#pragma once

// Shader language and program linking.
//
// A graphics program is a task, mesh and fragment shader linked together:
//
//   using Program = gl::RenderProgram<float, Task, Mesh, Fragment>;
//
// A compute program is one compute shader:
//
//   using Program = gl::ComputeProgram<float, Compute>;
//
// Shader members use the UNIFORM, BUFFER, ATTRIBUTE, VARYING and VARYING_OUT
// macros, which record their names and types at compile time. RenderProgram and
// ComputeProgram then validate the interfaces and expose typed bindings.
// Shaders run with a struct of the same name; the task stage runs once per
// task workgroup, the mesh stage once per mesh workgroup, the fragment stage
// once per 2x2 quad and the compute stage once per invocation. Compute local
// invocations share a thread team.

#include <new>
#include <atomic>
#include <concepts>
#include <coroutine>
#include <cstdlib>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "math.hpp"

#include "job_system.hpp"
#include "lane.hpp"

namespace gl {
  // Task emission. A task shader calls EmitMeshTasks, which copies the
  // current task payload into a work queue. The queue is consumed later by
  // mesh workgroups, one record per workgroup.
  namespace detail {
    struct TaskEmitContext {
      void (*emit)(void *owner, unsigned task, void const *payload,
                   ::std::size_t size, unsigned x, unsigned y, unsigned z);
      void *owner;
      unsigned task;
    };

    // Workgroup execution. One shader invocation is one coroutine. A large
    // workgroup submits every invocation to the job system, and a small
    // graphics workgroup runs its invocations on the calling worker. A barrier
    // suspends the invocation. The last arrival releases the whole phase, and
    // no worker blocks.
    struct CoroutineArena {
      // A block never moves once allocated. A coroutine frame stays valid
      // while the arena adds blocks for later frames.
      struct Block {
        ::std::vector<unsigned char> data;
        ::std::size_t used = 0;
      };

      ::std::vector<Block> blocks;

      void *allocate(::std::size_t size) {
        constexpr ::std::size_t align = alignof(::std::max_align_t);
        size = (size + align - 1) & ~(align - 1);

        for (Block& b : blocks)
          if (b.data.size() - b.used >= size) {
            void *p = b.data.data() + b.used;
            b.used += size;
            return p;
          }

        Block block;
        block.data.resize(size > 4096 ? size : 4096);
        block.used = size;
        blocks.push_back(::std::move(block));
        return blocks.back().data.data();
      }
    };

    inline thread_local CoroutineArena *active_arena = nullptr;

    struct FrameHeader {
      bool arena = false;
    };

    inline constexpr ::std::size_t frame_header_size =
      (sizeof(FrameHeader) + alignof(::std::max_align_t) - 1) &
      ~(alignof(::std::max_align_t) - 1);

    struct WorkgroupState;
    struct Invocation;
    struct WorkgroupTask;

    inline void resume_invocation(void *p);
    inline void resume_later(Invocation *invocation);

    struct WorkgroupPromise {
      WorkgroupState *workgroup = nullptr;
      Invocation *invocation = nullptr;

      WorkgroupTask get_return_object();
      ::std::suspend_always initial_suspend() noexcept { return {}; }
      ::std::suspend_always final_suspend() noexcept;
      void return_void() noexcept {}
      void unhandled_exception() noexcept { ::std::abort(); }

      static void *operator new(::std::size_t size) {
        void *raw = active_arena
          ? active_arena->allocate(size + frame_header_size)
          : ::operator new(size + frame_header_size);

        auto *header = static_cast<FrameHeader *>(raw);
        header->arena = active_arena != nullptr;
        return static_cast<char *>(raw) + frame_header_size;
      }

      static void operator delete(void *p) noexcept {
        if (!p)
          return;

        void *raw = static_cast<char *>(p) - frame_header_size;
        auto *header = static_cast<FrameHeader *>(raw);
        if (!header->arena)
          ::operator delete(raw);
      }

      static void operator delete(void *p, ::std::size_t) noexcept {
        operator delete(p);
      }
    };

    struct WorkgroupTask {
      using promise_type = WorkgroupPromise;
      ::std::coroutine_handle<WorkgroupPromise> handle;
    };

    inline WorkgroupTask
    WorkgroupPromise::get_return_object() {
      return { ::std::coroutine_handle<WorkgroupPromise>::from_promise(*this) };
    }

    struct Invocation {
      enum : int { created, running, suspended, finished };
      enum : int { idle, resuming, pending };

      WorkgroupState *workgroup = nullptr;
      ::std::coroutine_handle<WorkgroupPromise> handle;
      ::std::atomic<int> state {created};
      ::std::atomic<int> gate {idle};
    };

    struct WorkgroupState {
      JobSystem *scheduler;
      ::std::size_t local_size;
      ::std::atomic<::std::size_t> remaining;
      ::std::atomic<::std::size_t> outstanding {0};
      ::std::size_t arrived = 0;
      bool serial = false;
      ::std::mutex barrier_mutex;
      ::std::vector<Invocation *> waiters;
      ::std::vector<Invocation> invocations;
      CoroutineArena arena;

      WorkgroupState(JobSystem& system, ::std::size_t count)
        : scheduler(&system), local_size(count), remaining(count),
          invocations(count) {
      }

      void
      finish() {
        remaining.fetch_sub(1, ::std::memory_order_acq_rel);
      }

      // The invocation is already suspended when this call runs. The last
      // waiter releases the whole phase, so no worker blocks.
      void
      suspend_waiter(Invocation *invocation) {
        if (serial) {
          waiters.push_back(invocation);

          if (++arrived == local_size)
            arrived = 0;

          return;
        }

        ::std::unique_lock lock(barrier_mutex);
        waiters.push_back(invocation);

        if (++arrived < local_size)
          return;

        arrived = 0;

        for (Invocation *ready_invocation : waiters)
          resume_later(ready_invocation);

        waiters.clear();
      }
    };

    inline ::std::suspend_always
    WorkgroupPromise::final_suspend() noexcept {
      invocation->state.store(Invocation::finished, ::std::memory_order_release);
      workgroup->finish();
      return {};
    }

    inline void
    submit_invocation(Invocation *invocation) {
      invocation->workgroup->outstanding.fetch_add(
        1, ::std::memory_order_relaxed);
      invocation->workgroup->scheduler->submit(
        { &resume_invocation, invocation });
    }

    // A barrier releases an invocation only when the previous resume call for
    // it has returned. If a resume is in progress, record a pending resume and
    // let that call submit it before it exits.
    inline void
    resume_later(Invocation *invocation) {
      if (invocation->gate.exchange(Invocation::pending,
                                    ::std::memory_order_acq_rel) ==
          Invocation::idle)
        submit_invocation(invocation);
    }

    inline void
    resume_invocation(void *p) {
      Invocation& invocation = *static_cast<Invocation *>(p);

      int gate = invocation.gate.exchange(Invocation::resuming,
                                          ::std::memory_order_acq_rel);

      if (gate == Invocation::resuming) {
        invocation.workgroup->outstanding.fetch_sub(1, ::std::memory_order_acq_rel);
        return;
      }

      int state = invocation.state.load(::std::memory_order_acquire);

      if (state == Invocation::finished ||
          !invocation.state.compare_exchange_strong(
            state, Invocation::running, ::std::memory_order_acq_rel,
            ::std::memory_order_acquire)) {
        invocation.gate.store(Invocation::idle, ::std::memory_order_release);
        invocation.workgroup->outstanding.fetch_sub(1, ::std::memory_order_acq_rel);
        return;
      }

      invocation.handle.resume();

      if (invocation.gate.exchange(Invocation::idle,
                                   ::std::memory_order_acq_rel) ==
          Invocation::pending)
        submit_invocation(&invocation);

      invocation.workgroup->outstanding.fetch_sub(1, ::std::memory_order_acq_rel);
    }

    // A barrier suspends the invocation before it registers as a waiter. The
    // handoff coroutine runs after that suspension, so the last registration
    // never resumes a coroutine that is still inside await_suspend.
    struct Handoff {
      struct promise_type;
      using handle_type = ::std::coroutine_handle<promise_type>;

      struct promise_type {
        Handoff get_return_object();
        ::std::suspend_always initial_suspend() noexcept { return {}; }
        ::std::suspend_always final_suspend() noexcept { return {}; }
        void return_void() noexcept {}
        void unhandled_exception() noexcept { ::std::abort(); }
      };

      handle_type handle;

      Handoff(handle_type h) : handle(h) {}

      ~Handoff() {
        if (handle)
          handle.destroy();
      }

      Handoff(Handoff const&) = delete;
      Handoff& operator=(Handoff const&) = delete;
      Handoff(Handoff&&) = delete;
      Handoff& operator=(Handoff&&) = delete;
    };

    inline Handoff
    Handoff::promise_type::get_return_object() {
      return { handle_type::from_promise(*this) };
    }

    inline thread_local Invocation *pending_waiter = nullptr;

    inline Handoff
    handoff_coroutine() {
      for (;;) {
        if (Invocation *invocation = pending_waiter) {
          pending_waiter = nullptr;
          invocation->workgroup->suspend_waiter(invocation);
        }

        co_await ::std::suspend_always {};
      }
    }

    inline ::std::coroutine_handle<>
    handoff() {
      thread_local Handoff coroutine = handoff_coroutine();
      return coroutine.handle;
    }

    struct BarrierAwaiter {
      bool await_ready() const noexcept { return false; }

      ::std::coroutine_handle<>
      await_suspend(::std::coroutine_handle<WorkgroupPromise> h) const noexcept {
        Invocation *invocation = h.promise().invocation;
        invocation->state.store(Invocation::suspended,
                                ::std::memory_order_release);

        pending_waiter = invocation;
        return handoff();
      }

      void await_resume() const noexcept {}
    };
  }

  template<typename T, typename U>
  U
  interpolate(::gl::vec<3,T> const& P, U const& x, U const& y, U const& z) {
    return P.x * x + P.y * y + P.z * z;
  }

  template<typename T>
  struct plain {
    using TYPE = T;
  };

  template<>
  struct plain<::gl::lane::f> {
    using TYPE = float;
  };

  template<>
  struct plain<::gl::lane::vec<2>> {
    using TYPE = ::gl::vec<2,float>;
  };

  template<>
  struct plain<::gl::lane::vec<3>> {
    using TYPE = ::gl::vec<3,float>;
  };

  template<>
  struct plain<::gl::lane::vec<4>> {
    using TYPE = ::gl::vec<4,float>;
  };

  template<typename T>
  using plain_t = typename plain<T>::TYPE;

  inline ::gl::lane::f
  pack_lanes(float const (&v)[lane::width]) {
    return ::gl::lane::pack(v);
  }

  template<typename V>
  inline ::gl::lane::f
  pack_lanes(V const (&v)[lane::width], int c) {
    float a[lane::width];
    for (int i=0; i<lane::width; ++i)
      a[i] = v[i][c];
    return ::gl::lane::pack(a);
  }

  inline ::gl::lane::vec<2>
  pack_lanes(::gl::vec<2,float> const (&v)[lane::width]) {
    return ::gl::lane::vec<2>(pack_lanes(v, 0), pack_lanes(v, 1));
  }

  inline ::gl::lane::vec<3>
  pack_lanes(::gl::vec<3,float> const (&v)[lane::width]) {
    return ::gl::lane::vec<3>(pack_lanes(v, 0), pack_lanes(v, 1), pack_lanes(v, 2));
  }

  inline ::gl::lane::vec<4>
  pack_lanes(::gl::vec<4,float> const (&v)[lane::width]) {
    return ::gl::lane::vec<4>(pack_lanes(v, 0), pack_lanes(v, 1), pack_lanes(v, 2), pack_lanes(v, 3));
  }

  namespace shader {
    using ::std::size_t;

    template<typename...> struct LIST {};

    template<typename, typename> struct APPEND;

    template<typename U, typename... T>
    struct APPEND<LIST<T...>, U> {
      using TYPE = LIST<T..., U>;
    };

    template<size_t N>
    struct fixed_string {
      char data[N];

      constexpr fixed_string(char const (&s)[N]) : data{} {
        for (size_t i=0; i<N; i++)
          data[i] = s[i];
      }
    };

    template<size_t N>
    fixed_string(char const (&)[N]) -> fixed_string<N>;

    template<fixed_string S>
    struct KEY {
      static constexpr auto VALUE = S;
    };

    template<typename N, typename V>
    struct PAIR {
      using NAME = N;
      using TYPE = V;
    };

    template<typename, typename, typename = void> struct LOOKUP;

    template<typename K, typename V, typename... L>
    struct LOOKUP<K, LIST<PAIR<K,V>, L...>, void> {
      using TYPE = V;
   };

    template<typename K, typename V, typename... L>
    struct LOOKUP<K, LIST<V, L...>, ::std::void_t<typename LOOKUP<K, LIST<L...>>::TYPE>> {
      using TYPE = typename LOOKUP<K, LIST<L...>>::TYPE;
    };

    template<typename K, typename L>
    using LOOKUP_T = typename LOOKUP<K,L>::TYPE;

    template<typename K, typename V, typename L, typename = void>
    struct INSERT {
      using TYPE = typename APPEND<L, PAIR<K,V>>::TYPE;
    };

    template<typename K, typename V, typename L>
    struct INSERT<K,V,L, ::std::void_t<LOOKUP_T<K,L>>> {
      static_assert(::std::is_same<V, LOOKUP_T<K,L>>::value);
      using TYPE = L;
    };

    template<typename, typename...> struct EXTEND;

    template<typename L>
    struct EXTEND<L> {
      using TYPE = L;
    };

    template<typename L, typename... U>
    struct EXTEND<L, LIST<>, U...> {
      using TYPE = typename EXTEND<L, U...>::TYPE;
    };

    template<typename L, typename T, typename... U, typename... V>
    struct EXTEND<L, LIST<T, U...>, V...> {
      using TYPE = typename EXTEND<typename INSERT<typename T::NAME, typename T::TYPE, L>::TYPE, LIST<U...>, V...>::TYPE;
    };

    template<typename... U>
    using MAKE_PAIR_LIST = typename EXTEND<LIST<>, U...>::TYPE;


    template<typename L, typename M>
    struct VALIDATE;

    template<typename L, typename... M>
    struct VALIDATE<L, LIST<M...>> {
      static_assert((... && ::std::is_same_v<::gl::plain_t<typename M::TYPE>, LOOKUP_T<typename M::NAME, L>>));
      using TYPE = L;
    };

    template<typename L, typename... T>
    using ENSURE_DEFINED = typename VALIDATE<L, T...>::TYPE;

    template<typename, typename ...>
    constexpr
    size_t INDEX_OF = 0;

    template<typename T, typename... U>
    constexpr
    size_t INDEX_OF<T, T, U...> = 0;

    template<typename T, typename U, typename... V>
    constexpr
    size_t INDEX_OF<T, U, V...> = 1 + INDEX_OF<T, V...>;

    template<typename N, typename T, typename V, V* T::* x>
    struct MEMBER {
      using NAME = N;
      using TYPE = V;
      static constexpr auto POINTER = x;
    };

    template<typename> struct BINDING_DATA;

    template<typename... F>
    struct BINDING_DATA<LIST<F...>> {
      using FIELDS = LIST<F...>;
      void *ptr[sizeof...(F)]{};

      template<typename T>
      inline
      void
      set(LOOKUP_T<T, FIELDS> *p) {
        ptr[INDEX_OF<T, typename F::NAME...>] = p;
      }

      template<typename T, typename... M>
      inline
      void
      bind(T *x, size_t n) {
        auto f = [](auto&a, auto *p){a = p;};
        (f(x->*(M::POINTER), lookup<M>(n)),...);
      }

      template<typename M>
      inline
      typename M::TYPE *
      lookup(size_t n) {
        return ((typename M::TYPE *)(ptr[INDEX_OF<typename M::NAME, typename F::NAME...>]) + n);
      }

      template<typename M, typename V>
      inline
      V *
      lookup_typed(size_t n) {
        return ((V *)(ptr[INDEX_OF<typename M::NAME, typename F::NAME...>]) + n);
      }

      void
      alloc(size_t n) {
        new (&ptr) decltype(ptr) {::std::malloc(sizeof(typename F::TYPE)*n)...};
      }

      // dst = a + (b - a) * t, for every stored field.
      void
      lerp(size_t dst, size_t a, size_t b, float t) {
        size_t i = 0;
        auto f = [&](auto field) {
          using V = typename decltype(field)::TYPE;
          auto *p = (V *)(ptr[i++]);
          p[dst] = p[a] + (p[b] - p[a]) * t;
        };
        (f(F()),...);
      }

      // dst = src, for every stored field.
      void
      copy(size_t dst, size_t src) {
        size_t i = 0;
        auto f = [&](auto field) {
          using V = typename decltype(field)::TYPE;
          auto *p = (V *)(ptr[i++]);
          p[dst] = p[src];
        };
        (f(F()),...);
      }

      void
      free() {
        for(size_t i=0; i < sizeof...(F); i++)
          ::std::free(ptr[i]);
      }

    };

    template<typename FIELDS, typename ...M>
    struct BINDING {
      BINDING_DATA<FIELDS> data;

      template<size_t N, typename V>
      inline
      void
      set(char const (&name)[N], V *p) {
        set(name, p, FIELDS());
      }

      template<size_t N, typename V, typename... F>
      inline
      void
      set(char const (&name)[N], V *p, LIST<F...>) {
        bool found = false, mismatch = false;

        auto f = [&](auto field) {
          using Member = decltype(field);
          using Key = typename Member::NAME;
          if (!found && ::std::strcmp(name, Key::VALUE.data) == 0) {
            if constexpr (::std::is_same_v<typename Member::TYPE, V>)
              data.template set<typename Member::NAME>(p);
            else
              mismatch = true;
            found = true;
          }
        };

        (f(F()),...);

        if (!found)
          throw ::std::runtime_error("unknown shader member");
        if (mismatch)
          throw ::std::runtime_error("shader member type mismatch");
      }

      template<typename T, typename... L>
      inline
      void
      bind(T *x, size_t n, LIST<L...>) {
        data.template bind<T,L...>(x, n);
      }

      template<typename T, typename L = LOOKUP_T<T, LIST<M...>>>
      inline
      void
      bind(T *v, size_t n=0) {
        bind(v, n, L());
      }
    };


    enum class kind { uniform, attribute, varying, shared, storage };

    template<kind, typename, size_t>
    struct Counter {
    };

    template<kind K, typename T, size_t N>
    concept has_member = requires {
      gl_shader_member_probe(Counter<K, T, N>{}, (T *)nullptr);
    };

    template<kind K, typename T, size_t N>
    using MEMBER_TYPE = ::std::remove_pointer_t<decltype(gl_shader_member_probe(Counter<K, T, N>{}, (T *)nullptr))>;

    template<kind K, typename T, size_t N, size_t MAX, typename L>
    consteval auto
    collect_members() {
      if constexpr (N == MAX)
        return L {};
      else if constexpr (has_member<K, T, N>)
        return collect_members<K, T, N + 1, MAX, typename APPEND<L, MEMBER_TYPE<K, T, N>>::TYPE>();
      else
        return collect_members<K, T, N + 1, MAX, L>();
    }

    template<kind K, typename T>
    using MEMBERS = decltype(collect_members<K, T, 0, 256, LIST<>>());

    template<typename Program, typename... M>
    struct INTERPOLATION {
      alignas(::gl::lane::vec<4>) char buf[(0 + ... + sizeof(typename M::TYPE))];

      INTERPOLATION(typename Program::vec3 const& P, decltype(Program::varying.data)& data, size_t i0, size_t i1, size_t i2) {
        char *p = buf;

        auto f = [&p,&P](size_t size, auto*x, auto*y, auto*z){
          *((decltype(x))p) = ::gl::interpolate(P, *x, *y, *z);
          p += size;
        };

        (f(sizeof(typename M::TYPE),
           data.template lookup<M>(i0),
           data.template lookup<M>(i1),
           data.template lookup<M>(i2)),...);
      }

      INTERPOLATION(typename Program::vec3 const (&P)[lane::width], decltype(Program::varying.data)& data, size_t i0, size_t i1, size_t i2) {
        char *p = buf;
        (assign<M>(p, P, data, i0, i1, i2),...);
      }

    private:
      template<typename U>
      static
      void
      assign(char *&p, typename Program::vec3 const (&P)[lane::width], decltype(Program::varying.data)& data, size_t i0, size_t i1, size_t i2) {
        using V = ::gl::plain_t<typename U::TYPE>;

        auto x = data.template lookup_typed<U, V>(i0);
        auto y = data.template lookup_typed<U, V>(i1);
        auto z = data.template lookup_typed<U, V>(i2);

        V q[lane::width];
        for (int i=0; i<lane::width; ++i)
          q[i] = ::gl::interpolate(P[i], *x, *y, *z);

        *reinterpret_cast<typename U::TYPE *>(p) = ::gl::pack_lanes(q);

        p += sizeof(typename U::TYPE);
      }

    public:

      void
      bind(typename Program::Fragment *frag) {
        char *p = buf;

        auto f = [frag,&p](size_t size, auto m) {
          frag->*m = (::std::remove_reference_t<decltype(frag->*m)>)p;
          p += size;
        };

        (f(sizeof(typename M::TYPE), M::POINTER),...);
      }

    };

    // A task stage that declares TASK_PAYLOAD and uses TASK_SHADER_EMIT
    // drives a dynamic mesh workgroup queue instead of the legacy mask.
    template<typename T, typename = void>
    struct task_emits_tasks : ::std::false_type {};

    template<typename T>
    struct task_emits_tasks<T, ::std::void_t<typename T::__emits_mesh_tasks>> : ::std::true_type {};

    // A mesh stage that declares gl_MaxPrimitives emits vertices plus
    // triangle indices. Without it, the output is a triangle list.
    template<typename T, typename = void>
    struct mesh_writes_indices : ::std::false_type {};

    template<typename T>
    struct mesh_writes_indices<T, ::std::void_t<decltype(T::gl_MaxPrimitives)>> : ::std::true_type {};

    template<typename T, typename = void>
    struct has_payload : ::std::false_type {};

    template<typename T>
    struct has_payload<T, ::std::void_t<typename T::__payload_type>> : ::std::true_type {};

    template<typename T, bool = has_payload<T>::value>
    struct payload_type_of {
      using TYPE = void;
    };

    template<typename T>
    struct payload_type_of<T, true> {
      using TYPE = typename T::__payload_type;
    };

    template<typename T, bool = has_payload<T>::value>
    struct payload_bytes_of : ::std::integral_constant<size_t, 0> {};

    template<typename T>
    struct payload_bytes_of<T, true> : ::std::integral_constant<size_t, sizeof(typename T::__payload_type)> {};

    template<bool, typename A, typename B>
    struct same_payload : ::std::true_type {};

    template<typename A, typename B>
    struct same_payload<true, A, B> : ::std::is_same<A, B> {};

    template<bool, typename V>
    struct copyable_payload : ::std::true_type {};

    template<typename V>
    struct copyable_payload<true, V> : ::std::is_trivially_copyable<V> {};

    template<typename M, bool = mesh_writes_indices<M>::value>
    struct max_primitives_of {
      static constexpr size_t VALUE = M::gl_MaxVertices / 3;
    };

    template<typename M>
    struct max_primitives_of<M, true> {
      static constexpr size_t VALUE = M::gl_MaxPrimitives;
    };

    template<typename T, typename = void>
    struct local_size_of : ::std::integral_constant<size_t, 1> {};

    template<typename T>
    struct local_size_of<T, ::std::void_t<decltype(T::gl_LocalSize)>>
      : ::std::integral_constant<size_t, T::gl_LocalSize> {};

    template<typename T, typename = void>
    struct workgroup_stage : ::std::false_type {};

    template<typename T>
    struct workgroup_stage<T, ::std::void_t<typename T::__workgroup>> : ::std::true_type {};

    template<typename L>
    struct shared_bytes_of;

    template<typename... F>
    struct shared_bytes_of<LIST<F...>> {
      static constexpr size_t VALUE = (0 + ... + (sizeof(typename F::TYPE) + alignof(typename F::TYPE)));
    };

    template<typename T>
    concept task_stage = requires (T &t) {
      typename T::vec4;
      t.gl_TaskCount;
    };

    template<typename T>
    concept mesh_stage = requires (T &t) {
      typename T::vec4;
      t.gl_Position;
      t.gl_VertexCount;
      { T::gl_MaxVertices } -> ::std::convertible_to<::std::size_t>;
    };

    template<typename T>
    concept fragment_stage = requires (T &t) {
      typename T::vec4;
      t.gl_FragColor;
    };

    template<typename T>
    concept compute_stage = requires (T &t) {
      typename T::vec4;
      t.gl_GlobalInvocationID;
      t.gl_LocalInvocationID;
      t.gl_NumWorkGroups;
    };

    template<typename S, typename... M>
    inline
    void
    bind_shared(S *s, void *base, LIST<M...>) {
      size_t offset = 0;

      auto f = [&](auto m) {
        using V = typename decltype(m)::TYPE;
        offset = (offset + alignof(V) - 1) & ~(alignof(V) - 1);
        s->*(decltype(m)::POINTER) =
          reinterpret_cast<V *>(static_cast<char *>(base) + offset);
        offset += sizeof(V);
      };

      (f(M()),...);
    }

    // Run one workgroup. A plain stage runs its body once. A workgroup stage
    // runs one coroutine per local invocation. A barrier suspends the
    // invocation. Small graphics workgroups finish on the calling worker, so
    // thousands of workgroups keep every core busy without a task per
    // invocation. Large workgroups submit each invocation to the pool.
    template<bool Group, bool SmallSerial, typename Stage>
    inline
    void
    run_workgroup(Stage *stages, size_t count) {
      if constexpr (!Group) {
        stages[0].main();
      } else {
        JobSystem& system = job_system();
        detail::WorkgroupState state(system, count);

        detail::CoroutineArena *previous_arena = detail::active_arena;
        detail::active_arena = &state.arena;

        for (size_t j=0; j<count; ++j) {
          auto task = stages[j].main();
          auto handle = task.handle;

          handle.promise().workgroup = &state;
          handle.promise().invocation = &state.invocations[j];

          state.invocations[j].workgroup = &state;
          state.invocations[j].handle = handle;
        }

        detail::active_arena = previous_arena;

        bool serial = false;
        if constexpr (SmallSerial)
          serial = count <= 8;

        if (serial) {
          state.serial = true;

          ::std::vector<detail::Invocation *> ready;
          ready.reserve(count);

          for (auto &invocation : state.invocations)
            ready.push_back(&invocation);

          while (state.remaining.load(::std::memory_order_acquire) != 0) {
            for (detail::Invocation *invocation : ready) {
              invocation->state.store(detail::Invocation::running,
                                      ::std::memory_order_relaxed);
              invocation->handle.resume();
            }

            if (state.remaining.load(::std::memory_order_acquire) == 0)
              break;

            ready.clear();
            ready.swap(state.waiters);

            if (ready.empty())
              break;
          }
        } else {
          for (size_t j=0; j<count; ++j)
            detail::submit_invocation(&state.invocations[j]);

          system.wait_until([&state] {
            return state.remaining.load(::std::memory_order_acquire) == 0 &&
                   state.outstanding.load(::std::memory_order_acquire) == 0;
          });
        }

        for (auto &invocation : state.invocations) {
          if (invocation.handle) {
            invocation.handle.destroy();
            invocation.handle = {};
          }
        }
      }
    }

    template<typename T, template<typename> typename TaskStage, template<typename> typename MeshStage, template<typename> typename F>
      requires task_stage<TaskStage<T>> && mesh_stage<MeshStage<T>> && fragment_stage<F<T>>
    struct RenderProgram {
      using Float = T;
      using Task = TaskStage<T>;
      using Mesh = MeshStage<T>;
      using Fragment = F<T>;

      using vec2 = ::gl::vec<2,T>;
      using vec3 = ::gl::vec<3,T>;
      using vec4 = ::gl::vec<4,T>;
      using mat4 = ::gl::mat<4,4,T>;

      using task_uniforms = MEMBERS<kind::uniform, Task>;
      using mesh_uniforms = MEMBERS<kind::uniform, Mesh>;
      using fragment_uniforms = MEMBERS<kind::uniform, Fragment>;
      using task_attributes = MEMBERS<kind::attribute, Task>;
      using mesh_attributes = MEMBERS<kind::attribute, Mesh>;
      using mesh_varyings = MEMBERS<kind::varying, Mesh>;
      using fragment_varyings = MEMBERS<kind::varying, Fragment>;
      using task_shared = MEMBERS<kind::shared, Task>;
      using mesh_shared = MEMBERS<kind::shared, Mesh>;

      BINDING<
        MAKE_PAIR_LIST<task_uniforms, mesh_uniforms, fragment_uniforms>,
        PAIR<Task, task_uniforms>,
        PAIR<Mesh, mesh_uniforms>,
        PAIR<Fragment, fragment_uniforms>
        > uniform;

      BINDING<
        MAKE_PAIR_LIST<task_attributes>,
        PAIR<Task, task_attributes>
        > task_attribute;

      BINDING<
        MAKE_PAIR_LIST<mesh_attributes>,
        PAIR<Mesh, mesh_attributes>
        > mesh_attribute;

      BINDING<
        ENSURE_DEFINED<MAKE_PAIR_LIST<mesh_varyings>, fragment_varyings>,
        PAIR<Mesh, mesh_varyings>,
        PAIR<Fragment, fragment_varyings>
        > varying;

      static constexpr bool dynamic = task_emits_tasks<Task>::value;
      static constexpr bool indexed = mesh_writes_indices<Mesh>::value;
      static constexpr bool task_group = workgroup_stage<Task>::value;
      static constexpr bool mesh_group = workgroup_stage<Mesh>::value;
      static constexpr size_t task_local_size = local_size_of<Task>::value;
      static constexpr size_t mesh_local_size = local_size_of<Mesh>::value;
      static constexpr size_t task_shared_bytes = shared_bytes_of<task_shared>::VALUE;
      static constexpr size_t mesh_shared_bytes = shared_bytes_of<mesh_shared>::VALUE;

      static_assert(task_local_size >= 1 && task_local_size <= 1024,
                    "task local size is outside 1..1024");
      static_assert(mesh_local_size >= 1 && mesh_local_size <= 1024,
                    "mesh local size is outside 1..1024");

      static_assert(!dynamic || has_payload<Task>::value,
                    "an emitting task shader needs TASK_PAYLOAD");
      static_assert(!dynamic || has_payload<Mesh>::value,
                    "a mesh shader for an emitting task needs MESH_PAYLOAD");
      static_assert(!dynamic || same_payload<dynamic,
                      typename payload_type_of<Task>::TYPE,
                      typename payload_type_of<Mesh>::TYPE>::value,
                    "task and mesh payload types differ");
      static_assert(!dynamic || copyable_payload<dynamic,
                      typename payload_type_of<Task>::TYPE>::value,
                    "the task payload must be trivially copyable");

      static constexpr size_t payload_bytes = payload_bytes_of<Task>::value;

      static constexpr size_t max_vertices = Mesh::gl_MaxVertices;
      static_assert(max_vertices >= 3);
      static_assert(indexed || max_vertices % 3 == 0,
                    "a triangle-list mesh stage emits a multiple of three vertices");

      // A primitive crosses the near plane at most once, so clipping adds at
      // most two vertices and two triangles per primitive. One mesh workgroup
      // owns one slab: output vertices first, then clip vertices. The triangle
      // slab keeps the input index list and the clipped list apart.
      static constexpr size_t max_primitives = max_primitives_of<Mesh>::VALUE;
      static_assert(max_primitives >= 1);
      static_assert(!indexed || (max_vertices <= 256 && max_primitives <= 256),
                    "indexed mesh output exceeds the 256 vertex/primitive limit");
      static constexpr size_t slab_vertices = max_vertices + 2 * max_primitives;
      static constexpr size_t slab_triangles = 3 * max_primitives;

      // mesh_groups is the number of mesh workgroups. A legacy program fixes
      // it at link time. An emitting task shader fills a queue of at most
      // mesh_groups records, split evenly across task workgroups.
      size_t mesh_groups;
      size_t tasks;
      size_t invocations;
      size_t emit_per_task = 0;
      vec4 *gl_Position;
      unsigned *gl_VertexCount;
      unsigned *gl_VertexBase;
      unsigned *gl_PrimitiveBase;
      unsigned *gl_TriangleCount;
      unsigned *gl_Triangles;
      unsigned *gl_TaskCount;

      struct EmitInfo {
        unsigned id[3];
        unsigned draw_id = 0;
        unsigned base_instance = 0;
      };

      ::std::vector<EmitInfo> emit_info;
      ::std::vector<unsigned> task_group_id;
      ::std::vector<unsigned> task_draw_id;
      ::std::vector<unsigned> task_base_instance;
      ::std::vector<unsigned char> emit_payload;
      ::std::vector<unsigned> emit_count;
      ::std::vector<detail::TaskEmitContext> emit_context;

      RenderProgram(size_t groups, size_t task_count)
        : mesh_groups(groups), tasks(task_count) {
        if constexpr (dynamic) {
          emit_per_task = tasks ? (mesh_groups + tasks - 1) / tasks : 0;
          invocations = tasks * emit_per_task;
        } else {
          invocations = mesh_groups;
        }

        gl_Position = (vec4 *)::std::malloc(sizeof(vec4) * invocations * slab_vertices);
        gl_VertexCount = (unsigned *)::std::malloc(sizeof(unsigned) * invocations);
        gl_VertexBase = (unsigned *)::std::malloc(sizeof(unsigned) * invocations);
        gl_PrimitiveBase = (unsigned *)::std::malloc(sizeof(unsigned) * invocations);
        gl_TriangleCount = (unsigned *)::std::malloc(sizeof(unsigned) * invocations);
        gl_Triangles = (unsigned *)::std::malloc(sizeof(unsigned) * invocations * slab_triangles * 3);
        gl_TaskCount = (unsigned *)::std::malloc(sizeof(unsigned) * tasks);
        varying.data.alloc(invocations * slab_vertices);

        for (size_t i=0; i<invocations; ++i) {
          gl_VertexCount[i] = 0;
          gl_TriangleCount[i] = 0;
          gl_VertexBase[i] = unsigned(i * slab_vertices);
          gl_PrimitiveBase[i] = unsigned(i * slab_triangles * 3 + max_primitives * 3);
        }

        for (size_t i=0; i<tasks; ++i)
          gl_TaskCount[i] = 0;

        task_group_id.resize(tasks);
        task_draw_id.assign(tasks, 0);
        task_base_instance.assign(tasks, 0);

        for (size_t i=0; i<tasks; ++i)
          task_group_id[i] = unsigned(i);

        if constexpr (dynamic) {
          emit_info.resize(invocations);
          emit_payload.resize(invocations * payload_bytes);
          emit_count.assign(tasks, 0);
          emit_context.resize(tasks);

          for (size_t i=0; i<tasks; ++i)
            emit_context[i] = { &RenderProgram::emit_thunk, this, unsigned(i) };
        }
      }

      RenderProgram(RenderProgram const&) = delete;
      RenderProgram& operator=(RenderProgram const&) = delete;

      RenderProgram(RenderProgram&& other) noexcept
        : uniform(other.uniform), task_attribute(other.task_attribute),
          mesh_attribute(other.mesh_attribute), varying(other.varying),
          mesh_groups(other.mesh_groups), tasks(other.tasks),
          invocations(other.invocations), emit_per_task(other.emit_per_task),
          gl_Position(other.gl_Position), gl_VertexCount(other.gl_VertexCount),
          gl_VertexBase(other.gl_VertexBase), gl_PrimitiveBase(other.gl_PrimitiveBase),
          gl_TriangleCount(other.gl_TriangleCount), gl_Triangles(other.gl_Triangles),
          gl_TaskCount(other.gl_TaskCount),
          emit_info(::std::move(other.emit_info)),
          task_group_id(::std::move(other.task_group_id)),
          task_draw_id(::std::move(other.task_draw_id)),
          task_base_instance(::std::move(other.task_base_instance)),
          emit_payload(::std::move(other.emit_payload)),
          emit_count(::std::move(other.emit_count)),
          emit_context(::std::move(other.emit_context)) {
        other.mesh_groups = other.tasks = other.invocations = other.emit_per_task = 0;
        other.gl_Position = nullptr;
        other.gl_VertexCount = nullptr;
        other.gl_VertexBase = nullptr;
        other.gl_PrimitiveBase = nullptr;
        other.gl_TriangleCount = nullptr;
        other.gl_Triangles = nullptr;
        other.gl_TaskCount = nullptr;
        for (void*& p : other.varying.data.ptr)
          p = nullptr;

        // Emission contexts point back at the queue owner.
        for (auto& c : emit_context)
          c.owner = this;
      }

      ~RenderProgram() {
        varying.data.free();
        free(gl_Position);
        free(gl_VertexCount);
        free(gl_VertexBase);
        free(gl_PrimitiveBase);
        free(gl_TriangleCount);
        free(gl_Triangles);
        free(gl_TaskCount);
      }

      static
      void
      emit_thunk(void *owner, unsigned task, void const *payload, size_t size,
                 unsigned x, unsigned y, unsigned z) {
        RenderProgram *self = static_cast<RenderProgram *>(owner);
        if (size != payload_bytes || task >= self->tasks || self->emit_per_task == 0)
          return;

        size_t base = size_t(task) * self->emit_per_task;
        size_t n = self->emit_count[task];
        size_t total = size_t(x) * size_t(y) * size_t(z);

        for (size_t e = 0; e < total && n < self->emit_per_task; ++e) {
          size_t slot = base + n;

          self->emit_info[slot].id[0] = unsigned(e % x);
          self->emit_info[slot].id[1] = unsigned((e / x) % y);
          self->emit_info[slot].id[2] = unsigned(e / (size_t(x) * y));

          self->emit_info[slot].draw_id = self->task_draw_id[task];
          self->emit_info[slot].base_instance = self->task_base_instance[task];

          if (payload_bytes)
            ::std::memcpy(self->emit_payload.data() + slot * payload_bytes,
                          payload, payload_bytes);

          ++n;
        }

        self->emit_count[task] = unsigned(n);
      }

      void
      reset_emissions() {
        if constexpr (dynamic)
          for (unsigned& c : emit_count)
            c = 0;
      }

      void
      reset_task_draws() {
        for (size_t i=0; i<task_group_id.size(); ++i)
          task_group_id[i] = unsigned(i);
        for (unsigned& id : task_draw_id)
          id = 0;
        for (unsigned& base : task_base_instance)
          base = 0;
      }

      bool
      emitted(size_t i) const {
        if constexpr (dynamic) {
          if (!emit_per_task)
            return false;

          size_t task = i / emit_per_task;
          return task < tasks && (i - task * emit_per_task) < emit_count[task];
        } else {
          (void)i;
          return true;
        }
      }

      bool
      visible(size_t task) const {
        return gl_TaskCount[task] != 0;
      }

      bool
      active_group(size_t i, size_t triangles_per_task) const {
        if constexpr (dynamic) {
          (void)triangles_per_task;
          return emitted(i);
        } else {
          return visible(i / triangles_per_task);
        }
      }

      size_t
      mesh_group_count() const {
        if constexpr (dynamic) {
          size_t n = 0;
          for (unsigned c : emit_count)
            n += c;
          return n;
        } else {
          return invocations;
        }
      }

      size_t
      rendered_triangles(size_t triangles_per_task = 1) const {
        size_t n = 0;
        for (size_t i=0; i<invocations; ++i)
          if (active_group(i, triangles_per_task))
            n += gl_TriangleCount[i];
        return n;
      }

      template<typename L=mesh_varyings>
      static
      inline
      void
      fix_varying(Mesh *v, T const *w, size_t n) {
        fix_varying(v, w, n, L());
      }

      template<typename... U>
      static
      inline
      void
      fix_varying(Mesh *v, T const *w, size_t n, LIST<U...>) {
        (void)w;
        for (size_t k=0; k<n; ++k) {
          auto f = [k,w](auto *p){ p[k] = p[k] * w[k]; };
          (f(v->*(U::POINTER)),...);
        }
      }

      template<typename L=fragment_varyings>
      inline
      auto
      interpolate(vec3 const& P, size_t i0, size_t i1, size_t i2) {
        return interpolate(P, i0, i1, i2, L());
      }

      template<typename... U>
      inline
      auto
      interpolate(vec3 const& P, size_t i0, size_t i1, size_t i2, LIST<U...>) {
        return INTERPOLATION<RenderProgram, U...>(P, varying.data, i0, i1, i2);
      }

      template<typename L=fragment_varyings>
      inline
      auto
      interpolate(vec3 const (&P)[lane::width], size_t i0, size_t i1, size_t i2) {
        return interpolate(P, i0, i1, i2, L());
      }

      template<typename... U>
      inline
      auto
      interpolate(vec3 const (&P)[lane::width], size_t i0, size_t i1, size_t i2, LIST<U...>) {
        return INTERPOLATION<RenderProgram, U...>(P, varying.data, i0, i1, i2);
      }

      void
      bind_task_shared(Task *t, void *base) const {
        ::gl::shader::bind_shared(t, base, task_shared{});
      }

      void
      bind_mesh_shared(Mesh *m, void *base) const {
        ::gl::shader::bind_shared(m, base, mesh_shared{});
      }

      void
      run_task_stage(Task *tasks) const {
        ::gl::shader::run_workgroup<task_group, true>(tasks, task_local_size);
      }

      void
      run_mesh_stage(Mesh *meshes) const {
        ::gl::shader::run_workgroup<mesh_group, true>(meshes, mesh_local_size);
      }
    };

    template<typename T, template<typename> typename C>
      requires compute_stage<C<T>>
    struct ComputeProgram {
      using Float = T;
      using Shader = C<T>;

      using vec2 = ::gl::vec<2,T>;
      using vec3 = ::gl::vec<3,T>;
      using vec4 = ::gl::vec<4,T>;
      using mat4 = ::gl::mat<4,4,T>;

      using uniforms = MEMBERS<kind::uniform, Shader>;
      using buffers = MEMBERS<kind::storage, Shader>;
      using shared = MEMBERS<kind::shared, Shader>;

      BINDING<MAKE_PAIR_LIST<uniforms>, PAIR<Shader, uniforms>> uniform;
      BINDING<MAKE_PAIR_LIST<buffers>, PAIR<Shader, buffers>> buffer;

      static constexpr size_t local_size = local_size_of<Shader>::value;
      static constexpr size_t shared_bytes = shared_bytes_of<shared>::VALUE;

      static_assert(local_size >= 1 && local_size <= 1024,
                    "compute local size is outside 1..1024");
      static_assert(requires (Shader &s) {
                      { s.main() } -> ::std::same_as<::gl::detail::WorkgroupTask>;
                    },
                    "COMPUTE_SHADER body must use GROUP_MAIN()");

      void
      bind_shared(Shader *s, void *base) const {
        ::gl::shader::bind_shared(s, base, shared{});
      }

      void
      run(Shader *shaders, size_t count) const {
        ::gl::shader::run_workgroup<true, false>(shaders, count);
      }
    };
  }

  using shader::RenderProgram;
  using shader::ComputeProgram;

  // Storage-buffer atomics. Global buffers are shared by every workgroup, so
  // these use relaxed atomic operations. Shared memory is already serialized
  // inside one workgroup, but the same functions are safe there too.
  template<::std::integral T>
  inline T
  atomicAdd(T *p, T v) {
    return ::std::atomic_ref<T>(*p).fetch_add(v, ::std::memory_order_relaxed);
  }

  inline float
  atomicAdd(float *p, float v) {
    ::std::atomic_ref<float> a(*p);
    float old = a.load(::std::memory_order_relaxed);

    while (!a.compare_exchange_weak(old, old + v, ::std::memory_order_relaxed)) {
    }

    return old;
  }

  template<::std::integral T>
  inline T
  atomicMin(T *p, T v) {
    ::std::atomic_ref<T> a(*p);
    T old = a.load(::std::memory_order_relaxed);

    while (v < old && !a.compare_exchange_weak(old, v, ::std::memory_order_relaxed)) {
    }

    return old;
  }

  inline float
  atomicMin(float *p, float v) {
    ::std::atomic_ref<float> a(*p);
    float old = a.load(::std::memory_order_relaxed);

    while (v < old && !a.compare_exchange_weak(old, v, ::std::memory_order_relaxed)) {
    }

    return old;
  }

  template<::std::integral T>
  inline T
  atomicMax(T *p, T v) {
    ::std::atomic_ref<T> a(*p);
    T old = a.load(::std::memory_order_relaxed);

    while (v > old && !a.compare_exchange_weak(old, v, ::std::memory_order_relaxed)) {
    }

    return old;
  }

  inline float
  atomicMax(float *p, float v) {
    ::std::atomic_ref<float> a(*p);
    float old = a.load(::std::memory_order_relaxed);

    while (v > old && !a.compare_exchange_weak(old, v, ::std::memory_order_relaxed)) {
    }

    return old;
  }

  template<::std::integral T>
  inline T
  atomicAnd(T *p, T v) {
    return ::std::atomic_ref<T>(*p).fetch_and(v, ::std::memory_order_relaxed);
  }

  template<::std::integral T>
  inline T
  atomicOr(T *p, T v) {
    return ::std::atomic_ref<T>(*p).fetch_or(v, ::std::memory_order_relaxed);
  }

  template<::std::integral T>
  inline T
  atomicXor(T *p, T v) {
    return ::std::atomic_ref<T>(*p).fetch_xor(v, ::std::memory_order_relaxed);
  }

  template<typename T>
    requires ::std::is_trivially_copyable_v<T>
  inline T
  atomicExchange(T *p, T v) {
    return ::std::atomic_ref<T>(*p).exchange(v, ::std::memory_order_relaxed);
  }

  template<typename T>
    requires ::std::is_trivially_copyable_v<T>
  inline T
  atomicCompSwap(T *p, T compare, T data) {
    ::std::atomic_ref<T> a(*p);
    T old = compare;
    a.compare_exchange_strong(old, data, ::std::memory_order_relaxed);
    return old;
  }
}

#define _VAR(k, v, ...)                                                 \
  union {                                                               \
    struct {                                                            \
      ::std::add_lvalue_reference_t< __VA_ARGS__ > v;                   \
    };                                                                  \
    ::std::add_pointer_t< __VA_ARGS__ > _ptr_##v;                       \
  };                                                                    \
  friend constexpr ::gl::shader::MEMBER<                                \
    ::gl::shader::KEY<#v>, __CLASS__, __VA_ARGS__,                      \
    &__CLASS__::_ptr_##v> *                                             \
  gl_shader_member_probe(                                               \
    ::gl::shader::Counter<k, __CLASS__,                                 \
      __COUNTER__ - __CLASS__::__counter_base>,                         \
    __CLASS__ *) { return nullptr; }


#define _VAR_OUT(k, v, ...)                                             \
  ::std::add_pointer_t< __VA_ARGS__ > v;                                \
  friend constexpr ::gl::shader::MEMBER<                                \
    ::gl::shader::KEY<#v>, __CLASS__, __VA_ARGS__,                      \
    &__CLASS__::v> *                                                    \
  gl_shader_member_probe(                                               \
    ::gl::shader::Counter<k, __CLASS__,                                 \
      __COUNTER__ - __CLASS__::__counter_base>,                         \
    __CLASS__ *) { return nullptr; }


#define UNIFORM(v, ...) _VAR(::gl::shader::kind::uniform, v, __VA_ARGS__)
#define BUFFER(v, ...) _VAR(::gl::shader::kind::storage, v, __VA_ARGS__)
#define ATTRIBUTE(v, ...) _VAR(::gl::shader::kind::attribute, v, __VA_ARGS__)
#define ATTRIBUTE_IN(v, ...) _VAR_OUT(::gl::shader::kind::attribute, v, __VA_ARGS__)
#define VARYING(v, ...) _VAR(::gl::shader::kind::varying, v, __VA_ARGS__)
#define VARYING_OUT(v, ...) _VAR_OUT(::gl::shader::kind::varying, v, __VA_ARGS__)

// Workgroup shared memory. The name is a reference to an array with N
// elements. Every invocation of one workgroup sees the same storage, and the
// storage is zeroed before the workgroup starts.
#define SHARED(v, N, ...)                                               \
  union {                                                               \
    struct {                                                            \
      __VA_ARGS__ (&v)[N];                                              \
    };                                                                  \
    __VA_ARGS__ (*_ptr_##v)[N];                                         \
  };                                                                    \
  friend constexpr ::gl::shader::MEMBER<                                \
    ::gl::shader::KEY<#v>, __CLASS__, __VA_ARGS__[N],                   \
    &__CLASS__::_ptr_##v> *                                             \
  gl_shader_member_probe(                                               \
    ::gl::shader::Counter<::gl::shader::kind::shared, __CLASS__,        \
      __COUNTER__ - __CLASS__::__counter_base>,                         \
    __CLASS__ *) { return nullptr; }


#define TASK_SHADER(T,F)                                                \
  using __CLASS__ = T;                                                  \
  static constexpr ::std::size_t __counter_base = __COUNTER__;          \
  using vec2 = ::gl::vec<2,F>;                                          \
  using vec3 = ::gl::vec<3,F>;                                          \
  using uvec3 = ::gl::vec<3,unsigned>;                                  \
  using vec4 = ::gl::vec<4,F>;                                          \
  using mat4 = ::gl::mat<4,4,F>;                                        \
  union {                                                               \
    struct {                                                            \
      unsigned& gl_TaskCount;                                           \
    };                                                                  \
    unsigned* _ptr_gl_TaskCount;                                        \
  };                                                                    \
  uvec3 gl_WorkGroupID;                                                 \
  unsigned gl_DrawID;                                                   \
  unsigned gl_BaseInstance

// A task shader that emits mesh workgroups. EmitMeshTasks snapshots the
// payload into the work queue, and gl_WorkGroupID.x selects the instance.
#define TASK_SHADER_EMIT(T,F)                                           \
  TASK_SHADER(T,F);                                                     \
  ::gl::detail::TaskEmitContext *__emit_context;                        \
  using __emits_mesh_tasks = void;                                      \
  void EmitMeshTasks(unsigned x, unsigned y, unsigned z) {              \
    __emit_context->emit(__emit_context->owner, __emit_context->task,   \
                         &taskPayloadSharedEXT,                         \
                         sizeof(taskPayloadSharedEXT), x, y, z);        \
  }                                                                     \
  void EmitMeshTasks(unsigned count) { EmitMeshTasks(count, 1, 1); }

#define TASK_PAYLOAD(...)                                               \
  using __payload_type = __VA_ARGS__;                                   \
  __VA_ARGS__ taskPayloadSharedEXT

#define MESH_SHADER(T,F)                                                \
  using __CLASS__ = T;                                                  \
  static constexpr ::std::size_t __counter_base = __COUNTER__;          \
  using vec2 = ::gl::vec<2,F>;                                          \
  using vec3 = ::gl::vec<3,F>;                                          \
  using uvec3 = ::gl::vec<3,unsigned>;                                  \
  using vec4 = ::gl::vec<4,F>;                                          \
  using mat4 = ::gl::mat<4,4,F>;                                        \
  vec4 *gl_Position;                                                    \
  union {                                                               \
    struct {                                                            \
      unsigned& gl_VertexCount;                                         \
    };                                                                  \
    unsigned* _ptr_gl_VertexCount;                                      \
  };                                                                    \
  uvec3 gl_WorkGroupID;                                                 \
  unsigned gl_DrawID;                                                   \
  unsigned gl_BaseInstance

// A mesh shader with an independent primitive limit. It writes unique
// vertices to gl_Position and triangle indices to
// gl_PrimitiveTriangleIndicesEXT, then sets gl_VertexCount and
// gl_PrimitiveCount. Vertices can be shared inside one workgroup.
#define MESH_SHADER_INDEXED(T,F)                                        \
  MESH_SHADER(T,F);                                                     \
  uvec3 *gl_PrimitiveTriangleIndicesEXT;                                \
  union {                                                               \
    struct {                                                            \
      unsigned& gl_PrimitiveCount;                                      \
    };                                                                  \
    unsigned* _ptr_gl_PrimitiveCount;                                   \
  };                                                                    \
  void SetMeshOutputsEXT(unsigned v, unsigned p) {                      \
    gl_VertexCount = v;                                                 \
    gl_PrimitiveCount = p;                                              \
  }

#define MESH_PAYLOAD(...) TASK_PAYLOAD(__VA_ARGS__)

// A workgroup shader. Its body is a coroutine: one invocation per local index.
// GROUP_MAIN replaces void main(), and the body ends with co_return.
#define GROUP_MAIN() ::gl::detail::WorkgroupTask main()

#define TASK_SHADER_GROUP(T,F,N)                                        \
  TASK_SHADER_EMIT(T,F);                                                \
  using __workgroup = void;                                             \
  static constexpr ::std::size_t gl_LocalSize = N;                      \
  unsigned gl_LocalInvocationIndex;                                     \
  uvec3 gl_LocalInvocationID;                                           \
  ::gl::detail::BarrierAwaiter barrier() { return {}; }

#define MESH_SHADER_GROUP(T,F,N)                                        \
  MESH_SHADER(T,F);                                                     \
  using __workgroup = void;                                             \
  static constexpr ::std::size_t gl_LocalSize = N;                      \
  unsigned gl_LocalInvocationIndex;                                     \
  uvec3 gl_LocalInvocationID;                                           \
  ::gl::detail::BarrierAwaiter barrier() { return {}; }

#define MESH_SHADER_INDEXED_GROUP(T,F,N)                                \
  MESH_SHADER_INDEXED(T,F);                                             \
  using __workgroup = void;                                             \
  static constexpr ::std::size_t gl_LocalSize = N;                      \
  unsigned gl_LocalInvocationIndex;                                     \
  uvec3 gl_LocalInvocationID;                                           \
  ::gl::detail::BarrierAwaiter barrier() { return {}; }

// A compute shader. The body is a coroutine, like the task and mesh workgroup
// stages. Use GROUP_MAIN and co_await barrier(). SHARED and barrier() are
// always available. Each local invocation is one coroutine on the shared
// work-stealing pool.
#define COMPUTE_SHADER(T,F,N)                                           \
  using __CLASS__ = T;                                                  \
  static constexpr ::std::size_t __counter_base = __COUNTER__;          \
  using vec2 = ::gl::vec<2,F>;                                          \
  using vec3 = ::gl::vec<3,F>;                                          \
  using uvec3 = ::gl::vec<3,unsigned>;                                  \
  using vec4 = ::gl::vec<4,F>;                                          \
  using mat4 = ::gl::mat<4,4,F>;                                        \
  using __workgroup = void;                                             \
  static constexpr ::std::size_t gl_LocalSize = N;                      \
  uvec3 gl_WorkGroupID;                                                 \
  uvec3 gl_LocalInvocationID;                                           \
  unsigned gl_LocalInvocationIndex;                                     \
  uvec3 gl_GlobalInvocationID;                                          \
  uvec3 gl_NumWorkGroups;                                               \
  uvec3 gl_WorkGroupSize;                                               \
  ::gl::detail::BarrierAwaiter barrier() { return {}; }

#define FRAGMENT_SHADER(T,F)                                            \
  using __CLASS__ = T;                                                  \
  static constexpr ::std::size_t __counter_base = __COUNTER__;          \
  using vec2 = ::gl::lane::vec<2>;                                      \
  using vec3 = ::gl::lane::vec<3>;                                      \
  using vec4 = ::gl::lane::vec<4>;                                      \
  using mat4 = ::gl::mat<4,4,F>;                                        \
  union {                                                               \
    struct {                                                            \
      vec4& gl_FragColor;                                               \
    };                                                                  \
    vec4* _ptr_gl_FragColor;                                            \
  };                                                                    \
  union {                                                               \
    struct {                                                            \
      ::gl::lane::f& gl_CoverageMask;                                   \
    };                                                                  \
    ::gl::lane::f* _ptr_gl_CoverageMask;                                \
  };                                                                    \
  union {                                                               \
    struct {                                                            \
      vec4& gl_FragCoord;                                               \
    };                                                                  \
    vec4* _ptr_gl_FragCoord;                                            \
  }
