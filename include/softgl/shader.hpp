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
// once per fragment block and the compute stage once per invocation.

#include <new>
#include <algorithm>
#include <atomic>
#include <concepts>
#include <coroutine>
#include <cstdlib>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

#include "image.hpp"
#include "job_system.hpp"
#include "lane.hpp"
#include "math.hpp"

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

    // Coroutine frames are private to their workgroup. Only the frame
    // allocator uses thread-local state.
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

    struct WorkgroupTask;

    struct WorkgroupPromise {
      WorkgroupTask get_return_object();
      ::std::suspend_always initial_suspend() noexcept { return {}; }
      ::std::suspend_always final_suspend() noexcept { return {}; }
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

    using BarrierAwaiter = ::std::suspend_always;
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

    template<fixed_string S, bool Flat=false>
    struct KEY {
      static constexpr auto VALUE = S;
      static constexpr bool FLAT = Flat;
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

    // Position-based list access for reflection metadata. INDEX_OF maps a
    // type to its index; GET_INDEX walks a list by position.
    template<size_t I, typename L>
    struct GET_INDEX;

    template<typename T, typename... R>
    struct GET_INDEX<0, LIST<T, R...>> {
      using TYPE = T;
    };

    template<size_t I, typename T, typename... R>
    struct GET_INDEX<I, LIST<T, R...>> : GET_INDEX<I - 1, LIST<R...>> {};

    template<typename L>
    struct LIST_SIZE;

    template<typename... T>
    struct LIST_SIZE<LIST<T...>> {
      static constexpr size_t VALUE = sizeof...(T);
    };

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
          if constexpr (decltype(field)::NAME::FLAT)
            p[dst] = p[a];
          else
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

      // Read-only reflection metadata. FIELDS is the pair list built by
      // MAKE_PAIR_LIST, so each element is PAIR<KEY<name>, member type>.
      template<size_t I>
      using member_at = typename GET_INDEX<I, FIELDS>::TYPE;

      template<fixed_string S>
      using member_by_name = LOOKUP_T<KEY<S>, FIELDS>;

      static constexpr size_t field_count = LIST_SIZE<FIELDS>::VALUE;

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

      // Runtime value binding lookup, used by command buffer push
      // constants. value_index checks the name, the exact C++ type and the
      // byte size against the reflected fields and returns the field index
      // in FIELDS order. It never changes the table.
      ::std::size_t
      value_index(char const *name, ::std::type_info const& type, ::std::size_t bytes) const {
        return value_index(name, type, bytes, ::std::make_index_sequence<field_count>{});
      }

      template<::std::size_t... I>
      ::std::size_t
      value_index(char const *name, ::std::type_info const& type, ::std::size_t bytes, ::std::index_sequence<I...>) const {
        ::std::size_t result = ~::std::size_t(0);
        bool found = false;

        auto f = [&](auto index_tag) {
          constexpr ::std::size_t J = decltype(index_tag)::value;
          using Member = member_at<J>;
          using MemberType = typename Member::TYPE;
          using Key = typename Member::NAME;
          if (!found && ::std::strcmp(name, Key::VALUE.data) == 0) {
            if (typeid(MemberType) != type || sizeof(MemberType) != bytes)
              throw ::std::runtime_error("shader member type mismatch");
            result = J;
            found = true;
          }
        };

        (f(::std::integral_constant<::std::size_t, I>{}),...);

        if (!found)
          throw ::std::runtime_error("unknown shader member");
        return result;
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

    template<typename FIELDS, typename... M>
    struct IMAGE_BINDING : BINDING<FIELDS, M...> {
      template<size_t N, typename V>
      inline
      void
      set(char const (&name)[N], V *p) {
        set(name, p, FIELDS{});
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
            if constexpr (::std::is_same_v<typename Member::TYPE*, V>)
              this->data.ptr[INDEX_OF<Key, typename F::NAME...>] = p;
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

      template<typename Field, typename T, typename... L>
      inline
      void
      bind_one(T *x, LIST<L...>) const {
        ::std::size_t const index =
          INDEX_OF<typename Field::NAME, typename L::NAME...>;
        auto *const slot =
          static_cast<typename Field::TYPE **>(this->data.ptr[index]);
        if (slot == nullptr || *slot == nullptr || !(*slot)->valid())
          throw ::std::runtime_error("the image descriptor is invalid");
        x->*(Field::POINTER) = *slot;
      }

      template<typename T, typename... L>
      inline
      void
      bind(T *x, size_t n, LIST<L...>) const {
        (bind_one<L, T>(x, LIST<L...>{}), ...);
      }

      template<typename T, typename L = LOOKUP_T<T, LIST<M...>>>
      inline
      void
      bind(T *v, size_t n=0) const {
        bind(v, n, L());
      }
    };


    enum class kind { uniform, attribute, varying, shared, storage, image };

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
      template<typename U>
      static constexpr size_t stride =
        ((sizeof(typename U::TYPE) + alignof(::gl::lane::vec<4>) - 1)
         / alignof(::gl::lane::vec<4>)) * alignof(::gl::lane::vec<4>);

      alignas(::gl::lane::vec<4>) char buf[(0 + ... + stride<M>)];

      INTERPOLATION(typename Program::vec3 const& P, decltype(Program::varying.data)& data, size_t i0, size_t i1, size_t i2)
        : INTERPOLATION(P, data, i0, i1, i2, i0) {}

      INTERPOLATION(typename Program::vec3 const& P, decltype(Program::varying.data)& data, size_t i0, size_t i1, size_t i2, size_t provoking) {
        char *p = buf;

        auto f = [&p,&P,&data,&provoking,&i0,&i1,&i2](auto m){
          using Field = decltype(m);
          if constexpr (Field::NAME::FLAT) {
            auto *s = data.template lookup<Field>(provoking);
            *reinterpret_cast<typename Field::TYPE *>(p) = *s;
          } else {
            auto *x = data.template lookup<Field>(i0);
            auto *y = data.template lookup<Field>(i1);
            auto *z = data.template lookup<Field>(i2);
            *reinterpret_cast<typename Field::TYPE *>(p)
              = ::gl::interpolate(P, *x, *y, *z);
          }
          p += stride<Field>;
        };

        (f(M{}),...);
      }

      INTERPOLATION(typename Program::vec3 const (&P)[lane::width], decltype(Program::varying.data)& data, size_t i0, size_t i1, size_t i2)
        : INTERPOLATION(P, data, i0, i1, i2, i0) {}

      INTERPOLATION(typename Program::vec3 const (&P)[lane::width], decltype(Program::varying.data)& data, size_t i0, size_t i1, size_t i2, size_t provoking) {
        char *p = buf;
        (assign<M>(p, P, data, i0, i1, i2, provoking),...);
      }

    private:
      template<typename U>
      static
      void
      assign(char *&p, typename Program::vec3 const (&P)[lane::width], decltype(Program::varying.data)& data, size_t i0, size_t i1, size_t i2, size_t provoking) {
        if constexpr (U::NAME::FLAT) {
          auto *s = data.template lookup<U>(provoking);
          *reinterpret_cast<typename U::TYPE *>(p) = *s;
          p += stride<U>;
        } else {
          using V = ::gl::plain_t<typename U::TYPE>;

          auto x = data.template lookup_typed<U, V>(i0);
          auto y = data.template lookup_typed<U, V>(i1);
          auto z = data.template lookup_typed<U, V>(i2);

          V q[lane::width];
          for (int i=0; i<lane::width; ++i)
            q[i] = ::gl::interpolate(P[i], *x, *y, *z);

          *reinterpret_cast<typename U::TYPE *>(p) = ::gl::pack_lanes(q);

          p += stride<U>;
        }
      }

    public:

      void
      bind(typename Program::Fragment *frag) {
        char *p = buf;

        auto f = [frag,&p](size_t size, auto m) {
          frag->*m = (::std::remove_reference_t<decltype(frag->*m)>)p;
          p += size;
        };

        (f(stride<M>, M::POINTER),...);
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

    template<typename L>
    struct list_has_flat : ::std::false_type {};

    template<typename... U>
    struct list_has_flat<LIST<U...>>
      : ::std::bool_constant<(... || U::NAME::FLAT)> {};

    // A fragment stage that declares an integer output. FRAGMENT_SHADER_UINT
    // adds gl_FragUint and this marker; the rasterizer checks the pair with
    // the target format at draw time.
    template<typename T, typename = void>
    struct fragment_writes_uint : ::std::false_type {};

    template<typename T>
    struct fragment_writes_uint<T, ::std::void_t<typename T::__uint_output>> : ::std::true_type {};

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

    // Local size dimensions of a workgroup stage. A stage without the
    // group macros runs one invocation; a group stage declares
    // gl_LocalSizeX/Y/Z.
    template<typename T, typename = void>
    struct local_dims_of {
      static constexpr size_t x = 1;
      static constexpr size_t y = 1;
      static constexpr size_t z = 1;
    };

    template<typename T>
    struct local_dims_of<T, ::std::void_t<decltype(T::gl_LocalSizeX)>> {
      static constexpr size_t x = T::gl_LocalSizeX;
      static constexpr size_t y = T::gl_LocalSizeY;
      static constexpr size_t z = T::gl_LocalSizeZ;
    };

    // True when a workgroup size (X, Y, Z) is legal: every dimension >= 1 and
    // the product X*Y*Z <= 1024. The product is never formed, so a huge
    // compile-time constant cannot wrap past the check. For positive
    // dimensions X*Y*Z <= 1024 is equivalent to Z <= (1024 / X) / Y, tested
    // here by division. The X >= 1 and Y >= 1 terms short-circuit first, so
    // the divisions never divide by zero; a zero dimension is reported by the
    // caller's dimension assert instead.
    inline constexpr bool
    local_size_in_range(size_t x, size_t y, size_t z) {
      return x >= 1 && y >= 1 && z >= 1 && z <= (1024 / x) / y;
    }

    // Boundary cases of the range check, verified in every build: the
    // exact 1024 product passes, zero dimensions and oversized products
    // fail, and products that would wrap to zero or a small value on a
    // naive multiply stay rejected because the check divides only.
    static_assert(local_size_in_range(1, 1, 1), "unit workgroup");
    static_assert(local_size_in_range(32, 32, 1), "1024 workgroup");
    static_assert(local_size_in_range(1, 1, 1024), "z-only workgroup");
    static_assert(!local_size_in_range(0, 1, 1), "zero x");
    static_assert(!local_size_in_range(1, 0, 1), "zero y");
    static_assert(!local_size_in_range(1, 1, 0), "zero z");
    static_assert(!local_size_in_range(1025, 1, 1), "oversized x");
    static_assert(!local_size_in_range(32, 32, 2), "product above 1024");
    static_assert(!local_size_in_range(1u << 22, 1u << 22, 1u << 22),
                  "wrap-to-zero product");
    static_assert(!local_size_in_range(1u << 21, 1u << 11, 1u << 20),
                  "wrap-to-small product");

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

    // A phase ends once all invocations have finished or reached a barrier.
    // Completed invocations release their frames. Suspended invocations use
    // the same job pool to continue after the group completes its phase.
    template<bool Group, bool SmallSerial, typename Stage>
    inline void
    run_workgroup(Stage *stages, size_t count, bool prefer_serial = false) {
      if constexpr (!Group || ::std::is_void_v<decltype(stages[0].main())>) {
        for (size_t i = 0; i < count; ++i)
          stages[i].main();
      } else {
        bool serial = prefer_serial || (SmallSerial && count <= 8);
        using Handle = ::std::coroutine_handle<detail::WorkgroupPromise>;
        struct Frames {
          detail::CoroutineArena arena;
          ::std::vector<Handle> handles;
          ~Frames() {
            for (Handle h : handles)
              h.destroy();
          }
        } frames;
        frames.handles.reserve(count);

        auto *previous = detail::active_arena;
        detail::active_arena = &frames.arena;
        try {
          for (size_t i=0; i<count; ++i) {
            Handle h = stages[i].main().handle;
            if (serial)
              h.resume();
            if (h.done())
              h.destroy();
            else
              frames.handles.push_back(h);
          }
        } catch (...) {
          detail::active_arena = previous;
          throw;
        }
        detail::active_arena = previous;

        auto resume = [&](size_t i) {
          Handle h = frames.handles[i];
          if (!h.done())
            h.resume();
        };
        while (!frames.handles.empty()) {
          if (serial) {
            for (size_t i=0; i<frames.handles.size(); ++i)
              resume(i);
          } else {
            job_system().parallel_for(frames.handles.size(), resume, 1);
          }
          ::std::erase_if(frames.handles, [](Handle h) {
            if (!h.done()) return false;
            h.destroy();
            return true;
          });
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

      // Binding table types. gl::DescriptorSet reuses these aliases, so the
      // member declarations below keep the same layout as before.
      using uniform_binding_type = BINDING<
        MAKE_PAIR_LIST<task_uniforms, mesh_uniforms, fragment_uniforms>,
        PAIR<Task, task_uniforms>,
        PAIR<Mesh, mesh_uniforms>,
        PAIR<Fragment, fragment_uniforms>
        >;

      using task_attribute_binding_type = BINDING<
        MAKE_PAIR_LIST<task_attributes>,
        PAIR<Task, task_attributes>
        >;

      using mesh_attribute_binding_type = BINDING<
        MAKE_PAIR_LIST<mesh_attributes>,
        PAIR<Mesh, mesh_attributes>
        >;

      uniform_binding_type uniform;
      task_attribute_binding_type task_attribute;
      mesh_attribute_binding_type mesh_attribute;

      BINDING<
        ENSURE_DEFINED<MAKE_PAIR_LIST<mesh_varyings>, fragment_varyings>,
        PAIR<Mesh, mesh_varyings>,
        PAIR<Fragment, fragment_varyings>
        > varying;

      static constexpr bool dynamic = task_emits_tasks<Task>::value;
      static constexpr bool indexed = mesh_writes_indices<Mesh>::value;
      static constexpr bool has_flat_varyings = list_has_flat<mesh_varyings>::value;
      static constexpr bool task_group = workgroup_stage<Task>::value;
      static constexpr bool mesh_group = workgroup_stage<Mesh>::value;
      static constexpr size_t task_local_size_x = local_dims_of<Task>::x;
      static constexpr size_t task_local_size_y = local_dims_of<Task>::y;
      static constexpr size_t task_local_size_z = local_dims_of<Task>::z;
      static constexpr size_t mesh_local_size_x = local_dims_of<Mesh>::x;
      static constexpr size_t mesh_local_size_y = local_dims_of<Mesh>::y;
      static constexpr size_t mesh_local_size_z = local_dims_of<Mesh>::z;
      static constexpr size_t task_shared_bytes = shared_bytes_of<task_shared>::VALUE;
      static constexpr size_t mesh_shared_bytes = shared_bytes_of<mesh_shared>::VALUE;

      // Validate before forming the products: the 1..1024 bound is proven by
      // division, never by a product that could wrap, so a huge constant is
      // rejected instead of passing. The products are defined only after the
      // checks, where they cannot overflow.
      static_assert(task_local_size_x >= 1 && task_local_size_y >= 1
                    && task_local_size_z >= 1,
                    "task local size dimensions must be positive");
      static_assert(local_size_in_range(task_local_size_x, task_local_size_y,
                                        task_local_size_z),
                    "task local size is outside 1..1024");
      static_assert(mesh_local_size_x >= 1 && mesh_local_size_y >= 1
                    && mesh_local_size_z >= 1,
                    "mesh local size dimensions must be positive");
      static_assert(local_size_in_range(mesh_local_size_x, mesh_local_size_y,
                                        mesh_local_size_z),
                    "mesh local size is outside 1..1024");

      static constexpr size_t task_local_size =
        task_local_size_x * task_local_size_y * task_local_size_z;
      static constexpr size_t mesh_local_size =
        mesh_local_size_x * mesh_local_size_y * mesh_local_size_z;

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
      ::std::vector<unsigned> gl_ProvokingVertex;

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

        if constexpr (has_flat_varyings)
          gl_ProvokingVertex.resize(invocations * slab_triangles);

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
          gl_ProvokingVertex(::std::move(other.gl_ProvokingVertex)),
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
        if constexpr (!dynamic)
          if (triangles_per_task == 0)
            throw ::std::runtime_error("triangles_per_task must be positive");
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
          auto f = [k,w,v]<typename Field>(){
            if constexpr (!Field::NAME::FLAT) {
              auto *p = v->*(Field::POINTER);
              p[k] = p[k] * w[k];
            }
          };
          (f.template operator()<U>(),...);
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
      interpolate(vec3 const& P, size_t i0, size_t i1, size_t i2, size_t provoking) {
        return interpolate(P, i0, i1, i2, provoking, L());
      }

      template<typename... U>
      inline
      auto
      interpolate(vec3 const& P, size_t i0, size_t i1, size_t i2, size_t provoking, LIST<U...>) {
        return INTERPOLATION<RenderProgram, U...>(P, varying.data, i0, i1, i2, provoking);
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

      template<typename L=fragment_varyings>
      inline
      auto
      interpolate(vec3 const (&P)[lane::width], size_t i0, size_t i1, size_t i2, size_t provoking) {
        return interpolate(P, i0, i1, i2, provoking, L());
      }

      template<typename... U>
      inline
      auto
      interpolate(vec3 const (&P)[lane::width], size_t i0, size_t i1, size_t i2, size_t provoking, LIST<U...>) {
        return INTERPOLATION<RenderProgram, U...>(P, varying.data, i0, i1, i2, provoking);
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
      using images = MEMBERS<kind::image, Shader>;
      using shared = MEMBERS<kind::shared, Shader>;

      // Binding table types. gl::DescriptorSet reuses these aliases.
      using uniform_binding_type = BINDING<MAKE_PAIR_LIST<uniforms>, PAIR<Shader, uniforms>>;
      using buffer_binding_type = BINDING<MAKE_PAIR_LIST<buffers>, PAIR<Shader, buffers>>;
      using image_binding_type = IMAGE_BINDING<MAKE_PAIR_LIST<images>, PAIR<Shader, images>>;

      uniform_binding_type uniform;
      buffer_binding_type buffer;
      image_binding_type image;

      static constexpr size_t local_size_x = Shader::gl_LocalSizeX;
      static constexpr size_t local_size_y = Shader::gl_LocalSizeY;
      static constexpr size_t local_size_z = Shader::gl_LocalSizeZ;
      static constexpr size_t shared_bytes = shared_bytes_of<shared>::VALUE;

      // Validate before forming the product: the 1..1024 bound is proven by
      // division, never by a product that could wrap, so a huge constant is
      // rejected instead of passing. The product is defined only after the
      // checks, where it cannot overflow.
      static_assert(local_size_x >= 1 && local_size_y >= 1 && local_size_z >= 1,
                    "compute local size dimensions must be positive");
      static_assert(local_size_in_range(local_size_x, local_size_y,
                                        local_size_z),
                    "compute local size is outside 1..1024");
      static constexpr size_t local_size = local_size_x * local_size_y * local_size_z;
      static_assert(::std::is_void_v<decltype(::std::declval<Shader&>().main())>
                    || ::std::is_same_v<decltype(::std::declval<Shader&>().main()),
                                         ::gl::detail::WorkgroupTask>,
                    "COMPUTE_SHADER body must use void main() or GROUP_MAIN()");

      void
      bind_shared(Shader *s, void *base) const {
        ::gl::shader::bind_shared(s, base, shared{});
      }

      void
      run(Shader *shaders, size_t count) const {
        run(shaders, count, false);
      }

      void
      run(Shader *shaders, size_t count, bool prefer_serial) const {
        ::gl::shader::run_workgroup<true, false>(shaders, count, prefer_serial);
      }
    };
  }

  using shader::RenderProgram;
  using shader::ComputeProgram;

  // Command recording reads descriptor tables as a friend. The class itself
  // arrives with the command buffer work.
  class CommandBuffer;

  // A descriptor set holds the reflection binding tables of one program
  // kind. It does not own or construct the program. Command recording
  // rejects a set whose program type differs from the bound pipeline.
  template<typename P>
  class DescriptorSet;

  // set_* forwards to BINDING::set, so an unknown member name or a type
  // mismatch throws std::runtime_error, as before. A buffer member is set
  // with the address of the caller's pointer variable (T**); the table
  // stores that address and reads the pointer value during execution.
  template<typename T, template<typename> typename TaskStage,
           template<typename> typename MeshStage, template<typename> typename F>
  class DescriptorSet<shader::RenderProgram<T, TaskStage, MeshStage, F>> {
  public:
    template<::std::size_t N, typename V>
    void
    set_uniform(char const (&name)[N], V *p) {
      uniform_.set(name, p);
    }

    template<::std::size_t N, typename V>
    void
    set_task_attribute(char const (&name)[N], V *p) {
      task_attribute_.set(name, p);
    }

    template<::std::size_t N, typename V>
    void
    set_mesh_attribute(char const (&name)[N], V *p) {
      mesh_attribute_.set(name, p);
    }

    void
    clear() {
      uniform_ = {};
      task_attribute_ = {};
      mesh_attribute_ = {};
    }

  private:
    using Program = shader::RenderProgram<T, TaskStage, MeshStage, F>;

    typename Program::uniform_binding_type uniform_;
    typename Program::task_attribute_binding_type task_attribute_;
    typename Program::mesh_attribute_binding_type mesh_attribute_;

    friend class CommandBuffer;
  };

  template<typename T, template<typename> typename C>
  class DescriptorSet<shader::ComputeProgram<T, C>> {
  public:
    template<::std::size_t N, typename V>
    void
    set_uniform(char const (&name)[N], V *p) {
      uniform_.set(name, p);
    }

    template<::std::size_t N, typename V>
    void
    set_buffer(char const (&name)[N], V *p) {
      buffer_.set(name, p);
    }

    // Binds one image member with the address of the caller's gl::Image2D*
    // variable, like set_buffer binds a pointer variable. The image object
    // must stay alive through Queue::submit; the set keeps the address.
    template<::std::size_t N, typename V>
    void
    set_image(char const (&name)[N], V *p) {
      image_.set(name, p);
    }

    void
    clear() {
      uniform_ = {};
      buffer_ = {};
      image_ = {};
    }

  private:
    using Program = shader::ComputeProgram<T, C>;

    typename Program::uniform_binding_type uniform_;
    typename Program::buffer_binding_type buffer_;
    typename Program::image_binding_type image_;

    friend class CommandBuffer;
  };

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

  template<typename T>
    requires (::std::integral<T> || ::std::is_same_v<T, float>)
  inline T
  atomicMin(T *p, ::std::type_identity_t<T> v) {
    ::std::atomic_ref<T> a(*p);
    T old = a.load(::std::memory_order_relaxed);

    while (v < old && !a.compare_exchange_weak(old, v, ::std::memory_order_relaxed)) {
    }

    return old;
  }

  template<typename T>
    requires (::std::integral<T> || ::std::is_same_v<T, float>)
  inline T
  atomicMax(T *p, ::std::type_identity_t<T> v) {
    ::std::atomic_ref<T> a(*p);
    T old = a.load(::std::memory_order_relaxed);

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

#define _VAR_QUALIFIED(k, v, flat, ...)                                 \
  union {                                                               \
    struct {                                                            \
      ::std::add_lvalue_reference_t< __VA_ARGS__ > v;                   \
    };                                                                  \
    ::std::add_pointer_t< __VA_ARGS__ > _ptr_##v;                       \
  };                                                                    \
  friend constexpr ::gl::shader::MEMBER<                                \
    ::gl::shader::KEY<#v, flat>, __CLASS__, __VA_ARGS__,                \
    &__CLASS__::_ptr_##v> *                                             \
  gl_shader_member_probe(                                               \
    ::gl::shader::Counter<k, __CLASS__,                                 \
      __COUNTER__ - __CLASS__::__counter_base>,                         \
    __CLASS__ *) { return nullptr; }

#define _VAR(k, v, ...) _VAR_QUALIFIED(k, v, false, __VA_ARGS__)


#define _VAR_OUT_QUALIFIED(k, v, flat, ...)                             \
  ::std::add_pointer_t< __VA_ARGS__ > v;                                \
  friend constexpr ::gl::shader::MEMBER<                                \
    ::gl::shader::KEY<#v, flat>, __CLASS__, __VA_ARGS__,                \
    &__CLASS__::v> *                                                    \
  gl_shader_member_probe(                                               \
    ::gl::shader::Counter<k, __CLASS__,                                 \
      __COUNTER__ - __CLASS__::__counter_base>,                         \
    __CLASS__ *) { return nullptr; }

#define _VAR_OUT(k, v, ...) _VAR_OUT_QUALIFIED(k, v, false, __VA_ARGS__)


#define UNIFORM(v, ...) _VAR(::gl::shader::kind::uniform, v, __VA_ARGS__)
#define BUFFER(v, ...) _VAR(::gl::shader::kind::storage, v, __VA_ARGS__)
#define ATTRIBUTE(v, ...) _VAR(::gl::shader::kind::attribute, v, __VA_ARGS__)
#define ATTRIBUTE_IN(v, ...) _VAR_OUT(::gl::shader::kind::attribute, v, __VA_ARGS__)
#define VARYING(v, ...) _VAR(::gl::shader::kind::varying, v, __VA_ARGS__)
#define VARYING_OUT(v, ...) _VAR_OUT(::gl::shader::kind::varying, v, __VA_ARGS__)
#define FLAT_VARYING(v, ...) _VAR_QUALIFIED(::gl::shader::kind::varying, v, true, __VA_ARGS__)
#define FLAT_VARYING_OUT(v, ...) _VAR_OUT_QUALIFIED(::gl::shader::kind::varying, v, true, __VA_ARGS__)
// A compute image binding. IMAGE(view, gl::Image2D) declares one image
// member; the descriptor set binds the address of a gl::Image2D* variable
// with set_image, exactly like a BUFFER binds a pointer variable. The image
// is a caller-owned view: it must stay alive through Queue::submit.
#define IMAGE(v, ...) _VAR(::gl::shader::kind::image, v, __VA_ARGS__)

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

// The group macros declare the workgroup dimensions X, Y and Z, the same
// Vulkan local_size_x/y/z values as COMPUTE_SHADER. A 1D workgroup is
// (N, 1, 1). Local IDs linearize x first.
#define TASK_SHADER_GROUP(T,F,X,Y,Z)                                    \
  TASK_SHADER_EMIT(T,F);                                                \
  using __workgroup = void;                                             \
  static constexpr ::std::size_t gl_LocalSizeX = X;                     \
  static constexpr ::std::size_t gl_LocalSizeY = Y;                     \
  static constexpr ::std::size_t gl_LocalSizeZ = Z;                     \
  unsigned gl_LocalInvocationIndex;                                     \
  uvec3 gl_LocalInvocationID;                                           \
  ::gl::detail::BarrierAwaiter barrier() { return {}; }

#define MESH_SHADER_GROUP(T,F,X,Y,Z)                                    \
  MESH_SHADER(T,F);                                                     \
  using __workgroup = void;                                             \
  static constexpr ::std::size_t gl_LocalSizeX = X;                     \
  static constexpr ::std::size_t gl_LocalSizeY = Y;                     \
  static constexpr ::std::size_t gl_LocalSizeZ = Z;                     \
  unsigned gl_LocalInvocationIndex;                                     \
  uvec3 gl_LocalInvocationID;                                           \
  ::gl::detail::BarrierAwaiter barrier() { return {}; }

#define MESH_SHADER_INDEXED_GROUP(T,F,X,Y,Z)                            \
  MESH_SHADER_INDEXED(T,F);                                             \
  using __workgroup = void;                                             \
  static constexpr ::std::size_t gl_LocalSizeX = X;                     \
  static constexpr ::std::size_t gl_LocalSizeY = Y;                     \
  static constexpr ::std::size_t gl_LocalSizeZ = Z;                     \
  unsigned gl_LocalInvocationIndex;                                     \
  uvec3 gl_LocalInvocationID;                                           \
  ::gl::detail::BarrierAwaiter barrier() { return {}; }

// Every compute shader uses GROUP_MAIN(). co_return completes an invocation.
// co_await barrier() suspends it until the workgroup completes the phase.
// The three dimensions are the Vulkan workgroup size local_size_x/y/z; a
// 1D workgroup is COMPUTE_SHADER(Name, T, N, 1, 1). The runtime linearizes
// the local IDs x first: gl_LocalInvocationIndex is
// x + y*sizeX + z*sizeX*sizeY, and gl_GlobalInvocationID is
// gl_WorkGroupID * gl_WorkGroupSize + gl_LocalInvocationID.
#define COMPUTE_SHADER(T,F,X,Y,Z)                                       \
  using __CLASS__ = T;                                                  \
  static constexpr ::std::size_t __counter_base = __COUNTER__;          \
  using vec2 = ::gl::vec<2,F>;                                          \
  using vec3 = ::gl::vec<3,F>;                                          \
  using uvec3 = ::gl::vec<3,unsigned>;                                  \
  using vec4 = ::gl::vec<4,F>;                                          \
  using mat4 = ::gl::mat<4,4,F>;                                        \
  using __workgroup = void;                                             \
  static constexpr ::std::size_t gl_LocalSizeX = X;                     \
  static constexpr ::std::size_t gl_LocalSizeY = Y;                     \
  static constexpr ::std::size_t gl_LocalSizeZ = Z;                     \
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

// A fragment stage with an integer output: it adds gl_FragUint, one u32
// per lane, stored unchanged into an R32_UINT target. The pair is checked
// strictly: gl_FragUint output needs R32_UINT and vice versa; a mismatch
// or a blend state throws instead of writing a wrong result silently.
#define FRAGMENT_SHADER_UINT(T, F)                                      \
  FRAGMENT_SHADER(T, F);                                                 \
  using __uint_output = void;                                            \
  union {                                                               \
    struct {                                                            \
      ::gl::lane::u32& gl_FragUint;                                     \
    };                                                                  \
    ::gl::lane::u32* _ptr_gl_FragUint;                                  \
  };
