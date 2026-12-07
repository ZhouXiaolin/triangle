#pragma once

// Shader language and program linking.
//
// A program is a task, mesh and fragment shader linked together:
//
//   using Program = gl::Link<float, Task, Mesh, Fragment>;
//
// Shader members use the UNIFORM, ATTRIBUTE, VARYING and VARYING_OUT macros,
// which record their names and types at compile time. Link then validates the
// interfaces and exposes typed bindings through uniform, task_attribute,
// mesh_attribute and varying. Shaders run with a struct of the same name; the
// stages are invoked once per task, once per triangle and once per 2x2 quad.

#include <new>
#include <concepts>
#include <cstdlib>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <type_traits>

#include <glm/glm.hpp>

#include "lane.hpp"

namespace gl {
  template<typename T, typename U>
  U
  interpolate(::glm::vec<3,T> const& P, U const& x, U const& y, U const& z) {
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
    using TYPE = ::glm::vec<2,float>;
  };

  template<>
  struct plain<::gl::lane::vec<3>> {
    using TYPE = ::glm::vec<3,float>;
  };

  template<>
  struct plain<::gl::lane::vec<4>> {
    using TYPE = ::glm::vec<4,float>;
  };

  template<typename T>
  using plain_t = typename plain<T>::TYPE;

  inline ::gl::lane::f
  pack4(float a, float b, float c, float d) {
    return ::gl::lane::f(a, b, c, d);
  }

  inline ::gl::lane::vec<2>
  pack4(::glm::vec<2,float> const& a, ::glm::vec<2,float> const& b,
        ::glm::vec<2,float> const& c, ::glm::vec<2,float> const& d) {
    return ::gl::lane::vec<2>(::gl::lane::f(a.x, b.x, c.x, d.x),
                              ::gl::lane::f(a.y, b.y, c.y, d.y));
  }

  inline ::gl::lane::vec<3>
  pack4(::glm::vec<3,float> const& a, ::glm::vec<3,float> const& b,
        ::glm::vec<3,float> const& c, ::glm::vec<3,float> const& d) {
    return ::gl::lane::vec<3>(::gl::lane::f(a.x, b.x, c.x, d.x),
                              ::gl::lane::f(a.y, b.y, c.y, d.y),
                              ::gl::lane::f(a.z, b.z, c.z, d.z));
  }

  inline ::gl::lane::vec<4>
  pack4(::glm::vec<4,float> const& a, ::glm::vec<4,float> const& b,
        ::glm::vec<4,float> const& c, ::glm::vec<4,float> const& d) {
    return ::gl::lane::vec<4>(::gl::lane::f(a.x, b.x, c.x, d.x),
                              ::gl::lane::f(a.y, b.y, c.y, d.y),
                              ::gl::lane::f(a.z, b.z, c.z, d.z),
                              ::gl::lane::f(a.w, b.w, c.w, d.w));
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


    enum class kind { uniform, attribute, varying };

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

      INTERPOLATION(typename Program::vec3 const (&P)[4], decltype(Program::varying.data)& data, size_t i0, size_t i1, size_t i2) {
        char *p = buf;
        (assign<M>(p, P, data, i0, i1, i2),...);
      }

    private:
      template<typename U>
      static
      void
      assign(char *&p, typename Program::vec3 const (&P)[4], decltype(Program::varying.data)& data, size_t i0, size_t i1, size_t i2) {
        using V = ::gl::plain_t<typename U::TYPE>;

        auto x = data.template lookup_typed<U, V>(i0);
        auto y = data.template lookup_typed<U, V>(i1);
        auto z = data.template lookup_typed<U, V>(i2);

        *reinterpret_cast<typename U::TYPE *>(p) = ::gl::pack4(
          ::gl::interpolate(P[0], *x, *y, *z),
          ::gl::interpolate(P[1], *x, *y, *z),
          ::gl::interpolate(P[2], *x, *y, *z),
          ::gl::interpolate(P[3], *x, *y, *z));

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

    template<typename T, template<typename> typename TaskStage, template<typename> typename MeshStage, template<typename> typename F>
      requires task_stage<TaskStage<T>> && mesh_stage<MeshStage<T>> && fragment_stage<F<T>>
    struct Link {
      using Float = T;
      using Task = TaskStage<T>;
      using Mesh = MeshStage<T>;
      using Fragment = F<T>;

      using vec2 = ::glm::vec<2,T>;
      using vec3 = ::glm::vec<3,T>;
      using vec4 = ::glm::vec<4,T>;
      using mat2 = ::glm::mat<2,2,T>;
      using mat3 = ::glm::mat<3,3,T>;
      using mat4 = ::glm::mat<4,4,T>;

      using task_uniforms = MEMBERS<kind::uniform, Task>;
      using mesh_uniforms = MEMBERS<kind::uniform, Mesh>;
      using fragment_uniforms = MEMBERS<kind::uniform, Fragment>;
      using task_attributes = MEMBERS<kind::attribute, Task>;
      using mesh_attributes = MEMBERS<kind::attribute, Mesh>;
      using mesh_varyings = MEMBERS<kind::varying, Mesh>;
      using fragment_varyings = MEMBERS<kind::varying, Fragment>;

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

      static constexpr size_t max_vertices = Mesh::gl_MaxVertices;
      static_assert(max_vertices >= 3 && max_vertices % 3 == 0);

      // A near-plane clip turns one triangle into two, so the output needs
      // twice the vertices of the mesh stage. Each invocation owns one slab:
      // [mesh output, clipped output].
      static constexpr size_t max_clipped = 2 * max_vertices;
      static constexpr size_t slab_vertices = max_vertices + max_clipped;

      size_t vertices;
      size_t tasks;
      size_t invocations;
      vec4 *gl_Position;
      unsigned *gl_VertexCount;
      unsigned *gl_VertexBase;
      unsigned *gl_TaskCount;

      Link(size_t vertices, size_t tasks)
        : vertices(vertices), tasks(tasks), invocations(vertices / 3) {
        gl_Position = (vec4 *)::std::malloc(sizeof(vec4) * invocations * slab_vertices);
        gl_VertexCount = (unsigned *)::std::malloc(sizeof(unsigned) * invocations);
        gl_VertexBase = (unsigned *)::std::malloc(sizeof(unsigned) * invocations);
        gl_TaskCount = (unsigned *)::std::malloc(sizeof(unsigned) * tasks);
        varying.data.alloc(invocations * slab_vertices);

        // An invocation without clipping reads its vertices in place.
        for (size_t i=0; i<invocations; ++i)
          gl_VertexBase[i] = unsigned(i * slab_vertices);
      }

      Link(Link const&) = delete;
      Link& operator=(Link const&) = delete;

      Link(Link&& other) noexcept
        : uniform(other.uniform), task_attribute(other.task_attribute),
          mesh_attribute(other.mesh_attribute), varying(other.varying),
          vertices(other.vertices), tasks(other.tasks), invocations(other.invocations),
          gl_Position(other.gl_Position), gl_VertexCount(other.gl_VertexCount),
          gl_VertexBase(other.gl_VertexBase), gl_TaskCount(other.gl_TaskCount) {
        other.vertices = other.tasks = other.invocations = 0;
        other.gl_Position = nullptr;
        other.gl_VertexCount = nullptr;
        other.gl_VertexBase = nullptr;
        other.gl_TaskCount = nullptr;
        for (void*& p : other.varying.data.ptr)
          p = nullptr;
      }

      ~Link() {
        varying.data.free();
        free(gl_Position);
        free(gl_VertexCount);
        free(gl_VertexBase);
        free(gl_TaskCount);
      }

      bool
      visible(size_t task) const {
        return gl_TaskCount[task] != 0;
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
        return INTERPOLATION<Link, U...>(P, varying.data, i0, i1, i2);
      }

      template<typename L=fragment_varyings>
      inline
      auto
      interpolate(vec3 const (&P)[4], size_t i0, size_t i1, size_t i2) {
        return interpolate(P, i0, i1, i2, L());
      }

      template<typename... U>
      inline
      auto
      interpolate(vec3 const (&P)[4], size_t i0, size_t i1, size_t i2, LIST<U...>) {
        return INTERPOLATION<Link, U...>(P, varying.data, i0, i1, i2);
      }
    };
  }

  using shader::Link;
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
#define ATTRIBUTE(v, ...) _VAR(::gl::shader::kind::attribute, v, __VA_ARGS__)
#define ATTRIBUTE_IN(v, ...) _VAR_OUT(::gl::shader::kind::attribute, v, __VA_ARGS__)
#define VARYING(v, ...) _VAR(::gl::shader::kind::varying, v, __VA_ARGS__)
#define VARYING_OUT(v, ...) _VAR_OUT(::gl::shader::kind::varying, v, __VA_ARGS__)


#define TASK_SHADER(T,F)                                                \
  using __CLASS__ = T;                                                  \
  static constexpr ::std::size_t __counter_base = __COUNTER__;          \
  using vec2 = ::glm::vec<2,F>;                                         \
  using vec3 = ::glm::vec<3,F>;                                         \
  using vec4 = ::glm::vec<4,F>;                                         \
  using mat2 = ::glm::mat<2,2,F>;                                       \
  using mat3 = ::glm::mat<3,3,F>;                                       \
  using mat4 = ::glm::mat<4,4,F>;                                       \
  union {                                                               \
    struct {                                                            \
      unsigned& gl_TaskCount;                                           \
    };                                                                  \
    unsigned* _ptr_gl_TaskCount;                                        \
  }

#define MESH_SHADER(T,F)                                                \
  using __CLASS__ = T;                                                  \
  static constexpr ::std::size_t __counter_base = __COUNTER__;          \
  using vec2 = ::glm::vec<2,F>;                                         \
  using vec3 = ::glm::vec<3,F>;                                         \
  using vec4 = ::glm::vec<4,F>;                                         \
  using mat2 = ::glm::mat<2,2,F>;                                       \
  using mat3 = ::glm::mat<3,3,F>;                                       \
  using mat4 = ::glm::mat<4,4,F>;                                       \
  vec4 *gl_Position;                                                    \
  unsigned gl_VertexCount

#define FRAGMENT_SHADER(T,F)                                            \
  using __CLASS__ = T;                                                  \
  static constexpr ::std::size_t __counter_base = __COUNTER__;          \
  using vec2 = ::gl::lane::vec<2>;                                      \
  using vec3 = ::gl::lane::vec<3>;                                      \
  using vec4 = ::gl::lane::vec<4>;                                      \
  using mat2 = ::glm::mat<2,2,F>;                                       \
  using mat3 = ::glm::mat<3,3,F>;                                       \
  using mat4 = ::glm::mat<4,4,F>;                                       \
  union {                                                               \
    struct {                                                            \
      vec4& gl_FragColor;                                               \
    };                                                                  \
    vec4* _ptr_gl_FragColor;                                            \
  }
