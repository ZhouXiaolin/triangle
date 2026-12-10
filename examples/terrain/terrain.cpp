#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <MiniFB.h>
#include <softgl/softgl.hpp>

namespace {
  constexpr ::std::size_t WIDTH = 800;
  constexpr ::std::size_t HEIGHT = 600;

  using T = float;
  using vec2 = ::gl::vec<2,T>;
  using vec3 = ::gl::vec<3,T>;
  using mat4 = ::gl::mat<4,4,T>;

  constexpr int GRID = 20;
  constexpr T EXTENT = 12;
  constexpr ::std::size_t TRIANGLES_PER_TASK = 16;

  template<typename T>
  class Task {
  public:
    TASK_SHADER(Task, T);

    UNIFORM(mvp, mat4);
    ATTRIBUTE(bounds_min, vec3);
    ATTRIBUTE(bounds_max, vec3);

    void
    main() {
      unsigned inside = 0;

      for (int i=0; i<8; ++i) {
        vec3 corner(i & 1 ? bounds_max.x : bounds_min.x,
                    i & 2 ? bounds_max.y : bounds_min.y,
                    i & 4 ? bounds_max.z : bounds_min.z);
        auto c = mvp * vec4(corner, T(1.0));

        inside |= unsigned(c.x >= -c.w) << 0;
        inside |= unsigned(c.x <=  c.w) << 1;
        inside |= unsigned(c.y >= -c.w) << 2;
        inside |= unsigned(c.y <=  c.w) << 3;
        inside |= unsigned(c.z >= -c.w) << 4;
        inside |= unsigned(c.z <=  c.w) << 5;
      }

      gl_TaskCount = inside == 0x3F;
    }
  };

  template<typename T>
  class Mesh {
  public:
    MESH_SHADER(Mesh, T);
    static constexpr ::std::size_t gl_MaxVertices = 48;

    UNIFORM(mvp, mat4);
    UNIFORM(time, T);
    UNIFORM(detail, T);
    ATTRIBUTE_IN(position, vec3);
    VARYING_OUT(vNormal, vec3);
    VARYING_OUT(vHeight, T);

    T
    height(vec2 const& p) const {
      return T(0.45) * ::std::sin(p.x * T(1.1) + time * T(0.9))
                       * ::std::cos(p.y * T(1.3) - time * T(0.7))
           + T(0.20) * ::std::sin((p.x + p.y) * T(2.0) + time * T(1.3));
    }

    vec3
    normal(vec2 const& p) const {
      T e = T(0.02);
      T hx = (height(p + vec2(e, T(0))) - height(p - vec2(e, T(0)))) / (T(2) * e);
      T hy = (height(p + vec2(T(0), e)) - height(p - vec2(T(0), e))) / (T(2) * e);
      return normalize(vec3(-hx, -hy, T(1)));
    }

    void
    main() {
      int n = int(detail + T(0.5));
      if (n < 1) n = 1;
      if (n > 4) n = 4;

      ::std::size_t out = 0;

      auto emit = [&](int i, int j) {
        T a = T(n - i - j) / T(n);
        T b = T(i) / T(n);
        T c = T(j) / T(n);

        vec2 p = vec2(position[0].x, position[0].y) * a
               + vec2(position[1].x, position[1].y) * b
               + vec2(position[2].x, position[2].y) * c;
        T h = height(p);

        gl_Position[out] = mvp * vec4(vec3(p.x, p.y, h), T(1.0));
        vNormal[out] = normal(p);
        vHeight[out] = h;
        ++out;
      };

      for (int i=0; i<n; ++i)
        for (int j=0; j<n-i; ++j) {
          emit(i, j);
          emit(i+1, j);
          emit(i, j+1);

          if (i + j <= n - 2) {
            emit(i+1, j);
            emit(i+1, j+1);
            emit(i, j+1);
          }
        }

      gl_VertexCount = unsigned(out);
    }
  };

  template<typename T>
  class Fragment {
  public:
    FRAGMENT_SHADER(Fragment, T);

    UNIFORM(light, vec3);
    VARYING(vNormal, vec3);
    VARYING(vHeight, ::gl::lane::f);

    void
    main() {
      auto u = ::gl::lane::clamp((vHeight + T(0.7)) / T(1.4), T(0), T(1));
      vec3 c = ::gl::lane::mix(vec3(0.04, 0.12, 0.28), vec3(0.85, 0.78, 0.60), u);
      auto shade = ::gl::lane::max(dot(normalize(vNormal), normalize(light)), T(0));
      gl_FragColor = vec4(c * (T(0.35) + T(0.65) * shade), T(1));
    }
  };

  using Program = ::gl::RenderProgram<float, Task, Mesh, Fragment>;

  ::std::vector<vec3>
  make_grid() {
    ::std::vector<vec3> position;
    position.reserve(GRID * GRID * 6);

    T step = T(2) * EXTENT / T(GRID);

    for (int j=0; j<GRID; ++j)
      for (int i=0; i<GRID; ++i) {
        T x = -EXTENT + T(i) * step;
        T y = -EXTENT + T(j) * step;
        T x1 = x + step;
        T y1 = y + step;

        vec3 a(x, y, T(0)), b(x1, y, T(0)), c(x, y1, T(0)), d(x1, y1, T(0));

        position.push_back(a);
        position.push_back(b);
        position.push_back(d);

        position.push_back(a);
        position.push_back(d);
        position.push_back(c);
      }

    return position;
  }

  struct Scene {
    ::std::vector<vec3> position;
    ::std::size_t tasks;
    ::gl::GraphicsPipeline<Program> pipeline;
    ::gl::DescriptorSet<Program> descriptors;
    ::std::vector<vec3> bounds_min, bounds_max;
    mat4 mvp;
    ::gl::lane::vec3 light;
    T time = T(0);
    T detail = T(2);

    Scene()
      : position(make_grid()),
        tasks((position.size() / 3 + TRIANGLES_PER_TASK - 1) / TRIANGLES_PER_TASK),
        pipeline(Program(position.size() / 3, tasks)),
        bounds_min(tasks),
        bounds_max(tasks),
        light(::gl::lane::normalize(::gl::lane::vec3(T(1), T(-0.6), T(1.2)))) {
      for (::std::size_t t=0; t<tasks; ++t) {
        ::std::size_t begin = t * TRIANGLES_PER_TASK * 3;
        ::std::size_t end = ::std::min(begin + TRIANGLES_PER_TASK * 3, position.size());

        vec3 lo = position[begin], hi = lo;
        for (::std::size_t i=begin+1; i<end; ++i) {
          lo.x = ::std::min(lo.x, position[i].x);
          lo.y = ::std::min(lo.y, position[i].y);
          hi.x = ::std::max(hi.x, position[i].x);
          hi.y = ::std::max(hi.y, position[i].y);
        }

        lo.z = T(-0.8);
        hi.z = T(0.8);

        bounds_min[t] = lo;
        bounds_max[t] = hi;
      }

      descriptors.set_uniform("mvp", &mvp);
      descriptors.set_uniform("light", &light);
      descriptors.set_uniform("time", &time);
      descriptors.set_uniform("detail", &detail);
      descriptors.set_task_attribute("bounds_min", bounds_min.data());
      descriptors.set_task_attribute("bounds_max", bounds_max.data());
      descriptors.set_mesh_attribute("position", position.data());
    }

    void
    update(T t) {
      time = t;

      T angle = t * T(0.25);
      vec3 eye(::std::cos(angle) * T(16), ::std::sin(angle) * T(16), T(9));

      mvp = ::gl::perspective(::gl::pi<T>() * T(0.25), T(WIDTH) / T(HEIGHT), T(0.5), T(80.0))
          * ::gl::lookAt(eye, vec3(T(0)), vec3(T(0), T(0), T(1)));
    }

    ::std::size_t
    visible_tasks() const {
      ::std::size_t n = 0;
      for (::std::size_t t=0; t<tasks; ++t)
        n += pipeline.task_visible(t);
      return n;
    }
  };
}

int
main() {
  mfb_window *window = mfb_open("task mesh demo  1-4: detail  esc: quit", WIDTH, HEIGHT);
  if (!window)
    return 1;

  ::std::vector<::std::uint32_t> buffer(WIDTH * HEIGHT);
  auto pixels = (unsigned char (*)[4])buffer.data();
  ::std::vector<float> depth(WIDTH * HEIGHT);

  Scene scene;

  ::gl::CommandBuffer commands;
  ::gl::Queue queue;

  commands.begin_rendering(::gl::ImageView::bgra8(WIDTH, HEIGHT, pixels),
                           ::gl::DepthView{WIDTH, HEIGHT, depth.data()},
                           ::gl::LoadOp::Load, ::gl::LoadOp::Clear);
  commands.bind_pipeline(scene.pipeline);
  commands.bind_descriptor_set(scene.descriptors);
  commands.draw(TRIANGLES_PER_TASK);
  commands.end_rendering();

  auto start = ::std::chrono::steady_clock::now();
  int level = 2;

  for (unsigned frame=0;; ++frame) {
    const ::std::uint8_t *keys = mfb_get_key_buffer(window);
    if (keys[MFB_KB_KEY_ESCAPE])
      break;

    for (int i=0; i<4; ++i)
      if (keys[MFB_KB_KEY_1 + i])
        level = i + 1;

    scene.detail = T(level);

    T t = ::std::chrono::duration<T>(::std::chrono::steady_clock::now() - start).count();
    scene.update(t);

    ::std::fill(buffer.begin(), buffer.end(), ::std::uint32_t(0xFF101820));
    queue.submit(commands);

    if (frame % 15 == 0) {
      char title[128];
      ::std::snprintf(title, sizeof(title), "task mesh demo | detail %d | tasks %zu/%zu",
                      level, scene.visible_tasks(), scene.tasks);
      mfb_set_title(window, title);
    }

    if (mfb_update(window, buffer.data()) != MFB_STATE_OK)
      break;
    if (!mfb_wait_sync(window))
      break;
  }

  mfb_close(window);
  return 0;
}
