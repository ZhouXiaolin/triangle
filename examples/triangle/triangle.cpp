// Minimal softgl example: one triangle, one task, one mesh invocation.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <vector>

#include <MiniFB.h>
#include <softgl/softgl.hpp>

namespace {

constexpr std::size_t WIDTH = 800;
constexpr std::size_t HEIGHT = 600;

using T = float;
using vec2 = ::gl::vec<2,T>;
using vec3 = ::gl::vec<3,T>;
using mat4 = ::gl::mat<4,4,T>;

template<typename T>
class Task {
public:
  TASK_SHADER(Task, T);

  void
  main() {
    gl_TaskCount = 1;
  }
};

template<typename T>
class Mesh {
public:
  MESH_SHADER(Mesh, T);
  static constexpr std::size_t gl_MaxVertices = 3;

  UNIFORM(mvp, mat4);
  ATTRIBUTE_IN(position, vec3);
  ATTRIBUTE_IN(color, vec3);
  VARYING_OUT(vColor, vec3);

  void
  main() {
    for (std::size_t i=0; i<3; ++i) {
      gl_Position[i] = mvp * vec4(position[i], T(1.0));
      vColor[i] = color[i];
    }
    gl_VertexCount = 3;
  }
};

template<typename T>
class Fragment {
public:
  FRAGMENT_SHADER(Fragment, T);

  VARYING(vColor, vec3);

  void
  main() {
    gl_FragColor = vec4(vColor, T(1.0));
  }
};

using Program = ::gl::RenderProgram<T, Task, Mesh, Fragment>;

} // namespace

int
main() {
  mfb_window *window = mfb_open("softgl triangle   esc: quit", WIDTH, HEIGHT);
  if (!window)
    return 1;

  std::vector<std::uint32_t> buffer(WIDTH * HEIGHT);
  auto pixels = (unsigned char (*)[4])buffer.data();
  std::vector<float> depth(WIDTH * HEIGHT);

  ::gl::GraphicsPipeline<Program> pipeline{Program(1, 1)};

  vec3 position[] = {
    {-0.6f, -0.6f, -2.0f},
    { 0.6f, -0.6f, -2.0f},
    { 0.0f,  0.7f, -2.0f}
  };

  vec3 color[] = {
    {1.0f, 0.1f, 0.1f},
    {0.1f, 1.0f, 0.1f},
    {0.1f, 0.1f, 1.0f}
  };

  mat4 mvp;
  ::gl::DescriptorSet<Program> descriptors;
  descriptors.set_uniform("mvp", &mvp);
  descriptors.set_mesh_attribute("position", position);
  descriptors.set_mesh_attribute("color", color);

  ::gl::CommandBuffer commands;
  ::gl::Queue queue;

  commands.begin_rendering(::gl::ImageView::bgra8(WIDTH, HEIGHT, pixels),
                           ::gl::DepthView{WIDTH, HEIGHT, depth.data()},
                           ::gl::LoadOp::Load, ::gl::LoadOp::Clear);
  commands.bind_pipeline(pipeline);
  commands.bind_descriptor_set(descriptors);
  commands.draw(1);
  commands.end_rendering();

  auto start = std::chrono::steady_clock::now();

  for (;;) {
    const unsigned char *keys = mfb_get_key_buffer(window);
    if (keys[MFB_KB_KEY_ESCAPE])
      break;

    T t = std::chrono::duration<T>(std::chrono::steady_clock::now() - start).count();

    mat4 model = ::gl::rotate(::gl::mat4(1.0f), t * T(0.8), vec3(T(0), T(1), T(0)));
    mat4 view = ::gl::lookAt(vec3(T(0), T(0), T(0)), vec3(T(0), T(0), T(-1)), vec3(T(0), T(1), T(0)));
    mat4 projection = ::gl::perspective(::gl::pi<T>() * T(0.25),
                                        T(WIDTH) / T(HEIGHT), T(0.1), T(10.0));
    mvp = projection * view * model;

    std::fill(buffer.begin(), buffer.end(), std::uint32_t(0xFF101820));
    queue.submit(commands);

    if (mfb_update(window, buffer.data()) != MFB_STATE_OK)
      break;
    if (!mfb_wait_sync(window))
      break;
  }

  mfb_close(window);
  return 0;
}
