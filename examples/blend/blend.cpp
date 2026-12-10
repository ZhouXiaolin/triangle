#include <softgl/softgl.hpp>

#include <cmath>
#include <cstdio>
#include <cstring>

namespace {

constexpr int kWidth = 4;
constexpr int kHeight = 4;

template<typename T>
struct FullscreenTask {
  TASK_SHADER(FullscreenTask, T);

  void
  main() {
    gl_TaskCount = 1;
  }
};

template<typename T>
struct FullscreenMesh {
  MESH_SHADER(FullscreenMesh, T);
  static constexpr ::std::size_t gl_MaxVertices = 3;

  VARYING_OUT(vUv, vec2);

  void
  main() {
    vec2 corner[3] = {
      vec2(T(-1), T(-1)),
      vec2(T(3), T(-1)),
      vec2(T(-1), T(3))
    };

    for (::std::size_t i=0; i<3; ++i) {
      gl_Position[i] = vec4(corner[i], T(1), T(1));
      vUv[i] = corner[i] * T(0.5) + T(0.5);
    }

    gl_VertexCount = 3;
  }
};

template<typename T>
struct FlatFragment {
  FRAGMENT_SHADER(FlatFragment, T);

  UNIFORM(color, vec4);
  VARYING(vUv, vec2);

  void
  main() {
    gl_FragColor = color;
  }
};

using Program = ::gl::RenderProgram<float, FullscreenTask, FullscreenMesh, FlatFragment>;

} // namespace

int
main() {
  unsigned char pixels[kWidth * kHeight * 4] = {};
  auto bgra = reinterpret_cast<unsigned char (*)[4]>(pixels);

  ::gl::PipelineState opaque_state;
  opaque_state.cull = ::gl::Cull::None;
  opaque_state.depth_test = false;
  opaque_state.depth_write = false;

  ::gl::PipelineState alpha_state = opaque_state;
  alpha_state.blend.enable = true;
  alpha_state.blend.src_color = ::gl::BlendFactor::SrcAlpha;
  alpha_state.blend.dst_color = ::gl::BlendFactor::OneMinusSrcAlpha;

  ::gl::PipelineState maximum_state = opaque_state;
  maximum_state.blend.enable = true;
  maximum_state.blend.color_op = ::gl::BlendOp::Max;
  maximum_state.blend.src_color = ::gl::BlendFactor::Zero;
  maximum_state.blend.dst_color = ::gl::BlendFactor::Zero;

  ::gl::GraphicsPipeline<Program> opaque{Program(1, 1), opaque_state};
  ::gl::GraphicsPipeline<Program> alpha{Program(1, 1), alpha_state};
  ::gl::GraphicsPipeline<Program> maximum{Program(1, 1), maximum_state};

  ::gl::CommandBuffer commands;
  ::gl::Queue queue;

  commands.begin_rendering(::gl::ImageView::bgra8(kWidth, kHeight, bgra));
  commands.bind_pipeline(opaque);
  commands.push_constants("color",
                          ::gl::lane::vec4(0.25f, 0.5f, 0.75f, 1.0f));
  commands.draw_fullscreen();
  commands.bind_pipeline(alpha);
  commands.push_constants("color",
                          ::gl::lane::vec4(1.0f, 0.0f, 0.0f, 0.5f));
  commands.draw_fullscreen();
  commands.end_rendering();

  queue.submit(commands);

  int expected[4] = {96, 64, 160, 128};
  bool ok = true;

  for (int k=0; k<4; ++k)
    if (::std::abs(int(pixels[k]) - expected[k]) > 1)
      ok = false;

  unsigned alpha_bgra[4] = {
    unsigned(pixels[0]), unsigned(pixels[1]),
    unsigned(pixels[2]), unsigned(pixels[3])
  };

  // Min and Max ignore the blend factors. A factor of Zero would erase the
  // result if the implementation applied the factors first.
  ::std::memset(pixels, 0, sizeof(pixels));

  commands.reset();
  commands.begin_rendering(::gl::ImageView::bgra8(kWidth, kHeight, bgra));
  commands.bind_pipeline(opaque);
  commands.push_constants("color",
                          ::gl::lane::vec4(0.2f, 0.4f, 0.6f, 1.0f));
  commands.draw_fullscreen();
  commands.bind_pipeline(maximum);
  commands.push_constants("color",
                          ::gl::lane::vec4(0.1f, 0.8f, 0.3f, 1.0f));
  commands.draw_fullscreen();
  commands.end_rendering();

  queue.submit(commands);

  int expected_max[4] = {153, 204, 51, 255};

  for (int k=0; k<4; ++k)
    if (::std::abs(int(pixels[k]) - expected_max[k]) > 1)
      ok = false;

  ::std::printf("blend %s: alpha %u %u %u %u, max %u %u %u %u\n",
                ok ? "ok" : "FAILED",
                alpha_bgra[0], alpha_bgra[1], alpha_bgra[2], alpha_bgra[3],
                unsigned(pixels[0]), unsigned(pixels[1]),
                unsigned(pixels[2]), unsigned(pixels[3]));
  return ok ? 0 : 1;
}
