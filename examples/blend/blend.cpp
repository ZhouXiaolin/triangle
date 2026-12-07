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

  ::gl::Context context;
  context.set_target(kWidth, kHeight, bgra);

  Program program(1, 1);
  ::gl::lane::vec4 color(0.25f, 0.5f, 0.75f, 1.0f);
  program.uniform.set("color", &color);

  ::gl::PipelineState state;
  state.cull = ::gl::Cull::None;
  state.depth_test = false;
  state.depth_write = false;

  context.draw_fullscreen(program, state);

  state.blend.enable = true;
  state.blend.src_color = ::gl::BlendFactor::SrcAlpha;
  state.blend.dst_color = ::gl::BlendFactor::OneMinusSrcAlpha;

  color = ::gl::lane::vec4(1.0f, 0.0f, 0.0f, 0.5f);
  context.draw_fullscreen(program, state);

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

  state.blend.enable = false;
  color = ::gl::lane::vec4(0.2f, 0.4f, 0.6f, 1.0f);
  context.draw_fullscreen(program, state);

  state.blend.enable = true;
  state.blend.color_op = ::gl::BlendOp::Max;
  state.blend.src_color = ::gl::BlendFactor::Zero;
  state.blend.dst_color = ::gl::BlendFactor::Zero;
  color = ::gl::lane::vec4(0.1f, 0.8f, 0.3f, 1.0f);
  context.draw_fullscreen(program, state);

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
