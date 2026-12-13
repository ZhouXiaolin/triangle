#include <softgl/softgl.hpp>

#include "hiz.hpp"

#include <array>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

using virtual_mesh::HiZBaseProgram;
using virtual_mesh::HiZReduceProgram;

void check(bool condition, char const* message) {
  if (!condition)
    throw std::runtime_error(message);
}

struct Case {
  unsigned depth_w;
  unsigned depth_h;
  unsigned base_w;
  unsigned base_h;
};

std::size_t level_width(unsigned w, unsigned level) {
  return ::gl::image_level_width(w, level);
}

std::size_t level_height(unsigned h, unsigned level) {
  return ::gl::image_level_height(h, level);
}

unsigned base_footprint_x(unsigned x, unsigned depth_w, unsigned base_w) {
  return x * depth_w / base_w;
}

unsigned base_footprint_x1(unsigned x, unsigned depth_w, unsigned base_w) {
  return ((x + 1) * depth_w + base_w - 1) / base_w - 1;
}

unsigned base_footprint_y(unsigned y, unsigned depth_h, unsigned base_h) {
  return y * depth_h / base_h;
}

unsigned base_footprint_y1(unsigned y, unsigned depth_h, unsigned base_h) {
  return ((y + 1) * depth_h + base_h - 1) / base_h - 1;
}

unsigned clamp_top(unsigned v, unsigned limit) {
  return v < limit ? v : limit;
}

std::vector<float> build_base_reference(Case const& c, std::vector<float> const& source) {
  std::vector<float> level(level_width(c.base_w, 0) * level_height(c.base_h, 0));
  unsigned const sw = c.depth_w, sh = c.depth_h, bw = c.base_w, bh = c.base_h;
  for (unsigned y = 0; y < bh; ++y) {
    unsigned sy0 = base_footprint_y(y, sh, bh);
    unsigned sy1 = clamp_top(base_footprint_y1(y, sh, bh), sh - 1);
    for (unsigned x = 0; x < bw; ++x) {
      unsigned sx0 = base_footprint_x(x, sw, bw);
      unsigned sx1 = clamp_top(base_footprint_x1(x, sw, bw), sw - 1);
      float d = 0;
      for (unsigned sy = sy0; sy <= sy1; ++sy)
        for (unsigned sx = sx0; sx <= sx1; ++sx)
          d = ::std::max(d, source[sy * sw + sx]);
      level[y * bw + x] = d;
    }
  }
  return level;
}

std::vector<float> build_reduce_reference(unsigned srcw, unsigned srch,
                                          unsigned dst_w, unsigned dst_h,
                                          std::vector<float> const& src) {
  std::vector<float> dst(dst_w * dst_h);
  for (unsigned y = 0; y < dst_h; ++y) {
    unsigned sy0 = clamp_top(2 * y, srch - 1);
    unsigned sy1 = clamp_top(sy0 + 1, srch - 1);
    for (unsigned x = 0; x < dst_w; ++x) {
      unsigned sx0 = clamp_top(2 * x, srcw - 1);
      unsigned sx1 = clamp_top(sx0 + 1, srcw - 1);
      float d = src[sy0 * srcw + sx0];
      d = ::std::max(d, src[sy0 * srcw + sx1]);
      d = ::std::max(d, src[sy1 * srcw + sx0]);
      d = ::std::max(d, src[sy1 * srcw + sx1]);
      dst[y * dst_w + x] = d;
    }
  }
  return dst;
}

class Pyramid {
public:
  explicit Pyramid(Case const& c)
    : levels_(::gl::image_mip_level_count(c.base_w, c.base_h)) {
    storage_.reserve(levels_);
    std::array<void*, ::gl::Image2D::max_levels> pixels = {};
    for (::std::size_t i = 0; i < levels_; ++i) {
      storage_.emplace_back(level_width(c.base_w, i) * level_height(c.base_h, i),
                            -1.0f);
      pixels[i] = storage_[i].data();
    }
    image_ = ::gl::Image2D::create(::gl::ImageFormat::R32_SFLOAT, c.base_w,
                                   c.base_h, levels_, pixels.data());
  }

  ::std::size_t level_count() const { return levels_; }
  ::gl::Image2D& image() { return image_; }
  std::vector<float> const& level(::std::size_t i) const { return storage_[i]; }

private:
  ::std::size_t levels_;
  std::vector<std::vector<float>> storage_;
  ::gl::Image2D image_;
};

template<typename T>
struct ChainReset {
  COMPUTE_SHADER(ChainReset, T, 1, 1, 1);
  BUFFER(count, unsigned*);
  BUFFER(args, gl::MeshTasksIndirect*);
  BUFFER(stamps, unsigned*);
  void main() {
    *count = 0;
    args->task_count = 0;
    args->base_instance = 1;
    for (unsigned i = 0; i < 3; ++i)
      stamps[i] = 0;
  }
};
using ChainResetProgram = gl::ComputeProgram<float, ChainReset>;

template<typename T>
struct ChainSelect {
  COMPUTE_SHADER(ChainSelect, T, 8, 1, 1);
  UNIFORM(mask, unsigned);
  BUFFER(count, unsigned*);
  BUFFER(visible, unsigned*);
  void main() {
    unsigned i = gl_GlobalInvocationID.x;
    if (i < 3 && (mask & (1u << i))) {
      unsigned slot = ::gl::atomicAdd(count, 1u);
      visible[1 + slot] = i;
    }
  }
};
using ChainSelectProgram = gl::ComputeProgram<float, ChainSelect>;

template<typename T>
struct ChainFinalize {
  COMPUTE_SHADER(ChainFinalize, T, 1, 1, 1);
  BUFFER(count, unsigned*);
  BUFFER(args, gl::MeshTasksIndirect*);
  void main() {
    args->task_count = *count;
    args->base_instance = 1;
  }
};
using ChainFinalizeProgram = gl::ComputeProgram<float, ChainFinalize>;

template<typename T>
struct ChainTask {
  TASK_SHADER_EMIT(ChainTask, T);
  TASK_PAYLOAD(unsigned);
  UNIFORM(visible, unsigned*);
  void main() {
    taskPayloadSharedEXT = visible[gl_BaseInstance + gl_WorkGroupID.x];
    EmitMeshTasks(1);
  }
};

template<typename T>
struct ChainMesh {
  MESH_SHADER(ChainMesh, T);
  MESH_PAYLOAD(unsigned);
  static constexpr std::size_t gl_MaxVertices = 3;
  UNIFORM(stamps, unsigned*);
  FLAT_VARYING_OUT(identity,unsigned);
  void main() {
    unsigned id = taskPayloadSharedEXT;
    float z_window = 0.75f - 0.25f * float(id);
    float clipz = 2.0f * z_window - 1.0f;
    gl_Position[0] = vec4(-1.0f, -1.0f, clipz, 1.0f);
    gl_Position[1] = vec4(3.0f, -1.0f, clipz, 1.0f);
    gl_Position[2] = vec4(-1.0f, 3.0f, clipz, 1.0f);
    identity[0] = 0x80000000u + id;
    identity[1] = 0x80000000u + id;
    identity[2] = 0x80000000u + id;
    gl_VertexCount = 3;
    stamps[id] = id + 1;
  }
};

template<typename T>
struct ChainFragment {
  FRAGMENT_SHADER_UINT(ChainFragment, T);
  FLAT_VARYING(identity,unsigned);
  void main() {
    unsigned values[gl::lane::width];
    for (int l = 0; l < gl::lane::width; ++l)
      values[l] = identity;
    gl_FragUint = gl::lane::pack_u32(values);
  }
};
using ChainProgram = gl::RenderProgram<float, ChainTask, ChainMesh, ChainFragment>;

template<typename T>
struct FlatTask {
  TASK_SHADER_EMIT(FlatTask, T);
  TASK_PAYLOAD(unsigned);
  void main() {
    EmitMeshTasks(1);
  }
};

template<typename T>
struct FlatMesh {
  MESH_SHADER(FlatMesh, T);
  MESH_PAYLOAD(unsigned);
  static constexpr std::size_t gl_MaxVertices = 3;
  UNIFORM(mode,unsigned);
  FLAT_VARYING_OUT(key,unsigned);
  VARYING_OUT(smooth,float);
  static constexpr unsigned keys[3] = {0xF1234567u, 0x89ABCDEFu, 0xDEADBEEFu};
  void main() {
    gl_Position[0] = vec4(-1.0f, -1.0f, 0.0f, 1.0f);
    gl_Position[1] = vec4(3.0f, -1.0f, 0.0f, 1.0f);
    gl_Position[2] = vec4(-1.0f, 3.0f, 0.0f, 1.0f);
    if (mode == 1)
      ::std::swap(gl_Position[1], gl_Position[2]);
    if (mode == 2) {
      gl_Position[0] = vec4(-2.0f, -2.0f, 0.0f, 2.0f);
      gl_Position[1] = vec4(12.0f, -4.0f, 0.0f, 4.0f);
    }
    if (mode == 3) {
      gl_Position[0] = vec4(-0.25f, -0.25f, 0.0f, -1.0f);
      gl_Position[1] = vec4(0.75f, -0.75f, 0.0f, 1.0f);
      gl_Position[2] = vec4(-0.75f, 0.75f, 0.0f, 1.0f);
    }
    if (mode == 4) {
      gl_Position[0] = vec4(0.0f, 0.0f, 0.0f, 1.0f);
      gl_Position[1] = vec4(-0.5f, -0.5f, 0.0f, -1.0f);
      gl_Position[2] = vec4(0.5f, -0.5f, 0.0f, -1.0f);
    }
    key[0] = keys[0];
    key[1] = keys[1];
    key[2] = keys[2];
    smooth[0] = 0.5f;
    smooth[1] = 0.5f;
    smooth[2] = 0.5f;
    gl_VertexCount = 3;
  }
};

template<typename T>
struct FlatFragment {
  FRAGMENT_SHADER_UINT(FlatFragment, T);
  FLAT_VARYING(key,unsigned);
  VARYING(smooth,gl::lane::f);
  void main() {
    unsigned values[gl::lane::width];
    for (int l = 0; l < gl::lane::width; ++l) {
      float s = smooth[l];
      bool ok = ::std::abs(s - 0.5f) <= 1e-5f;
      values[l] = ok ? key : 0u;
    }
    gl_FragUint = gl::lane::pack_u32(values);
  }
};
using FlatProgram = gl::RenderProgram<float, FlatTask, FlatMesh, FlatFragment>;

void run_case(Case const& c) {
  std::vector<float> source(c.depth_w * c.depth_h);
  for (unsigned y = 0; y < c.depth_h; ++y)
    for (unsigned x = 0; x < c.depth_w; ++x)
      source[y * c.depth_w + x] =
        float((x * 13 + y * 7) % 31) / 32.0f;

  Pyramid pa(c), pb(c);
  ::std::size_t const levels = pa.level_count();
  std::array<void*, 1> depth_pixels = {source.data()};
  ::gl::Image2D depth_image = ::gl::Image2D::create(
      ::gl::ImageFormat::D32_SFLOAT, c.depth_w, c.depth_h, 1,
      depth_pixels.data());
  ::gl::Image2D *depth_ptr = &depth_image;
  ::gl::Image2D *pyramid_ptr = &pa.image();

  ::gl::ComputePipeline<HiZBaseProgram> base_pipeline{HiZBaseProgram{}};
  ::gl::DescriptorSet<HiZBaseProgram> base_set;
  base_set.set_image("depth", &depth_ptr);
  base_set.set_image("pyramid", &pyramid_ptr);

  ::gl::ComputePipeline<HiZReduceProgram> reduce_pipeline{HiZReduceProgram{}};
  ::gl::DescriptorSet<HiZReduceProgram> reduce_set;
  reduce_set.set_image("pyramid", &pyramid_ptr);

  ::gl::CommandBuffer commands;
  commands.bind_pipeline(base_pipeline);
  commands.bind_descriptor_set(base_set);
  commands.dispatch((c.base_w + 7) / 8, (c.base_h + 7) / 8);
  for (::std::size_t level = 1; level < levels; ++level) {
    commands.bind_pipeline(reduce_pipeline);
    commands.bind_descriptor_set(reduce_set);
    unsigned src_level = unsigned(level - 1);
    commands.push_constants("source_level", src_level);
    unsigned dst_w = unsigned(level_width(c.base_w, level));
    unsigned dst_h = unsigned(level_height(c.base_h, level));
    commands.dispatch((dst_w + 7) / 8, (dst_h + 7) / 8);
  }

  ::gl::Queue queue;
  auto compare_levels = [&](Pyramid const& p,
                            std::vector<std::vector<float>> const& reference,
                            char const* tag) {
    for (::std::size_t level = 0; level < levels; ++level) {
      unsigned w = unsigned(level_width(c.base_w, level));
      unsigned h = unsigned(level_height(c.base_h, level));
      std::vector<float> const& got = p.level(level);
      std::vector<float> const& want = reference[level];
      for (unsigned y = 0; y < h; ++y)
        for (unsigned x = 0; x < w; ++x) {
          std::size_t index = ::std::size_t(y) * w + x;
          if (got[index] != want[index]) {
            ::std::printf("case %ux%u base %ux%u %s level %u at %u,%u: "
                          "actual %f expected %f\n",
                          c.depth_w, c.depth_h, c.base_w, c.base_h, tag,
                          unsigned(level), x, y, got[index], want[index]);
            throw std::runtime_error("hiz level mismatch");
          }
        }
    }
  };

  std::vector<std::vector<float>> reference(levels);
  reference[0] = build_base_reference(c, source);
  for (::std::size_t level = 1; level < levels; ++level) {
    unsigned sw = unsigned(level_width(c.base_w, level - 1));
    unsigned sh = unsigned(level_height(c.base_h, level - 1));
    unsigned dw = unsigned(level_width(c.base_w, level));
    unsigned dh = unsigned(level_height(c.base_h, level));
    reference[level] =
      build_reduce_reference(sw, sh, dw, dh, reference[level - 1]);
  }

  queue.submit(commands);
  compare_levels(pa, reference, "A");

  for (float& v : source)
    v = 1.0f - v;
  std::vector<std::vector<float>> second(levels);
  second[0] = build_base_reference(c, source);
  for (::std::size_t level = 1; level < levels; ++level) {
    unsigned sw = unsigned(level_width(c.base_w, level - 1));
    unsigned sh = unsigned(level_height(c.base_h, level - 1));
    unsigned dw = unsigned(level_width(c.base_w, level));
    unsigned dh = unsigned(level_height(c.base_h, level));
    second[level] =
      build_reduce_reference(sw, sh, dw, dh, second[level - 1]);
  }

  pyramid_ptr = &pb.image();
  queue.submit(commands);
  compare_levels(pb, second, "B");
  compare_levels(pa, reference, "A");

  queue.submit(commands);
  compare_levels(pb, second, "B");
  for (::std::size_t i = 0; i < source.size(); ++i) {
    unsigned x = unsigned(i % c.depth_w);
    unsigned y = unsigned(i / c.depth_w);
    float original = float((x * 13 + y * 7) % 31) / 32.0f;
    check(source[i] == 1.0f - original,
          "repeated submit leaves the D32 source unchanged");
  }
}

void indirect_visibility_hiz() {
  Case const c{16, 16, 8, 8};
  ::std::array<unsigned, 256> ids{};
  ::std::array<float, 256> depth{};
  Pyramid pa(c), pb(c);
  ::std::size_t const levels = pa.level_count();
  std::array<void*, 1> depth_pixels = {depth.data()};
  ::gl::Image2D depth_image = ::gl::Image2D::create(
      ::gl::ImageFormat::D32_SFLOAT, c.depth_w, c.depth_h, 1,
      depth_pixels.data());
  ::gl::Image2D *depth_ptr = &depth_image;
  ::gl::Image2D *pyramid_ptr = &pa.image();
  unsigned count = 99;
  unsigned *count_ptr = &count;
  unsigned visible[4] = {0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu};
  unsigned *visible_ptr = visible;
  unsigned stamps[3] = {};
  unsigned *stamps_ptr = stamps;
  ::gl::MeshTasksIndirect args = {99, 99};
  ::gl::MeshTasksIndirect *args_ptr = &args;
  unsigned mask = 5;

  ::gl::ComputePipeline<ChainResetProgram> reset_pipeline{ChainResetProgram{}};
  ::gl::DescriptorSet<ChainResetProgram> reset_set;
  reset_set.set_buffer("count", &count_ptr);
  reset_set.set_buffer("args", &args_ptr);
  reset_set.set_buffer("stamps", &stamps_ptr);

  ::gl::ComputePipeline<ChainSelectProgram> select_pipeline{ChainSelectProgram{}};
  ::gl::DescriptorSet<ChainSelectProgram> select_set;
  select_set.set_uniform("mask", &mask);
  select_set.set_buffer("count", &count_ptr);
  select_set.set_buffer("visible", &visible_ptr);

  ::gl::ComputePipeline<ChainFinalizeProgram> finalize_pipeline{ChainFinalizeProgram{}};
  ::gl::DescriptorSet<ChainFinalizeProgram> finalize_set;
  finalize_set.set_buffer("count", &count_ptr);
  finalize_set.set_buffer("args", &args_ptr);

  ::gl::PipelineState state{::gl::Cull::None, true, true};
  ::gl::GraphicsPipeline<ChainProgram> gfx{ChainProgram(3, 3), state};
  ::gl::DescriptorSet<ChainProgram> gfx_set;
  gfx_set.set_uniform("visible", &visible_ptr);
  gfx_set.set_uniform("stamps", &stamps_ptr);

  ::gl::ComputePipeline<HiZBaseProgram> base_pipeline{HiZBaseProgram{}};
  ::gl::DescriptorSet<HiZBaseProgram> base_set;
  base_set.set_image("depth", &depth_ptr);
  base_set.set_image("pyramid", &pyramid_ptr);

  ::gl::ComputePipeline<HiZReduceProgram> reduce_pipeline{HiZReduceProgram{}};
  ::gl::DescriptorSet<HiZReduceProgram> reduce_set;
  reduce_set.set_image("pyramid", &pyramid_ptr);

  ::gl::CommandBuffer commands;
  ::gl::Queue queue;
  commands.bind_pipeline(reset_pipeline);
  commands.bind_descriptor_set(reset_set);
  commands.dispatch(1);
  commands.bind_pipeline(select_pipeline);
  commands.bind_descriptor_set(select_set);
  commands.dispatch(1);
  commands.bind_pipeline(finalize_pipeline);
  commands.bind_descriptor_set(finalize_set);
  commands.dispatch(1);
  commands.begin_rendering(::gl::ImageView::r32uint(16, 16, ids.data()),
                           ::gl::DepthView{16, 16, depth.data()},
                           ::gl::LoadOp::Clear, ::gl::LoadOp::Clear,
                           ::gl::ClearValue::r32uint(0xFFFFFFFFu));
  commands.bind_pipeline(gfx);
  commands.bind_descriptor_set(gfx_set);
  commands.draw_indirect(args_ptr, 1);
  commands.end_rendering();
  commands.bind_pipeline(base_pipeline);
  commands.bind_descriptor_set(base_set);
  commands.dispatch(1, 1);
  for (::std::size_t level = 1; level < levels; ++level) {
    commands.bind_pipeline(reduce_pipeline);
    commands.bind_descriptor_set(reduce_set);
    unsigned src_level = unsigned(level - 1);
    commands.push_constants("source_level", src_level);
    unsigned dst_w = unsigned(level_width(c.base_w, level));
    unsigned dst_h = unsigned(level_height(c.base_h, level));
    commands.dispatch((dst_w + 7) / 8, (dst_h + 7) / 8);
  }

  auto check_ids = [&](unsigned value, char const* tag) {
    for (::std::size_t i = 0; i < ids.size(); ++i)
      if (ids[i] != value) {
        ::std::printf("chain %s ids at %u: actual %08X expected %08X\n", tag,
                      unsigned(i), ids[i], value);
        throw std::runtime_error("chain ids mismatch");
      }
  };
  auto check_depth = [&](float value, char const* tag) {
    for (::std::size_t i = 0; i < depth.size(); ++i)
      if (depth[i] != value) {
        ::std::printf("chain %s depth at %u: actual %f expected %f\n", tag,
                      unsigned(i), depth[i], value);
        throw std::runtime_error("chain depth mismatch");
      }
  };
  auto check_pyramid = [&](Pyramid const& p, float value, char const* tag) {
    for (::std::size_t level = 0; level < levels; ++level) {
      std::vector<float> const& got = p.level(level);
      for (::std::size_t i = 0; i < got.size(); ++i)
        if (got[i] != value) {
          ::std::printf("chain %s level %u at %u: actual %f expected %f\n",
                        tag, unsigned(level), unsigned(i), got[i], value);
          throw std::runtime_error("chain pyramid mismatch");
        }
    }
  };
  auto check_selected = [&](unsigned n, unsigned const* expected,
                            ::std::size_t expected_n) {
    check(visible[0] == 0xDEADBEEFu, "chain sentinel survives");
    check(count == n, "chain count matches the selection");
    check(args.task_count == n && args.base_instance == 1,
          "chain indirect arguments match the selection");
    for (::std::size_t e = 0; e < expected_n; ++e) {
      unsigned hits = 0;
      for (unsigned i = 1; i <= n; ++i)
        if (visible[i] == expected[e])
          ++hits;
      check(hits == 1, "chain selected set has no duplicates or gaps");
    }
    for (unsigned i = 1; i <= n; ++i) {
      bool listed = false;
      for (::std::size_t e = 0; e < expected_n; ++e)
        if (visible[i] == expected[e])
          listed = true;
      check(listed, "chain selected set covers every slot");
    }
  };

  queue.submit(commands);
  unsigned expect_a[2] = {0, 2};
  check_selected(2, expect_a, 2);
  check(stamps[0] == 1 && stamps[1] == 0 && stamps[2] == 3,
        "chain A stamps");
  check_ids(0x80000002u, "A");
  check_depth(0.25f, "A");
  check_pyramid(pa, 0.25f, "A");
  check(gfx.rendered_triangles() == 2, "chain A triangle count");

  mask = 2;
  pyramid_ptr = &pb.image();
  queue.submit(commands);
  unsigned expect_b[1] = {1};
  check_selected(1, expect_b, 1);
  check(stamps[0] == 0 && stamps[1] == 2 && stamps[2] == 0,
        "chain B stamps");
  check_ids(0x80000001u, "B");
  check_depth(0.5f, "B");
  check_pyramid(pb, 0.5f, "B");
  check_pyramid(pa, 0.25f, "A");
  check(gfx.rendered_triangles() == 1, "chain B triangle count");

  mask = 0;
  pyramid_ptr = &pa.image();
  queue.submit(commands);
  check_selected(0, expect_a, 0);
  check(stamps[0] == 0 && stamps[1] == 0 && stamps[2] == 0,
        "chain C stamps");
  check_ids(0xFFFFFFFFu, "C");
  check_depth(1.0f, "C");
  check_pyramid(pa, 1.0f, "C");
  check_pyramid(pb, 0.5f, "B");

  queue.submit(commands);
  check_selected(0, expect_a, 0);
  check(stamps[0] == 0 && stamps[1] == 0 && stamps[2] == 0,
        "chain C repeat stamps");
  check_ids(0xFFFFFFFFu, "C2");
  check_depth(1.0f, "C2");
  check_pyramid(pa, 1.0f, "C2");
  check_pyramid(pb, 0.5f, "B");
}

void flat_varying_check() {
  ::std::array<unsigned, 1024> pixels{};
  unsigned mode = 0;
  ::gl::MeshTasksIndirect args = {1, 0};
  ::gl::MeshTasksIndirect *args_ptr = &args;
  ::gl::PipelineState state{::gl::Cull::None, false, false};
  ::gl::GraphicsPipeline<FlatProgram> gfx{FlatProgram(1, 1), state};
  ::gl::DescriptorSet<FlatProgram> gfx_set;
  gfx_set.set_uniform("mode", &mode);
  ::gl::CommandBuffer commands;
  ::gl::Queue queue;
  commands.begin_rendering(::gl::ImageView::r32uint(32, 32, pixels.data()),
                           {}, ::gl::LoadOp::Clear, ::gl::LoadOp::Load,
                           ::gl::ClearValue::r32uint(0xFFFFFFFFu));
  commands.bind_pipeline(gfx);
  commands.bind_descriptor_set(gfx_set);
  commands.draw_indirect(args_ptr, 1);
  commands.end_rendering();
  unsigned const clear_value = 0xFFFFFFFFu;
  unsigned const expect = 0xF1234567u;
  for (unsigned m = 0; m < 5; ++m) {
    mode = m;
    for (unsigned pass = 0; pass < 2; ++pass) {
      queue.submit(commands);
      if (m < 3) {
        for (::std::size_t i = 0; i < pixels.size(); ++i)
          if (pixels[i] != expect) {
            ::std::printf("flat mode %u pass %u pixel %u: actual %08X expected %08X\n",
                          m, pass, unsigned(i), pixels[i], expect);
            throw std::runtime_error("flat mode not full screen");
          }
      } else {
        unsigned covered = 0;
        for (::std::size_t i = 0; i < pixels.size(); ++i) {
          if (pixels[i] == clear_value)
            continue;
          ++covered;
          if (pixels[i] != expect) {
            ::std::printf("flat mode %u pass %u pixel %u: actual %08X expected %08X\n",
                          m, pass, unsigned(i), pixels[i], expect);
            throw std::runtime_error("flat clip lost the provoking key");
          }
        }
        if (!covered) {
          ::std::printf("flat mode %u pass %u covers no pixel\n", m, pass);
          throw std::runtime_error("flat mode 3 or 4 geometry covers nothing");
        }
      }
    }
  }
}

}

int main() {
  try {
    run_case({13, 9, 8, 8});
    run_case({19, 7, 16, 4});
    run_case({1, 1, 1, 1});
    indirect_visibility_hiz();
    flat_varying_check();
    std::puts("virtual mesh checks passed");
    return 0;
  } catch (std::exception const& e) {
    std::fprintf(stderr, "virtual mesh check failed: %s\n", e.what());
    return 1;
  }
}
