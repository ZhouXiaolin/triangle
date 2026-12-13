#include <softgl/softgl.hpp>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <stdexcept>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::size_t aligned_allocations = 0;
}

// Count arena allocations without exposing the command buffer's internals.
void* operator new(std::size_t size, std::align_val_t alignment) {
  auto align = static_cast<std::size_t>(alignment);
#ifdef _WIN32
  void* p = _aligned_malloc(size, align);
#else
  void* p = std::aligned_alloc(align, (size + align - 1) / align * align);
#endif
  if (!p)
    throw std::bad_alloc();
  ++aligned_allocations;
  return p;
}

void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _WIN32
  _aligned_free(p);
#else
  std::free(p);
#endif
}

namespace {
void check(bool condition, char const* message) {
  if (!condition)
    throw std::runtime_error(message);
}

void rejects(auto&& command) {
  bool rejected = false;
  try {
    command();
  } catch (std::runtime_error const&) {
    rejected = true;
  }
  check(rejected, "invalid command was accepted");
}

template<typename T>
struct Copy {
  COMPUTE_SHADER(Copy, T, 1, 1, 1);
  UNIFORM(value, unsigned);
  BUFFER(output, unsigned*);
  void main() { output[0] = value; }
};
using CopyProgram = gl::ComputeProgram<float, Copy>;

struct alignas(64) Large {
  unsigned values[8192];
};

template<typename T>
struct CopyArrays {
  COMPUTE_SHADER(CopyArrays, T, 1, 1, 1);
  UNIFORM(grid, unsigned[2][3]);
  UNIFORM(large, Large);
  BUFFER(output, unsigned*);
  void main() {
    output[0] = grid[1][2];
    output[1] = large.values[8191];
  }
};
using ArrayProgram = gl::ComputeProgram<float, CopyArrays>;

template<typename T>
struct Task {
  TASK_SHADER(Task, T);
  void main() { gl_TaskCount = gl_WorkGroupID.x == 0 ? 1 : 0; }
};

template<typename T>
struct Mesh {
  MESH_SHADER(Mesh, T);
  static constexpr std::size_t gl_MaxVertices = 3;
  void main() {
    gl_Position[0] = vec4(-1, -1, 1, 1);
    gl_Position[1] = vec4(3, -1, 1, 1);
    gl_Position[2] = vec4(-1, 3, 1, 1);
    gl_VertexCount = 3;
  }
};

template<typename T>
struct Fragment {
  FRAGMENT_SHADER(Fragment, T);
  UNIFORM(color, vec4);
  void main() { gl_FragColor = color; }
};
using GraphicsProgram = gl::RenderProgram<float, Task, Mesh, Fragment>;

template<typename T>
struct IdTask {
  TASK_SHADER(IdTask, T);
  void main() { gl_TaskCount = gl_WorkGroupID.x == 0 ? 1 : 0; }
};

// The ID scene. w sets the depth value but not the coverage: the NDC
// corners scale with w, and the window z of every vertex is
// (1/w + 1)/2, constant across the triangle. part selects the triangle:
// 0 spans the whole target, 1 the corner triangle over pixels (0, 0),
// (3, 0) and (0, 3).
template<typename T>
struct IdMesh {
  MESH_SHADER(IdMesh, T);
  static constexpr std::size_t gl_MaxVertices = 3;
  UNIFORM(w, float);
  UNIFORM(part, float);
  void main() {
    T span = part < T(0.5) ? T(3.0) : T(0.5);
    gl_Position[0] = vec4(-w, -w, T(1.0), w);
    gl_Position[1] = vec4(span * w, -w, T(1.0), w);
    gl_Position[2] = vec4(-w, span * w, T(1.0), w);
    gl_VertexCount = 3;
  }
};

template<typename T>
struct IdFragment {
  FRAGMENT_SHADER_UINT(IdFragment, T);
  UNIFORM(id, unsigned);
  void main() {
    // Every lane gets its own ID: the draw base plus the lane index. The
    // values never pass through float, so the high bits survive.
    unsigned values[gl::lane::width];
    for (int l = 0; l < gl::lane::width; ++l)
      values[l] = id + unsigned(l);
    gl_FragUint = gl::lane::pack_u32(values);
  }
};
using IdProgram = gl::RenderProgram<float, IdTask, IdMesh, IdFragment>;

// The ID written at shader-space pixel (x, y) with y up: the draw base
// plus the lane offset inside the fragment block. The checks use rows
// y < 2, where the offset is independent of the lane width.
unsigned id_at(unsigned base, int x, int y) {
  return base + unsigned(x & 1) + 2u * unsigned(y & 1);
}

template<typename T>
struct IndirectTask {
  TASK_SHADER_EMIT(IndirectTask, T);
  TASK_PAYLOAD(unsigned);
  UNIFORM(output, unsigned*);
  void main() {
    output[gl_BaseInstance + gl_WorkGroupID.x] = 100 * gl_DrawID + gl_WorkGroupID.x + 1;
    EmitMeshTasks(0);
  }
};

template<typename T>
struct IndirectMesh {
  MESH_SHADER(IndirectMesh, T);
  MESH_PAYLOAD(unsigned);
  static constexpr std::size_t gl_MaxVertices = 3;
  void main() { gl_VertexCount = 0; }
};
using IndirectProgram = gl::RenderProgram<float, IndirectTask, IndirectMesh, Fragment>;

// One coordinate record per compute invocation. The 2D/3D local-size
// checks compare every field, so each invocation is distinguishable.
struct GridId {
  unsigned lid[3];
  unsigned index;
  unsigned gid[3];
  unsigned wgid[3];
  unsigned num_wg[3];
  unsigned wgs[3];
  unsigned tile_next;
};

template<typename S>
void fill_grid_id(S const& s, GridId& id) {
  id.lid[0] = s.gl_LocalInvocationID.x;
  id.lid[1] = s.gl_LocalInvocationID.y;
  id.lid[2] = s.gl_LocalInvocationID.z;
  id.index = s.gl_LocalInvocationIndex;
  id.gid[0] = s.gl_GlobalInvocationID.x;
  id.gid[1] = s.gl_GlobalInvocationID.y;
  id.gid[2] = s.gl_GlobalInvocationID.z;
  id.wgid[0] = s.gl_WorkGroupID.x;
  id.wgid[1] = s.gl_WorkGroupID.y;
  id.wgid[2] = s.gl_WorkGroupID.z;
  id.num_wg[0] = s.gl_NumWorkGroups.x;
  id.num_wg[1] = s.gl_NumWorkGroups.y;
  id.num_wg[2] = s.gl_NumWorkGroups.z;
  id.wgs[0] = s.gl_WorkGroupSize.x;
  id.wgs[1] = s.gl_WorkGroupSize.y;
  id.wgs[2] = s.gl_WorkGroupSize.z;
}

// An 8x8 workgroup. The barrier must cover all 64 invocations: tile_next
// reads the slot written by the next invocation of the same workgroup.
template<typename T>
struct Grid2D {
  COMPUTE_SHADER(Grid2D, T, 8, 8, 1);

  BUFFER(ids, GridId*);
  SHARED(tile, 64, unsigned);

  GROUP_MAIN() {
    tile[gl_LocalInvocationIndex] =
      gl_GlobalInvocationID.x + 1000u * gl_GlobalInvocationID.y;
    co_await barrier();

    GridId id;
    fill_grid_id(*this, id);
    id.tile_next = tile[(gl_LocalInvocationIndex + 1) % 64];

    unsigned block = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    ids[block * 64 + gl_LocalInvocationIndex] = id;
    co_return;
  }
};
using Grid2DProgram = gl::ComputeProgram<float, Grid2D>;

// A 2x3x4 workgroup: the z dimension and the x-first linear index.
template<typename T>
struct Grid3D {
  COMPUTE_SHADER(Grid3D, T, 2, 3, 4);

  BUFFER(ids, GridId*);

  GROUP_MAIN() {
    GridId id{};
    fill_grid_id(*this, id);

    unsigned block = (gl_WorkGroupID.z * gl_NumWorkGroups.y
                    + gl_WorkGroupID.y) * gl_NumWorkGroups.x
                   + gl_WorkGroupID.x;
    ids[block * 24 + gl_LocalInvocationIndex] = id;
    co_return;
  }
};
using Grid3DProgram = gl::ComputeProgram<float, Grid3D>;

// --- compute image checks ---

// Writes the pattern 1000 + x + 7*y into level 0 of an R32_SFLOAT image.
template<typename T>
struct PatternWrite {
  COMPUTE_SHADER(PatternWrite, T, 8, 8, 1);
  IMAGE(view, gl::Image2D);
  void main() {
    unsigned x = gl_GlobalInvocationID.x;
    unsigned y = gl_GlobalInvocationID.y;
    if (x < 64 && y < 64)
      imageStore(view, 0, x, y, 1000.0f + float(x) + 7.0f * float(y));
  }
};
using PatternWriteProgram = gl::ComputeProgram<float, PatternWrite>;

// Reads level 0 back into a buffer, one invocation per texel.
template<typename T>
struct PatternRead {
  COMPUTE_SHADER(PatternRead, T, 8, 8, 1);
  IMAGE(view, gl::Image2D);
  BUFFER(output, float*);
  void main() {
    unsigned x = gl_GlobalInvocationID.x;
    unsigned y = gl_GlobalInvocationID.y;
    if (x < 64 && y < 64)
      output[y * 64 + x] = imageLoad<float>(view, 0, x, y);
  }
};
using PatternReadProgram = gl::ComputeProgram<float, PatternRead>;

// T2: writes every level of a mip chain. Texel (x, y) of level L holds
// 10000*L + x + 7*y; the chain dimensions come from the bound image.
template<typename T>
struct MipWrite {
  COMPUTE_SHADER(MipWrite, T, 8, 8, 1);
  IMAGE(view, gl::Image2D);
  void main() {
    unsigned x = gl_GlobalInvocationID.x;
    unsigned y = gl_GlobalInvocationID.y;
    for (unsigned level = 0; level < view.levels; ++level) {
      unsigned w = ::gl::image_level_width(view.width, level);
      unsigned h = ::gl::image_level_height(view.height, level);
      if (x < w && y < h)
        imageStore(view, level, x, y,
                   10000.0f * float(level) + float(x) + 7.0f * float(y));
    }
  }
};
using MipWriteProgram = gl::ComputeProgram<float, MipWrite>;

// T2: explicit per-level max reduce. One workgroup covers one 8x8 block
// of every level; each invocation loads one texel and reduces it into
// peaks[level] with atomicMax.
template<typename T>
struct MipMax {
  COMPUTE_SHADER(MipMax, T, 8, 8, 1);
  IMAGE(view, gl::Image2D);
  BUFFER(peaks, float*);
  void main() {
    unsigned bx = gl_WorkGroupID.x * 8u + gl_LocalInvocationID.x;
    unsigned by = gl_WorkGroupID.y * 8u + gl_LocalInvocationID.y;
    for (unsigned level = 0; level < view.levels; ++level) {
      unsigned w = ::gl::image_level_width(view.width, level);
      unsigned h = ::gl::image_level_height(view.height, level);
      if (bx < w && by < h) {
        float v = imageLoad<float>(view, level, bx, by);
        ::gl::atomicMax(&peaks[level], v);
      }
    }
  }
};
using MipMaxProgram = gl::ComputeProgram<float, MipMax>;

// T3: R32_UINT round trip. Every texel stores 0x80000000 | (y*64 + x),
// so the sign bit and every index bit must survive the image.
template<typename T>
struct UintWrite {
  COMPUTE_SHADER(UintWrite, T, 8, 8, 1);
  IMAGE(view, gl::Image2D);
  void main() {
    unsigned x = gl_GlobalInvocationID.x;
    unsigned y = gl_GlobalInvocationID.y;
    if (x < 64 && y < 64)
      imageStore(view, 0, x, y, 0x80000000u | (y * 64u + x));
  }
};
using UintWriteProgram = gl::ComputeProgram<float, UintWrite>;

template<typename T>
struct UintRead {
  COMPUTE_SHADER(UintRead, T, 8, 8, 1);
  IMAGE(view, gl::Image2D);
  BUFFER(output, unsigned*);
  void main() {
    unsigned x = gl_GlobalInvocationID.x;
    unsigned y = gl_GlobalInvocationID.y;
    if (x < 64 && y < 64)
      output[y * 64 + x] = imageLoad<unsigned>(view, 0, x, y);
  }
};
using UintReadProgram = gl::ComputeProgram<float, UintRead>;

// T5: reads the depth attachment of a pass through a D32_SFLOAT image of
// the same caller-owned storage, one invocation per texel.
template<typename T>
struct DepthRead {
  COMPUTE_SHADER(DepthRead, T, 8, 8, 1);
  IMAGE(view, gl::Image2D);
  BUFFER(output, float*);
  void main() {
    unsigned x = gl_GlobalInvocationID.x;
    unsigned y = gl_GlobalInvocationID.y;
    if (x < 64 && y < 64)
      output[y * 64 + x] = imageLoad<float>(view, 0, x, y);
  }
};
using DepthReadProgram = gl::ComputeProgram<float, DepthRead>;

template<typename T>
struct RgbaWrite {
  COMPUTE_SHADER(RgbaWrite, T, 8, 8, 1);
  IMAGE(view, gl::Image2D);
  void main() {
    unsigned x = gl_GlobalInvocationID.x;
    unsigned y = gl_GlobalInvocationID.y;
    if (x < 64 && y < 64) {
      float r = x == 0 ? -0.25f : x == 1 ? 0.1f
              : x == 2 ? 1.25f : float(x) / 255.0f;
      imageStore(view, 0, x, y,
                 gl::vec<4,float>(r, float(y) / 255.0f, 0.5f, 1.0f));
    }
  }
};
using RgbaWriteProgram = gl::ComputeProgram<float, RgbaWrite>;

template<typename T>
struct RgbaRead {
  COMPUTE_SHADER(RgbaRead, T, 8, 8, 1);
  IMAGE(view, gl::Image2D);
  BUFFER(output, float*);
  void main() {
    unsigned x = gl_GlobalInvocationID.x;
    unsigned y = gl_GlobalInvocationID.y;
    if (x < 64 && y < 64) {
      gl::vec<4,float> v = imageLoad<gl::vec<4,float>>(view, 0, x, y);
      output[(y * 64 + x) * 4 + 0] = v.x;
      output[(y * 64 + x) * 4 + 1] = v.y;
      output[(y * 64 + x) * 4 + 2] = v.z;
      output[(y * 64 + x) * 4 + 3] = v.w;
    }
  }
};
using RgbaReadProgram = gl::ComputeProgram<float, RgbaRead>;

template<typename T>
struct RgbaSwizzle {
  COMPUTE_SHADER(RgbaSwizzle, T, 8, 8, 1);
  IMAGE(source, gl::Image2D);
  IMAGE(destination, gl::Image2D);
  void main() {
    unsigned x = gl_GlobalInvocationID.x;
    unsigned y = gl_GlobalInvocationID.y;
    if (x < 64 && y < 64) {
      gl::vec<4,float> v = imageLoad<gl::vec<4,float>>(source, 0, x, y);
      imageStore(destination, 0, x, y,
                 gl::vec<4,float>(v.z, v.x, v.w, v.y));
    }
  }
};
using RgbaSwizzleProgram = gl::ComputeProgram<float, RgbaSwizzle>;

// T5: writes gl_FragCoord.z and gl_FragCoord.w into an RGBA32 target so
// the host can check the window depth and 1/w_clip per pixel.
template<typename T>
struct CoordFragment {
  FRAGMENT_SHADER(CoordFragment, T);
  void main() {
    gl_FragColor = vec4(gl_FragCoord.z, gl_FragCoord.w, 0.0f, 1.0f);
  }
};

template<typename T>
struct RampMesh {
  MESH_SHADER(RampMesh, T);
  static constexpr std::size_t gl_MaxVertices = 3;
  void main() {
    gl_Position[0] = vec4(-4, -4, -2, 4);
    gl_Position[1] = vec4(24, -8, 0, 8);
    gl_Position[2] = vec4(-2, 6, 1, 2);
    gl_VertexCount = 3;
  }
};
using RampProgram = gl::RenderProgram<float, IdTask, RampMesh, CoordFragment>;

// T5: one draw per compare op. The stored depth is 0.5 everywhere and
// the fragment window z is 0.25 (z_clip/w = -0.5), so Less, LessEqual
// and Equal-adjacent cases pass while the rest reject.
template<typename T>
struct FlatMesh {
  MESH_SHADER(FlatMesh, T);
  static constexpr std::size_t gl_MaxVertices = 3;
  void main() {
    gl_Position[0] = vec4(-4, -4, -2, 4);
    gl_Position[1] = vec4(12, -4, -2, 4);
    gl_Position[2] = vec4(-4, 12, -2, 4);
    gl_VertexCount = 3;
  }
};
using FlatProgram = gl::RenderProgram<float, IdTask, FlatMesh, CoordFragment>;

template<typename T>
struct RgbaSampleFragment {
  FRAGMENT_SHADER(RgbaSampleFragment, T);
  UNIFORM(sampled, gl::Texture2D);
  void main() {
    vec2 uv(gl_FragCoord.x / 64.0f, 1.0f - gl_FragCoord.y / 64.0f);
    gl_FragColor = gl::lane::texture_gl(sampled, uv);
  }
};
using RgbaSampleProgram = gl::RenderProgram<float, IdTask, FlatMesh, RgbaSampleFragment>;
template<typename T>
struct ArgWriter {
  COMPUTE_SHADER(ArgWriter, T, 1, 1, 1);

  UNIFORM(count, unsigned);
  BUFFER(args, gl::DispatchIndirect*);

  void main() {
    args->x = count;
    args->y = 1;
    args->z = 1;
  }
};
using ArgWriterProgram = gl::ComputeProgram<float, ArgWriter>;

// Stamps one value per workgroup: the group index plus ten.
template<typename T>
struct GroupStamp {
  COMPUTE_SHADER(GroupStamp, T, 1, 1, 1);

  BUFFER(output, unsigned*);

  void main() {
    output[gl_GlobalInvocationID.x] = gl_WorkGroupID.x + 10u;
  }
};
using GroupStampProgram = gl::ComputeProgram<float, GroupStamp>;

void bindings() {
  gl::ComputePipeline<CopyProgram> const pipeline{CopyProgram{}};
  gl::DescriptorSet<CopyProgram> descriptors;
  unsigned a = 0, b = 0, value = 3, other = 99;
  unsigned* output = &a;
  unsigned* unused = &b;
  descriptors.set_uniform("value", &value);
  descriptors.set_buffer("output", &output);
  gl::CommandBuffer commands;
  gl::Queue queue;
  commands.bind_pipeline(pipeline);
  commands.bind_descriptor_set(descriptors);
  commands.dispatch(1);
  descriptors.set_uniform("value", &other);
  descriptors.set_buffer("output", &unused);
  value = 7;
  queue.submit(commands);
  check(a == 7 && b == 0, "descriptor address snapshot");
  output = &b;
  value = 11;
  queue.submit(commands);
  check(a == 7 && b == 11, "repeat submit reads current buffer pointer");

  commands.reset();
  commands.bind_pipeline(pipeline);
  commands.bind_descriptor_set(descriptors);
  unsigned pushed = 13;
  commands.push_constants("value", pushed);
  pushed = 42;
  commands.push_constants("value", 17u);
  commands.bind_descriptor_set(descriptors);
  commands.dispatch(1);
  queue.submit(commands);
  check(b == 17, "last push survives descriptor bind");
  b = 0;
  queue.submit(commands);
  check(b == 17, "repeat submit preserves pushed value");
  commands.bind_pipeline(pipeline);
  rejects([&] { commands.dispatch(1); });
  rejects([&] { commands.push_constants("missing", 1u); });
  rejects([&] { commands.push_constants("value", 1.0f); });
  descriptors.clear();
  descriptors.set_buffer("output", &output);
  commands.bind_descriptor_set(descriptors);
  commands.push_constants("value", 19u);
  commands.dispatch(1);
  queue.submit(commands);
  check(b == 19, "push supplies a missing descriptor uniform");
}

void arena() {
  gl::ComputePipeline<CopyProgram> const pipeline{CopyProgram{}};
  gl::DescriptorSet<CopyProgram> descriptors;
  unsigned result = 0;
  unsigned* output = &result;
  descriptors.set_buffer("output", &output);
  gl::CommandBuffer commands;
  gl::Queue queue;
  auto record = [&] {
    commands.reset();
    commands.bind_pipeline(pipeline);
    commands.bind_descriptor_set(descriptors);
    for (unsigned i = 0; i < 2000; ++i) {
      commands.push_constants("value", i);
      commands.dispatch(0);
    }
    commands.dispatch(1);
  };
  record();
  queue.submit(commands);
  check(result == 1999, "commands survive arena growth");
  auto allocations = aligned_allocations;
  for (unsigned frame = 0; frame < 4; ++frame) {
    record();
    check(aligned_allocations == allocations, "reset did not reuse all arena blocks");
    result = 0;
    queue.submit(commands);
    check(result == 1999, "re-recorded command chain");
  }

  gl::ComputePipeline<ArrayProgram> const arrays{ArrayProgram{}};
  gl::DescriptorSet<ArrayProgram> array_descriptors;
  unsigned values[2]{};
  unsigned* array_output = values;
  array_descriptors.set_buffer("output", &array_output);
  unsigned grid[2][3] = {{1, 2, 3}, {4, 5, 6}};
  Large large{};
  large.values[8191] = 123;
  auto record_arrays = [&] {
    commands.reset();
    commands.bind_pipeline(arrays);
    commands.bind_descriptor_set(array_descriptors);
    commands.push_constants("grid", grid);
    commands.push_constants("large", large);
    commands.dispatch(1);
  };
  record_arrays();
  grid[1][2] = 99;
  large.values[8191] = 99;
  queue.submit(commands);
  check(values[0] == 6 && values[1] == 123, "aligned array snapshots");
  queue.submit(commands);
  check(values[0] == 6 && values[1] == 123, "aligned snapshots survive replay");
  allocations = aligned_allocations;
  record_arrays();
  check(aligned_allocations == allocations, "oversized block was not reused");
  queue.submit(commands);
  check(values[0] == 99 && values[1] == 99, "reset replaces oversized snapshots");
}

void attachments() {
  constexpr std::size_t width = 4, height = 4;
  std::array<std::array<float, 4>, width * height> hdr{};
  unsigned char pixels[width * height][4]{};
  gl::PipelineState state{gl::Cull::None, false, false};
  gl::GraphicsPipeline<GraphicsProgram> const pipeline{
    GraphicsProgram(4, 2), state};
  gl::CommandBuffer commands;
  gl::Queue queue;
  gl::lane::vec4 color(0.25f, 0.5f, 0.75f, 1.0f);
  commands.begin_rendering(gl::ImageView::rgba32(width, height,
    reinterpret_cast<float (*)[4]>(hdr.data())));
  commands.bind_pipeline(pipeline);
  commands.push_constants("color", color);
  rejects([&] { commands.draw(0); });
  rejects([&] { pipeline.rendered_triangles(0); });
  commands.draw(2);
  commands.end_rendering();
  queue.submit(commands);
  check(pipeline.rendered_triangles(2) == 2, "fixed task triangle statistics");
  for (auto const& pixel : hdr)
    check(pixel[0] == 0.25f && pixel[2] == 0.75f, "RGBA32 attachment");

  commands.reset();
  commands.begin_rendering(gl::ImageView::bgra8(width, height, pixels));
  commands.bind_pipeline(pipeline);
  commands.push_constants("color", color);
  commands.draw_fullscreen();
  commands.end_rendering();
  queue.submit(commands);
  for (auto const& pixel : pixels)
    check(pixel[0] == 191 && pixel[1] == 128 && pixel[2] == 64
          && pixel[3] == 255, "BGRA8 attachment");
  commands.reset();
  rejects([&] { commands.draw(1); });
}

// R32_UINT through the full recording path: clear, integer fragment
// output with high-bit IDs, and the depth order. Shader-space pixel
// (x, y) with y up lives at buffer index (height - 1 - y) * width + x;
// the depth pixels use the row order without that flip.
void uint_ids() {
  constexpr std::size_t width = 4, height = 4;
  std::array<unsigned, width * height> ids{};
  std::array<float, width * height> depth{};
  gl::CommandBuffer commands;
  gl::Queue queue;

  // The clear writes color_u32 to every pixel.
  commands.begin_rendering(gl::ImageView::r32uint(width, height, ids.data()),
                           gl::DepthView{}, gl::LoadOp::Clear,
                           gl::LoadOp::Load,
                           gl::ClearValue::r32uint(0xABCD1234u));
  commands.end_rendering();
  queue.submit(commands);
  for (unsigned id : ids)
    check(id == 0xABCD1234u, "R32_UINT clear");

  // Two draws store per-lane IDs side by side: the corner triangle
  // overwrites pixels (0, 0), (1, 0) and (0, 1) — adjacent lanes of one
  // fragment call — and the rest keeps the first draw's IDs. The bases
  // carry the high bits.
  gl::PipelineState state{gl::Cull::None, false, false};
  gl::GraphicsPipeline<IdProgram> const pipeline{IdProgram(1, 1), state};
  std::fill(ids.begin(), ids.end(), 0u);
  commands.reset();
  commands.begin_rendering(gl::ImageView::r32uint(width, height, ids.data()));
  commands.bind_pipeline(pipeline);
  commands.push_constants("w", 1.0f);
  commands.push_constants("part", 0.0f);
  commands.push_constants("id", 0xDEADBEE0u);
  commands.draw(1);
  commands.push_constants("id", 0x12345670u);
  commands.push_constants("part", 1.0f);
  commands.draw(1);
  commands.end_rendering();
  queue.submit(commands);
  check(ids[12] == 0x12345670u, "corner pixel keeps the second ID");
  check(ids[13] == 0x12345671u, "adjacent lanes carry different IDs");
  check(ids[8] == 0x12345672u, "corner pixel in the second row");
  check(ids[10] == id_at(0xDEADBEE0u, 2, 1), "first ID survives outside");
  check(ids[15] == id_at(0xDEADBEE0u, 3, 0), "first ID survives in the column");

  // Depth ordering under the standard semantics: the clear writes 1.0
  // and Less passes while the window z is below the stored depth. The
  // clip z stays 1.0, so the window z is (1/w + 1)/2: w = 8 stores
  // 0.5625, w = 4 stores 0.625 and w = 16 stores 0.53125.
  gl::PipelineState depth_state{gl::Cull::None, true, true};
  gl::GraphicsPipeline<IdProgram> const depth_pipeline{
    IdProgram(1, 1), depth_state};
  std::fill(ids.begin(), ids.end(), 0u);
  std::fill(depth.begin(), depth.end(), 0.0f);
  commands.reset();
  commands.begin_rendering(gl::ImageView::r32uint(width, height, ids.data()),
                           gl::DepthView{width, height, depth.data()},
                           gl::LoadOp::Clear, gl::LoadOp::Clear,
                           gl::ClearValue{});
  commands.bind_pipeline(depth_pipeline);
  commands.push_constants("w", 4.0f);
  commands.push_constants("part", 0.0f);
  commands.push_constants("id", 0x89ABCD00u);
  commands.draw(1);
  commands.push_constants("w", 8.0f);
  commands.push_constants("part", 1.0f);
  commands.push_constants("id", 0xDEADBEE0u);
  commands.draw(1);
  commands.push_constants("w", 4.0f);
  commands.push_constants("id", 0x11111110u);
  commands.draw(1);
  commands.end_rendering();
  queue.submit(commands);
  check(ids[12] == 0xDEADBEE0u, "near corner wins over the far fill");
  check(ids[13] == 0xDEADBEE1u, "near corner writes per-lane IDs");
  check(ids[8] == 0xDEADBEE2u, "near corner covers the second row");
  check(ids[10] == id_at(0x89ABCD00u, 2, 1), "far fill survives outside");
  check(ids[15] == id_at(0x89ABCD00u, 3, 0), "far fill survives in the column");
  // The depth buffer follows the same rule. Pixel (0, 0) holds the near
  // depth 0.5625 and pixel (3, 3) the far one 0.625, exact because the
  // window z is constant across the triangle.
  check(depth[0] > 0.56f && depth[0] < 0.57f, "near depth written");
  check(depth[15] > 0.62f && depth[15] < 0.63f, "far depth kept");

  // A repeat submit replays the same pass with the same result.
  queue.submit(commands);
  check(ids[12] == 0xDEADBEE0u, "repeat submit replays the integer pass");
  check(depth[15] > 0.62f && depth[15] < 0.63f, "repeat submit keeps the depth");

  // Clear regression for the float formats: the integer clear field does
  // not change their behavior.
  std::array<float, width * height * 4> hdr{};
  std::array<unsigned char, width * height * 4> bytes{};
  gl::ClearValue clear;
  clear.color[0] = 0.25f;
  clear.color[1] = 0.5f;
  clear.color[2] = 0.75f;
  clear.color[3] = 1.0f;
  commands.reset();
  commands.begin_rendering(gl::ImageView::rgba32(width, height,
      reinterpret_cast<float (*)[4]>(hdr.data())),
    gl::DepthView{}, gl::LoadOp::Clear, gl::LoadOp::Load, clear);
  commands.end_rendering();
  commands.begin_rendering(gl::ImageView::bgra8(width, height,
      reinterpret_cast<unsigned char (*)[4]>(bytes.data())),
    gl::DepthView{}, gl::LoadOp::Clear, gl::LoadOp::Load, clear);
  commands.end_rendering();
  queue.submit(commands);
  for (std::size_t i = 0; i < hdr.size(); i += 4)
    check(hdr[i] == 0.25f && hdr[i + 1] == 0.5f && hdr[i + 2] == 0.75f
          && hdr[i + 3] == 1.0f, "RGBA32 clear regression");
  for (std::size_t i = 0; i < bytes.size(); i += 4)
    check(bytes[i] == 191 && bytes[i + 1] == 128 && bytes[i + 2] == 64
          && bytes[i + 3] == 255, "BGRA8 clear regression");
}

// One recording switches color formats between passes and is submitted
// twice. Each pass must write only its own target: a target kept from the
// previous pass would corrupt the values checked here.
void uint_formats() {
  constexpr std::size_t width = 4, height = 4;
  std::array<unsigned, width * height> ids{};
  std::array<float, width * height * 4> hdr{};
  unsigned char bytes[width * height][4]{};
  gl::CommandBuffer commands;
  gl::Queue queue;
  gl::PipelineState state{gl::Cull::None, false, false};
  gl::GraphicsPipeline<IdProgram> const id_pipeline{IdProgram(1, 1), state};
  gl::GraphicsPipeline<GraphicsProgram> const float_pipeline{
    GraphicsProgram(4, 2), state};

  // An R32_UINT draw followed by a BGRA8 draw, one recording.
  std::fill(ids.begin(), ids.end(), 0xFFFFFFFFu);
  for (auto& pixel : bytes) {
    pixel[0] = pixel[1] = pixel[2] = pixel[3] = 0xAA;
  }
  commands.reset();
  commands.begin_rendering(gl::ImageView::r32uint(width, height, ids.data()));
  commands.bind_pipeline(id_pipeline);
  commands.push_constants("w", 1.0f);
  commands.push_constants("part", 0.0f);
  commands.push_constants("id", 0xFEED0000u);
  commands.draw(1);
  commands.end_rendering();
  commands.begin_rendering(gl::ImageView::bgra8(width, height, bytes));
  commands.bind_pipeline(float_pipeline);
  commands.push_constants("color", gl::lane::vec4(1.0f, 0.0f, 0.0f, 1.0f));
  commands.draw_fullscreen();
  commands.end_rendering();
  queue.submit(commands);
  queue.submit(commands);
  for (std::size_t y = 0; y < 2; ++y)
    for (std::size_t x = 0; x < width; ++x)
      check(ids[(height - 1 - y) * width + x]
              == id_at(0xFEED0000u, int(x), int(y)),
            "R32_UINT then BGRA8 keeps each target");
  for (auto const& pixel : bytes)
    check(pixel[0] == 0 && pixel[1] == 0 && pixel[2] == 255
          && pixel[3] == 255, "BGRA8 pass writes its bytes");

  // An RGBA32 draw followed by an R32_UINT draw.
  std::fill(hdr.begin(), hdr.end(), 0.0f);
  std::fill(ids.begin(), ids.end(), 0xFFFFFFFFu);
  gl::lane::vec4 color(0.25f, 0.5f, 0.75f, 1.0f);
  commands.reset();
  commands.begin_rendering(gl::ImageView::rgba32(width, height,
      reinterpret_cast<float (*)[4]>(hdr.data())));
  commands.bind_pipeline(float_pipeline);
  commands.push_constants("color", color);
  commands.draw_fullscreen();
  commands.end_rendering();
  commands.begin_rendering(gl::ImageView::r32uint(width, height, ids.data()));
  commands.bind_pipeline(id_pipeline);
  commands.push_constants("w", 1.0f);
  commands.push_constants("part", 0.0f);
  commands.push_constants("id", 0xCAFE0000u);
  commands.draw(1);
  commands.end_rendering();
  queue.submit(commands);
  for (std::size_t i = 0; i < hdr.size(); i += 4)
    check(hdr[i] == 0.25f && hdr[i + 1] == 0.5f && hdr[i + 2] == 0.75f
          && hdr[i + 3] == 1.0f, "RGBA32 pass writes its pixels");
  for (std::size_t y = 0; y < 2; ++y)
    for (std::size_t x = 0; x < width; ++x)
      check(ids[(height - 1 - y) * width + x]
              == id_at(0xCAFE0000u, int(x), int(y)),
            "RGBA32 then R32_UINT keeps each target");
}

// Wrong format combinations must be rejected with a clear error instead
// of writing a wrong result silently.
void uint_rejections() {
  constexpr std::size_t width = 4, height = 4;
  std::array<unsigned, width * height> ids{};
  unsigned char pixels[width * height][4]{};
  gl::CommandBuffer commands;
  gl::Queue queue;

  // Blending combines floats in [0, 1] and has no integer definition, so
  // an enabled blend state on an R32_UINT target is rejected before the
  // draw runs; neither the color nor the depth target is written.
  gl::PipelineState blend{gl::Cull::None, true, true};
  blend.blend.enable = true;
  gl::GraphicsPipeline<IdProgram> const blend_pipeline{IdProgram(1, 1), blend};
  std::array<float, width * height> depth{};
  depth.fill(0.75f);
  commands.begin_rendering(gl::ImageView::r32uint(width, height, ids.data()),
                           gl::DepthView{width, height, depth.data()});
  commands.bind_pipeline(blend_pipeline);
  commands.push_constants("w", 1.0f);
  commands.push_constants("part", 0.0f);
  commands.push_constants("id", 1u);
  commands.draw(1);
  commands.end_rendering();
  bool rejected = false;
  try {
    queue.submit(commands);
  } catch (std::runtime_error const&) {
    rejected = true;
  }
  check(rejected, "blending on R32_UINT must be rejected");
  for (unsigned id : ids)
    check(id == 0u, "a rejected draw must not write the color target");
  for (float d : depth)
    check(d == 0.75f, "a rejected draw must not write depth");
  commands.reset();

  // An integer output program on a float target is rejected.
  gl::PipelineState state{gl::Cull::None, false, false};
  gl::GraphicsPipeline<IdProgram> const int_pipeline{IdProgram(1, 1), state};
  commands.begin_rendering(gl::ImageView::bgra8(width, height, pixels));
  commands.bind_pipeline(int_pipeline);
  commands.push_constants("w", 1.0f);
  commands.push_constants("part", 0.0f);
  commands.push_constants("id", 1u);
  commands.draw(1);
  commands.end_rendering();
  rejected = false;
  try {
    queue.submit(commands);
  } catch (std::runtime_error const&) {
    rejected = true;
  }
  check(rejected, "gl_FragUint output on a float target must be rejected");
  for (auto const& pixel : pixels)
    check(pixel[0] == 0 && pixel[3] == 0, "a rejected draw must not write BGRA8");
  commands.reset();

  // An R32_UINT target with a float-only fragment shader is rejected.
  gl::GraphicsPipeline<GraphicsProgram> const float_pipeline{
    GraphicsProgram(1, 1), state};
  commands.begin_rendering(gl::ImageView::r32uint(width, height, ids.data()));
  commands.bind_pipeline(float_pipeline);
  commands.push_constants("color", gl::lane::vec4(1.0f, 1.0f, 1.0f, 1.0f));
  commands.draw(1);
  commands.end_rendering();
  rejected = false;
  try {
    queue.submit(commands);
  } catch (std::runtime_error const&) {
    rejected = true;
  }
  check(rejected, "an R32_UINT target requires gl_FragUint output");
}

void indirect() {
  unsigned first[8]{}, second[8]{};
  unsigned* output = first;
  unsigned char pixel[1][4]{};
  gl::PipelineState state{gl::Cull::None, false, false};
  gl::GraphicsPipeline<IndirectProgram> const pipeline{IndirectProgram(4, 4), state};
  gl::DescriptorSet<IndirectProgram> descriptors;
  descriptors.set_uniform("output", &output);
  gl::MeshTasksIndirect records[] = {{1, 0}, {2, 3}};
  gl::CommandBuffer commands;
  gl::Queue queue;
  commands.begin_rendering(gl::ImageView::bgra8(1, 1, pixel));
  commands.bind_pipeline(pipeline);
  commands.bind_descriptor_set(descriptors);
  commands.push_constants("color", gl::lane::vec4(1.0f, 1.0f, 1.0f, 1.0f));
  rejects([&] { commands.draw_indirect(nullptr, 1); });
  commands.draw_indirect(nullptr, 0);
  commands.draw_indirect(records, 2);
  commands.end_rendering();
  records[0] = {2, 1};
  records[1] = {1, 5};
  output = second;
  queue.submit(commands);
  check(second[1] == 1 && second[2] == 2 && second[5] == 101,
        "indirect records and pointer uniforms are read at submit");
  for (unsigned value : first)
    check(value == 0, "pointer uniform retained an old pointee");
  std::fill(std::begin(second), std::end(second), 0u);
  records[0].task_count = 0;
  records[1] = {2, 4};
  queue.submit(commands);
  check(second[1] == 0 && second[2] == 0 && second[4] == 101 && second[5] == 102,
        "indirect replay reads updated records");
}

// A 2D workgroup of 8x8 invocations through the full command path. Every
// record is checked, so the output distinguishes each invocation.
void local_size_2d() {
  constexpr unsigned groups_x = 2, groups_y = 3;
  std::array<GridId, groups_x * groups_y * 64> ids{};
  GridId* ids_ptr = ids.data();

  gl::ComputePipeline<Grid2DProgram> pipeline{Grid2DProgram{}};
  gl::DescriptorSet<Grid2DProgram> descriptors;
  descriptors.set_buffer("ids", &ids_ptr);

  gl::CommandBuffer commands;
  gl::Queue queue;
  commands.bind_pipeline(pipeline);
  commands.bind_descriptor_set(descriptors);
  commands.dispatch(groups_x, groups_y);
  queue.submit(commands);

  for (unsigned gy = 0; gy < groups_y; ++gy)
    for (unsigned gx = 0; gx < groups_x; ++gx)
      for (unsigned i = 0; i < 64; ++i) {
        GridId const& id = ids[(gy * groups_x + gx) * 64 + i];
        unsigned lx = i % 8, ly = i / 8;
        unsigned j = (i + 1) % 64;
        check(id.lid[0] == lx && id.lid[1] == ly && id.lid[2] == 0,
              "2D local invocation ID");
        check(id.index == i, "2D local invocation index");
        check(id.gid[0] == gx * 8 + lx && id.gid[1] == gy * 8 + ly
              && id.gid[2] == 0, "2D global invocation ID");
        check(id.wgid[0] == gx && id.wgid[1] == gy && id.wgid[2] == 0,
              "2D workgroup ID");
        check(id.num_wg[0] == groups_x && id.num_wg[1] == groups_y
              && id.num_wg[2] == 1, "2D num workgroups");
        check(id.wgs[0] == 8 && id.wgs[1] == 8 && id.wgs[2] == 1,
              "2D workgroup size");
        check(id.tile_next == (gx * 8 + j % 8) + 1000u * (gy * 8 + j / 8),
              "2D barrier covers all 64 invocations");
      }
}

// A 3D workgroup of 2x3x4 invocations. The z dimension and the global
// linear mapping (workGroupID * workGroupSize + localInvocationID) are
// checked for every invocation.
void local_size_3d() {
  constexpr unsigned groups_x = 2, groups_y = 2, groups_z = 2;
  std::array<GridId, groups_x * groups_y * groups_z * 24> ids{};
  GridId* ids_ptr = ids.data();

  gl::ComputePipeline<Grid3DProgram> pipeline{Grid3DProgram{}};
  gl::DescriptorSet<Grid3DProgram> descriptors;
  descriptors.set_buffer("ids", &ids_ptr);

  gl::CommandBuffer commands;
  gl::Queue queue;
  commands.bind_pipeline(pipeline);
  commands.bind_descriptor_set(descriptors);
  commands.dispatch(groups_x, groups_y, groups_z);
  queue.submit(commands);

  for (unsigned gz = 0; gz < groups_z; ++gz)
    for (unsigned gy = 0; gy < groups_y; ++gy)
      for (unsigned gx = 0; gx < groups_x; ++gx)
        for (unsigned i = 0; i < 24; ++i) {
          GridId const& id
            = ids[((gz * groups_y + gy) * groups_x + gx) * 24 + i];
          unsigned lx = i % 2, ly = (i / 2) % 3, lz = i / 6;
          check(id.lid[0] == lx && id.lid[1] == ly && id.lid[2] == lz,
                "3D local invocation ID");
          check(id.index == i, "3D x-first linear index");
          check(id.gid[0] == gx * 2 + lx && id.gid[1] == gy * 3 + ly
                && id.gid[2] == gz * 4 + lz, "3D global mapping");
          check(id.wgid[0] == gx && id.wgid[1] == gy && id.wgid[2] == gz,
                "3D workgroup ID");
          check(id.num_wg[0] == groups_x && id.num_wg[1] == groups_y
                && id.num_wg[2] == groups_z, "3D num workgroups");
          check(id.wgs[0] == 2 && id.wgs[1] == 3 && id.wgs[2] == 4,
                "3D workgroup size");
        }
}

// dispatch_indirect reads the record at submit, so a compute command
// earlier in the same recording can write it. Repeated submits re-read
// the current values; zero counts are the no-op of dispatch and an
// overflowing group product throws.
void dispatch_indirect_check() {
  gl::DispatchIndirect args{};
  gl::DispatchIndirect* args_ptr = &args;
  std::array<unsigned, 8> output{};
  unsigned* output_ptr = output.data();
  unsigned count = 3;

  gl::ComputePipeline<ArgWriterProgram> writer{ArgWriterProgram{}};
  gl::DescriptorSet<ArgWriterProgram> writer_descriptors;
  writer_descriptors.set_uniform("count", &count);
  writer_descriptors.set_buffer("args", &args_ptr);

  gl::ComputePipeline<GroupStampProgram> stamp{GroupStampProgram{}};
  gl::DescriptorSet<GroupStampProgram> stamp_descriptors;
  stamp_descriptors.set_buffer("output", &output_ptr);

  gl::CommandBuffer commands;
  gl::Queue queue;

  // One recording: compute writes the record, then dispatch_indirect
  // reads it. The recorded {0, 0, 0} would dispatch nothing.
  commands.bind_pipeline(writer);
  commands.bind_descriptor_set(writer_descriptors);
  commands.dispatch(1);
  commands.bind_pipeline(stamp);
  commands.bind_descriptor_set(stamp_descriptors);
  rejects([&] { commands.dispatch_indirect(nullptr); });
  commands.dispatch_indirect(&args);
  queue.submit(commands);

  check(args.x == 3 && args.y == 1 && args.z == 1,
        "compute wrote the indirect record");
  for (unsigned i = 0; i < 3; ++i)
    check(output[i] == i + 10u, "indirect dispatch read the recorded values");
  check(output[3] == 0, "groups beyond the record stay untouched");

  // The same recording submits again with changed counts: the result
  // follows the record, not the recording.
  commands.reset();
  commands.bind_pipeline(stamp);
  commands.bind_descriptor_set(stamp_descriptors);
  commands.dispatch_indirect(&args);

  args = gl::DispatchIndirect{2, 1, 1};
  std::fill(output.begin(), output.end(), 0u);
  queue.submit(commands);
  check(output[0] == 10 && output[1] == 11 && output[2] == 0,
        "a changed record changes the dispatch");

  args = gl::DispatchIndirect{0, 1, 1};
  std::fill(output.begin(), output.end(), 7u);
  queue.submit(commands);
  for (unsigned value : output)
    check(value == 7u, "zero counts dispatch nothing");

  // An overflowing group product throws instead of wrapping.
  args = gl::DispatchIndirect{1u << 22, 1u << 22, 1u << 22};
  bool rejected = false;
  try {
    queue.submit(commands);
  } catch (std::runtime_error const&) {
    rejected = true;
  }
  check(rejected, "an overflowing group product is rejected");
  for (unsigned value : output)
    check(value == 7u, "a rejected dispatch writes nothing");

  // Direct dispatch rejects the same overflow.
  commands.reset();
  commands.bind_pipeline(stamp);
  commands.bind_descriptor_set(stamp_descriptors);
  commands.dispatch(1u << 22, 1u << 22, 1u << 22);
  rejected = false;
  try {
    queue.submit(commands);
  } catch (std::runtime_error const&) {
    rejected = true;
  }
  check(rejected, "direct dispatch overflow is rejected");

  // The error semantics of dispatch hold for the indirect form.
  commands.reset();
  gl::PipelineState state{gl::Cull::None, false, false};
  gl::GraphicsPipeline<GraphicsProgram> const graphics{GraphicsProgram(1, 1), state};
  unsigned char pixel[1][4]{};
  commands.begin_rendering(gl::ImageView::bgra8(1, 1, pixel));
  commands.bind_pipeline(stamp);
  rejects([&] { commands.dispatch_indirect(&args); });
  commands.end_rendering();
  commands.bind_pipeline(graphics);
  rejects([&] { commands.dispatch_indirect(&args); });
}

// T1: one dispatch writes the pattern, another reads it back in the same
// recording. Both see the caller-owned storage; no pixels are copied.
void image_float() {
  float level0[64 * 64]{};
  float readback[64 * 64]{};
  void *levels[] = {level0};
  gl::Image2D image = gl::Image2D::create(gl::ImageFormat::R32_SFLOAT,
                                          64, 64, 1, levels);
  gl::Image2D *image_ptr = &image;

  gl::ComputePipeline<PatternWriteProgram> writer{PatternWriteProgram{}};
  gl::DescriptorSet<PatternWriteProgram> writer_set;
  writer_set.set_image("view", &image_ptr);

  gl::ComputePipeline<PatternReadProgram> reader{PatternReadProgram{}};
  gl::DescriptorSet<PatternReadProgram> reader_set;
  float *output = readback;
  reader_set.set_image("view", &image_ptr);
  reader_set.set_buffer("output", &output);

  gl::CommandBuffer commands;
  gl::Queue queue;
  commands.bind_pipeline(writer);
  commands.bind_descriptor_set(writer_set);
  commands.dispatch(8, 8);
  commands.bind_pipeline(reader);
  commands.bind_descriptor_set(reader_set);
  commands.dispatch(8, 8);
  queue.submit(commands);

  for (unsigned y = 0; y < 64; ++y)
    for (unsigned x = 0; x < 64; ++x) {
      float expected = 1000.0f + float(x) + 7.0f * float(y);
      check(level0[y * 64 + x] == expected, "image store writes the texel");
      check(readback[y * 64 + x] == expected, "image load reads the texel");
    }

  // A repeat submit replays both dispatches on the same storage.
  std::fill_n(readback, 64 * 64, 0.0f);
  queue.submit(commands);
  for (unsigned y = 0; y < 64; ++y)
    for (unsigned x = 0; x < 64; ++x)
      check(readback[y * 64 + x]
              == 1000.0f + float(x) + 7.0f * float(y),
            "repeat submit replays the image pass");
}

// T2: a 64x64 image with a real 3-level chain. Every level is a separate
// caller-owned array; the write fills all three, the max reduce proves
// each level holds its own data.
void image_mip() {
  float level0[64 * 64]{};
  float level1[32 * 32]{};
  float level2[16 * 16]{};
  void *levels[] = {level0, level1, level2};
  gl::Image2D image = gl::Image2D::create(gl::ImageFormat::R32_SFLOAT,
                                          64, 64, 3, levels);
  gl::Image2D *image_ptr = &image;

  gl::ComputePipeline<MipWriteProgram> writer{MipWriteProgram{}};
  gl::DescriptorSet<MipWriteProgram> writer_set;
  writer_set.set_image("view", &image_ptr);

  float peaks[3] = {-1.0f, -1.0f, -1.0f};
  float *peaks_ptr = peaks;
  gl::ComputePipeline<MipMaxProgram> max_program{MipMaxProgram{}};
  gl::DescriptorSet<MipMaxProgram> max_set;
  max_set.set_image("view", &image_ptr);
  max_set.set_buffer("peaks", &peaks_ptr);

  gl::CommandBuffer commands;
  gl::Queue queue;
  commands.bind_pipeline(writer);
  commands.bind_descriptor_set(writer_set);
  commands.dispatch(8, 8);
  commands.bind_pipeline(max_program);
  commands.bind_descriptor_set(max_set);
  commands.dispatch(8, 8);
  queue.submit(commands);

  // Level dimensions: 64, 32 and 16. Each texel is distinguishable.
  for (unsigned level = 0; level < 3; ++level) {
    unsigned dim = 64u >> level;
    for (unsigned y = 0; y < dim; ++y)
      for (unsigned x = 0; x < dim; ++x) {
        float expected
          = 10000.0f * float(level) + float(x) + 7.0f * float(y);
        float *base = level == 0 ? level0 : level == 1 ? level1 : level2;
        check(base[y * dim + x] == expected, "mip level holds its texel");
      }
    float expected_peak
      = 10000.0f * float(level) + float(dim - 1) + 7.0f * float(dim - 1);
    check(peaks[level] == expected_peak, "max reduce reads the level");
  }
}

// T3: the R32_UINT image round trip. 0x80000000 | index must arrive
// bit-exact: no float conversion, no sign loss.
void image_uint() {
  unsigned level0[64 * 64]{};
  unsigned readback[64 * 64]{};
  void *levels[] = {level0};
  gl::Image2D image = gl::Image2D::create(gl::ImageFormat::R32_UINT,
                                          64, 64, 1, levels);
  gl::Image2D *image_ptr = &image;

  gl::ComputePipeline<UintWriteProgram> writer{UintWriteProgram{}};
  gl::DescriptorSet<UintWriteProgram> writer_set;
  writer_set.set_image("view", &image_ptr);

  gl::ComputePipeline<UintReadProgram> reader{UintReadProgram{}};
  gl::DescriptorSet<UintReadProgram> reader_set;
  unsigned *output = readback;
  reader_set.set_image("view", &image_ptr);
  reader_set.set_buffer("output", &output);

  gl::CommandBuffer commands;
  gl::Queue queue;
  commands.bind_pipeline(writer);
  commands.bind_descriptor_set(writer_set);
  commands.dispatch(8, 8);
  commands.bind_pipeline(reader);
  commands.bind_descriptor_set(reader_set);
  commands.dispatch(8, 8);
  queue.submit(commands);

  for (unsigned i = 0; i < 64 * 64; ++i) {
    unsigned expected = 0x80000000u | i;
    check(level0[i] == expected, "uint image store is bit-exact");
    check(readback[i] == expected, "uint image load is bit-exact");
  }
}

void image_rgba8() {
  unsigned char level0[64 * 64 * 4]{};
  float readback[64 * 64 * 4]{};
  void *levels[] = {level0};
  gl::Image2D image = gl::Image2D::create(gl::ImageFormat::RGBA8_UNORM,
                                          64, 64, 1, levels);
  gl::Image2D *image_ptr = &image;

  gl::ComputePipeline<RgbaWriteProgram> writer{RgbaWriteProgram{}};
  gl::DescriptorSet<RgbaWriteProgram> writer_set;
  writer_set.set_image("view", &image_ptr);

  gl::ComputePipeline<RgbaReadProgram> reader{RgbaReadProgram{}};
  gl::DescriptorSet<RgbaReadProgram> reader_set;
  float *output = readback;
  reader_set.set_image("view", &image_ptr);
  reader_set.set_buffer("output", &output);

  gl::CommandBuffer commands;
  gl::Queue queue;
  commands.bind_pipeline(writer);
  commands.bind_descriptor_set(writer_set);
  commands.dispatch(8, 8);
  commands.bind_pipeline(reader);
  commands.bind_descriptor_set(reader_set);
  commands.dispatch(8, 8);
  queue.submit(commands);

  for (unsigned y = 0; y < 64; ++y)
    for (unsigned x = 0; x < 64; ++x) {
      unsigned char const *texel = level0 + (y * 64 + x) * 4;
      float const *back = readback + (y * 64 + x) * 4;
      unsigned r = x == 0 ? 0u : x == 1 ? 26u : x == 2 ? 255u : x;
      check(texel[0] == r, "rgba8 store quantizes R");
      check(texel[1] == y, "rgba8 store quantizes G");
      check(texel[2] == 128, "rgba8 store quantizes B");
      check(texel[3] == 255, "rgba8 store quantizes A");
      check(back[0] == float(r) / 255.0f, "rgba8 load returns R");
      check(back[1] == float(y) / 255.0f, "rgba8 load returns G");
      check(back[2] == 128.0f / 255.0f, "rgba8 load returns B");
      check(back[3] == 1.0f, "rgba8 load returns A");
    }

  float flevel[64 * 64]{};
  void *flevels[] = {flevel};
  gl::Image2D float_image = gl::Image2D::create(
    gl::ImageFormat::R32_SFLOAT, 64, 64, 1, flevels);
  float dlevel[64 * 64]{};
  void *dlevels[] = {dlevel};
  gl::Image2D depth_image = gl::Image2D::create(
    gl::ImageFormat::D32_SFLOAT, 64, 64, 1, dlevels);

  rejects([&] { gl::imageStore(image, 0, 0, 0, 1.0f); });
  rejects([&] { gl::imageLoad<float>(image, 0, 0, 0); });
  rejects([&] { gl::imageStore(image, 0, 0, 0, 1u); });
  rejects([&] { gl::imageLoad<unsigned>(image, 0, 0, 0); });
  rejects([&] { gl::imageStore(float_image, 0, 0, 0,
                               gl::vec<4,float>(0.0f, 0.0f, 0.0f, 1.0f)); });
  rejects([&] { gl::imageLoad<gl::vec<4,float>>(float_image, 0, 0, 0); });
  rejects([&] { gl::imageStore(depth_image, 0, 0, 0,
                               gl::vec<4,float>(0.0f, 0.0f, 0.0f, 1.0f)); });
  rejects([&] { gl::imageLoad<gl::vec<4,float>>(depth_image, 0, 0, 0); });
  rejects([&] { gl::imageLoad<gl::vec<4,float>>(image, 0, 64, 0); });
  rejects([&] { gl::imageStore(image, 0, 0, 64,
                               gl::vec<4,float>(0.0f, 0.0f, 0.0f, 1.0f)); });
  rejects([&] { gl::imageLoad<gl::vec<4,float>>(image, 1, 0, 0); });
  rejects([&] { gl::imageStore(image, 1, 0, 0,
                               gl::vec<4,float>(0.0f, 0.0f, 0.0f, 1.0f)); });

  unsigned kept[4] = {0x12345678u, 0x87654321u, 0xABCDEF01u, 0x10203040u};
  void *uint_levels[] = {kept};
  gl::Image2D uint_image = gl::Image2D::create(
    gl::ImageFormat::R32_UINT, 1, 1, 1, uint_levels);
  rejects([&] { gl::imageLoad<gl::vec<4,float>>(uint_image, 0, 0, 0); });
  rejects([&] { gl::imageStore(uint_image, 0, 0, 0,
                               gl::vec<4,float>(0.0f, 0.0f, 0.0f, 1.0f)); });
  check(kept[0] == 0x12345678u, "the rejected vec4 accesses keep R32_UINT");
  check(kept[1] == 0x87654321u, "the rejected vec4 accesses keep R32_UINT");
  check(kept[2] == 0xABCDEF01u, "the rejected vec4 accesses keep R32_UINT");
  check(kept[3] == 0x10203040u, "the rejected vec4 accesses keep R32_UINT");
}

void image_rgba8_sampling() {
  std::array<unsigned char, 64 * 64 * 4> src{};
  std::array<unsigned char, 64 * 64 * 4> dst{};
  std::array<float, 64 * 64 * 4> output{};
  void *src_levels[] = {src.data()};
  void *dst_levels[] = {dst.data()};
  gl::Image2D src_image = gl::Image2D::create(gl::ImageFormat::RGBA8_UNORM,
                                              64, 64, 1, src_levels);
  gl::Image2D dst_image = gl::Image2D::create(gl::ImageFormat::RGBA8_UNORM,
                                              64, 64, 1, dst_levels);
  gl::Image2D *src_ptr = &src_image;
  gl::Image2D *dst_ptr = &dst_image;

  gl::ComputePipeline<RgbaWriteProgram> writer{RgbaWriteProgram{}};
  gl::DescriptorSet<RgbaWriteProgram> writer_set;
  writer_set.set_image("view", &src_ptr);

  gl::ComputePipeline<RgbaSwizzleProgram> swizzle{RgbaSwizzleProgram{}};
  gl::DescriptorSet<RgbaSwizzleProgram> swizzle_set;
  swizzle_set.set_image("source", &src_ptr);
  swizzle_set.set_image("destination", &dst_ptr);

  gl::Texture2D sampled(dst.data(), 64, 64, gl::TextureFormat::RGBA8);
  gl::GraphicsPipeline<RgbaSampleProgram> const pipeline{
    RgbaSampleProgram(1, 1), gl::PipelineState{gl::Cull::None, false, false}};
  gl::DescriptorSet<RgbaSampleProgram> descriptors;
  descriptors.set_uniform("sampled", &sampled);

  gl::CommandBuffer commands;
  gl::Queue queue;
  commands.bind_pipeline(writer);
  commands.bind_descriptor_set(writer_set);
  commands.dispatch(8, 8);
  commands.bind_pipeline(swizzle);
  commands.bind_descriptor_set(swizzle_set);
  commands.dispatch(8, 8);
  commands.begin_rendering(
    gl::ImageView::rgba32(64, 64,
      reinterpret_cast<float (*)[4]>(output.data())));
  commands.bind_pipeline(pipeline);
  commands.bind_descriptor_set(descriptors);
  commands.draw(1);
  commands.end_rendering();
  queue.submit(commands);
  auto verify_pixels = [&] {
    for (unsigned y = 0; y < 64; ++y)
      for (unsigned x = 0; x < 64; ++x) {
        unsigned const index = y * 64 + x;
        unsigned r = x == 0 ? 0u : x == 1 ? 26u : x == 2 ? 255u : x;
        unsigned char const *s = src.data() + index * 4;
        unsigned char const *d = dst.data() + index * 4;
        check(s[0] == r, "sampling src R");
        check(s[1] == y, "sampling src G");
        check(s[2] == 128, "sampling src B");
        check(s[3] == 255, "sampling src A");
        check(d[0] == 128, "sampling dst R");
        check(d[1] == r, "sampling dst G");
        check(d[2] == 255, "sampling dst B");
        check(d[3] == y, "sampling dst A");
      }
  };
  auto verify_output = [&] {
    for (unsigned y = 0; y < 64; ++y)
      for (unsigned x = 0; x < 64; ++x) {
        unsigned const index = y * 64 + x;
        unsigned r = x == 0 ? 0u : x == 1 ? 26u : x == 2 ? 255u : x;
        float const *o = output.data() + index * 4;
        check(std::abs(o[0] - 128.0f / 255.0f) <= 1e-6f, "sampling out R");
        check(std::abs(o[1] - float(r) / 255.0f) <= 1e-6f, "sampling out G");
        check(std::abs(o[2] - 1.0f) <= 1e-6f, "sampling out B");
        check(std::abs(o[3] - float(y) / 255.0f) <= 1e-6f, "sampling out A");
      }
  };
  verify_pixels();
  verify_output();
  queue.submit(commands);
  verify_pixels();
  verify_output();

  gl::lane::vec4 center = gl::lane::texture_gl(
    sampled, gl::lane::vec2(1.0f / 64, 1.0f - 1.0f / 64));
  float cr[gl::lane::width]{};
  float cg[gl::lane::width]{};
  float cb[gl::lane::width]{};
  float ca[gl::lane::width]{};
  center.x.store(cr);
  center.y.store(cg);
  center.z.store(cb);
  center.w.store(ca);
  for (unsigned i = 0; i < gl::lane::width; ++i) {
    check(std::abs(cr[i] - 128.0f / 255.0f) <= 1e-6f, "bilinear center R");
    check(std::abs(cg[i] - 13.0f / 255.0f) <= 1e-6f, "bilinear center G");
    check(std::abs(cb[i] - 1.0f) <= 1e-6f, "bilinear center B");
    check(std::abs(ca[i] - 0.5f / 255.0f) <= 1e-6f, "bilinear center A");
  }
}

// T4 and the render-to-compute path: graphics writes an R32_UINT color
// image and a depth image, compute reads both back in the same recording.
void image_render_compute() {
  constexpr unsigned dim = 64;
  std::array<unsigned, dim * dim> ids{};
  std::array<float, dim * dim> depth{};
  void *u_levels[] = {ids.data()};
  void *d_levels[] = {depth.data()};
  gl::Image2D uint_image = gl::Image2D::create(
    gl::ImageFormat::R32_UINT, dim, dim, 1, u_levels);
  gl::Image2D depth_image = gl::Image2D::create(
    gl::ImageFormat::D32_SFLOAT, dim, dim, 1, d_levels);
  gl::Image2D *uint_ptr = &uint_image;
  gl::Image2D *depth_ptr = &depth_image;

  std::array<unsigned, dim * dim> id_readback{};
  std::array<float, dim * dim> depth_readback{};
  unsigned *id_out = id_readback.data();
  float *depth_out = depth_readback.data();

  gl::ComputePipeline<UintReadProgram> id_reader{UintReadProgram{}};
  gl::DescriptorSet<UintReadProgram> id_reader_set;
  id_reader_set.set_image("view", &uint_ptr);
  id_reader_set.set_buffer("output", &id_out);

  gl::ComputePipeline<DepthReadProgram> depth_reader{DepthReadProgram{}};
  gl::DescriptorSet<DepthReadProgram> depth_reader_set;
  depth_reader_set.set_image("view", &depth_ptr);
  depth_reader_set.set_buffer("output", &depth_out);

  gl::PipelineState state{gl::Cull::None, true, true};
  gl::GraphicsPipeline<IdProgram> const pipeline{IdProgram(1, 1), state};

  gl::CommandBuffer commands;
  gl::Queue queue;
  commands.begin_rendering(
    gl::ImageView::r32uint(dim, dim, ids.data()),
    gl::DepthView{dim, dim, depth.data()},
    gl::LoadOp::Clear, gl::LoadOp::Clear,
    gl::ClearValue::r32uint(0x5A5A5A5Au));
  commands.bind_pipeline(pipeline);
  commands.push_constants("w", 8.0f);
  commands.push_constants("part", 0.0f);
  commands.push_constants("id", 0xF0000000u);
  commands.draw(1);
  commands.push_constants("w", 16.0f);
  commands.push_constants("part", 1.0f);
  commands.push_constants("id", 0xE0000000u);
  commands.draw(1);
  commands.end_rendering();

  commands.bind_pipeline(id_reader);
  commands.bind_descriptor_set(id_reader_set);
  commands.dispatch(8, 8);
  commands.bind_pipeline(depth_reader);
  commands.bind_descriptor_set(depth_reader_set);
  commands.dispatch(8, 8);
  queue.submit(commands);

  // Row order: color index = y*width + x with y up; depth uses the
  // raster row. The corner triangle covers shader rows y < 16.
  for (unsigned y = 0; y < dim; ++y)
    for (unsigned x = 0; x < dim; ++x) {
      unsigned lane_id = unsigned(x & 1)
                       + 2u * unsigned((y % (gl::lane::width / 2)));
      // The corner triangle spans (0,0)-(48,0)-(0,48): pixel centers
      // with x + y < 47 take the nearer depth 0.53125, the rest keep
      // the fill 0.5625. Centers exactly on the hypotenuse (x + y == 47)
      // fall to the uncovered side under the top-left fill rule.
      bool near = int(x) + int(y) < 47;
      unsigned expected = near ? 0xE0000000u + lane_id
                               : 0xF0000000u + lane_id;
      check(ids[(dim - 1 - y) * dim + x] == expected,
            "graphics wrote the uint image");
      check(id_readback[(dim - 1 - y) * dim + x] == expected,
            "compute read the uint image back");
      float want = near ? 0.53125f : 0.5625f;
      check(depth[y * dim + x] > want - 0.001f
              && depth[y * dim + x] < want + 0.001f,
            "graphics wrote the depth attachment");
      check(depth_readback[y * dim + x] > want - 0.001f
              && depth_readback[y * dim + x] < want + 0.001f,
            "compute read the depth image back");
    }
}

// T5: the eight compare ops. The stored depth is 0.5 and the fragment
// window z is 0.25, so the ops below the fragment pass and the rest do
// not. Each case runs in its own pass on a fresh target.
void depth_compare_matrix() {
  constexpr unsigned dim = 8;
  struct Case { gl::DepthCompare op; bool pass; };
  Case cases[] = {
    {gl::DepthCompare::Never, false},
    {gl::DepthCompare::Less, true},
    {gl::DepthCompare::Equal, false},
    {gl::DepthCompare::LessEqual, true},
    {gl::DepthCompare::Greater, false},
    {gl::DepthCompare::GreaterEqual, false},
    {gl::DepthCompare::NotEqual, true},
    {gl::DepthCompare::Always, true},
  };

  gl::CommandBuffer commands;
  gl::Queue queue;

  for (Case const& c : cases) {
    std::array<float, dim * dim * 4> color{};
    std::array<float, dim * dim> depth{};
    depth.fill(0.5f);
    gl::PipelineState state{gl::Cull::None, true, true};
    state.depth_compare = c.op;
    gl::GraphicsPipeline<FlatProgram> const pipeline{FlatProgram(1, 1), state};

    commands.reset();
    commands.begin_rendering(
      gl::ImageView::rgba32(dim, dim,
        reinterpret_cast<float (*)[4]>(color.data())),
      gl::DepthView{dim, dim, depth.data()},
      gl::LoadOp::Clear, gl::LoadOp::Load);
    commands.bind_pipeline(pipeline);
    commands.draw(1);
    commands.end_rendering();
    queue.submit(commands);

    // A passing op stores the fragment z in every covered pixel; a
    // rejecting op leaves the 0.5 fill. The triangle covers the whole
    // 8x8 target in window space.
    for (float v : depth)
      check(c.pass ? (v > 0.24f && v < 0.26f) : v == 0.5f,
            "depth compare op");
    for (std::size_t i = 0; i < color.size(); i += 4)
      check(c.pass ? color[i] != 0.0f : color[i] == 0.0f,
            "color follows the depth result");
  }
}

// T5: the two enable flags are independent. A disabled test passes every
// fragment; a disabled write keeps the stored depth. Always is a
// comparison that passes, not a replacement for the enable flag.
void depth_enable_flags() {
  constexpr unsigned dim = 8;
  gl::CommandBuffer commands;
  gl::Queue queue;

  auto run = [&](bool test, bool write, gl::DepthCompare op,
                 std::array<float, dim * dim>& depth) {
    std::array<float, dim * dim * 4> color{};
    depth.fill(0.5f);
    gl::PipelineState state{gl::Cull::None, test, write};
    state.depth_compare = op;
    gl::GraphicsPipeline<FlatProgram> const pipeline{FlatProgram(1, 1), state};
    commands.reset();
    commands.begin_rendering(
      gl::ImageView::rgba32(dim, dim,
        reinterpret_cast<float (*)[4]>(color.data())),
      gl::DepthView{dim, dim, depth.data()},
      gl::LoadOp::Clear, gl::LoadOp::Load);
    commands.bind_pipeline(pipeline);
    commands.draw(1);
    commands.end_rendering();
    queue.submit(commands);
  };

  // Test off, write on: every fragment passes and writes 0.25.
  std::array<float, dim * dim> depth{};
  run(false, true, gl::DepthCompare::Never, depth);
  for (float v : depth)
    check(v > 0.24f && v < 0.26f, "disabled test writes without comparing");

  // Test on, write off: Less passes but the stored depth stays 0.5.
  run(true, false, gl::DepthCompare::Less, depth);
  for (float v : depth)
    check(v == 0.5f, "disabled write keeps the stored depth");

  // Always with write off: the comparison passes, the write still stops.
  run(true, false, gl::DepthCompare::Always, depth);
  for (float v : depth)
    check(v == 0.5f, "Always is not a write switch");

  // Never with write on: nothing passes, nothing is written.
  run(true, true, gl::DepthCompare::Never, depth);
  for (float v : depth)
    check(v == 0.5f, "Never rejects every fragment");

  // The default state is test on, write on, Less.
  gl::PipelineState defaults;
  check(defaults.depth_test && defaults.depth_write
          && defaults.depth_compare == gl::DepthCompare::Less,
        "depth defaults");
}

void frag_coord_ramp() {
  constexpr unsigned dim = 8;
  std::array<float, dim * dim * 4> color{};
  std::array<float, dim * dim> depth{};
  gl::CommandBuffer commands;
  gl::Queue queue;

  auto run = [&](bool test, bool write) {
    color.fill(0.0f);
    depth.fill(1.0f);
    gl::PipelineState state{gl::Cull::None, test, write};
    gl::GraphicsPipeline<RampProgram> const pipeline{RampProgram(1, 1), state};
    commands.reset();
    commands.begin_rendering(
      gl::ImageView::rgba32(dim, dim,
        reinterpret_cast<float (*)[4]>(color.data())),
      gl::DepthView{dim, dim, depth.data()},
      gl::LoadOp::Clear, gl::LoadOp::Load);
    commands.bind_pipeline(pipeline);
    commands.draw(1);
    commands.end_rendering();
    queue.submit(commands);
  };

  run(false, false);
  for (unsigned y = 0; y < dim; ++y)
    for (unsigned x = 0; x < dim; ++x) {
      float b = (float(x) + 0.5f) / 16.0f;
      float c = (float(y) + 0.5f) / 16.0f;
      float a = 1.0f - b - c;
      float want_z = a * 0.25f + b * 0.5f + c * 0.75f;
      float want_iw = a * 0.25f + b * 0.125f + c * 0.5f;
      std::size_t base = ((dim - 1 - y) * dim + x) * 4;
      check(std::abs(color[base] - want_z) <= 1e-6f,
            "ramp window depth (test off)");
      check(std::abs(color[base + 1] - want_iw) <= 1e-6f,
            "ramp inverse w (test off)");
      check(color[base + 2] == 0.0f && color[base + 3] == 1.0f,
            "ramp color B/A (test off)");
      check(depth[y * dim + x] == 1.0f,
            "ramp stored depth (test off)");
    }

  run(true, true);
  for (unsigned y = 0; y < dim; ++y)
    for (unsigned x = 0; x < dim; ++x) {
      float b = (float(x) + 0.5f) / 16.0f;
      float c = (float(y) + 0.5f) / 16.0f;
      float a = 1.0f - b - c;
      float want_z = a * 0.25f + b * 0.5f + c * 0.75f;
      float want_iw = a * 0.25f + b * 0.125f + c * 0.5f;
      std::size_t base = ((dim - 1 - y) * dim + x) * 4;
      check(std::abs(color[base] - want_z) <= 1e-6f,
            "ramp window depth (write on)");
      check(std::abs(color[base + 1] - want_iw) <= 1e-6f,
            "ramp inverse w (write on)");
      check(color[base + 2] == 0.0f && color[base + 3] == 1.0f,
            "ramp color B/A (write on)");
      check(std::abs(depth[y * dim + x] - want_z) <= 1e-6f,
            "ramp stored depth (write on)");
    }
}

void depth_bias_check() {
  constexpr unsigned dim = 8;
  std::array<float, dim * dim * 4> color{};
  std::array<float, dim * dim> depth{};
  gl::CommandBuffer commands;
  gl::Queue queue;

  auto verify = [&](bool use_ramp, float expected_bias, bool depth_only) {
    for (unsigned y = 0; y < dim; ++y)
      for (unsigned x = 0; x < dim; ++x) {
        float base_z, want_iw;
        if (use_ramp) {
          float b = (float(x) + 0.5f) / 16.0f;
          float c = (float(y) + 0.5f) / 16.0f;
          float a = 1.0f - b - c;
          base_z = a * 0.25f + b * 0.5f + c * 0.75f;
          want_iw = a * 0.25f + b * 0.125f + c * 0.5f;
        } else {
          base_z = 0.25f;
          want_iw = 0.25f;
        }
        std::size_t base = ((dim - 1 - y) * dim + x) * 4;
        if (!depth_only) {
          check(color[base] == base_z + expected_bias,
                "bias depth R equals base plus bias");
          check(std::abs(color[base + 1] - want_iw) <= 1e-6f,
                "bias inverse w G");
          check(color[base + 2] == 0.0f && color[base + 3] == 1.0f,
                "bias color B/A");
        }
        check(depth[y * dim + x] == base_z + expected_bias,
              "bias stored depth equals base plus bias");
      }
  };

  auto record = [&](auto&& program, bool enable, float constant,
                    float slope, float clamp, bool use_ramp,
                    float expected_bias, bool depth_only) {
    color.fill(0.0f);
    depth.fill(1.0f);
    gl::PipelineState state{gl::Cull::None, true, true};
    state.depth_compare = gl::DepthCompare::Less;
    state.depth_bias = enable;
    state.depth_bias_constant_factor = constant;
    state.depth_bias_slope_factor = slope;
    state.depth_bias_clamp = clamp;
    gl::GraphicsPipeline<::std::remove_cvref_t<decltype(program)>> const
      pipeline{::std::move(program), state};
    commands.reset();
    if (depth_only)
      commands.begin_rendering(gl::ImageView{},
        gl::DepthView{dim, dim, depth.data()},
        gl::LoadOp::Load, gl::LoadOp::Clear);
    else
      commands.begin_rendering(
        gl::ImageView::rgba32(dim, dim,
          reinterpret_cast<float (*)[4]>(color.data())),
        gl::DepthView{dim, dim, depth.data()},
        gl::LoadOp::Clear, gl::LoadOp::Clear);
    commands.bind_pipeline(pipeline);
    commands.draw(1);
    commands.end_rendering();
    queue.submit(commands);
    verify(use_ramp, expected_bias, depth_only);
    queue.submit(commands);
    verify(use_ramp, expected_bias, depth_only);
  };

  record(FlatProgram(1, 1), false, 2.0f, 2.0f, 0.0f, false, 0.0f, false);
  record(FlatProgram(1, 1), true, 0.0f, 0.0f, 0.0f, false, 0.0f, false);
  record(FlatProgram(1, 1), true, 2.0f, 0.0f, 0.0f, false, 0x1p-24f, false);
  record(FlatProgram(1, 1), true, -2.0f, 0.0f, 0.0f, false, -0x1p-24f, false);
  record(FlatProgram(1, 1), true, 0.0f, 2.0f, 0.0f, false, 0.0f, false);
  record(FlatProgram(1, 1), true, 4194304.0f, 0.0f, 0.03125f, false, 0.03125f, false);
  record(FlatProgram(1, 1), true, -4194304.0f, 0.0f, -0.03125f, false, -0.03125f, false);
  record(FlatProgram(1, 1), true, -4194304.0f, 0.0f, 0.03125f, false, -0.125f, false);
  record(FlatProgram(1, 1), true, 4194304.0f, 0.0f, -0.03125f, false, 0.125f, false);
  record(RampProgram(1, 1), true, 2.0f, 0.0f, 0.0f, true, 0x1p-23f, false);
  record(RampProgram(1, 1), true, 0.0f, 2.0f, 0.0f, true, 0.0625f, false);
  record(RampProgram(1, 1), true, 0.0f, -2.0f, 0.0f, true, -0.0625f, false);
  record(RampProgram(1, 1), true, 2.0f, 2.0f, 0.0f, true, 0.0625f + 0x1p-23f, false);
  record(RampProgram(1, 1), true, 0.0f, 2.0f, 0.015625f, true, 0.015625f, false);
  record(RampProgram(1, 1), true, 0.0f, -2.0f, -0.015625f, true, -0.015625f, false);
  record(FlatProgram(1, 1), true, 2.0f, 0.0f, 0.0f, false, 0x1p-24f, true);
  record(RampProgram(1, 1), true, 2.0f, 2.0f, 0.0f, true, 0.0625f + 0x1p-23f, true);

  color.fill(0.0f);
  depth.fill(0.25f);
  gl::PipelineState state{gl::Cull::None, true, true};
  state.depth_compare = gl::DepthCompare::Less;
  state.depth_bias = true;
  state.depth_bias_constant_factor = 2.0f;
  gl::GraphicsPipeline<FlatProgram> const pipeline{FlatProgram(1, 1), state};
  commands.reset();
  commands.begin_rendering(
    gl::ImageView::rgba32(dim, dim,
      reinterpret_cast<float (*)[4]>(color.data())),
    gl::DepthView{dim, dim, depth.data()},
    gl::LoadOp::Clear, gl::LoadOp::Load);
  commands.bind_pipeline(pipeline);
  commands.draw(1);
  commands.end_rendering();
  queue.submit(commands);
  for (float v : depth)
    check(v == 0.25f, "bias before compare rejects, depth kept");
  for (float v : color)
    check(v == 0.0f, "bias before compare rejects, color cleared");
  color.fill(0.0f);
  depth.fill(0.25f);
  state.depth_bias_constant_factor = -2.0f;
  gl::GraphicsPipeline<FlatProgram> const pipeline2{FlatProgram(1, 1), state};
  commands.reset();
  commands.begin_rendering(
    gl::ImageView::rgba32(dim, dim,
      reinterpret_cast<float (*)[4]>(color.data())),
    gl::DepthView{dim, dim, depth.data()},
    gl::LoadOp::Clear, gl::LoadOp::Load);
  commands.bind_pipeline(pipeline2);
  commands.draw(1);
  commands.end_rendering();
  queue.submit(commands);
  for (float v : depth)
    check(v == 0.25f - 0x1p-24f,
          "bias before compare passes with negative constant");
  for (std::size_t i = 0; i < color.size(); i += 4)
    check(color[i] == 0.25f - 0x1p-24f,
          "bias before compare passes, color R");
  rejects([&] {
    std::array<float, dim * dim * 4> c{};
    gl::PipelineState s{gl::Cull::None, false, false};
    s.depth_bias = true;
    gl::GraphicsPipeline<FlatProgram> const p{FlatProgram(1, 1), s};
    commands.reset();
    commands.begin_rendering(gl::ImageView::rgba32(dim, dim,
      reinterpret_cast<float (*)[4]>(c.data())));
    commands.bind_pipeline(p);
    commands.draw(1);
    commands.end_rendering();
    queue.submit(commands);
  });
  commands.reset();
  gl::PipelineState defaults;
  check(!defaults.depth_bias && defaults.depth_bias_constant_factor == 0.0f
          && defaults.depth_bias_slope_factor == 0.0f
          && defaults.depth_bias_clamp == 0.0f,
        "depth bias defaults");
}

template<typename T>
struct DepthProbeFragment {
  FRAGMENT_SHADER(DepthProbeFragment, T);
  void main() { throw std::runtime_error("depth-only fragment probe"); }
};
using ProbeProgram = gl::RenderProgram<float, IdTask, FlatMesh, DepthProbeFragment>;

void depth_only_draw() {
  constexpr unsigned dim = 8;
  std::array<float, dim * dim> depth{};
  gl::CommandBuffer commands;
  gl::Queue queue;

  auto run = [&](bool test, bool write, gl::DepthCompare op,
                 float fill, gl::LoadOp load, bool repeat) {
    depth.fill(fill);
    gl::PipelineState state{gl::Cull::None, test, write};
    state.depth_compare = op;
    gl::GraphicsPipeline<FlatProgram> const pipeline{FlatProgram(1, 1), state};
    commands.reset();
    gl::ClearValue clear;
    clear.depth = 1.0f;
    commands.begin_rendering(gl::ImageView{},
                             gl::DepthView{dim, dim, depth.data()},
                             gl::LoadOp::Load, load, clear);
    commands.bind_pipeline(pipeline);
    commands.draw(1);
    commands.end_rendering();
    queue.submit(commands);
    if (repeat) {
      depth.fill(fill);
      queue.submit(commands);
    }
  };

  run(true, true, gl::DepthCompare::Less, 1.0f, gl::LoadOp::Clear, true);
  for (float v : depth)
    check(v > 0.24f && v < 0.26f, "depth-only draw writes the fragment z");

  run(true, true, gl::DepthCompare::Less, 0.125f, gl::LoadOp::Load, false);
  for (float v : depth)
    check(v == 0.125f, "Less rejects the stored depth");

  run(true, false, gl::DepthCompare::Less, 0.75f, gl::LoadOp::Load, false);
  for (float v : depth)
    check(v == 0.75f, "depth-only write off keeps the pixels");

  run(false, true, gl::DepthCompare::Never, 0.125f, gl::LoadOp::Load, false);
  for (float v : depth)
    check(v > 0.24f && v < 0.26f, "depth-only test off writes without comparing");
}

void depth_only_attachments() {
  constexpr unsigned dim = 8;
  std::array<float, dim * dim> depth{};
  gl::ClearValue clear;
  clear.depth = 0.75f;
  gl::CommandBuffer commands;
  gl::Queue queue;

  commands.begin_rendering(gl::ImageView{}, gl::DepthView{dim, dim, depth.data()},
                           gl::LoadOp::Load, gl::LoadOp::Clear, clear);
  commands.end_rendering();
  queue.submit(commands);
  for (float v : depth)
    check(v == 0.75f, "depth-only clear");

  depth.fill(0.25f);
  queue.submit(commands);
  for (float v : depth)
    check(v == 0.75f, "repeat submit re-clears the depth-only pass");

  depth.fill(0.625f);
  commands.reset();
  commands.begin_rendering(gl::ImageView{}, gl::DepthView{dim, dim, depth.data()});
  commands.end_rendering();
  queue.submit(commands);
  for (float v : depth)
    check(v == 0.625f, "depth-only load keeps the pixels");
}

void depth_only_fragment() {
  constexpr unsigned dim = 8;
  std::array<float, dim * dim> depth{};
  gl::PipelineState state{gl::Cull::None, true, true};
  gl::GraphicsPipeline<ProbeProgram> const pipeline{ProbeProgram(1, 1), state};
  gl::CommandBuffer commands;
  gl::Queue queue;

  gl::ClearValue clear;
  clear.depth = 1.0f;
  commands.begin_rendering(gl::ImageView{},
                           gl::DepthView{dim, dim, depth.data()},
                           gl::LoadOp::Load, gl::LoadOp::Clear, clear);
  commands.bind_pipeline(pipeline);
  commands.draw(1);
  commands.end_rendering();
  bool thrown = false;
  try {
    queue.submit(commands);
  } catch (std::runtime_error const& e) {
    thrown = ::std::strcmp(e.what(), "depth-only fragment probe") == 0;
  }
  check(thrown, "the depth-only fragment runs");
  commands.reset();
}

void depth_only_uint() {
  constexpr unsigned dim = 8;
  std::array<float, dim * dim> depth{};
  using UintDrawProgram = gl::RenderProgram<float, IdTask, FlatMesh, IdFragment>;
  gl::PipelineState state{gl::Cull::None, true, true};
  gl::GraphicsPipeline<UintDrawProgram> const pipeline{UintDrawProgram(1, 1), state};
  gl::CommandBuffer commands;
  gl::Queue queue;

  unsigned id = 0xF0000000u;
  gl::DescriptorSet<UintDrawProgram> descriptors;
  descriptors.set_uniform("id", &id);

  gl::ClearValue clear;
  clear.depth = 1.0f;
  commands.begin_rendering(gl::ImageView{},
                           gl::DepthView{dim, dim, depth.data()},
                           gl::LoadOp::Load, gl::LoadOp::Clear, clear);
  commands.bind_pipeline(pipeline);
  commands.bind_descriptor_set(descriptors);
  commands.draw(1);
  commands.end_rendering();
  queue.submit(commands);
  for (float v : depth)
    check(v > 0.24f && v < 0.26f, "depth-only uint fragment writes depth");
}

void depth_only_rejections() {
  constexpr unsigned dim = 8;
  std::array<float, dim * dim * 4> color{};
  std::array<float, dim * dim> depth{};
  gl::CommandBuffer commands;
  gl::Queue queue;

  rejects([&] { commands.begin_rendering(gl::ImageView{}, gl::DepthView{}); });
  commands.reset();

  gl::ImageView broken_color;
  broken_color.width = dim;
  broken_color.height = dim;
  rejects([&] {
    commands.begin_rendering(broken_color, gl::DepthView{dim, dim, depth.data()});
  });
  commands.reset();

  gl::DepthView broken_depth;
  broken_depth.width = dim;
  broken_depth.height = dim;
  rejects([&] {
    commands.begin_rendering(
      gl::ImageView::rgba32(dim, dim,
        reinterpret_cast<float (*)[4]>(color.data())),
      broken_depth);
  });
  commands.reset();

  rejects([&] {
    commands.begin_rendering(gl::ImageView{},
                             gl::DepthView{dim, dim, depth.data()},
                             gl::LoadOp::Clear);
  });
  commands.reset();

  rejects([&] {
    commands.begin_rendering(
      gl::ImageView::rgba32(dim, dim,
        reinterpret_cast<float (*)[4]>(color.data())),
      gl::DepthView{}, gl::LoadOp::Load, gl::LoadOp::Clear);
  });
  commands.reset();

  rejects([&] {
    commands.begin_rendering(
      gl::ImageView::rgba32(dim, dim,
        reinterpret_cast<float (*)[4]>(color.data())),
      gl::DepthView{4, 4, depth.data()});
  });
  commands.reset();

  gl::ImageView float_format =
    gl::ImageView::rgba32(dim, dim,
      reinterpret_cast<float (*)[4]>(color.data()));
  float_format.format = gl::ImageFormat::R32_SFLOAT;
  rejects([&] {
    commands.begin_rendering(float_format,
                             gl::DepthView{dim, dim, depth.data()});
  });
  commands.reset();

  gl::ClearValue clear;
  clear.depth = 0.5f;
  commands.begin_rendering(gl::ImageView{},
                           gl::DepthView{dim, dim, depth.data()},
                           gl::LoadOp::Load, gl::LoadOp::Clear, clear);
  commands.end_rendering();
  queue.submit(commands);
  for (float v : depth)
    check(v == 0.5f, "a valid depth-only pass recovers after rejections");
}

void depth_only_pass_switch() {
  constexpr unsigned dim = 8;
  std::array<float, dim * dim> depth{};
  unsigned char pixels[dim * dim][4]{};
  for (auto& pixel : pixels)
    pixel[0] = pixel[1] = pixel[2] = pixel[3] = 0xAA;
  gl::CommandBuffer commands;
  gl::Queue queue;

  gl::PipelineState depth_state{gl::Cull::None, true, true};
  gl::GraphicsPipeline<FlatProgram> const depth_pipeline{
    FlatProgram(1, 1), depth_state};
  gl::PipelineState color_state{gl::Cull::None, false, false};
  gl::GraphicsPipeline<GraphicsProgram> const color_pipeline{
    GraphicsProgram(dim, 2), color_state};
  gl::lane::vec4 color(0.25f, 0.5f, 0.75f, 1.0f);

  gl::ClearValue clear;
  clear.depth = 1.0f;
  commands.begin_rendering(gl::ImageView{},
                           gl::DepthView{dim, dim, depth.data()},
                           gl::LoadOp::Load, gl::LoadOp::Clear, clear);
  commands.bind_pipeline(depth_pipeline);
  commands.draw(1);
  commands.end_rendering();

  commands.begin_rendering(gl::ImageView::bgra8(dim, dim, pixels));
  commands.bind_pipeline(color_pipeline);
  commands.push_constants("color", color);
  commands.draw(2);
  commands.end_rendering();

  gl::ClearValue last_clear;
  last_clear.depth = 0.75f;
  commands.begin_rendering(gl::ImageView{},
                           gl::DepthView{dim, dim, depth.data()},
                           gl::LoadOp::Load, gl::LoadOp::Clear, last_clear);
  commands.bind_pipeline(depth_pipeline);
  commands.draw(1);
  commands.end_rendering();
  queue.submit(commands);

  for (float v : depth)
    check(v > 0.24f && v < 0.26f, "the first depth-only pass writes depth");
  for (auto const& pixel : pixels)
    check(pixel[0] == 191 && pixel[1] == 128 && pixel[2] == 64
          && pixel[3] == 255, "the color pass writes its pixels");
  for (float v : depth)
    check(v > 0.24f && v < 0.26f, "the last depth-only pass writes depth");
}

void image_binding_check() {
  constexpr unsigned dim = 64;
  std::array<float, dim * dim> image_a{};
  std::array<float, dim * dim> image_b{};
  std::array<float, dim * dim> readback{};
  image_a.fill(11.0f);
  image_b.fill(22.0f);
  void *a_levels[] = {image_a.data()};
  void *b_levels[] = {image_b.data()};
  gl::Image2D image_a_obj = gl::Image2D::create(
    gl::ImageFormat::R32_SFLOAT, dim, dim, 1, a_levels);
  gl::Image2D image_b_obj = gl::Image2D::create(
    gl::ImageFormat::R32_SFLOAT, dim, dim, 1, b_levels);

  gl::ComputePipeline<PatternReadProgram> reader{PatternReadProgram{}};
  gl::DescriptorSet<PatternReadProgram> descriptors;
  gl::Image2D *slot = &image_a_obj;
  float *output = readback.data();
  descriptors.set_image("view", &slot);
  descriptors.set_buffer("output", &output);

  gl::CommandBuffer commands;
  gl::Queue queue;
  commands.bind_pipeline(reader);
  commands.bind_descriptor_set(descriptors);
  commands.dispatch(8, 8);

  slot = &image_b_obj;
  queue.submit(commands);
  for (float v : readback)
    check(v == 22.0f, "the image pointer is read at submit");

  slot = &image_a_obj;
  queue.submit(commands);
  for (float v : readback)
    check(v == 11.0f, "the replay reads the updated pointer");

  gl::Image2D *other_slot = &image_b_obj;
  descriptors.set_image("view", &other_slot);
  queue.submit(commands);
  for (float v : readback)
    check(v == 11.0f, "the recording keeps the snapshot address");

  slot = nullptr;
  bool rejected = false;
  try {
    queue.submit(commands);
  } catch (std::runtime_error const&) {
    rejected = true;
  }
  check(rejected, "a null image slot is rejected");
  commands.reset();

  descriptors.set_image("view", &slot);
  slot = &image_a_obj;
  commands.bind_pipeline(reader);
  commands.bind_descriptor_set(descriptors);
  commands.dispatch(8, 8);
  readback.fill(0.0f);
  queue.submit(commands);
  for (float v : readback)
    check(v == 11.0f, "re-recording with a valid slot succeeds");

  rejects([&] { descriptors.set_image("missing", &slot); });
  float wrong = 0.0f;
  rejects([&] { descriptors.set_image("view", &wrong); });
}
}

int main() {
  try {
    bindings();
    arena();
    attachments();
    uint_ids();
    uint_formats();
    uint_rejections();
    indirect();
    local_size_2d();
    local_size_3d();
    dispatch_indirect_check();
    image_binding_check();
    image_float();
    image_mip();
    image_uint();
    image_rgba8();
    image_rgba8_sampling();
    image_render_compute();
    depth_compare_matrix();
    depth_enable_flags();
    frag_coord_ramp();
    depth_bias_check();
    depth_only_attachments();
    depth_only_draw();
    depth_only_fragment();
    depth_only_uint();
    depth_only_rejections();
    depth_only_pass_switch();
    std::puts("command buffer checks passed");
    return 0;
  } catch (std::exception const& e) {
    std::fprintf(stderr, "command buffer check failed: %s\n", e.what());
    return 1;
  }
}
