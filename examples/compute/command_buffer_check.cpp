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
  COMPUTE_SHADER(Copy, T, 1);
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
  COMPUTE_SHADER(CopyArrays, T, 1);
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
}

int main() {
  try {
    bindings();
    arena();
    attachments();
    indirect();
    std::puts("command buffer checks passed");
    return 0;
  } catch (std::exception const& e) {
    std::fprintf(stderr, "command buffer check failed: %s\n", e.what());
    return 1;
  }
}
