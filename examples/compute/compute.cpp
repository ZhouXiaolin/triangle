#include <softgl/softgl.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

namespace {

constexpr unsigned kCount = 1003;
constexpr unsigned kLocal = 64;

constexpr unsigned kGroupsX = 3;
constexpr unsigned kGroupsY = 2;
constexpr unsigned kGroupsZ = 2;
constexpr unsigned kCoordLocal = 4;

using uvec4 = ::gl::vec<4,unsigned>;

template<typename T>
struct ScaleShader {
  COMPUTE_SHADER(ScaleShader, T, kLocal, 1, 1);

  UNIFORM(count, unsigned);
  BUFFER(input, float const*);
  BUFFER(output, float*);
  BUFFER(sum, float*);
  BUFFER(counter, unsigned*);
  BUFFER(peak, unsigned*);
  SHARED(tile, kLocal, float);

  GROUP_MAIN() {
    unsigned i = gl_GlobalInvocationID.x;
    float v = 0.0f;

    if (i < count) {
      v = input[i] * 2.0f + 1.0f;
      output[i] = v;
      ::gl::atomicAdd(counter, 1u);
      ::gl::atomicMax(peak, i);
    }

    tile[gl_LocalInvocationIndex] = v;
    co_await barrier();

    if (gl_LocalInvocationIndex == 0) {
      float s = 0.0f;
      for (unsigned j=0; j<kLocal; ++j)
        s += tile[j];
      ::gl::atomicAdd(sum, s);
    }

    // Read the next invocation before any invocation overwrites shared data.
    float next = tile[(gl_LocalInvocationIndex + 1) % kLocal];
    co_await barrier();
    tile[gl_LocalInvocationIndex] = next;
    co_await barrier();
    if (i < count)
      output[i] = tile[(gl_LocalInvocationIndex + kLocal - 1) % kLocal];
    if (i >= count)
      co_return;
    co_await barrier();
  }
};

template<typename T>
struct CoordShader {
  COMPUTE_SHADER(CoordShader, T, kCoordLocal, 1, 1);

  BUFFER(ids, uvec4*);

  GROUP_MAIN() {
    uvec3 id = gl_GlobalInvocationID;
    unsigned stride = gl_NumWorkGroups.x * unsigned(gl_WorkGroupSize.x);
    unsigned index = ((id.z * gl_NumWorkGroups.y + id.y) * stride) + id.x;

    ids[index] = uvec4(id, gl_LocalInvocationIndex);
    co_return;
  }
};

  using ScaleProgram = ::gl::ComputeProgram<float, ScaleShader>;
  using CoordProgram = ::gl::ComputeProgram<float, CoordShader>;

} // namespace

int
main() {
  ::std::vector<float> input(kCount), output(kCount, 0.0f);
  for (unsigned i=0; i<kCount; ++i)
    input[i] = float(i);

  float sum = 0.0f;
  unsigned counter = 0, peak = 0;
  float const *input_ptr = input.data();
  float *output_ptr = output.data();
  float *sum_ptr = &sum;
  unsigned *counter_ptr = &counter;
  unsigned *peak_ptr = &peak;
  unsigned count = kCount;

  ::gl::ComputePipeline<ScaleProgram> scale{ScaleProgram()};

  ::gl::DescriptorSet<ScaleProgram> descriptors;
  descriptors.set_buffer("input", &input_ptr);
  descriptors.set_buffer("output", &output_ptr);
  descriptors.set_buffer("sum", &sum_ptr);
  descriptors.set_buffer("counter", &counter_ptr);
  descriptors.set_buffer("peak", &peak_ptr);

  ::gl::CommandBuffer commands;
  ::gl::Queue queue;

  commands.bind_pipeline(scale);
  commands.bind_descriptor_set(descriptors);
  commands.push_constants("count", count);
  commands.dispatch((kCount + kLocal - 1) / kLocal);

  queue.submit(commands);

  bool ok = true;
  float expected_sum = 0.0f;

  for (unsigned i=0; i<kCount; ++i) {
    float expected = input[i] * 2.0f + 1.0f;
    expected_sum += expected;

    if (output[i] != expected) {
      ::std::printf("mismatch at %u: %.1f != %.1f\n", i, output[i], expected);
      ok = false;
      break;
    }
  }

  if (::std::fabs(sum - expected_sum) > 0.5f) {
    ::std::printf("sum mismatch: %.1f != %.1f\n", sum, expected_sum);
    ok = false;
  }

  if (counter != kCount || peak != kCount - 1) {
    ::std::printf("atomic mismatch: counter %u, peak %u\n", counter, peak);
    ok = false;
  }

  float low = 2.0f, high = -2.0f;
  ::gl::atomicMin(&low, 1);
  ::gl::atomicMax(&high, 1.5);
  if (low != 1.0f || high != 1.5f) {
    ::std::printf("float atomic min/max mismatch\n");
    ok = false;
  }

  ::std::vector<uvec4> ids(kGroupsX * kGroupsY * kGroupsZ * kCoordLocal);
  uvec4 *ids_ptr = ids.data();

  ::gl::ComputePipeline<CoordProgram> coords{CoordProgram()};
  ::gl::DescriptorSet<CoordProgram> coord_descriptors;
  coord_descriptors.set_buffer("ids", &ids_ptr);

  commands.reset();
  commands.bind_pipeline(coords);
  commands.bind_descriptor_set(coord_descriptors);
  commands.dispatch(kGroupsX, kGroupsY, kGroupsZ);

  queue.submit(commands);

  bool coord_ok = true;

  for (unsigned z=0; z<kGroupsZ; ++z)
    for (unsigned y=0; y<kGroupsY; ++y)
      for (unsigned x=0; x<kGroupsX; ++x) {
        unsigned base = ((z * kGroupsY + y) * (kGroupsX * kCoordLocal)) +
                        x * kCoordLocal;

        for (unsigned j=0; j<kCoordLocal; ++j) {
          unsigned gx = x * kCoordLocal + j;
          unsigned index = base + j;
          uvec4 const& id = ids[index];

          if (id.x != gx || id.y != y || id.z != z || id.w != j) {
            coord_ok = false;
            ::std::printf("coord mismatch at %u: %u %u %u %u\n",
                          index, id.x, id.y, id.z, id.w);
          }
        }
      }

  if (!coord_ok)
    ok = false;

  ::std::printf("compute %s: %.1f\n", ok ? "ok" : "FAILED", sum);
  return ok ? 0 : 1;
}
