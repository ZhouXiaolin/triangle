#include "vct_renderer.hpp"

#include "scene_query.hpp"
#include "volume.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace vct {
namespace {

using T = float;
using vec3 = ::gl::vec<3,T>;
using vec4 = ::gl::vec<4,T>;

// ---------------------------------------------------------------------------
// Shading helpers. The cone tracer is the reference implementation's march.
// Its constants are in world units, and the voxel size follows the requested
// volume resolution.
// ---------------------------------------------------------------------------

// A pixel with no geometry keeps the colour of the window.
constexpr unsigned char CLEAR_B = 0x10u;
constexpr unsigned char CLEAR_G = 0x12u;
constexpr unsigned char CLEAR_R = 0x14u;

inline ::gl::vec3
orthogonal(::gl::vec3 u) {
  u = ::gl::normalize(u);
  ::gl::vec3 v(0.99146f, 0.11664f, 0.05832f);

  if (::std::fabs(::gl::dot(u, v)) > 0.99999f)
    v = ::gl::vec3(0.0f, 1.0f, 0.0f);

  return ::gl::normalize(::gl::cross(u, v));
}

using ::gl::detail::texture3d::MipBlend;
using ::gl::detail::texture3d::mip_blend;

// ---------------------------------------------------------------------------
// Opacity correction. Crassin et al. 2011, section 5, stores geometry
// visibility (the blocked-ray percentage of one voxel), not a density. A sample
// covers a world step ds along the ray, while the stored alpha is the opacity of
// one mip voxel of world width d_mip. Rescale the stored alpha to that step:
//
//   alpha' = 1 - (1 - alpha)^(ds / d_mip)
//
// The premultiplied rgb scales by alpha' / alpha, so the un-premultiplied
// radiance is unchanged. alpha == 0 gives rgb 0. This is a coverage rescale, not
// a Beer-Lambert sigma integral, and the exponent ds / d_mip is a ratio of two
// lengths, never a density.
// ---------------------------------------------------------------------------

// Rescale one visibility alpha to a world step. `a` is in [0, 1], ds and d_mip
// are positive world lengths.
inline float
opacity_for_step(float a, float ds, float d_mip) {
  a = ::std::clamp(a, 0.0f, 1.0f);
  if (a <= 0.0f)
    return 0.0f;
  return 1.0f - ::std::pow(1.0f - a, ds / d_mip);
}

// Rescale a premultiplied RGBA sample to a world step. rgb scales by
// alpha' / alpha; alpha 0 returns zero rgb.
inline ::gl::vec4
correct_opacity(::gl::vec4 s, float ds, float d_mip) {
  float a = ::std::clamp(s.w, 0.0f, 1.0f);
  if (a <= 0.0f)
    return ::gl::vec4(0.0f);
  float alpha_corr = opacity_for_step(s.w, ds, d_mip);
  float scale = alpha_corr / a;
  return ::gl::vec4(s.x * scale, s.y * scale, s.z * scale, alpha_corr);
}

// Sample one mip level of a packed volume and correct it for the step. A
// MipBlend with weight 0 reads exactly that level, so per-level correction does
// not add sampling work over the internal blend.
inline ::gl::vec4
sample_corrected(::gl::Texture3DRgba8 const& volume, ::gl::vec3 uv, int level,
                 float ds, float voxel) {
  ::gl::vec4 s = volume.sample(uv, MipBlend{level, 0.0f});
  return correct_opacity(s, ds, voxel * ::std::pow(2.0f, float(level)));
}

struct ConeStep {
  float distance;
  MipBlend mip;
  float ds;              // world step to the next sample, capped at the cutoff
  float inverse_radius;  // 2 / cone footprint diameter
};

struct ConeSchedule {
  ::std::array<ConeStep,40> steps{};
  unsigned count = 0;
  float voxel = 0.0f;    // base world voxel width, for the mip alpha correction
};

ConeSchedule
make_cone_schedule(float voxel, int last_mip) {
  constexpr float spread = 0.325f;
  constexpr float cutoff = 1.414213f;
  ConeSchedule result;
  result.voxel = voxel;
  float distance = voxel * 12.5f;
  while (result.count < result.steps.size() && distance < cutoff) {
    // The cone footprint diameter at this distance. The step never exceeds it,
    // so the centre line has no gap between samples, and the last step is
    // truncated to the cutoff.
    float diameter = spread * distance;
    float level = ::std::log2(1.0f + diameter / voxel);
    float ds = ::std::min(diameter, cutoff - distance);
    result.steps[result.count++] = {
      distance, mip_blend(::std::min(level, 5.4f), last_mip),
      ds, 2.0f / diameter
    };
    distance += ds;
  }
  return result;
}

// One diffuse cone accumulates radiance over the reference march.
inline ::gl::vec3
trace_cone(::gl::Texture3DRgba8 const& volume, ::gl::vec3 const& from,
           ::gl::vec3 const& direction, ::gl::vec3 const& lo,
           ::gl::vec3 const& inv, ConeSchedule const& schedule) {
  ::gl::vec4 acc(0.0f);
  auto extent = 1.0f / inv;
  for (unsigned i=0; i<schedule.count; ++i) {
    if (acc.w >= 1.0f)
      break;

    ConeStep const& step = schedule.steps[i];
    ::gl::vec3 uv = (from + direction * step.distance - lo) * inv;
    // The cone footprint can still overlap the volume after its centre
    // leaves it. Fade the clamped sample over that remaining radius.
    float weight = 1.0f;
    if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f ||
        uv.z < 0.0f || uv.z > 1.0f) {
      auto outside = ::gl::max(::gl::max(-uv, uv - 1.0f), 0.0f);
      auto overlap = ::gl::max(
        1.0f - outside * extent * step.inverse_radius, 0.0f);
      weight = overlap.x * overlap.y * overlap.z;
    }

    if (weight > 0.0f) {
      // Correct each mip level for the step length, then blend the corrected
      // samples. The correction is nonlinear in alpha, so it does not commute
      // with the mip lerp: blending first and correcting once would be wrong.
      MipBlend mip = step.mip;
      ::gl::vec4 s = sample_corrected(volume, uv, mip.level, step.ds,
                                      schedule.voxel);
      if (mip.weight > 0.0f) {
        ::gl::vec4 hi =
            sample_corrected(volume, uv, mip.level + 1, step.ds, schedule.voxel);
        s = s + (hi - s) * mip.weight;
      }
      // Front-to-back premultiplied compositing. The overlap weight scales the
      // whole corrected sample, RGBA alike.
      acc += s * ((1.0f - acc.w) * weight);
    }
  }

  // Linear radiance. The march composites corrected premultiplied samples, so
  // the accumulated rgb is already the estimate; no contrast curve is applied.
  return ::gl::vec3(acc.x, acc.y, acc.z);
}

// Nine cosine-weighted hemisphere directions, equal-probability Fibonacci
// stratification. For i in 0..8: u=(i+0.5)/9, r=sqrt(u), z=sqrt(1-u),
// phi=i*2.39996323, local=(r cos phi, r sin phi, z). Precomputed constants;
// the per-pixel work is only the basis transform, never sin/cos.
const ::std::array<::gl::vec3, 9> kHemisphereDir = {{
  ::gl::vec3(0.235702261f, 0.0f, 0.971825302f),
  ::gl::vec3(-0.301029593f, 0.275767744f, 0.912870944f),
  ::gl::vec3(0.0460774042f, -0.525028229f, 0.849836588f),
  ::gl::vec3(0.379428297f, 0.494897008f, 0.781735957f),
  ::gl::vec3(-0.696297586f, -0.123165242f, 0.707106769f),
  ::gl::vec3(0.65959388f, -0.419579625f, 0.623609543f),
  ::gl::vec3(-0.220621243f, 0.82069999f, 0.527046263f),
  ::gl::vec3(-0.420748621f, -0.810125887f, 0.408248305f),
  ::gl::vec3(0.912856221f, 0.333373636f, 0.235702261f),
}};

// Nine diffuse cones sample the hemisphere around n with the quadrature above.
// Every cone starts at the same point a few voxels off the surface. The old
// per-axis offset (-0.01) shifted cone bases off their sampled direction, so
// it is removed as a non-quadrature offset. Each cone carries weight 1/9.
inline ::gl::vec3
trace_indirect(::gl::Texture3DRgba8 const& volume, ::gl::vec3 const& p,
               ::gl::vec3 const& n, ::gl::vec3 const& lo,
               ::gl::vec3 const& inv, float voxel,
               ConeSchedule const& schedule) {
  ::gl::vec3 from = p + n * (voxel * 3.828427f);
  ::gl::vec3 o = orthogonal(n);
  ::gl::vec3 o2 = ::gl::normalize(::gl::cross(o, n));

  ::gl::vec3 acc(0.0f);
  for (unsigned i=0; i<9; ++i) {
    ::gl::vec3 const& local = kHemisphereDir[i];
    ::gl::vec3 direction = local.x * o + local.y * o2 + local.z * n;
    acc += trace_cone(volume, from, direction, lo, inv, schedule);
  }

  // Equal-weight cosine-hemisphere quadrature. sum/9 approximates E/pi, the
  // cosine-weighted mean incident radiance (incident diffuse before albedo).
  return acc * (1.0f / 9.0f);
}

struct SpecularStep {
  float distance;
  MipBlend mip;
  float ds;  // world step to the next sample, capped at the cutoff
};

struct SpecularSchedule {
  ::std::array<SpecularStep,160> steps{};
  unsigned count = 0;
};

SpecularSchedule
make_specular_schedule(float diffusion, float voxel, int last_mip) {
  SpecularSchedule result;
  float distance = voxel * 8.0f;
  while (result.count < result.steps.size() && distance < 2.5f) {
    float level = 0.1f * diffusion * ::std::log2(1.0f + distance / voxel);
    float advance = voxel * (1.0f + 0.125f * level);
    float ds = ::std::min(advance, 2.5f - distance);
    result.steps[result.count++] = {distance,
      mip_blend(::std::min(level, 5.4f), last_mip), ds};
    distance += advance;
  }
  return result;
}

// One specular cone over the precomputed reflection schedule. The schedule
// carries the roughness: a rough material reads a coarser mip there.
inline ::gl::vec3
trace_specular(::gl::Texture3DRgba8 const& volume, ::gl::vec3 const& p,
               ::gl::vec3 const& n, ::gl::vec3 const& direction,
               ::gl::vec3 const& lo, ::gl::vec3 const& inv,
               float voxel, SpecularSchedule const& schedule) {
  ::gl::vec3 from = p + n * (voxel * 8.0f);
  ::gl::vec4 acc(0.0f);

  for (unsigned i=0; i<schedule.count; ++i) {
    if (acc.w >= 1.0f)
      break;

    SpecularStep const& step = schedule.steps[i];
    ::gl::vec3 uv = (from + direction * step.distance - lo) * inv;

    if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f ||
        uv.z < 0.0f || uv.z > 1.0f)
      break;

    // Correct each mip level for the step length, then blend. The step-length
    // alpha correction replaces the old per-step artistic decay.
    MipBlend mip = step.mip;
    ::gl::vec4 s = sample_corrected(volume, uv, mip.level, step.ds, voxel);
    if (mip.weight > 0.0f) {
      ::gl::vec4 hi = sample_corrected(volume, uv, mip.level + 1, step.ds, voxel);
      s = s + (hi - s) * mip.weight;
    }

    // Standard front-to-back premultiplied compositing.
    acc += s * (1.0f - acc.w);
  }

  // Linear premultiplied radiance. No artistic gain: the composite is already
  // bounded by the field, so a rough or smooth surface cannot amplify it.
  return ::gl::vec3(acc.x, acc.y, acc.z);
}

struct ShadowStep {
  struct Tap { int level; float weight; };

  float distance;
  float ds;  // world step to the next sample, capped at the cutoff;
             // trace_shadow truncates it at stop
  ::std::array<Tap,4> taps;
  unsigned count = 0;

  void add(int level, float weight) {
    for (unsigned i=0; i<count; ++i) {
      if (taps[i].level == level) {
        taps[i].weight += weight;
        return;
      }
    }
    taps[count++] = {level, weight};
  }

  void add_lod(float lod, int last, float weight) {
    auto mip = ::gl::detail::texture3d::mip_blend(lod, last);
    add(mip.level, weight * (1.0f - mip.weight));
    if (mip.weight > 0.0f)
      add(mip.level + 1, weight * mip.weight);
  }
};

using ShadowSteps = ::std::array<ShadowStep,512>;

ShadowSteps
shadow_steps(int levels, float voxel) {
  ShadowSteps result{};
  float distance = 3.0f * voxel;
  for (auto& step : result) {
    if (distance >= 2.5f)
      break;
    float sq = distance * distance;
    // The march integrates opacity out to the 2.5 world cutoff. The step is
    // the advance truncated to the remaining distance, so no alpha correction
    // extends past the cutoff, and the march advances by the actual step.
    float advance = 0.9f * voxel * (1.0f + 0.05f * sq);
    float ds = ::std::min(advance, 2.5f - distance);
    step.distance = distance;
    step.ds = ds;
    step.add_lod(1.0f + 0.75f * sq, levels - 1, 0.062f);
    step.add_lod(4.5f * sq, levels - 1, 0.135f);
    distance += ds;
  }
  return result;
}

// One shadow cone, as in the reference. It marches from the surface toward the
// light. Each step reads two mip levels along the cone, so translucent voxels
// blend into a soft shadow. Every tap alpha is rescaled to the step length at
// that tap's mip voxel width before the tap weight is applied.
inline float
trace_shadow(::gl::Texture3DAlpha8 const& volume,
             ShadowSteps const& steps, ::gl::vec3 const& p,
             ::gl::vec3 const& n, ::gl::vec3 const& direction, float target,
             ::gl::vec3 const& lo, ::gl::vec3 const& inv, float voxel) {
  // The offset removes the dark voxels that hold the surface itself.
  ::gl::vec3 from = p + n * 0.05f;
  const float stop = target - 16.0f * voxel;

  float acc = 0.0f;
  for (auto const& step : steps) {
    if (step.distance <= 0.0f || step.distance >= stop)
      break;

    ::gl::vec3 uv = (from + direction * step.distance - lo) * inv;
    if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f ||
        uv.z < 0.0f || uv.z > 1.0f)
      break;

    // The target stop can cut the last step short.
    float ds = ::std::min(step.ds, stop - step.distance);

    float s = 0.0f;
    for (unsigned i=0; i<step.count; ++i) {
      float a = volume.sample(step.taps[i].level, uv);
      float d_mip = voxel * ::std::pow(2.0f, float(step.taps[i].level));
      s += step.taps[i].weight * opacity_for_step(a, ds, d_mip);
    }
    acc += (1.0f - acc) * s;
    // The response clamps once the accumulated opacity reaches this value.
    if (acc * 1.4f >= 1.0f)
      return 0.0f;
  }

  float t = ::std::min(::std::max(acc * 1.4f, 0.0f), 1.0f);
  t = t * t * (3.0f - 2.0f * t);

  return 1.0f - (t > 0.0f ? ::std::pow(t, 1.0f / 1.4f) : 0.0f);
}

// The direction that a view ray takes inside a transparent surface, as the
// reference bends it.
inline ::gl::vec3
refract_dir(::gl::vec3 v, ::gl::vec3 n) {
  float eta = 1.0f / 1.4f;
  float cos_i = ::std::max(-::gl::dot(v, n), 0.0f);
  float k = 1.0f - eta * eta * (1.0f - cos_i * cos_i);
  return ::gl::normalize(v * eta + n * (eta * cos_i - ::std::sqrt(k)));
}

// Packs a unit normal into three 8-bit components.
inline unsigned
quantize(float v) {
  float q = (v * 0.5f + 0.5f) * 255.0f + 0.5f;

  if (q < 0.0f)
    q = 0.0f;
  if (q > 255.0f)
    q = 255.0f;

  return unsigned(q);
}

// ---------------------------------------------------------------------------
// Materials. Every table is indexed by the material id of the surface.
// ---------------------------------------------------------------------------

inline ::gl::vec3
albedo(unsigned id) {
  return ::gl::vec3(ALBEDO[id][0], ALBEDO[id][1], ALBEDO[id][2]);
}

// ---------------------------------------------------------------------------
// Volume passes
// ---------------------------------------------------------------------------

// A triangle projects along its dominant axis. Emitters win the key
// comparison, so the light quad keeps its voxels at the ceiling.
template<class Write>
void voxelize_triangle(vec3 p0, vec3 p1, vec3 p2, unsigned material,
                       vec3 voxelMin, vec3 voxelScale,
                       int const (&lo)[3], int const (&hi)[3], Write write) {
  vec3 cr = cross(p1 - p0, p2 - p0);
  float ax = ::std::fabs(cr.x), ay = ::std::fabs(cr.y), az = ::std::fabs(cr.z);

  int axis;
  if (ax >= ay && ax >= az)
    axis = 0;
  else if (ay >= az)
    axis = 1;
  else
    axis = 2;

  float area3d = axis == 0 ? ax : axis == 1 ? ay : az;

  if (area3d < 1e-12f)
    return;

  vec3 n = ::gl::normalize(cr);
  int u = axis == 0 ? 1 : 0;
  int v = axis == 2 ? 1 : 2;

  float q0u = (p0.comp(u) - voxelMin.comp(u)) * voxelScale.comp(u);
  float q0v = (p0.comp(v) - voxelMin.comp(v)) * voxelScale.comp(v);
  float q1u = (p1.comp(u) - voxelMin.comp(u)) * voxelScale.comp(u);
  float q1v = (p1.comp(v) - voxelMin.comp(v)) * voxelScale.comp(v);
  float q2u = (p2.comp(u) - voxelMin.comp(u)) * voxelScale.comp(u);
  float q2v = (p2.comp(v) - voxelMin.comp(v)) * voxelScale.comp(v);

  float area = (q1u - q0u) * (q2v - q0v) - (q1v - q0v) * (q2u - q0u);

  if (::std::fabs(area) < 1e-12f)
    return;

  int i0 = int(::std::floor(::std::min(q0u, ::std::min(q1u, q2u))));
  int i1 = int(::std::ceil(::std::max(q0u, ::std::max(q1u, q2u))));
  int j0 = int(::std::floor(::std::min(q0v, ::std::min(q1v, q2v))));
  int j1 = int(::std::ceil(::std::max(q0v, ::std::max(q1v, q2v))));

  i0 = ::std::max(i0, lo[u]);
  j0 = ::std::max(j0, lo[v]);
  i1 = ::std::min(i1, hi[u] - 1);
  j1 = ::std::min(j1, hi[v] - 1);

  unsigned nx = quantize(n.x), ny = quantize(n.y), nz = quantize(n.z);
  unsigned key = (material == unsigned(LIGHT) ? 0x80000000u : 0u)
               | (nx << 23) | (ny << 15) | (nz << 7) | (material & 0x7Fu);

  for (int j=j0; j<=j1; ++j) {
    for (int i=i0; i<=i1; ++i) {
      float cx = float(i) + 0.5f, cy = float(j) + 0.5f;

      float w0 = ((q1u - cx) * (q2v - cy) - (q1v - cy) * (q2u - cx)) / area;
      float w1 = ((q2u - cx) * (q0v - cy) - (q2v - cy) * (q0u - cx)) / area;

      if (w0 < 0.0f || w1 < 0.0f || w0 + w1 > 1.0f)
        continue;

      float w2 = 1.0f - w0 - w1;
      float depth = w0 * p0.comp(axis) + w1 * p1.comp(axis) + w2 * p2.comp(axis);
      int k = int(::std::floor((depth - voxelMin.comp(axis)) * voxelScale.comp(axis)));

      if (k < lo[axis] || k >= hi[axis])
        continue;

      int index[3] = { 0, 0, 0 };
      index[axis] = k;
      index[u] = i;
      index[v] = j;

      write(index[0], index[1], index[2], key);
    }
  }
}

// Box queries enumerate each brick's candidate triangles. A brick owns its
// voxels, so its projection writes need no atomic operations.
void voxelize_bricks(::gl::Tracing const& scene, Volume& volume) {
  constexpr int edge = 8;
  int dim = int(volume.dim);
  int bricks = (dim + edge - 1) / edge;
  vec3 padding = 0.001f / volume.voxel_scale;
  ::gl::parallel_for(std::size_t(bricks) * bricks * bricks, [&](std::size_t i) {
    int lo[] = {int(i % bricks) * edge, int(i / bricks % bricks) * edge,
                int(i / (bricks * bricks)) * edge};
    int hi[] = {std::min(lo[0] + edge, dim), std::min(lo[1] + edge, dim),
                std::min(lo[2] + edge, dim)};
    vec3 box_min = volume.lo + vec3(float(lo[0]), float(lo[1]), float(lo[2])) / volume.voxel_scale;
    vec3 box_max = volume.lo + vec3(float(hi[0]), float(hi[1]), float(hi[2])) / volume.voxel_scale;
    ::gl::BoxQuery query;
    query.initialize(scene, MASK_ALL, box_min - padding, box_max + padding,
                     ::gl::BoxQuery::Mode::Candidates);
    while (query.proceed()) {
      auto const& triangle = query.triangle();
      voxelize_triangle(triangle[0], triangle[1], triangle[2], query.instance(),
                        volume.lo, volume.voxel_scale, lo, hi,
        [&](int x, int y, int z, unsigned key) {
          auto& voxel = volume.keys[(std::size_t(z) * dim + y) * dim + x];
          voxel = std::max(voxel, key);
        });
    }
  });
}

// Streaming all triangles is the comparison path for a full rebuild.
void voxelize_scene(::gl::Tracing const& scene, Volume& volume) {
  int dim = int(volume.dim);
  int lo[] = {0, 0, 0}, hi[] = {dim, dim, dim};
  for (unsigned material = 0; material < scene.geometry_count; ++material) {
    auto const& geometry = scene.geometries[material];
    ::gl::parallel_for(geometry.primitive_count, [&](std::size_t i) {
      auto [a, b, c] = ::gl::detail::tracing::triangle(geometry, unsigned(i));
      voxelize_triangle(a, b, c, material, volume.lo, volume.voxel_scale, lo, hi,
        [&](int x, int y, int z, unsigned key) {
          ::gl::atomicMax(&volume.keys[(std::size_t(z) * dim + y) * dim + x], key);
        });
    }, 256);
  }
}

// One invocation per batch of voxels. Empty voxels cost a load and a branch.
// An occupied voxel shades its surface and writes the premultiplied radiance
// and opacity as RGBA8.
template<typename T>
struct InjectShader {
  COMPUTE_SHADER(InjectShader, T, 64, 1, 1);

  UNIFORM(voxelCount, unsigned);
  UNIFORM(voxelMin, vec3);
  UNIFORM(voxelScale, vec3);
  UNIFORM(volumeDim, unsigned);
  UNIFORM(lightCenter, vec3);
  UNIFORM(lightRadiance, float);
  BUFFER(keys, unsigned const*);
  BUFFER(radiance, unsigned char*);

  void main() {
    unsigned start = gl_GlobalInvocationID.x * 64u;
    unsigned end = ::std::min(start + 64u, voxelCount);

    for (unsigned s=start; s<end; ++s) {
      unsigned key = keys[s];

      if (key == 0u)
        continue;

      unsigned mat = key & 0x7Fu;

      if (mat >= MATERIAL_COUNT)
        mat = WALL;

      vec3 n(float((key >> 23) & 0xFFu) * (2.0f / 255.0f) - 1.0f,
             float((key >> 15) & 0xFFu) * (2.0f / 255.0f) - 1.0f,
             float((key >> 7) & 0xFFu) * (2.0f / 255.0f) - 1.0f);
      float len = ::gl::length(n);
      n = len > 1e-6f ? n / len : vec3(0.0f, 1.0f, 0.0f);

      unsigned x = s % volumeDim;
      unsigned y = (s / volumeDim) % volumeDim;
      unsigned z = s / (volumeDim * volumeDim);

      vec3 cell(1.0f / voxelScale.x, 1.0f / voxelScale.y, 1.0f / voxelScale.z);
      vec3 p(voxelMin.x + (float(x) + 0.5f) * cell.x,
             voxelMin.y + (float(y) + 0.5f) * cell.y,
             voxelMin.z + (float(z) + 0.5f) * cell.z);

      vec3 albedo(ALBEDO[mat][0], ALBEDO[mat][1], ALBEDO[mat][2]);

      float opacity = ::std::pow(1.0f - TRANSPARENCY[mat], 4.0f);
      vec3 radiance_value(0.0f);

      if (mat == LIGHT) {
        radiance_value = vec3(lightRadiance);
      } else {
        // The reference injects the direct light of the point without an
        // occlusion test. The indirect light then bleeds, which softens the
        // room. The direct light of a pixel still casts its own shadow rays.
        vec3 toLight = lightCenter - p;
        float distance = ::gl::length(toLight);
        vec3 l = toLight / ::std::max(distance, 1e-6f);

        vec3 face = n;
        if (::gl::dot(face, l) < 0.0f)
          face = -face;

        float cos_surface = ::std::max(::gl::dot(face, l), 0.0f);
        // Bounded attenuation. The light near the lamp does not saturate the
        // 8-bit channel.
        float d = distance * 1.1f;
        radiance_value = albedo * (lightRadiance * cos_surface / (1.0f + d * d));
      }

      vec3 premultiplied = radiance_value * opacity;
      float channel[4] = { premultiplied.x, premultiplied.y, premultiplied.z,
                           opacity };

      for (int c=0; c<4; ++c) {
        float q = channel[c] * 255.0f + 0.5f;
        radiance[s * 4 + c] = (unsigned char)(q < 0.0f ? 0.0f
                                            : (q > 255.0f ? 255.0f : q));
      }
    }

    return;
  }
};

// One invocation per batch of destination texels. A 2x2x2 box filter keeps the
// radiance premultiplied. The eight samples are summed as integers and rounded,
// so the 8-bit storage does not drift toward zero with every level.
template<typename T>
struct MipShader {
  COMPUTE_SHADER(MipShader, T, 64, 1, 1);

  UNIFORM(srcDim, unsigned);
  UNIFORM(dstDim, unsigned);
  UNIFORM(srcOffset, unsigned);
  UNIFORM(dstOffset, unsigned);
  UNIFORM(dstCount, unsigned);
  BUFFER(volume, unsigned char*);

  void main() {
    unsigned start = gl_GlobalInvocationID.x * 64u;
    unsigned end = ::std::min(start + 64u, dstCount);

    for (unsigned i=start; i<end; ++i) {
      unsigned x = i % dstDim;
      unsigned y = (i / dstDim) % dstDim;
      unsigned z = i / (dstDim * dstDim);
      unsigned acc[4] = { 0u, 0u, 0u, 0u };

      for (unsigned dz=0; dz<2; ++dz) {
        for (unsigned dy=0; dy<2; ++dy) {
          for (unsigned dx=0; dx<2; ++dx) {
            unsigned sx = ::std::min(2 * x + dx, srcDim - 1);
            unsigned sy = ::std::min(2 * y + dy, srcDim - 1);
            unsigned sz = ::std::min(2 * z + dz, srcDim - 1);
            unsigned src = srcOffset + ((sz * srcDim + sy) * srcDim + sx) * 4u;

            for (int c=0; c<4; ++c)
              acc[c] += volume[src + c];
          }
        }
      }

      unsigned dst = dstOffset + i * 4u;

      for (int c=0; c<4; ++c)
        volume[dst + c] = (unsigned char)((acc[c] + 4u) / 8u);
    }

    return;
  }
};

// ---------------------------------------------------------------------------
// Find and shade the visible surface of every output pixel.

template<typename T>
struct ShadeShader {
  COMPUTE_SHADER(ShadeShader, T, 64, 1, 1);

  UNIFORM(camera, Camera);
  UNIFORM(scene, ::gl::Tracing);
  UNIFORM(lightCenter, vec3);
  UNIFORM(lightRadiance, float);
  UNIFORM(voxelMin, vec3);
  UNIFORM(voxelInvSize, vec3);
  UNIFORM(voxelSize, float);
  UNIFORM(shadowOn, bool);
  UNIFORM(giOn, bool);
  UNIFORM(glossyOn, bool);
  UNIFORM(bounceOn, bool);
  UNIFORM(volume, ::gl::Texture3DRgba8 const*);
  UNIFORM(opacity, ::gl::Texture3DAlpha8 const*);
  UNIFORM(shadowSteps, ShadowSteps const*);
  UNIFORM(coneSteps, ConeSchedule const*);
  UNIFORM(specularSteps, SpecularSchedule const*);
  BUFFER(color, unsigned char*);

  static constexpr unsigned pixels_per_invocation = 16;

  void main() {
    // One invocation takes a run of pixels, so the dispatch of a full frame
    // stays small.
    unsigned start = gl_GlobalInvocationID.x * pixels_per_invocation;
    unsigned end = ::std::min(start + pixels_per_invocation, camera.width * camera.height);

    for (unsigned index=start; index<end; ++index) {
      unsigned i = index % camera.width;
      unsigned j = index / camera.width;
      unsigned char* dst = color + index * 4;

      vec3 ray = camera.ray(i, j);
      ::gl::RayQuery hit;
      if (!trace_primary(hit, scene, camera.eye, ray)) {
        dst[0] = CLEAR_B;
        dst[1] = CLEAR_G;
        dst[2] = CLEAR_R;
        dst[3] = 0xFFu;
        continue;
      }

      unsigned id = hit.instance();
      if (id == unsigned(LIGHT)) {
        auto light = ::gl::unorm8(::std::pow(::std::max(lightRadiance, 0.0f), 1.0f / 2.2f));
        dst[0] = dst[1] = dst[2] = light;
        dst[3] = 0xFFu;
        continue;
      }

      vec3 p = hit.position();
      vec3 n = hit.shading_normal();
      vec3 wi = ::gl::normalize(ray);
      if (::gl::dot(n, wi) > 0.0f)
        n = -n;

      vec3 to_light = lightCenter - p;
      float distance = ::gl::length(to_light);
      vec3 light_dir = distance > 0.0f ? to_light / distance : vec3(0.0f);
      float kd = DIFFUSE_REFLECTIVITY[id];
      vec3 alb = albedo(id);
      float reflectivity = REFLECTIVITY[id];
      float diffusion = SPECULAR_DIFFUSION[id];
      float transparency = TRANSPARENCY[id];

      vec3 color(0.0f);
      if (giOn && kd * (1.0f - transparency) > 0.01f)
        color += trace_indirect(*volume, p, n, voxelMin, voxelInvSize,
                                voxelSize, *coneSteps)
               * (alb + vec3(0.001f)) * kd;

      vec3 reflected = ::gl::normalize(::gl::reflect(wi, n));
      if (glossyOn && reflectivity * (1.0f - transparency) > 0.01f)
        color += trace_specular(*volume, p, n, reflected, voxelMin,
                                voxelInvSize, voxelSize, specularSteps[id])
               * alb * reflectivity;

      vec3 refracted(0.0f);
      if (transparency > 0.01f) {
        refracted = refract_dir(wi, n);
        if (bounceOn) {
          vec3 middle = (alb + vec3(1.0f, 1.0f, 1.0f)) * 0.5f;
          vec3 glass_tint = alb + (middle - alb) * transparency;
          vec3 transmitted = trace_specular(
            *volume, p, n, refracted, voxelMin, voxelInvSize, voxelSize,
            specularSteps[id]) * glass_tint;
          color = color + (transmitted - color) * transparency;
        }
      }

      float diffuse_angle = ::std::max(::gl::dot(n, light_dir), 0.0f);
      float reflection_angle = ::std::max(::gl::dot(reflected, light_dir), 0.0f);
      float refractive_angle = transparency > 0.01f
        ? transparency * ::std::max(::gl::dot(refracted, light_dir), 0.0f)
        : 0.0f;
      float specular_angle = ::std::max(reflection_angle, refractive_angle);
      float shadow = 1.0f;
      // Trace only when a direct diffuse or specular/refractive term actually
      // contributes, so a pure specular material (kd = 0) is still shadowed.
      if (shadowOn && distance > 1e-6f &&
          (diffuse_angle * kd * (1.0f - transparency) +
           specular_angle * reflectivity) > 0.0f)
        shadow = trace_shadow(*opacity, *shadowSteps, p, n, light_dir,
                              distance, voxelMin, voxelInvSize, voxelSize);

      // Shadow is a visibility factor in [0, 1]. It scales the direct light,
      // it does not clamp the angle.
      diffuse_angle *= shadow;
      float falloff = distance * 1.1f;
      float attenuation = 1.0f / (1.0f + falloff * falloff);
      float light = lightRadiance * attenuation * 0.96f;
      float phong = 1.0f / (1.0f + 0.25f * diffusion);
      // The specular lobe takes the unoccluded angle; shadow scales the result
      // instead of shrinking the angle before the pow.
      float glint = 4.0f * ::std::pow(specular_angle, phong * 65.0f);
      glint *= shadow;
      float direct_diffuse = diffuse_angle * (1.0f - transparency);
      color += light * alb * (kd * direct_diffuse + reflectivity * glint);

      // Gamma only. The reference has no tone curve, so the walls keep their
      // saturated colour.
      float gamma = 1.0f / 2.2f;
      float r = ::std::pow(::std::max(color.x, 0.0f), gamma);
      float g = ::std::pow(::std::max(color.y, 0.0f), gamma);
      float b = ::std::pow(::std::max(color.z, 0.0f), gamma);

      dst[0] = ::gl::unorm8(b);
      dst[1] = ::gl::unorm8(g);
      dst[2] = ::gl::unorm8(r);
      dst[3] = 0xFFu;
    }

    return;
  }
};

// Each compute program keeps its own interface, so each one links into its
// own pipeline. The aliases exist only as pipeline and descriptor-set
// template arguments.
using ShadeProgram = ::gl::ComputeProgram<T, ShadeShader>;
using InjectProgram = ::gl::ComputeProgram<T, InjectShader>;
using MipProgram = ::gl::ComputeProgram<T, MipShader>;

::gl::vec3
bounds_center(cbox::Mesh const& mesh) {
  ::gl::vec3 lo(1e30f), hi(-1e30f);

  for (::gl::vec3 const& p : mesh.position) {
    lo.x = ::std::min(lo.x, p.x);
    lo.y = ::std::min(lo.y, p.y);
    lo.z = ::std::min(lo.z, p.z);
    hi.x = ::std::max(hi.x, p.x);
    hi.y = ::std::max(hi.y, p.y);
    hi.z = ::std::max(hi.z, p.z);
  }

  return (lo + hi) * 0.5f;
}

} // namespace

struct Renderer::Impl {
  std::string asset_dir;
  int width = 0;
  int height = 0;
  unsigned voxel_dim = 64;

  std::size_t triangles = 0;
  ::gl::TracingBuilder builder;
  ::gl::Tracing scene{};

  vct::Volume volume;
  ::gl::Texture3DRgba8 volume_packed;
  ::gl::Texture3DAlpha8 opacity;
  ConeSchedule cone_schedule;
  SpecularSchedule specular_schedule[MATERIAL_COUNT];
  ShadowSteps shadow_schedule;
  ::gl::Texture3DRgba8 const* volume_packed_ptr = &volume_packed;
  ::gl::Texture3DAlpha8 const* opacity_ptr = &opacity;
  ConeSchedule const* cone_schedule_ptr = &cone_schedule;
  SpecularSchedule const* specular_schedule_ptr = specular_schedule;
  ShadowSteps const* shadow_steps_ptr = &shadow_schedule;

  // Three compute programs with distinct interfaces stay three pipelines.
  // Each descriptor set binds exactly one pipeline's reflected fields. The
  // command buffer snapshots binding addresses at record time and the
  // shader reads the pointees at submit, so every bound variable below is
  // a stable member that never changes storage.
  ::std::unique_ptr<::gl::ComputePipeline<ShadeProgram>> shade_pipeline;
  ::std::unique_ptr<::gl::ComputePipeline<InjectProgram>> inject_pipeline;
  ::std::unique_ptr<::gl::ComputePipeline<MipProgram>> mip_pipeline;
  ::gl::DescriptorSet<ShadeProgram> shade_descriptors;
  ::gl::DescriptorSet<InjectProgram> inject_descriptors;
  ::gl::DescriptorSet<MipProgram> mip_descriptors;
  ::gl::CommandBuffer commands;
  ::gl::Queue queue;

  // Inject slots. The volume vectors keep this size from build() onward, so
  // the data addresses written in build_volume() stay valid.
  unsigned inject_voxel_count = 0;
  unsigned const* inject_keys_ptr = nullptr;
  unsigned char* inject_radiance_ptr = nullptr;

  // Mip slots. Every level shares the radiance buffer; only the level
  // values change, and each level records and submits on its own.
  unsigned mip_src_dim = 1;
  unsigned mip_dst_dim = 1;
  unsigned mip_src_offset = 0;
  unsigned mip_dst_offset = 0;
  unsigned mip_dst_count = 0;
  unsigned char* mip_volume_ptr = nullptr;

  // Uniform storage. Pointers handed to the programs must stay valid.
  Camera camera;
  vec3 voxel_lo;
  vec3 voxel_inv;
  float voxel_size_plain = 0.0f; // world voxel size, set in build()
  vec3 light_center_plain;
  float light_radiance_plain = 1.0f;

  // The reference camera looks straight ahead from (0, 0.06, 2.4). That
  // framing puts the lamp and the models where the reference image has them.
  ::gl::vec3 target = ::gl::vec3(0.0f, 0.06f, 0.0f);
  float yaw = 0.0f;
  float pitch = 0.0f;
  float distance = 2.4f;
  bool auto_rotate = false;
  bool shadows = true;
  bool bounce = true;
  bool gi = true;
  bool glossy = true;

  Stats stats;

  // A still camera and a still scene give the same frame again. The renderer
  // keeps the last result and copies it back, so a still view costs one copy
  // instead of a full trace. `cache_enabled` stays off for timing runs.
  unsigned char *color_ptr = nullptr;

  bool cache_enabled = false;
  bool cache_valid = false;
  ::std::vector<unsigned char> cache;
  ::gl::vec3 cache_eye = ::gl::vec3(1e30f);
  ::gl::vec3 cache_target = ::gl::vec3(1e30f);
  bool cache_flags[4] = { false, false, false, false };

  void build();
  void build_volume();
  bool box_voxelization = false;
  void update_uniforms();
};

void
Renderer::Impl::build() {
  using clock = ::std::chrono::steady_clock;
  auto const start = clock::now();
  // The reference scene: five walls of the Cornell box, the dragon, the bunny,
  // the glass bunny and the light quad. The two boxes of the object file stay
  // out of the scene.
  std::string dir = asset_dir;

  if (!dir.empty() && dir.back() != '/')
    dir += '/';

  ::gl::vec3 scene_lo(1e30f), scene_hi(-1e30f);

  cbox::Mesh meshes[MATERIAL_COUNT];
  if (!load_scene(dir, REFERENCE_PLACEMENTS, std::size(REFERENCE_PLACEMENTS),
                  meshes))
    throw std::runtime_error("cannot load scene from " + dir);
  auto const loaded = clock::now();
  scene = build_tracing(builder, meshes);
  auto const built = clock::now();
  stats.load_ms = ::std::chrono::duration<double, std::milli>(loaded - start).count();
  stats.bvh_ms = ::std::chrono::duration<double, std::milli>(built - loaded).count();

  for (auto const& mesh : meshes) {
    triangles += mesh.triangles();
    for (::gl::vec3 const& p : mesh.position) {
      scene_lo.x = ::std::min(scene_lo.x, p.x);
      scene_lo.y = ::std::min(scene_lo.y, p.y);
      scene_lo.z = ::std::min(scene_lo.z, p.z);
      scene_hi.x = ::std::max(scene_hi.x, p.x);
      scene_hi.y = ::std::max(scene_hi.y, p.y);
      scene_hi.z = ::std::max(scene_hi.z, p.z);
    }
  }

  // Fit the volume to the scene with one voxel of padding.
  vec3 size = scene_hi - scene_lo;
  float pad = ::std::max(size.x, ::std::max(size.y, size.z)) / float(voxel_dim);
  volume.reset(voxel_dim, scene_lo - vec3(pad), scene_hi + vec3(pad));

  ::gl::vec3 center = bounds_center(meshes[LIGHT]);
  // The reference point light hangs below the emissive quad.
  center.y -= 0.38f;
  light_center_plain = center;
  // The light strength is one. The volume stores 8-bit channels, and the lamp
  // voxel is white. A larger value would clip the floor below the lamp.
  light_radiance_plain = 1.0f;

  voxel_lo = volume.lo;
  voxel_inv = volume.inv_size;
  // World voxel size: the largest bounds axis over dim. Schedule distances,
  // cone radii and shadow cutoffs are world space, so this must match the
  // bounds, not 1/dim. For non-cubic bounds it is a conservative scalar: the
  // largest axis, not each axis's exact length.
  voxel_size_plain = volume.cell;
  cone_schedule = make_cone_schedule(voxel_size_plain, volume.levels - 1);
  for (std::uint32_t m=0; m<MATERIAL_COUNT; ++m)
    specular_schedule[m] = make_specular_schedule(
      SPECULAR_DIFFUSION[m], voxel_size_plain, volume.levels - 1);

  // The pipelines own one program each. A descriptor set stores the address
  // of each host variable; the shader reads the value at submit, so the
  // slots below keep their addresses for the life of the renderer.
  shade_pipeline = ::std::make_unique<::gl::ComputePipeline<ShadeProgram>>(ShadeProgram());
  inject_pipeline = ::std::make_unique<::gl::ComputePipeline<InjectProgram>>(InjectProgram());
  mip_pipeline = ::std::make_unique<::gl::ComputePipeline<MipProgram>>(MipProgram());

  shade_descriptors.set_uniform("camera", &camera);
  shade_descriptors.set_uniform("scene", &scene);
  shade_descriptors.set_uniform("lightCenter", &light_center_plain);
  shade_descriptors.set_uniform("lightRadiance", &light_radiance_plain);
  shade_descriptors.set_uniform("voxelMin", &voxel_lo);
  shade_descriptors.set_uniform("voxelInvSize", &voxel_inv);
  shade_descriptors.set_uniform("voxelSize", &voxel_size_plain);
  shade_descriptors.set_uniform("shadowOn", &shadows);
  shade_descriptors.set_uniform("giOn", &gi);
  shade_descriptors.set_uniform("glossyOn", &glossy);
  shade_descriptors.set_uniform("bounceOn", &bounce);
  shade_descriptors.set_uniform("volume", &volume_packed_ptr);
  shade_descriptors.set_uniform("opacity", &opacity_ptr);
  shade_descriptors.set_uniform("shadowSteps", &shadow_steps_ptr);
  shade_descriptors.set_uniform("coneSteps", &cone_schedule_ptr);
  shade_descriptors.set_uniform("specularSteps", &specular_schedule_ptr);
  shade_descriptors.set_buffer("color", &color_ptr);

  inject_descriptors.set_uniform("voxelCount", &inject_voxel_count);
  inject_descriptors.set_uniform("voxelMin", &voxel_lo);
  inject_descriptors.set_uniform("voxelScale", &volume.voxel_scale);
  inject_descriptors.set_uniform("volumeDim", &voxel_dim);
  inject_descriptors.set_uniform("lightCenter", &light_center_plain);
  inject_descriptors.set_uniform("lightRadiance", &light_radiance_plain);
  inject_descriptors.set_buffer("keys", &inject_keys_ptr);
  inject_descriptors.set_buffer("radiance", &inject_radiance_ptr);

  mip_descriptors.set_uniform("srcDim", &mip_src_dim);
  mip_descriptors.set_uniform("dstDim", &mip_dst_dim);
  mip_descriptors.set_uniform("srcOffset", &mip_src_offset);
  mip_descriptors.set_uniform("dstOffset", &mip_dst_offset);
  mip_descriptors.set_uniform("dstCount", &mip_dst_count);
  mip_descriptors.set_buffer("volume", &mip_volume_ptr);

  build_volume();
}

void
Renderer::Impl::build_volume() {
  using clock = ::std::chrono::steady_clock;
  auto const start = clock::now();

  volume.clear();
  auto const cleared = clock::now();

  // The volume vectors keep this size from build() onward, so the data
  // addresses below stay valid for every later submit.
  inject_voxel_count = unsigned(volume.voxel_count());
  inject_keys_ptr = reinterpret_cast<unsigned const*>(volume.keys.data());
  inject_radiance_ptr = volume.radiance.data();
  mip_volume_ptr = volume.radiance.data();

  if (box_voxelization)
    voxelize_bricks(scene, volume);
  else
    voxelize_scene(scene, volume);
  auto const voxelized = clock::now();

  // One invocation shades 64 voxels, so the dispatch counts workgroups.
  // Submit is synchronous: injection finishes before the mips read it.
  commands.reset();
  commands.bind_pipeline(*inject_pipeline);
  commands.bind_descriptor_set(inject_descriptors);
  commands.dispatch(((inject_voxel_count + 63) / 64 + 63) / 64);
  queue.submit(commands);
  auto const injected = clock::now();

  // Every level writes the shared slots, then records and submits on its
  // own. The next level may only rewrite the slots after this submit: the
  // shader reads them at execution, and a recording snapshots the slot
  // addresses, not their values.
  for (int l=1; l<volume.levels; ++l) {
    mip_src_dim = ::std::max(1u, voxel_dim >> (l - 1));
    mip_dst_dim = ::std::max(1u, voxel_dim >> l);
    mip_src_offset = unsigned(volume.offset[std::size_t(l - 1)]);
    mip_dst_offset = unsigned(volume.offset[std::size_t(l)]);
    mip_dst_count = mip_dst_dim * mip_dst_dim * mip_dst_dim;

    commands.reset();
    commands.bind_pipeline(*mip_pipeline);
    commands.bind_descriptor_set(mip_descriptors);
    commands.dispatch(((mip_dst_count + 63) / 64 + 63) / 64);
    queue.submit(commands);
  }

  volume_packed.build(volume.texture);
  opacity.build(volume.texture);
  shadow_schedule = shadow_steps(opacity.levels(), voxel_size_plain);

  auto const end = clock::now();
  stats.build_ms = ::std::chrono::duration<double, std::milli>(end - start).count();

  auto ms = [](clock::time_point a, clock::time_point b) {
    return ::std::chrono::duration<double, std::milli>(b - a).count();
  };
  stats.voxelize_ms = ms(cleared, voxelized);
  stats.inject_ms = ms(voxelized, injected);
  stats.mip_ms = ms(injected, end);
}

void
Renderer::Impl::update_uniforms() {
  float const cp = ::std::cos(pitch);
  ::gl::vec3 p(target.x + distance * cp * ::std::sin(yaw),
               target.y + distance * ::std::sin(pitch),
               target.z + distance * cp * ::std::cos(yaw));

  ::gl::vec3 forward = ::gl::normalize(target - p);
  ::gl::vec3 right = ::gl::normalize(
    ::gl::cross(forward, ::gl::vec3(0.0f, 1.0f, 0.0f)));

  camera.eye = p;
  camera.right = right;
  camera.up = ::gl::cross(right, forward);
  camera.forward = forward;
  camera.aspect = float(width) / float(height);
  camera.width = unsigned(width);
  camera.height = unsigned(height);

}

Renderer::Renderer(std::string asset_dir, int width, int height, unsigned voxel_dim,
                   bool box_voxelization)
  : impl_(new Impl) {
  impl_->asset_dir = ::std::move(asset_dir);
  impl_->width = width;
  impl_->height = height;
  impl_->voxel_dim = voxel_dim;
  impl_->box_voxelization = box_voxelization;

  impl_->build();
}

Renderer::~Renderer() = default;

void
Renderer::render(unsigned char (*bgra)[4], float dt) {
  Impl &im = *impl_;

  auto const start = ::std::chrono::steady_clock::now();

  if (im.auto_rotate)
    im.yaw += dt * 0.2f;
  im.update_uniforms();

  auto const size = ::std::size_t(im.width) * im.height * 4;
  auto const eye_now = im.camera.eye;

  if (im.cache_enabled && im.cache_valid
      && eye_now.x == im.cache_eye.x && eye_now.y == im.cache_eye.y
      && eye_now.z == im.cache_eye.z
      && im.target.x == im.cache_target.x && im.target.y == im.cache_target.y
      && im.target.z == im.cache_target.z
      && im.shadows == im.cache_flags[0] && im.glossy == im.cache_flags[1]
      && im.bounce == im.cache_flags[2] && im.gi == im.cache_flags[3]) {
    ::std::memcpy(bgra, im.cache.data(), size);
    im.stats.frame_ms = ::std::chrono::duration<double, ::std::milli>(
      ::std::chrono::steady_clock::now() - start).count();
    im.stats.cached = true;
    return;
  }

  std::size_t const pixels = ::std::size_t(im.width) * im.height;
  im.color_ptr = &bgra[0][0];

  constexpr unsigned group_pixels = ShadeShader<T>::gl_LocalSizeX
                                  * ShadeShader<T>::pixels_per_invocation;
  auto const shade_start = ::std::chrono::steady_clock::now();
  // Record fresh every frame: the color buffer, the camera and the flags
  // change per frame. A compute dispatch runs outside render passes, and
  // submit is synchronous, so the pixels are complete when it returns.
  im.commands.reset();
  im.commands.bind_pipeline(*im.shade_pipeline);
  im.commands.bind_descriptor_set(im.shade_descriptors);
  im.commands.dispatch(unsigned((pixels + group_pixels - 1) / group_pixels));
  im.queue.submit(im.commands);
  auto const end = ::std::chrono::steady_clock::now();

  auto ms = [](::std::chrono::steady_clock::time_point a,
               ::std::chrono::steady_clock::time_point b) {
    return ::std::chrono::duration<double, ::std::milli>(b - a).count();
  };

  im.stats.shade_ms = ms(shade_start, end);

  if (im.cache_enabled) {
    im.cache.assign(reinterpret_cast<unsigned char *>(bgra),
                    reinterpret_cast<unsigned char *>(bgra) + size);
    im.cache_eye = eye_now;
    im.cache_target = im.target;
    im.cache_flags[0] = im.shadows;
    im.cache_flags[1] = im.glossy;
    im.cache_flags[2] = im.bounce;
    im.cache_flags[3] = im.gi;
    im.cache_valid = true;
  }

  im.stats.frame_ms =
    ::std::chrono::duration<double, ::std::milli>(end - start).count();
  im.stats.cached = false;
}

void
Renderer::set_cache(bool on) {
  impl_->cache_enabled = on;

  if (!on)
    impl_->cache_valid = false;
}

void
Renderer::orbit(float dx, float dy) {
  impl_->yaw -= dx * 0.005f;
  impl_->pitch = ::std::clamp(impl_->pitch + dy * 0.005f, -0.5f, 0.9f);
}

void
Renderer::zoom(float amount) {
  impl_->distance = ::std::clamp(impl_->distance * (1.0f - amount * 0.1f), 1.2f, 4.0f);
}

void
Renderer::set_auto_rotate(bool on) { impl_->auto_rotate = on; }
bool
Renderer::auto_rotate() const { return impl_->auto_rotate; }

void
Renderer::set_shadows(bool on) { impl_->shadows = on; }
bool
Renderer::shadows() const { return impl_->shadows; }

void
Renderer::set_bounce(bool on) { impl_->bounce = on; }
bool
Renderer::bounce() const { return impl_->bounce; }

void
Renderer::set_gi(bool on) { impl_->gi = on; }
bool
Renderer::gi() const { return impl_->gi; }

void
Renderer::set_glossy(bool on) { impl_->glossy = on; }
bool
Renderer::glossy() const { return impl_->glossy; }

int
Renderer::width() const { return impl_->width; }

int
Renderer::height() const { return impl_->height; }

Renderer::Info
Renderer::info() const {
  return { MATERIAL_COUNT, impl_->triangles, impl_->voxel_dim,
           impl_->volume.voxel_count() };
}

Renderer::Stats
Renderer::stats() const { return impl_->stats; }

} // namespace vct
