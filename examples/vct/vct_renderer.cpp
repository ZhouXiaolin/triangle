#include "vct_renderer.hpp"

#include "../cornell_box/obj.hpp"
#include "materials.hpp"
#include "scene.hpp"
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
using mat4 = ::gl::mat<4,4,T>;

// ---------------------------------------------------------------------------
// Shading helpers. The cone tracer is the reference implementation's march.
// Its constants are in world units: the room is two units wide, so one
// reference voxel is 1/64 of a unit.
// ---------------------------------------------------------------------------

constexpr float VOXEL = 1.0f / 64.0f;

// The ray query takes a mask. Every instance carries this one, so the mask
// keeps no surface out of the reflection.
constexpr std::uint32_t MASK_SCENE = 0x01u;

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

// One diffuse cone accumulates radiance over the reference march.
inline ::gl::vec3
trace_cone(::gl::Texture3D const& volume, ::gl::vec3 const& from,
           ::gl::vec3 const& direction, ::gl::vec3 const& lo,
           ::gl::vec3 const& inv) {
  struct Step { float distance, lod, weight, inverse_radius; };
  static auto const steps = [] {
    constexpr float spread = 0.325f;
    std::vector<Step> result;
    float distance = VOXEL * 12.5f;
    for (int i=0; i<40 && distance<1.414213f; ++i) {
      float level = ::std::log2(1.0f + spread * distance / VOXEL);
      float step = (level + 1.0f) * (level + 1.0f);
      result.push_back({distance, ::std::min(level, 5.4f), 0.075f * step,
                        2.0f / (spread * distance)});
      distance += step * VOXEL * 2.0f;
    }
    return result;
  }();

  ::gl::vec4 acc(0.0f);
  auto extent = 1.0f / inv;
  for (auto const& step : steps) {
    if (acc.w >= 1.0f)
      break;

    ::gl::vec3 uv = (from + direction * step.distance - lo) * inv;
    // The cone footprint can still overlap the volume after its centre
    // leaves it. Fade the clamped sample over that remaining radius.
    float weight = 1.0f;
    if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f ||
        uv.z < 0.0f || uv.z > 1.0f) {
      auto outside = ::gl::max(::gl::max(-uv, uv - 1.0f), 0.0f);
      auto overlap = ::gl::max(1.0f - outside * extent * step.inverse_radius, 0.0f);
      weight = overlap.x * overlap.y * overlap.z;
      if (weight <= 0.0f)
        continue;
    }

    ::gl::vec4 s = ::gl::texture3d(volume, uv, step.lod);
    float occlusion = 1.0f - s.w;
    acc += s * (step.weight * weight * occlusion * occlusion);
  }

  // `pow(x, 1.5)` is `x * sqrt(x)`, and the sum is never negative here.
  ::gl::vec3 x = ::gl::vec3(::std::max(acc.x * 2.0f, 0.0f),
                            ::std::max(acc.y * 2.0f, 0.0f),
                            ::std::max(acc.z * 2.0f, 0.0f));
  return ::gl::vec3(x.x * ::std::sqrt(x.x), x.y * ::std::sqrt(x.y),
                    x.z * ::std::sqrt(x.z));
}

// Nine diffuse cones: the normal, four at an angle and four corners. Each cone
// starts a little along its own axis, which keeps the cone bases apart.
inline ::gl::vec3
trace_indirect(::gl::Texture3D const& volume, ::gl::vec3 const& p,
               ::gl::vec3 const& n, ::gl::vec3 const& lo,
               ::gl::vec3 const& inv) {
  // The cones start a few voxels off the surface. The offset removes artifacts
  // from the dark voxels that hold the surface itself.
  ::gl::vec3 from = p + n * (VOXEL * 3.828427f);
  ::gl::vec3 o = orthogonal(n);
  ::gl::vec3 o2 = ::gl::normalize(::gl::cross(o, n));

  // The corner axes are half the length of the side axes, as in the reference.
  ::gl::vec3 corner = (o + o2) * 0.5f;
  ::gl::vec3 corner2 = (o - o2) * 0.5f;

  const float mix = 0.5f;
  const float offset = -0.01f;

  ::gl::vec3 const axis[8] = { o, -o, o2, -o2, corner, -corner, corner2, -corner2 };

  ::gl::vec3 acc = trace_cone(volume, from + n * offset, n, lo, inv);

  for (int i=0; i<8; ++i) {
    ::gl::vec3 direction = ::gl::normalize(n + axis[i] * mix);
    acc += trace_cone(volume, from + axis[i] * offset, direction, lo, inv);
  }

  return acc * 0.52f;
}

// One specular cone. The reflection blurs with the material's specular
// diffusion, so a rough surface reads a coarser mip.
inline ::gl::vec3
trace_specular(::gl::Texture3D const& volume, ::gl::vec3 const& p,
               ::gl::vec3 const& n, ::gl::vec3 const& direction,
               ::gl::vec3 const& lo, ::gl::vec3 const& inv,
               float diffusion) {
  ::gl::vec3 from = p + n * (VOXEL * 8.0f);
  ::gl::vec4 acc(0.0f);
  float distance = VOXEL * 8.0f;

  for (int i=0; i<160; ++i) {
    if (distance >= 2.5f || acc.w >= 1.0f)
      break;

    ::gl::vec3 uv = (from + direction * distance - lo) * inv;

    if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f ||
        uv.z < 0.0f || uv.z > 1.0f)
      break;

    float level = 0.1f * diffusion * ::std::log2(1.0f + distance / VOXEL);
    ::gl::vec4 s = ::gl::texture3d(volume, uv, ::std::min(level, 5.4f));

    float weight = 0.25f * (1.0f + diffusion) * (1.0f - acc.w);
    acc.x += s.x * s.w * weight;
    acc.y += s.y * s.w * weight;
    acc.z += s.z * s.w * weight;
    acc.w += 0.25f * s.w * (1.0f - acc.w);
    distance += VOXEL * (1.0f + 0.125f * level);
  }

  float gain = ::std::pow(diffusion + 1.0f, 0.8f);
  return ::gl::vec3(acc.x, acc.y, acc.z) * gain;
}

struct ShadowStep {
  struct Tap { int level; float weight; };

  float distance;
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

using ShadowSteps = ::std::array<ShadowStep,192>;

ShadowSteps
shadow_steps(int levels) {
  ShadowSteps result{};
  float distance = 3.0f * VOXEL;
  for (auto& step : result) {
    float sq = distance * distance;
    step.distance = distance;
    step.add_lod(1.0f + 0.75f * sq, levels - 1, 0.062f);
    step.add_lod(4.5f * sq, levels - 1, 0.135f);
    distance += 0.9f * VOXEL * (1.0f + 0.05f * sq);
  }
  return result;
}

// One shadow cone, as in the reference. It marches from the surface toward the
// light. Each step reads two mip levels of the cone along the axis, so the
// result is a smooth blend of the occluders near the light path. The march
// covers one voxel per step at the start and widens with the distance squared.
inline float
trace_shadow(::gl::Texture3DAlpha8 const& volume,
             ShadowSteps const& steps, ::gl::vec3 const& p,
             ::gl::vec3 const& n, ::gl::vec3 const& direction, float target,
             ::gl::vec3 const& lo, ::gl::vec3 const& inv) {
  // The offset removes the dark voxels that hold the surface itself.
  ::gl::vec3 from = p + n * 0.05f;
  const float stop = target - 16.0f * VOXEL;

  float acc = 0.0f;
  for (auto const& step : steps) {
    if (step.distance >= stop)
      break;

    ::gl::vec3 uv = (from + direction * step.distance - lo) * inv;
    if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f ||
        uv.z < 0.0f || uv.z > 1.0f)
      break;

    float s = 0.0f;
    for (unsigned i=0; i<step.count; ++i)
      s += step.taps[i].weight * volume.sample(step.taps[i].level, uv);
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

// One ray for the specular term. The hit gives the exact surface, and the
// volume gives the light that reaches it: the cone keeps the room's indirect
// light and loses the voxel steps along the way. The read uses the level that
// the march would reach at that distance, so a rough surface still blurs.
inline ::gl::vec3
trace_reflection(::gl::Tracing const& tracing, ::gl::Texture3D const& volume,
                 ::gl::vec3 const& from, ::gl::vec3 const& direction,
                 ::gl::vec3 const& lo, ::gl::vec3 const& inv,
                 float diffusion) {
  ::gl::RayQuery query;
  query.initialize(tracing, ::gl::RayQuery::FlagOpaque, MASK_SCENE,
                   from, 1e-3f, direction, 1e30f);
  while (query.proceed())
    query.confirm();

  if (!query.committed())
    return ::gl::vec3(0.0f);

  // The volume stores premultiplied radiance, so the read of the hit surface
  // already holds the light that the surface reflects. The ray needs no
  // offset and no alpha weight: a single well placed read replaces the blur
  // of the march.
  ::gl::vec3 p = query.position();
  float level = 0.1f * diffusion * ::std::log2(1.0f + query.t() / VOXEL);
  ::gl::vec4 s = ::gl::texture3d(volume, (p - lo) * inv,
                                 ::std::min(level, 5.4f));

  // The reference weights each step by `0.25 * (1 + diffusion)` and scales
  // the sum by `pow(diffusion + 1, 0.8)`. One opaque read carries the same
  // weight, so the ray and the cone agree on brightness. The stored radiance
  // is premultiplied, so the read divides by the coverage first: a coarse
  // level would otherwise fade to black where the surface is thin.
  ::gl::vec3 radiance = s.w > 1e-3f
    ? ::gl::vec3(s.x, s.y, s.z) / s.w
    : ::gl::vec3(0.0f);
  float gain = ::std::pow(diffusion + 1.0f, 0.8f);
  return radiance * (0.25f * (1.0f + diffusion) * gain);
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
// Surface data. One draw writes the world normal and the material of the
// nearest surface. The depth of the same draw holds the distance in 1/w form,
// so the shading pass rebuilds the surface point from the pixel and camera.
// ---------------------------------------------------------------------------

struct Camera {
  ::gl::vec3 eye;
  ::gl::vec3 right;
  ::gl::vec3 up;
  ::gl::vec3 forward;
  float tan_half = 0.7f;
  float aspect = 1.0f;
  unsigned width = 1;
  unsigned height = 1;
};

// The ray through the centre of a pixel. `i` counts from the left and `j` from
// row zero of the g-buffer, which holds the top of the picture. The forward
// part of the ray is one. The surface point is `eye + ray / depth` because
// the buffer stores 1/w. The depth buffer counts rows from the bottom, so
// its row for `j` is height - 1 - j.
inline ::gl::vec3
camera_ray(Camera const& c, unsigned i, unsigned j) {
  float x = (2.0f * (float(i) + 0.5f) / float(c.width) - 1.0f)
          * c.tan_half * c.aspect;
  float y = (1.0f - 2.0f * (float(j) + 0.5f) / float(c.height))
          * c.tan_half;
  return c.right * x + c.up * y + c.forward;
}

struct Surface {
  ::gl::vec3 p;
  ::gl::vec3 n;
  unsigned material = 0;
  bool hit = false;
};

// The surface of one pixel. The g-buffer holds the normal and the material.
inline Surface
surface_at(float const* gbuffer, float const* depth, Camera const& c,
           unsigned i, unsigned j) {
  float const* g = gbuffer + (::std::size_t(j) * c.width + i) * 4;
  float inv = depth[::std::size_t(c.height - 1 - j) * c.width + i];

  Surface s;
  if (!(inv > 0.0f))
    return s;

  s.n = ::gl::normalize(::gl::vec3(g[0], g[1], g[2]));
  s.material = unsigned(::std::min(::std::max(g[3], 0.0f),
                                   float(MATERIAL_COUNT - 1)) + 0.5f);

  s.p = c.eye + camera_ray(c, i, j) * (1.0f / inv);
  s.hit = true;
  return s;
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
  static constexpr unsigned triangles_per_group = 32;
  static constexpr unsigned gl_MaxVertices = 3 * triangles_per_group;

  UNIFORM(mvp, mat4);
  UNIFORM(positions, vec3*);
  UNIFORM(normals, vec3*);
  UNIFORM(materials, float*);
  UNIFORM(triangleCount, unsigned);
  VARYING_OUT(vNormal, vec3);
  VARYING_OUT(vMaterial, T);

  void
  main() {
    unsigned start = gl_WorkGroupID.x * triangles_per_group;
    unsigned count = ::std::min(triangles_per_group, triangleCount - start);
    gl_VertexCount = count * 3;
    for (unsigned i=0; i<count * 3; ++i) {
      unsigned vertex = start * 3 + i;
      gl_Position[i] = mvp * vec4(positions[vertex], T(1.0));
      vNormal[i] = normals[vertex];
      vMaterial[i] = materials[vertex];
    }
  }
};

// One invocation per triangle. The triangle projects along its dominant axis.
// Each covered cell writes one voxel key. The key holds the face normal, the
// material and an emitter bit. Emitters win the atomic max, so the light quad
// keeps its voxels when the ceiling projects into the same row.
template<typename T>
struct VoxelizeShader {
  COMPUTE_SHADER(VoxelizeShader, T, 64);

  UNIFORM(triangleCount, unsigned);
  UNIFORM(voxelMin, vec3);
  UNIFORM(voxelScale, vec3);
  UNIFORM(volumeDim, unsigned);
  BUFFER(positions, vec3*);
  BUFFER(materials, float*);
  BUFFER(keys, unsigned*);

  GROUP_MAIN() {
    unsigned t = gl_GlobalInvocationID.x;

    if (t >= triangleCount)
      co_return;

    vec3 p0 = positions[t * 3 + 0];
    vec3 p1 = positions[t * 3 + 1];
    vec3 p2 = positions[t * 3 + 2];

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
      co_return;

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
      co_return;

    int i0 = int(::std::floor(::std::min(q0u, ::std::min(q1u, q2u))));
    int i1 = int(::std::ceil(::std::max(q0u, ::std::max(q1u, q2u))));
    int j0 = int(::std::floor(::std::min(q0v, ::std::min(q1v, q2v))));
    int j1 = int(::std::ceil(::std::max(q0v, ::std::max(q1v, q2v))));

    i0 = ::std::max(i0, 0);
    j0 = ::std::max(j0, 0);
    i1 = ::std::min(i1, int(volumeDim) - 1);
    j1 = ::std::min(j1, int(volumeDim) - 1);

    unsigned mat = unsigned(materials[t * 3] + 0.5f);
    unsigned nx = quantize(n.x), ny = quantize(n.y), nz = quantize(n.z);
    unsigned key = (mat == unsigned(LIGHT) ? 0x80000000u : 0u)
                 | (nx << 23) | (ny << 15) | (nz << 7) | (mat & 0x7Fu);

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

        if (k < 0 || k >= int(volumeDim))
          continue;

        int index[3] = { 0, 0, 0 };
        index[axis] = k;
        index[u] = i;
        index[v] = j;

        unsigned slot = unsigned((index[2] * int(volumeDim) + index[1])
                               * int(volumeDim) + index[0]);
        ::gl::atomicMax(keys + slot, key);
      }
    }

    co_return;
  }
};

// One invocation per batch of voxels. Empty voxels cost a load and a branch.
// An occupied voxel shades its surface and writes the premultiplied radiance
// and opacity as RGBA8.
template<typename T>
struct InjectShader {
  COMPUTE_SHADER(InjectShader, T, 64);

  UNIFORM(voxelCount, unsigned);
  UNIFORM(voxelMin, vec3);
  UNIFORM(voxelScale, vec3);
  UNIFORM(volumeDim, unsigned);
  UNIFORM(lightCenter, vec3);
  UNIFORM(lightRadiance, float);
  BUFFER(keys, unsigned const*);
  BUFFER(radiance, unsigned char*);

  GROUP_MAIN() {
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

      float opacity = OPACITY[mat];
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

    co_return;
  }
};

// One invocation per batch of destination texels. A 2x2x2 box filter keeps the
// radiance premultiplied. The eight samples are summed as integers and rounded,
// so the 8-bit storage does not drift toward zero with every level.
template<typename T>
struct MipShader {
  COMPUTE_SHADER(MipShader, T, 64);

  UNIFORM(srcDim, unsigned);
  UNIFORM(dstDim, unsigned);
  UNIFORM(srcOffset, unsigned);
  UNIFORM(dstOffset, unsigned);
  UNIFORM(dstCount, unsigned);
  BUFFER(volume, unsigned char*);

  GROUP_MAIN() {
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

    co_return;
  }
};

// ---------------------------------------------------------------------------
// The geometry pass. It writes the world normal and the material. The depth
// buffer of the same draw holds the surface point, so no pass repeats it.
// ---------------------------------------------------------------------------

template<typename T>
class Fragment {
public:
  FRAGMENT_SHADER(Fragment, T);
  using f = ::gl::lane::f;

  VARYING(vNormal, vec3);
  VARYING(vMaterial, f);

  void
  main() {
    gl_FragColor = vec4(vNormal, vMaterial);
  }
};

// ---------------------------------------------------------------------------
// Shade the visible surface of every output pixel.

template<typename T>
struct ShadeShader {
  COMPUTE_SHADER(ShadeShader, T, 64);

  UNIFORM(camera, Camera);
  UNIFORM(lightCenter, vec3);
  UNIFORM(lightRadiance, float);
  UNIFORM(ambient, float);
  UNIFORM(voxelMin, vec3);
  UNIFORM(voxelInvSize, vec3);
  UNIFORM(shadowOn, bool);
  UNIFORM(giOn, bool);
  UNIFORM(glossyOn, bool);
  UNIFORM(bounceOn, bool);
  UNIFORM(volume, ::gl::Texture3D);
  UNIFORM(opacity, ::gl::Texture3DAlpha8 const*);
  UNIFORM(shadowSteps, ShadowSteps const*);
  UNIFORM(tracing, ::gl::Tracing);
  BUFFER(gbuffer, float const*);
  BUFFER(depth, float const*);
  BUFFER(color, unsigned char*);

  static constexpr unsigned pixels_per_invocation = 16;

  GROUP_MAIN() {
    // One invocation takes a run of pixels, so the dispatch of a full frame
    // stays small.
    unsigned start = gl_GlobalInvocationID.x * pixels_per_invocation;
    unsigned end = ::std::min(start + pixels_per_invocation, camera.width * camera.height);

    for (unsigned index=start; index<end; ++index) {
      unsigned i = index % camera.width;
      unsigned j = index / camera.width;
      unsigned char* dst = color + index * 4;

      Surface s = surface_at(gbuffer, depth, camera, i, j);

      if (!s.hit) {
        dst[0] = CLEAR_B;
        dst[1] = CLEAR_G;
        dst[2] = CLEAR_R;
        dst[3] = 0xFFu;
        continue;
      }

      unsigned id = s.material;
      if (id == unsigned(LIGHT)) {
        auto light = ::gl::unorm8(::std::pow(::std::max(lightRadiance, 0.0f), 1.0f / 2.2f));
        dst[0] = dst[1] = dst[2] = light;
        dst[3] = 0xFFu;
        continue;
      }

      vec3 wi = ::gl::normalize(s.p - camera.eye);
      if (::gl::dot(s.n, wi) > 0.0f)
        s.n = -s.n;

      vec3 to_light = lightCenter - s.p;
      float distance = ::gl::length(to_light);
      vec3 light_dir = distance > 0.0f ? to_light / distance : vec3(0.0f);
      float kd = DIFFUSE_REFLECTIVITY[id];
      vec3 indirect = giOn && kd > 0.0f
        ? trace_indirect(volume, s.p, s.n, voxelMin, voxelInvSize) : vec3(0.0f);

      vec3 alb = albedo(id);
      vec3 reflected = ::gl::normalize(::gl::reflect(wi, s.n));
      bool glass = id == unsigned(GLASS_BUNNY);
      vec3 refracted = glass ? refract_dir(wi, s.n) : vec3(0.0f);
      float diffusion = SPECULAR_DIFFUSION[id];
      vec3 glossy(0.0f);
      if (glass && bounceOn)
        glossy = trace_specular(volume, s.p, s.n, refracted, voxelMin, voxelInvSize, diffusion);
      if (glossyOn && id == unsigned(DRAGON))
        glossy = trace_reflection(tracing, volume, s.p, reflected, voxelMin, voxelInvSize, diffusion);
      if (glossyOn && id == unsigned(BUNNY))
        glossy = trace_specular(volume, s.p, s.n, reflected, voxelMin, voxelInvSize, diffusion);

      float transparency = TRANSPARENCY[id];
      float cos_surface = ::std::max(::gl::dot(s.n, light_dir), 0.0f);
      float angle = ::std::max(::gl::dot(reflected, light_dir), 0.0f);
      float bent = transparency * ::std::max(::gl::dot(refracted, light_dir), 0.0f);
      float specular_angle = ::std::max(angle, bent);
      float shadow = 1.0f;
      if (shadowOn && distance > 1e-6f && (cos_surface > 0.0f || specular_angle > 0.0f))
        shadow = trace_shadow(*opacity, *shadowSteps, s.p, s.n, light_dir,
                              distance, voxelMin, voxelInvSize);

      float falloff = distance * 1.1f;
      float attenuation = 1.0f / (1.0f + falloff * falloff);
      float light = lightRadiance * attenuation * 0.96f;
      float phong = 1.0f / (1.0f + 0.25f * diffusion);
      float glint = 4.0f * light * ::std::pow(::std::min(shadow, specular_angle), phong * 65.0f);
      float direct = light * ::std::min(shadow, cos_surface) * (1.0f - transparency);

      float sky = 0.65f + 0.35f * ::std::max(s.n.y, 0.0f);
      vec3 color = alb * (direct * kd + glint * REFLECTIVITY[id] + ambient * sky);
      color = color + alb * (indirect * kd);

      // The reflection takes the albedo as its specular colour. The glass
      // tints its read half way from its own colour to white.
      vec3 tint = (alb + vec3(1.0f, 1.0f, 1.0f)) * 0.5f;
      vec3 spec = glass ? tint : alb * REFLECTIVITY[id];
      color = color + spec * glossy;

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

    co_return;
  }
};

using Program = ::gl::RenderProgram<T, Task, Mesh, Fragment>;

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

  cbox::Mesh meshes[MATERIAL_COUNT];
  std::vector<vec3> positions;
  std::vector<vec3> normals;
  std::vector<float> materials;
  std::size_t triangles = 0;

  // The geometry pass.
  ::std::unique_ptr<Program> program;

  // The BVH of the same triangles that the rasterizer draws. The reflection
  // ray reads the first surface in front of the mirror direction.
  ::gl::TracingBuilder builder;
  ::gl::Tracing tracing;

  vct::Volume volume;
  ::gl::Texture3DAlpha8 opacity;
  ShadowSteps shadow_schedule;
  ::gl::Texture3DAlpha8 const* opacity_ptr = &opacity;
  ShadowSteps const* shadow_steps_ptr = &shadow_schedule;

  ::gl::ComputeProgram<T, VoxelizeShader> voxelize;
  ::gl::ComputeProgram<T, InjectShader> inject;
  ::gl::ComputeProgram<T, MipShader> mip;

  ::gl::ComputeProgram<T, ShadeShader> shade_pass;

  unsigned triangle_count = 0;
  unsigned voxel_count = 0;

  // Pointers stay alive after the program binds them.
  vec3 *positions_ptr = nullptr;
  vec3 *normals_ptr = nullptr;
  float *materials_ptr = nullptr;
  unsigned *keys_ptr = nullptr;
  unsigned const *keys_read_ptr = nullptr;
  unsigned char *radiance_ptr = nullptr;

  // Uniform storage. Pointers handed to the programs must stay valid.
  Camera camera;
  vec3 voxel_lo;
  vec3 voxel_inv;
  vec3 light_center_plain;
  float light_radiance_plain = 1.0f;
  float ambient_plain = 0.0f;

  ::gl::Context context;
  ::gl::PipelineState state;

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
  ::std::vector<float> gbuffer;

  float const *gbuffer_ptr = nullptr;
  float const *depth_ptr = nullptr;
  unsigned char *color_ptr = nullptr;

  bool cache_enabled = false;
  bool cache_valid = false;
  ::std::vector<unsigned char> cache;
  ::gl::vec3 cache_eye = ::gl::vec3(1e30f);
  ::gl::vec3 cache_target = ::gl::vec3(1e30f);
  bool cache_flags[4] = { false, false, false, false };

  void build();
  void build_volume();
  void update_uniforms();
};

void
Renderer::Impl::build() {
  // The reference scene: five walls of the Cornell box, the dragon, the bunny,
  // the glass bunny and the light quad. The two boxes of the object file stay
  // out of the scene.
  static Placement const PLACEMENTS[] = {
    { "cornell.obj", 0, RED_WALL,   { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { 0.995f, 0.995f, 0.995f } },
    { "cornell.obj", 1, WALL,       { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { 0.995f, 0.995f, 0.995f } },
    { "cornell.obj", 2, WALL,       { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { 0.995f, 0.995f, 0.995f } },
    { "cornell.obj", 3, BLUE_WALL,  { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { 0.995f, 0.995f, 0.995f } },
    { "cornell.obj", 4, WALL,       { 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f }, { 0.995f, 0.995f, 0.995f } },
    { "susanne.obj", -1, GLASS_BUNNY, { 0.07f, -0.49f, 0.36f }, { 0.0f, 0.30f, 0.0f }, { 0.23f, 0.23f, 0.23f } },
    { "dragon.obj", -1, DRAGON,     { -0.28f, -0.52f, 0.0f }, { 0.0f, 2.1f, 0.0f }, { 1.3f, 1.3f, 1.3f } },
    { "bunny.obj", -1, BUNNY,       { 0.44f, -0.52f, 0.0f }, { 0.0f, 0.4f, 0.0f }, { 0.31f, 0.31f, 0.31f } },
    { "quad.obj", -1, LIGHT,        { 0.0f, 0.975f, 0.0f }, { -1.57079632679f, 1.57079632679f, 0.0f }, { 0.14f, 0.34f, 1.0f } }
  };

  std::string dir = asset_dir;

  if (!dir.empty() && dir.back() != '/')
    dir += '/';

  ::gl::vec3 scene_lo(1e30f), scene_hi(-1e30f);

  if (!load_scene(dir, PLACEMENTS, sizeof(PLACEMENTS) / sizeof(PLACEMENTS[0]),
                  meshes))
    throw std::runtime_error("cannot load scene from " + dir);

  for (std::uint32_t m=0; m<MATERIAL_COUNT; ++m) {
    if (meshes[m].triangles() == 0)
      throw std::runtime_error("scene has no geometry for material "
                               + std::to_string(m));

    for (::gl::vec3 const& p : meshes[m].position) {
      scene_lo.x = ::std::min(scene_lo.x, p.x);
      scene_lo.y = ::std::min(scene_lo.y, p.y);
      scene_lo.z = ::std::min(scene_lo.z, p.z);
      scene_hi.x = ::std::max(scene_hi.x, p.x);
      scene_hi.y = ::std::max(scene_hi.y, p.y);
      scene_hi.z = ::std::max(scene_hi.z, p.z);
    }

    for (std::size_t t=0; t<meshes[m].triangles(); ++t) {
      for (std::size_t c=0; c<3; ++c) {
        std::uint32_t index = meshes[m].index[t * 3 + c];
        positions.push_back(meshes[m].position[index]);
        normals.push_back(meshes[m].normal[index]);
        materials.push_back(float(m));
      }
    }
  }

  triangles = positions.size() / 3;
  triangle_count = unsigned(triangles);

  // Fit the volume to the scene with one voxel of padding.
  vec3 size = scene_hi - scene_lo;
  float pad = ::std::max(size.x, ::std::max(size.y, size.z)) / float(voxel_dim);
  volume.reset(voxel_dim, scene_lo - vec3(pad), scene_hi + vec3(pad));
  voxel_count = unsigned(volume.voxel_count());

  ::gl::vec3 center = bounds_center(meshes[LIGHT]);
  // The reference point light hangs below the emissive quad.
  center.y -= 0.38f;
  light_center_plain = center;
  // The light strength is one. The volume stores 8-bit channels, and the lamp
  // voxel is white. A larger value would clip the floor below the lamp.
  light_radiance_plain = 1.0f;

  voxel_lo = volume.lo;
  voxel_inv = volume.inv_size;

  // The reflection ray needs the geometry only, so every material joins one
  // instance list. The vertex data already holds the world space transform.
  for (std::uint32_t m=0; m<MATERIAL_COUNT; ++m) {
    std::uint32_t mesh = builder.add_mesh(
      meshes[m].position.data(), std::uint32_t(meshes[m].position.size()),
      meshes[m].index.data(), std::uint32_t(meshes[m].triangles()),
      meshes[m].normal.data());
    builder.add_instance(mesh, mat4(1.0f), MASK_SCENE);
  }

  builder.build();
  tracing = builder.tracing();

  constexpr auto batch = Mesh<T>::triangles_per_group;
  auto groups = (triangles + batch - 1) / batch;
  program = ::std::make_unique<Program>(groups, 1);
  positions_ptr = positions.data();
  normals_ptr = normals.data();
  materials_ptr = materials.data();
  program->uniform.set("positions", &positions_ptr);
  program->uniform.set("normals", &normals_ptr);
  program->uniform.set("materials", &materials_ptr);
  program->uniform.set("triangleCount", &triangle_count);

  state.cull = ::gl::Cull::None;

  shade_pass.uniform.set("camera", &camera);
  shade_pass.uniform.set("lightCenter", &light_center_plain);
  shade_pass.uniform.set("lightRadiance", &light_radiance_plain);
  shade_pass.uniform.set("ambient", &ambient_plain);
  shade_pass.uniform.set("voxelMin", &voxel_lo);
  shade_pass.uniform.set("voxelInvSize", &voxel_inv);
  shade_pass.uniform.set("shadowOn", &shadows);
  shade_pass.uniform.set("giOn", &gi);
  shade_pass.uniform.set("glossyOn", &glossy);
  shade_pass.uniform.set("bounceOn", &bounce);
  shade_pass.uniform.set("volume", &volume.texture);
  shade_pass.uniform.set("opacity", &opacity_ptr);
  shade_pass.uniform.set("shadowSteps", &shadow_steps_ptr);
  shade_pass.uniform.set("tracing", &tracing);
  shade_pass.buffer.set("gbuffer", &gbuffer_ptr);
  shade_pass.buffer.set("depth", &depth_ptr);
  shade_pass.buffer.set("color", &color_ptr);

  build_volume();
}

void
Renderer::Impl::build_volume() {
  using clock = ::std::chrono::steady_clock;
  auto const start = clock::now();

  volume.clear();
  auto const cleared = clock::now();

  keys_ptr = reinterpret_cast<unsigned *>(volume.keys.data());
  keys_read_ptr = reinterpret_cast<unsigned const *>(volume.keys.data());
  radiance_ptr = volume.radiance.data();

  voxelize.uniform.set("triangleCount", &triangle_count);
  voxelize.uniform.set("voxelMin", &voxel_lo);
  voxelize.uniform.set("voxelScale", &volume.voxel_scale);
  voxelize.uniform.set("volumeDim", &voxel_dim);
  voxelize.buffer.set("positions", &positions_ptr);
  voxelize.buffer.set("materials", &materials_ptr);
  voxelize.buffer.set("keys", &keys_ptr);

  // One invocation voxelizes one triangle.
  context.dispatch(voxelize, (triangle_count + 63) / 64);
  auto const voxelized = clock::now();

  inject.uniform.set("voxelCount", &voxel_count);
  inject.uniform.set("voxelMin", &voxel_lo);
  inject.uniform.set("voxelScale", &volume.voxel_scale);
  inject.uniform.set("volumeDim", &voxel_dim);
  inject.uniform.set("lightCenter", &light_center_plain);
  inject.uniform.set("lightRadiance", &light_radiance_plain);
  inject.buffer.set("keys", &keys_read_ptr);
  inject.buffer.set("radiance", &radiance_ptr);

  // One invocation shades 64 voxels, so the dispatch counts workgroups.
  context.dispatch(inject, ((voxel_count + 63) / 64 + 63) / 64);
  auto const injected = clock::now();

  mip.buffer.set("volume", &radiance_ptr);

  for (int l=1; l<volume.levels; ++l) {
    unsigned src_dim = ::std::max(1u, voxel_dim >> (l - 1));
    unsigned dst_dim = ::std::max(1u, voxel_dim >> l);
    unsigned src_offset = unsigned(volume.offset[std::size_t(l - 1)]);
    unsigned dst_offset = unsigned(volume.offset[std::size_t(l)]);
    unsigned dst_count = dst_dim * dst_dim * dst_dim;

    mip.uniform.set("srcDim", &src_dim);
    mip.uniform.set("dstDim", &dst_dim);
    mip.uniform.set("srcOffset", &src_offset);
    mip.uniform.set("dstOffset", &dst_offset);
    mip.uniform.set("dstCount", &dst_count);

    context.dispatch(mip, ((dst_count + 63) / 64 + 63) / 64);
  }

  opacity.build(volume.texture);
  shadow_schedule = shadow_steps(opacity.levels());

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
  camera.tan_half = ::std::tan(::gl::radians(T(70.0f)) * 0.5f);
  camera.aspect = float(width) / float(height);
  camera.width = unsigned(width);
  camera.height = unsigned(height);

  ambient_plain = gi ? 0.0f : 0.50f;
}

Renderer::Renderer(std::string asset_dir, int width, int height, unsigned voxel_dim)
  : impl_(new Impl) {
  impl_->asset_dir = ::std::move(asset_dir);
  impl_->width = width;
  impl_->height = height;
  impl_->voxel_dim = voxel_dim;

  auto const start = ::std::chrono::steady_clock::now();
  impl_->build();
  impl_->stats.load_ms = ::std::chrono::duration<double, ::std::milli>(
    ::std::chrono::steady_clock::now() - start).count();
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
  im.gbuffer.resize(pixels * 4);

  mat4 view = ::gl::lookAt(im.camera.eye, im.target, vec3(0.0f, 1.0f, 0.0f));
  mat4 projection = ::gl::perspective(::gl::radians(T(70.0f)),
                                      T(im.width) / T(im.height), T(0.05f),
                                      T(100.0f));
  mat4 mvp = projection * view;
  im.program->uniform.set("mvp", &mvp);

  auto const gbuffer = reinterpret_cast<float (*)[4]>(im.gbuffer.data());
  im.gbuffer_ptr = im.gbuffer.data();
  im.color_ptr = &bgra[0][0];

  // One raster of the scene. It writes the normal and the material, and the
  // depth of the same draw holds the surface point of every pixel.
  auto const raster_start = ::std::chrono::steady_clock::now();
  im.context.set_target(std::size_t(im.width), std::size_t(im.height), nullptr,
                        gbuffer);
  im.depth_ptr = im.context.depth.data();
  im.context.clear_depth();
  im.context.draw(*im.program, im.program->mesh_groups, im.state);
  auto const raster_end = ::std::chrono::steady_clock::now();

  constexpr unsigned group_pixels = ShadeShader<T>::gl_LocalSize
                                  * ShadeShader<T>::pixels_per_invocation;
  im.context.dispatch(im.shade_pass, unsigned((pixels + group_pixels - 1) / group_pixels));
  auto const end = ::std::chrono::steady_clock::now();

  auto ms = [](::std::chrono::steady_clock::time_point a,
               ::std::chrono::steady_clock::time_point b) {
    return ::std::chrono::duration<double, ::std::milli>(b - a).count();
  };

  im.stats.raster_ms = ms(raster_start, raster_end);
  im.stats.shade_ms = ms(raster_end, end);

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
