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

// One diffuse cone. The march, the cone spread and the weighting are the
// reference implementation's. `cell` is the world size of one voxel, so the
// constants stay in voxel units. The result is the accumulated radiance.
inline ::gl::vec3
trace_cone(::gl::Texture3D const& volume, ::gl::vec3 const& from,
           ::gl::vec3 const& direction, ::gl::vec3 const& lo,
           ::gl::vec3 const& inv) {
  const float spread = 0.325f;
  const float limit = 1.414213f;

  ::gl::vec4 acc(0.0f);
  float distance = VOXEL * 12.5f;

  for (int i=0; i<40; ++i) {
    if (distance >= limit || acc.w >= 1.0f)
      break;

    ::gl::vec3 uv = (from + direction * distance - lo) * inv;

    // A step that leaves the room reads the room's edge voxels, as the
    // reference does. Stopping there instead would drop the step at once, and
    // the place where it drops would move across a flat wall as a line. The
    // sample clamps to the edge, so the sum stays continuous.
    // The footprint decides the mip level. A larger footprint reads a coarser
    // level, so the cone stays soft far from the surface.
    float level = ::std::log2(1.0f + spread * distance / VOXEL);
    float step = (level + 1.0f) * (level + 1.0f);
    ::gl::vec4 s = ::gl::texture3d(volume, uv, ::std::min(level, 5.4f));

    // An occupied voxel blocks the light behind it. The squared term keeps the
    // cone from bleeding through thin surfaces.
    float occlusion = 1.0f - s.w;
    float weight = 0.075f * step * occlusion * occlusion;
    acc += ::gl::vec4(s.x, s.y, s.z, s.w) * weight;
    distance += step * VOXEL * 2.0f;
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

// One shadow cone, as in the reference. It marches from the surface toward the
// light. Each step reads two mip levels of the cone along the axis, so the
// result is a smooth blend of the occluders near the light path. The march
// covers one voxel per step at the start and widens with the distance squared.
inline float
trace_shadow(::gl::Texture3D const& volume, ::gl::vec3 const& p,
             ::gl::vec3 const& n, ::gl::vec3 const& direction, float target,
             ::gl::vec3 const& lo, ::gl::vec3 const& inv) {
  // The offset removes the dark voxels that hold the surface itself.
  ::gl::vec3 from = p + n * 0.05f;
  const float stop = target - 16.0f * VOXEL;

  float acc = 0.0f;
  float distance = 3.0f * VOXEL;

  for (int i=0; i<192; ++i) {
    if (distance >= stop || acc >= 1.0f)
      break;

    ::gl::vec3 uv = (from + direction * distance - lo) * inv;

    if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f ||
        uv.z < 0.0f || uv.z > 1.0f)
      break;

    // The squared distance widens the read mips, so a far step sees the whole
    // room. A near step stays sharp and keeps contact shadows.
    // The shadow cone reads the coverage only, so it skips the colour mix.
    float sq = distance * distance;
    float s = 0.062f * ::gl::texture3d_alpha(volume, uv, 1.0f + 0.75f * sq)
            + 0.135f * ::gl::texture3d_alpha(volume, uv, 4.5f * sq);
    acc += (1.0f - acc) * s;
    distance += 0.9f * VOXEL * (1.0f + 0.05f * sq);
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
// so a pass rebuilds the surface point from the pixel and the camera. That
// keeps the geometry and the direct light sharp at full size, and gives the
// passes that trace on a smaller grid their input without a second raster.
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
// part of the ray is one, so the eye plus `ray * depth` gives the surface
// point. `depth` holds 1/w, and the depth buffer counts its rows from the
// bottom, so its row for `j` is height - 1 - j.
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
  s.n = ::gl::normalize(::gl::vec3(g[0], g[1], g[2]));
  s.material = unsigned(::std::min(::std::max(g[3], 0.0f),
                                   float(MATERIAL_COUNT - 1)) + 0.5f);

  if (!(inv > 0.0f))
    return s;

  s.p = c.eye + camera_ray(c, i, j) * (1.0f / inv);
  s.hit = true;
  return s;
}

// The full size pixel under the centre of a pixel of a smaller grid.
inline unsigned
upsample(unsigned i, unsigned low, unsigned full) {
  unsigned k = unsigned((float(i) + 0.5f) * float(full) / float(low));
  return ::std::min(k, full - 1);
}

// One texel of a float map.
inline ::gl::vec4
texel_at(float const* map, unsigned width, unsigned x, unsigned y) {
  float const* p = map + (::std::size_t(y) * width + x) * 4;
  return ::gl::vec4(p[0], p[1], p[2], p[3]);
}

// Bilinear read of a float map. `v` gives the row as a fraction of the map
// height, counted from row zero, the way the g-buffer counts its rows.
inline ::gl::vec4
sample(float const* map, unsigned width, unsigned height, float u, float v) {
  if (!map || !width || !height)
    return ::gl::vec4(0.0f);

  float x = u * float(width) - 0.5f;
  float y = v * float(height) - 0.5f;
  int x0 = int(::std::floor(x)), y0 = int(::std::floor(y));
  float fx = x - float(x0), fy = y - float(y0);
  int x1 = x0 + 1, y1 = y0 + 1;

  x0 = ::std::clamp(x0, 0, int(width) - 1);
  x1 = ::std::clamp(x1, 0, int(width) - 1);
  y0 = ::std::clamp(y0, 0, int(height) - 1);
  y1 = ::std::clamp(y1, 0, int(height) - 1);

  ::gl::vec4 const a = texel_at(map, width, unsigned(x0), unsigned(y0));
  ::gl::vec4 const b = texel_at(map, width, unsigned(x1), unsigned(y0));
  ::gl::vec4 const c = texel_at(map, width, unsigned(x0), unsigned(y1));
  ::gl::vec4 const d = texel_at(map, width, unsigned(x1), unsigned(y1));

  float const corner[4][4] = {
    { a.x, a.y, a.z, a.w }, { b.x, b.y, b.z, b.w },
    { c.x, c.y, c.z, c.w }, { d.x, d.y, d.z, d.w }
  };
  float out[4];

  for (int k=0; k<4; ++k) {
    float top = corner[0][k] + (corner[1][k] - corner[0][k]) * fx;
    float bottom = corner[2][k] + (corner[3][k] - corner[2][k]) * fx;
    out[k] = top + (bottom - top) * fy;
  }

  return ::gl::vec4(out[0], out[1], out[2], out[3]);
}

// ---------------------------------------------------------------------------
// Materials. Every table is indexed by the material id of the surface.
// ---------------------------------------------------------------------------

inline ::gl::vec3
albedo(unsigned id) {
  return ::gl::vec3(ALBEDO[id][0], ALBEDO[id][1], ALBEDO[id][2]);
}

// Direct light from the lamp. `blend` is the soft shadow from the volume: a
// zero blend removes the light, a one blend keeps all of it. `refracted` is
// the direction that the light takes through a transparent surface, and
// `transparency` is its weight. `glint` receives the specular highlight.
inline ::gl::vec3
direct_light(::gl::vec3 const& p, ::gl::vec3 const& n, ::gl::vec3 const& v,
             float spread, float blend, ::gl::vec3 const& refracted,
             float transparency, ::gl::vec3 const& light_center,
             float light_radiance, float& glint) {
  ::gl::vec3 d = light_center - p;
  float distance = ::gl::length(d);
  ::gl::vec3 l = d / distance;

  float cos_surface = ::std::max(::gl::dot(n, l), 0.0f);
  float falloff = distance * 1.1f;
  float attenuation = 1.0f / (1.0f + falloff * falloff);

  // The reference scales the whole direct sum by this factor.
  float light = light_radiance * attenuation * 0.96f;

  // Perfect reflection model, as in the reference. Transparent surfaces also
  // carry the light that they bend, so a glass body lights up like a lens.
  ::gl::vec3 reflected = ::gl::normalize(v - n * (2.0f * ::gl::dot(v, n)));
  float phong = 1.0f / (1.0f + 0.25f * spread);
  float angle = ::std::max(::gl::dot(reflected, l), 0.0f);
  float bent = transparency * ::std::max(::gl::dot(refracted, l), 0.0f);
  glint = 4.0f * light * ::std::pow(::std::min(blend, ::std::max(angle, bent)),
                                    phong * 65.0f);

  return light * ::std::min(blend, cos_surface) * (1.0f - transparency);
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
  static constexpr std::size_t gl_MaxVertices = 3;

  UNIFORM(mvp, mat4);
  ATTRIBUTE_IN(position, vec3);
  ATTRIBUTE_IN(normal, vec3);
  ATTRIBUTE_IN(materialId, T);
  VARYING_OUT(vPosition, vec3);
  VARYING_OUT(vNormal, vec3);
  VARYING_OUT(vMaterial, T);

  void
  main() {
    for (std::size_t i=0; i<3; ++i) {
      gl_Position[i] = mvp * vec4(position[i], T(1.0));
      vPosition[i] = position[i];
      vNormal[i] = normal[i];
      vMaterial[i] = materialId[i];
    }
    gl_VertexCount = 3;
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

inline ::gl::lane::vec3
pick(::gl::lane::f m, ::gl::lane::vec3 const& a, ::gl::lane::vec3 const& b) {
  using f = ::gl::lane::f;
  return ::gl::lane::vec3(::gl::lane::select(m, a.x, b.x),
                          ::gl::lane::select(m, a.y, b.y),
                          ::gl::lane::select(m, a.z, b.z));
}

template<typename T>
class Fragment {
public:
  FRAGMENT_SHADER(Fragment, T);
  using f = ::gl::lane::f;

  UNIFORM(eye, vec3);
  VARYING(vPosition, vec3);
  VARYING(vNormal, vec3);
  VARYING(vMaterial, f);

  void
  main() {
    vec3 n = normalize(vNormal);

    // The normal turns toward the eye, as the reference turns it.
    f away = gtf(dot(n, normalize(vPosition - eye)), f(0.0f));
    n = pick(away, n * f(-1.0f), n);

    gl_FragColor = vec4(n.x, n.y, n.z, vMaterial);
  }
};

// ---------------------------------------------------------------------------
// The cone passes. Each runs on a smaller grid. A pixel of that grid takes the
// full size pixel under its centre from the g-buffer, so the surface point is
// exact and the grid only coarsens the soft terms.
// ---------------------------------------------------------------------------

template<typename T>
struct IndirectShader {
  COMPUTE_SHADER(IndirectShader, T, 64);

  UNIFORM(camera, Camera);
  UNIFORM(gridWidth, unsigned);
  UNIFORM(gridHeight, unsigned);
  UNIFORM(voxelMin, vec3);
  UNIFORM(voxelInvSize, vec3);
  UNIFORM(lightCenter, vec3);
  UNIFORM(shadowOn, float);
  UNIFORM(giOn, float);
  UNIFORM(volume, ::gl::Texture3D);
  BUFFER(gbuffer, float const*);
  BUFFER(depth, float const*);
  BUFFER(out, float*);

  GROUP_MAIN() {
    unsigned index = gl_GlobalInvocationID.x;

    if (index >= gridWidth * gridHeight)
      co_return;

    unsigned i = index % gridWidth;
    unsigned j = index / gridWidth;

    Surface s = surface_at(gbuffer, depth, camera,
                           upsample(i, gridWidth, camera.width),
                           upsample(j, gridHeight, camera.height));

    float blend = 1.0f;
    vec3 gi(0.0f);

    if (s.hit) {
      if (shadowOn > 0.5f) {
        vec3 to_light = lightCenter - s.p;
        float target = ::gl::length(to_light);

        if (target > 1e-6f)
          blend = trace_shadow(volume, s.p, s.n, to_light / target, target,
                               voxelMin, voxelInvSize);
      }

      if (giOn > 0.5f)
        gi = trace_indirect(volume, s.p, s.n, voxelMin, voxelInvSize);
    }

    float* dst = out + index * 4;
    dst[0] = gi.x;
    dst[1] = gi.y;
    dst[2] = gi.z;
    dst[3] = blend;
  }
};

template<typename T>
struct GlossyShader {
  COMPUTE_SHADER(GlossyShader, T, 64);

  UNIFORM(camera, Camera);
  UNIFORM(gridWidth, unsigned);
  UNIFORM(gridHeight, unsigned);
  UNIFORM(voxelMin, vec3);
  UNIFORM(voxelInvSize, vec3);
  UNIFORM(glossyOn, float);
  UNIFORM(bounceOn, float);
  UNIFORM(volume, ::gl::Texture3D);
  UNIFORM(tracing, ::gl::Tracing);
  BUFFER(gbuffer, float const*);
  BUFFER(depth, float const*);
  BUFFER(out, float*);

  GROUP_MAIN() {
    unsigned index = gl_GlobalInvocationID.x;

    if (index >= gridWidth * gridHeight)
      co_return;

    unsigned i = index % gridWidth;
    unsigned j = index / gridWidth;

    Surface s = surface_at(gbuffer, depth, camera,
                           upsample(i, gridWidth, camera.width),
                           upsample(j, gridHeight, camera.height));

    bool mirrored = s.material >= unsigned(DRAGON)
                 && s.material <= unsigned(BUNNY);
    bool glass = s.material == unsigned(GLASS_BUNNY);

    vec3 result(0.0f);

    if (s.hit && ((mirrored && glossyOn > 0.5f)
               || (glass && bounceOn > 0.5f))) {
      vec3 wi = ::gl::normalize(s.p - camera.eye);
      float diffusion = SPECULAR_DIFFUSION[s.material];

      if (glass) {
        // The glass keeps the cone. A ray would skip the glass body, and the
        // body carries the cyan that the reference picture shows.
        result = trace_specular(volume, s.p, s.n, refract_dir(wi, s.n),
                                voxelMin, voxelInvSize, diffusion);
      } else {
        // The mirror direction of the surface, as the reference builds it
        // from the mesh normal.
        vec3 refl = ::gl::normalize(wi - s.n * (2.0f * ::gl::dot(wi, s.n)));

        // The dragon is close to a mirror, so a ray gives a sharper reflection
        // than the volume can. The bunny blurs its reflection, and only the
        // cone reads that blur.
        result = s.material == unsigned(DRAGON)
          ? trace_reflection(tracing, volume, s.p, refl, voxelMin,
                             voxelInvSize, diffusion)
          : trace_specular(volume, s.p, s.n, refl, voxelMin, voxelInvSize,
                           diffusion);
      }
    }

    float* dst = out + index * 4;
    dst[0] = result.x;
    dst[1] = result.y;
    dst[2] = result.z;
    dst[3] = 1.0f;

    co_return;
  }
};

// ---------------------------------------------------------------------------
// The last pass. It runs at full size. The geometry, the direct light and the
// edges stay sharp; the two small grids only feed the soft terms.
// ---------------------------------------------------------------------------

template<typename T>
struct ShadeShader {
  COMPUTE_SHADER(ShadeShader, T, 64);

  UNIFORM(camera, Camera);
  UNIFORM(lightCenter, vec3);
  UNIFORM(lightRadiance, float);
  UNIFORM(ambient, float);
  UNIFORM(indirectWidth, unsigned);
  UNIFORM(indirectHeight, unsigned);
  UNIFORM(glossyWidth, unsigned);
  UNIFORM(glossyHeight, unsigned);
  BUFFER(gbuffer, float const*);
  BUFFER(depth, float const*);
  BUFFER(indirectMap, float*);
  BUFFER(glossyMap, float*);
  BUFFER(color, unsigned char*);

  GROUP_MAIN() {
    // One invocation takes a run of pixels, so the dispatch of a full frame
    // stays small.
    const unsigned batch = 16u;
    unsigned start = gl_GlobalInvocationID.x * batch;
    unsigned end = ::std::min(start + batch, camera.width * camera.height);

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

      // The pixel centre over the full size gives the place of the pixel in
      // both small grids. A neighbour then blends in, and no block edge shows.
      float u = (float(i) + 0.5f) / float(camera.width);
      float v = (float(j) + 0.5f) / float(camera.height);
      vec4 indirect = sample(indirectMap, indirectWidth, indirectHeight, u, v);
      vec4 glossy = sample(glossyMap, glossyWidth, glossyHeight, u, v);

      unsigned id = s.material;
      vec3 alb = albedo(id);
      vec3 wi = ::gl::normalize(s.p - camera.eye);

      float glint;
      vec3 e = direct_light(s.p, s.n, wi, SPECULAR_DIFFUSION[id], indirect.w,
                            refract_dir(wi, s.n), TRANSPARENCY[id],
                            lightCenter, lightRadiance, glint);

      float kd = DIFFUSE_REFLECTIVITY[id];
      float sky = 0.65f + 0.35f * ::std::max(s.n.y, 0.0f);
      vec3 color = alb * (e * kd + glint * REFLECTIVITY[id] + ambient * sky);
      color = color + alb * (vec3(indirect.x, indirect.y, indirect.z) * kd);

      // The reflection takes the albedo as its specular colour. The glass
      // tints its read half way from its own colour to white.
      vec3 tint = (alb + vec3(1.0f, 1.0f, 1.0f)) * 0.5f;
      vec3 spec = id == unsigned(GLASS_BUNNY) ? tint : alb * REFLECTIVITY[id];
      color = color + spec * vec3(glossy.x, glossy.y, glossy.z);

      if (id == unsigned(LIGHT))
        color = vec3(lightRadiance);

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

  ::gl::ComputeProgram<T, VoxelizeShader> voxelize;
  ::gl::ComputeProgram<T, InjectShader> inject;
  ::gl::ComputeProgram<T, MipShader> mip;

  ::gl::ComputeProgram<T, IndirectShader> indirect_pass;
  ::gl::ComputeProgram<T, GlossyShader> glossy_pass;
  ::gl::ComputeProgram<T, ShadeShader> shade_pass;

  unsigned triangle_count = 0;
  unsigned voxel_count = 0;

  // Pointers stay alive after the program binds them.
  vec3 *positions_ptr = nullptr;
  float *materials_ptr = nullptr;
  unsigned *keys_ptr = nullptr;
  unsigned const *keys_read_ptr = nullptr;
  unsigned char *radiance_ptr = nullptr;

  // Uniform storage. Pointers handed to the programs must stay valid.
  ::gl::lane::vec3 eye;
  ::gl::lane::f shadow_on;
  Camera camera;
  vec3 voxel_lo;
  vec3 voxel_inv;
  vec3 light_center_plain;
  float light_radiance_plain = 1.0f;
  float ambient_plain = 0.0f;
  float shadow_on_plain = 1.0f;
  float bounce_on_plain = 1.0f;
  float gi_on_plain = 1.0f;
  float glossy_on_plain = 1.0f;
  unsigned indirect_w = 1, indirect_h = 1;
  unsigned glossy_w = 1, glossy_h = 1;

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
  // A drag traces the two grids at a coarser size. The window keeps the full
  // size, so the camera stays easy to steer.
  int indirect_scale = 1;
  int glossy_scale = 1;
  ::std::vector<float> gbuffer;
  ::std::vector<float> indirect;
  ::std::vector<float> reflected;

  float const *gbuffer_ptr = nullptr;
  float const *depth_ptr = nullptr;
  float *indirect_ptr = nullptr;
  float *reflected_ptr = nullptr;
  unsigned char *color_ptr = nullptr;

  bool cache_enabled = false;
  bool cache_valid = false;
  ::std::vector<unsigned char> cache;
  ::gl::vec3 cache_eye = ::gl::vec3(1e30f);
  ::gl::vec3 cache_target = ::gl::vec3(1e30f);
  bool cache_flags[4] = { false, false, false, false };
  int cache_scale = 0;
  int cache_glossy_scale = 0;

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

  program = ::std::make_unique<Program>(triangles, 1);
  program->uniform.set("eye", &eye);
  program->mesh_attribute.set("position", positions.data());
  program->mesh_attribute.set("normal", normals.data());
  program->mesh_attribute.set("materialId", materials.data());

  state.cull = ::gl::Cull::None;

  // The cone passes share the volume and the grid sizes. The pointers to the
  // frame data join them in render().
  indirect_pass.uniform.set("camera", &camera);
  indirect_pass.uniform.set("gridWidth", &indirect_w);
  indirect_pass.uniform.set("gridHeight", &indirect_h);
  indirect_pass.uniform.set("voxelMin", &voxel_lo);
  indirect_pass.uniform.set("voxelInvSize", &voxel_inv);
  indirect_pass.uniform.set("lightCenter", &light_center_plain);
  indirect_pass.uniform.set("shadowOn", &shadow_on_plain);
  indirect_pass.uniform.set("giOn", &gi_on_plain);
  indirect_pass.uniform.set("volume", &volume.texture);

  glossy_pass.uniform.set("camera", &camera);
  glossy_pass.uniform.set("gridWidth", &glossy_w);
  glossy_pass.uniform.set("gridHeight", &glossy_h);
  glossy_pass.uniform.set("voxelMin", &voxel_lo);
  glossy_pass.uniform.set("voxelInvSize", &voxel_inv);
  glossy_pass.uniform.set("glossyOn", &glossy_on_plain);
  glossy_pass.uniform.set("bounceOn", &bounce_on_plain);
  glossy_pass.uniform.set("tracing", &tracing);
  glossy_pass.uniform.set("volume", &volume.texture);

  shade_pass.uniform.set("camera", &camera);
  shade_pass.uniform.set("lightCenter", &light_center_plain);
  shade_pass.uniform.set("lightRadiance", &light_radiance_plain);
  shade_pass.uniform.set("ambient", &ambient_plain);
  shade_pass.uniform.set("indirectWidth", &indirect_w);
  shade_pass.uniform.set("indirectHeight", &indirect_h);
  shade_pass.uniform.set("glossyWidth", &glossy_w);
  shade_pass.uniform.set("glossyHeight", &glossy_h);

  build_volume();
}

void
Renderer::Impl::build_volume() {
  using clock = ::std::chrono::steady_clock;
  auto const start = clock::now();

  volume.clear();
  auto const cleared = clock::now();

  positions_ptr = positions.data();
  materials_ptr = materials.data();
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

  eye = ::gl::lane::vec3(p.x, p.y, p.z);

  camera.eye = p;
  camera.right = right;
  camera.up = ::gl::cross(right, forward);
  camera.forward = forward;
  camera.tan_half = ::std::tan(::gl::radians(T(70.0f)) * 0.5f);
  camera.aspect = float(width) / float(height);
  camera.width = unsigned(width);
  camera.height = unsigned(height);

  shadow_on = ::gl::lane::f(shadows ? 1.0f : 0.0f);
  shadow_on_plain = shadows ? 1.0f : 0.0f;
  bounce_on_plain = bounce ? 1.0f : 0.0f;
  gi_on_plain = gi ? 1.0f : 0.0f;
  glossy_on_plain = glossy ? 1.0f : 0.0f;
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
  int const iscale = ::std::max(1, im.indirect_scale);
  int const gscale = ::std::max(1, im.glossy_scale);
  im.indirect_w = unsigned(::std::max(1, im.width / iscale));
  im.indirect_h = unsigned(::std::max(1, im.height / iscale));
  im.glossy_w = unsigned(::std::max(1, im.width / gscale));
  im.glossy_h = unsigned(::std::max(1, im.height / gscale));

  ::gl::vec3 eye_now(im.eye.x[0], im.eye.y[0], im.eye.z[0]);

  if (im.cache_enabled && im.cache_valid
      && eye_now.x == im.cache_eye.x && eye_now.y == im.cache_eye.y
      && eye_now.z == im.cache_eye.z
      && im.target.x == im.cache_target.x && im.target.y == im.cache_target.y
      && im.target.z == im.cache_target.z
      && im.shadows == im.cache_flags[0] && im.glossy == im.cache_flags[1]
      && im.bounce == im.cache_flags[2] && im.gi == im.cache_flags[3]
      && iscale == im.cache_scale && gscale == im.cache_glossy_scale) {
    ::std::memcpy(bgra, im.cache.data(), size);
    im.stats.frame_ms = ::std::chrono::duration<double, ::std::milli>(
      ::std::chrono::steady_clock::now() - start).count();
    im.stats.cached = true;
    return;
  }

  std::size_t const pixels = ::std::size_t(im.width) * im.height;
  std::size_t const ind_count = std::size_t(im.indirect_w) * im.indirect_h;
  std::size_t const glo_count = std::size_t(im.glossy_w) * im.glossy_h;

  im.gbuffer.resize(pixels * 4);
  im.indirect.resize(ind_count * 4);
  im.reflected.resize(glo_count * 4);

  // The draw writes only the covered g-buffer texels, so clear it first. The
  // coarse maps come from passes that write every texel.
  ::std::fill_n(im.gbuffer.data(), pixels * 4, 0.0f);

  mat4 view = ::gl::lookAt(im.camera.eye, im.target, vec3(0.0f, 1.0f, 0.0f));
  mat4 projection = ::gl::perspective(::gl::radians(T(70.0f)),
                                      T(im.width) / T(im.height), T(0.05f),
                                      T(100.0f));
  mat4 mvp = projection * view;
  im.program->uniform.set("mvp", &mvp);

  auto const gbuffer = reinterpret_cast<float (*)[4]>(im.gbuffer.data());
  auto const indirect = reinterpret_cast<float (*)[4]>(im.indirect.data());
  auto const reflected = reinterpret_cast<float (*)[4]>(im.reflected.data());

  im.gbuffer_ptr = im.gbuffer.data();
  im.indirect_ptr = im.indirect.data();
  im.reflected_ptr = im.reflected.data();
  im.color_ptr = &bgra[0][0];

  // One raster of the scene. It writes the normal and the material, and the
  // depth of the same draw holds the surface point of every pixel.
  auto const raster_start = ::std::chrono::steady_clock::now();
  im.context.set_target(std::size_t(im.width), std::size_t(im.height), nullptr,
                        gbuffer);
  im.depth_ptr = im.context.depth.data();
  im.context.clear_depth();
  im.context.draw(*im.program, im.triangles, im.state);
  auto const raster_end = ::std::chrono::steady_clock::now();

  im.indirect_pass.buffer.set("gbuffer", &im.gbuffer_ptr);
  im.indirect_pass.buffer.set("depth", &im.depth_ptr);
  im.indirect_pass.buffer.set("out", &im.indirect_ptr);
  im.context.dispatch(im.indirect_pass,
                      unsigned((ind_count + 63) / 64));
  auto const indirect_end = ::std::chrono::steady_clock::now();

  im.glossy_pass.buffer.set("gbuffer", &im.gbuffer_ptr);
  im.glossy_pass.buffer.set("depth", &im.depth_ptr);
  im.glossy_pass.buffer.set("out", &im.reflected_ptr);
  im.context.dispatch(im.glossy_pass,
                      unsigned((glo_count + 63) / 64));
  auto const glossy_end = ::std::chrono::steady_clock::now();

  im.shade_pass.buffer.set("gbuffer", &im.gbuffer_ptr);
  im.shade_pass.buffer.set("depth", &im.depth_ptr);
  im.shade_pass.buffer.set("indirectMap", &im.indirect_ptr);
  im.shade_pass.buffer.set("glossyMap", &im.reflected_ptr);
  im.shade_pass.buffer.set("color", &im.color_ptr);
  im.context.dispatch(im.shade_pass, unsigned((pixels / 16u + 63) / 64));
  auto const end = ::std::chrono::steady_clock::now();

  auto ms = [](::std::chrono::steady_clock::time_point a,
               ::std::chrono::steady_clock::time_point b) {
    return ::std::chrono::duration<double, ::std::milli>(b - a).count();
  };

  im.stats.raster_ms = ms(raster_start, raster_end);
  im.stats.indirect_ms = ms(raster_end, indirect_end);
  im.stats.glossy_ms = ms(indirect_end, glossy_end);
  im.stats.shade_ms = ms(glossy_end, end);

  if (im.cache_enabled) {
    im.cache.assign(reinterpret_cast<unsigned char *>(bgra),
                    reinterpret_cast<unsigned char *>(bgra) + size);
    im.cache_eye = eye_now;
    im.cache_target = im.target;
    im.cache_flags[0] = im.shadows;
    im.cache_flags[1] = im.glossy;
    im.cache_flags[2] = im.bounce;
    im.cache_flags[3] = im.gi;
    im.cache_scale = iscale;
    im.cache_glossy_scale = gscale;
    im.cache_valid = true;
  }

  im.stats.frame_ms =
    ::std::chrono::duration<double, ::std::milli>(end - start).count();
  im.stats.cached = false;
}

void
Renderer::set_scale(int indirect, int glossy) {
  impl_->indirect_scale = ::std::clamp(indirect, 1, 8);
  impl_->glossy_scale = ::std::clamp(glossy, 1, 8);
  impl_->cache_valid = false;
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
