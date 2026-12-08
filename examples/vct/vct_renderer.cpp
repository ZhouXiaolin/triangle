#include "vct_renderer.hpp"

#include "../cornell_box/obj.hpp"
#include "materials.hpp"
#include "scene.hpp"
#include "volume.hpp"

#include <algorithm>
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
// Shading helpers. These run once per fragment block, not once per lane, so
// they use plain floats. The cone tracer is the reference implementation's
// march. Its constants are in world units: the room is two units wide, so one
// reference voxel is 1/64 of a unit.
// ---------------------------------------------------------------------------

constexpr float VOXEL = 1.0f / 64.0f;

// The ray query takes a mask. Every instance carries this one, so the mask
// keeps no surface out of the reflection.
constexpr std::uint32_t MASK_SCENE = 0x01u;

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

// ---------------------------------------------------------------------------
// Volume passes
// ---------------------------------------------------------------------------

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
// Shading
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
  UNIFORM(lightCenter, vec3);
  UNIFORM(lightRadiance, f);
  UNIFORM(ambient, f);
  UNIFORM(shadowOn, f);
  UNIFORM(bounceOn, f);
  UNIFORM(volume, ::gl::Texture3D);
  UNIFORM(tracing, ::gl::Tracing);
  UNIFORM(passMode, f);
  UNIFORM(indirectMap, ::gl::Texture2D);
  UNIFORM(glossyMap, ::gl::Texture2D);
  UNIFORM(invTarget, vec2);
  UNIFORM(voxelMin, ::gl::vec<3,T>);
  UNIFORM(voxelInvSize, ::gl::vec<3,T>);
  UNIFORM(giOn, T);
  UNIFORM(glossyOn, T);
  VARYING(vPosition, vec3);
  VARYING(vNormal, vec3);
  VARYING(vMaterial, f);

  void
  main() {
    vec3 p = vPosition;
    vec3 i = normalize(p - eye);
    vec3 n = normalize(vNormal);

    n = pick(gtf(dot(n, i), f(0.0f)), n * f(-1.0f), n);

    f id = vMaterial;
    f emitter = band(id, f(float(LIGHT) - 0.5f), f(float(LIGHT) + 0.5f));

    // The reference shades one pixel at a time, so every cone runs for every
    // lane. A trace that serves a whole 2 by 4 block would give the block one
    // value, and on a nearly flat wall that value reads as a grid.
    alignas(32) float px[::gl::lane::width], py[::gl::lane::width];
    alignas(32) float pz[::gl::lane::width];
    alignas(32) float nx[::gl::lane::width], ny[::gl::lane::width];
    alignas(32) float nz[::gl::lane::width];
    alignas(32) float ex[::gl::lane::width], ey[::gl::lane::width];
    alignas(32) float ez[::gl::lane::width];
    alignas(32) float cx[::gl::lane::width], cy[::gl::lane::width];
    alignas(32) float cz[::gl::lane::width];
    alignas(32) float mid[::gl::lane::width];
    alignas(32) float blend[::gl::lane::width];
    p.x.store(px);
    p.y.store(py);
    p.z.store(pz);
    n.x.store(nx);
    n.y.store(ny);
    n.z.store(nz);
    eye.x.store(ex);
    eye.y.store(ey);
    eye.z.store(ez);
    lightCenter.x.store(cx);
    lightCenter.y.store(cy);
    lightCenter.z.store(cz);
    id.store(mid);

    // The indirect pass writes the shadow blend and the diffuse cones into a
    // smaller target. The shade pass reads that target at full size, so the
    // geometry, the direct light and their edges stay sharp.
    if (passMode[0] > 0.5f && passMode[0] < 1.5f) {
      for (int l=0; l<::gl::lane::width; ++l) {
        blend[l] = 1.0f;

        if (shadowOn[0] < 0.5f)
          continue;

        ::gl::vec3 gp(px[l], py[l], pz[l]);
        ::gl::vec3 gn = ::gl::normalize(::gl::vec3(nx[l], ny[l], nz[l]));
        ::gl::vec3 to_light = ::gl::vec3(cx[l], cy[l], cz[l]) - gp;
        float target = ::gl::length(to_light);

        if (target > 1e-6f)
          blend[l] = trace_shadow(volume, gp, gn, to_light / target, target,
                                  voxelMin, voxelInvSize);
      }

      alignas(32) float gr[::gl::lane::width];
      alignas(32) float gg[::gl::lane::width];
      alignas(32) float gb[::gl::lane::width];

      for (int l=0; l<::gl::lane::width; ++l) {
        gr[l] = 0.0f;
        gg[l] = 0.0f;
        gb[l] = 0.0f;

        if (giOn < 0.5f)
          continue;

        ::gl::vec3 q = trace_indirect(volume, ::gl::vec3(px[l], py[l], pz[l]),
                                      ::gl::normalize(::gl::vec3(nx[l], ny[l], nz[l])),
                                      voxelMin, voxelInvSize);
        gr[l] = q.x;
        gg[l] = q.y;
        gb[l] = q.z;
      }

      gl_FragColor = vec4(::gl::lane::pack(gr), ::gl::lane::pack(gg),
                          ::gl::lane::pack(gb), ::gl::lane::pack(blend));
      return;
    }

    // The glossy pass writes the reflection and the refraction into a second
    // small target. The dragon and the bunny reflect, the glass bends.
    if (passMode[0] > 1.5f) {
      alignas(32) float sr[::gl::lane::width], sg[::gl::lane::width];
      alignas(32) float sb[::gl::lane::width];

      for (int l=0; l<::gl::lane::width; ++l) {
        sr[l] = 0.0f;
        sg[l] = 0.0f;
        sb[l] = 0.0f;

        bool mirrored = mid[l] > float(DRAGON) - 0.5f
                     && mid[l] < float(BUNNY) + 0.5f;
        bool glass = mid[l] > float(GLASS_BUNNY) - 0.5f
                  && mid[l] < float(GLASS_BUNNY) + 0.5f;

        if (!(mirrored && glossyOn > 0.5f) && !(glass && bounceOn[0] > 0.5f))
          continue;

        ::gl::vec3 gp(px[l], py[l], pz[l]);
        ::gl::vec3 gn = ::gl::normalize(::gl::vec3(nx[l], ny[l], nz[l]));
        ::gl::vec3 wi = ::gl::normalize(gp - ::gl::vec3(ex[l], ey[l], ez[l]));
        int material = int(mid[l] + 0.5f);
        float diffusion = SPECULAR_DIFFUSION[material];

        ::gl::vec3 s;

        if (glass) {
          // The glass keeps the cone. A ray would skip the glass body, and the
          // body carries the cyan that the reference picture shows.
          s = trace_specular(volume, gp, gn, refract_dir(wi, gn), voxelMin,
                             voxelInvSize, diffusion);
        } else {
          // The mirror direction of the surface, as the reference builds it
          // from the mesh normal.
          ::gl::vec3 refl = ::gl::normalize(wi - gn * (2.0f * ::gl::dot(wi, gn)));

          // The dragon is close to a mirror, so a ray gives a sharper
          // reflection than the volume can. The bunny blurs its reflection,
          // and only the cone reads that blur.
          s = material == DRAGON
            ? trace_reflection(tracing, volume, gp, refl, voxelMin,
                               voxelInvSize, diffusion)
            : trace_specular(volume, gp, gn, refl, voxelMin, voxelInvSize,
                             diffusion);
        }

        sr[l] = s.x;
        sg[l] = s.y;
        sb[l] = s.z;
      }

      gl_FragColor = vec4(::gl::lane::pack(sr), ::gl::lane::pack(sg),
                          ::gl::lane::pack(sb), f(1.0f));
      return;
    }

    // The shade pass runs at full size. It reads the two small targets with
    // the pixel centre, so a neighbour pixel blends in and no block edge
    // shows.
    // The pixel centre over the full target size gives the place of the
    // pixel in the picture. Both small targets share that place. The target
    // stores the top row first, so the vertical coordinate flips.
    vec2 uv = vec2(gl_FragCoord.x * invTarget.x,
                   f(1.0f) - gl_FragCoord.y * invTarget.y);
    vec4 indirect = ::gl::lane::texture_gl(indirectMap, uv);
    vec4 glossy = ::gl::lane::texture_gl(glossyMap, uv);

    vec3 alb = albedo(id);
    vec3 color = shade(indirect.w, p, n, id);
    color = color + alb * vec3(indirect.x, indirect.y, indirect.z)
                  * diffuse_reflectivity(id);

    // The reflection takes the albedo as its specular colour. The glass tints
    // its read half way from its own colour to white.
    f one = f(1.0f);
    vec3 tint = (alb + vec3(one, one, one)) * f(0.5f);
    f glass = band(id, f(float(GLASS_BUNNY) - 0.5f),
                   f(float(GLASS_BUNNY) + 0.5f));
    vec3 spec = pick(glass, tint, alb * reflectivity(id));
    color = color + spec * vec3(glossy.x, glossy.y, glossy.z);

    color = pick(emitter, vec3(lightRadiance, lightRadiance, lightRadiance), color);

    // Gamma only. The reference has no tone curve, so the walls keep their
    // saturated colour.
    f gamma = f(1.0f / 2.2f);
    color = vec3(powf(max(color.x, f(0.0f)), gamma),
                 powf(max(color.y, f(0.0f)), gamma),
                 powf(max(color.z, f(0.0f)), gamma));

    gl_FragColor = vec4(color, f(1.0f));
  }

private:
  static vec3
  albedo(f id) {
    vec3 c{ f(ALBEDO[WALL][0]), f(ALBEDO[WALL][1]), f(ALBEDO[WALL][2]) };
    c = pick(band(id, f(float(RED_WALL) - 0.5f), f(float(RED_WALL) + 0.5f)),
             vec3(f(ALBEDO[RED_WALL][0]), f(ALBEDO[RED_WALL][1]),
                  f(ALBEDO[RED_WALL][2])), c);
    c = pick(band(id, f(float(BLUE_WALL) - 0.5f), f(float(BLUE_WALL) + 0.5f)),
             vec3(f(ALBEDO[BLUE_WALL][0]), f(ALBEDO[BLUE_WALL][1]),
                  f(ALBEDO[BLUE_WALL][2])), c);
    c = pick(band(id, f(float(DRAGON) - 0.5f), f(float(DRAGON) + 0.5f)),
             vec3(f(ALBEDO[DRAGON][0]), f(ALBEDO[DRAGON][1]),
                  f(ALBEDO[DRAGON][2])), c);
    c = pick(band(id, f(float(BUNNY) - 0.5f), f(float(BUNNY) + 0.5f)),
             vec3(f(ALBEDO[BUNNY][0]), f(ALBEDO[BUNNY][1]),
                  f(ALBEDO[BUNNY][2])), c);
    c = pick(band(id, f(float(GLASS_BUNNY) - 0.5f), f(float(GLASS_BUNNY) + 0.5f)),
             vec3(f(ALBEDO[GLASS_BUNNY][0]), f(ALBEDO[GLASS_BUNNY][1]),
                  f(ALBEDO[GLASS_BUNNY][2])), c);
    c = pick(band(id, f(float(LIGHT) - 0.5f), f(float(LIGHT) + 0.5f)),
             vec3(f(ALBEDO[LIGHT][0]), f(ALBEDO[LIGHT][1]),
                  f(ALBEDO[LIGHT][2])), c);
    return c;
  }

  // How much of the specular cone replaces the diffuse shading.
  static f
  reflectivity(f id) {
    f r = f(REFLECTIVITY[WALL]);
    r = select(band(id, f(float(DRAGON) - 0.5f), f(float(DRAGON) + 0.5f)),
               f(REFLECTIVITY[DRAGON]), r);
    r = select(band(id, f(float(BUNNY) - 0.5f), f(float(BUNNY) + 0.5f)),
               f(REFLECTIVITY[BUNNY]), r);
    r = select(band(id, f(float(GLASS_BUNNY) - 0.5f),
                   f(float(GLASS_BUNNY) + 0.5f)),
               f(REFLECTIVITY[GLASS_BUNNY]), r);
    return r;
  }

  // How much diffuse light the surface reflects. The metals reflect none.
  static f
  diffuse_reflectivity(f id) {
    f k = f(DIFFUSE_REFLECTIVITY[WALL]);
    k = select(band(id, f(float(DRAGON) - 0.5f), f(float(DRAGON) + 0.5f)),
               f(DIFFUSE_REFLECTIVITY[DRAGON]), k);
    k = select(band(id, f(float(BUNNY) - 0.5f), f(float(BUNNY) + 0.5f)),
               f(DIFFUSE_REFLECTIVITY[BUNNY]), k);
    k = select(band(id, f(float(GLASS_BUNNY) - 0.5f),
                   f(float(GLASS_BUNNY) + 0.5f)),
               f(DIFFUSE_REFLECTIVITY[GLASS_BUNNY]), k);
    return k;
  }

  // Blur of the voxel specular reflection.
  static f
  diffusion(f id) {
    f d = f(SPECULAR_DIFFUSION[WALL]);
    d = select(band(id, f(float(DRAGON) - 0.5f), f(float(DRAGON) + 0.5f)),
               f(SPECULAR_DIFFUSION[DRAGON]), d);
    d = select(band(id, f(float(BUNNY) - 0.5f), f(float(BUNNY) + 0.5f)),
               f(SPECULAR_DIFFUSION[BUNNY]), d);
    d = select(band(id, f(float(GLASS_BUNNY) - 0.5f),
                   f(float(GLASS_BUNNY) + 0.5f)),
               f(SPECULAR_DIFFUSION[GLASS_BUNNY]), d);
    return d;
  }

  static f
  band(f id, f lo, f hi) {
    return select(gtf(id, lo), ltf(id, hi), f(0.0f));
  }

  // Direct light from the lamp. `blend` is the soft shadow from the volume. A
  // zero blend removes the light, a one blend keeps all of it. `refracted` is
  // the direction that the light takes through a transparent surface, and
  // `transparency` is its weight.
  f
  direct(vec3 p, vec3 n, vec3 v, f spread, f blend, vec3 refracted,
         f transparency, f& glint) {
    vec3 d = lightCenter - p;
    f distance = sqrt(dot(d, d));
    vec3 l = d / distance;

    f cos_surface = max(dot(n, l), f(0.0f));
    f falloff = distance * f(1.1f);
    f attenuation = f(1.0f) / (f(1.0f) + falloff * falloff);

    // The reference scales the whole direct sum by this factor.
    f light = lightRadiance * attenuation * f(0.96f);

    // Perfect reflection model, as in the reference. Transparent surfaces also
    // carry the light that they bend, so a glass body lights up like a lens.
    vec3 reflected = normalize(v - n * (f(2.0f) * dot(v, n)));
    f phong = f(1.0f) / (f(1.0f) + f(0.25f) * spread);
    f angle = max(dot(reflected, l), f(0.0f));
    f bent = transparency * max(dot(refracted, l), f(0.0f));
    glint = f(4.0f) * light * powf(min(blend, max(angle, bent)),
                                    phong * f(65.0f));

    return light * min(blend, cos_surface) * (f(1.0f) - transparency);
  }

  // The weight of the see-through path of a material.
  static f
  transparency(f id) {
    f t = f(TRANSPARENCY[WALL]);
    t = select(band(id, f(float(GLASS_BUNNY) - 0.5f),
                   f(float(GLASS_BUNNY) + 0.5f)),
               f(TRANSPARENCY[GLASS_BUNNY]), t);
    return t;
  }

  // The direction that a view ray takes inside a transparent surface.
  static vec3
  refraction(vec3 v, vec3 n) {
    f eta = f(1.0f / 1.4f);
    f cos_i = max(-dot(v, n), f(0.0f));
    f k = f(1.0f) - eta * eta * (f(1.0f) - cos_i * cos_i);
    return normalize(v * eta + n * (eta * cos_i - sqrt(max(k, f(0.0f)))));
  }

  vec3
  shade(f blend, vec3 p, vec3 n, f id) {
    f glint;
    vec3 v = normalize(p - eye);
    f e = direct(p, n, v, diffusion(id), blend, refraction(v, n),
                 transparency(id), glint);
    f sky = f(0.65f) + f(0.35f) * max(n.y, f(0.0f));
    return albedo(id) * (e * diffuse_reflectivity(id)
                         + glint * reflectivity(id) + ambient * sky);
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

  ::std::unique_ptr<Program> program;

  // The BVH of the same triangles that the rasterizer draws. The reflection
  // ray reads the first surface in front of the mirror direction.
  ::gl::TracingBuilder builder;
  ::gl::Tracing tracing;

  vct::Volume volume;

  ::gl::ComputeProgram<T, VoxelizeShader> voxelize;
  ::gl::ComputeProgram<T, InjectShader> inject;
  ::gl::ComputeProgram<T, MipShader> mip;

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
  ::gl::lane::vec3 light_center;
  ::gl::lane::f light_radiance;
  ::gl::lane::f ambient;
  ::gl::lane::f shadow_on;
  ::gl::lane::f bounce_on;
  vec3 voxel_lo;
  vec3 voxel_inv;
  float gi_on = 1.0f;
  float glossy_on = 0.0f;
  vec3 light_center_plain;
  float light_radiance_plain = 1.0f;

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
  // A drag renders fewer pixels and scales the frame up. The window keeps the
  // full size, so the camera stays easy to steer.
  int indirect_scale = 1;
  int glossy_scale = 1;
  ::std::vector<unsigned char> low_pixels;
  ::std::vector<float> indirect;
  ::std::vector<float> reflected;
  ::gl::Texture2D indirect_map;
  ::gl::Texture2D glossy_map;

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
  light_center = ::gl::lane::vec3(center.x, center.y, center.z);
  light_center_plain = center;
  // The light strength is one. The volume stores 8-bit channels, and the lamp
  // voxel is white. A larger value would clip the floor below the lamp.
  light_radiance = ::gl::lane::f(1.0f);
  light_radiance_plain = 1.0f;

  ambient = ::gl::lane::f(0.12f);
  shadow_on = ::gl::lane::f(1.0f);
  bounce_on = ::gl::lane::f(1.0f);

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
  program->uniform.set("lightCenter", &light_center);
  program->uniform.set("lightRadiance", &light_radiance);
  program->uniform.set("ambient", &ambient);
  program->uniform.set("shadowOn", &shadow_on);
  program->uniform.set("bounceOn", &bounce_on);
  program->uniform.set("eye", &eye);
  program->uniform.set("volume", &volume.texture);
  program->uniform.set("tracing", &tracing);
  program->uniform.set("voxelMin", &voxel_lo);
  program->uniform.set("voxelInvSize", &voxel_inv);
  program->uniform.set("giOn", &gi_on);
  program->uniform.set("glossyOn", &glossy_on);
  program->mesh_attribute.set("position", positions.data());
  program->mesh_attribute.set("normal", normals.data());
  program->mesh_attribute.set("materialId", materials.data());

  state.cull = ::gl::Cull::None;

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
  eye = ::gl::lane::vec3(target.x + distance * cp * ::std::sin(yaw),
                         target.y + distance * ::std::sin(pitch),
                         target.z + distance * cp * ::std::cos(yaw));
  shadow_on = ::gl::lane::f(shadows ? 1.0f : 0.0f);
  bounce_on = ::gl::lane::f(bounce ? 1.0f : 0.0f);
  gi_on = gi ? 1.0f : 0.0f;
  glossy_on = glossy ? 1.0f : 0.0f;
  ambient = ::gl::lane::f(gi ? 0.0f : 0.50f);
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
  int const ind_w = ::std::max(1, im.width / iscale);
  int const ind_h = ::std::max(1, im.height / iscale);
  int const glo_w = ::std::max(1, im.width / gscale);
  int const glo_h = ::std::max(1, im.height / gscale);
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

  // The two small targets have their own size. The shadow and the diffuse
  // cones blur a lot, so they take the coarser grid. The reflection keeps
  // more detail, so a mirror stays a mirror.
  ::std::size_t const ind_count = ::std::size_t(ind_w) * ind_h;
  ::std::size_t const glo_count = ::std::size_t(glo_w) * glo_h;
  ::std::size_t const low_count = ::std::max(ind_count, glo_count);

  im.low_pixels.resize(low_count * 4);
  im.indirect.resize(ind_count * 4);
  im.reflected.resize(glo_count * 4);

  auto low = reinterpret_cast<unsigned char (*)[4]>(im.low_pixels.data());
  auto indirect = reinterpret_cast<float (*)[4]>(im.indirect.data());
  auto reflect = reinterpret_cast<float (*)[4]>(im.reflected.data());

  ::std::fill_n(&low[0][0], low_count * 4, 0xFF141210u);
  ::std::fill_n(&indirect[0][0], ind_count * 4, 0.0f);
  ::std::fill_n(&reflect[0][0], glo_count * 4, 0.0f);

  im.indirect_map = ::gl::Texture2D(im.indirect.data(), ::std::size_t(ind_w),
                                    ::std::size_t(ind_h),
                                    ::gl::TextureFormat::RGBA32F);
  im.glossy_map = ::gl::Texture2D(im.reflected.data(), ::std::size_t(glo_w),
                                  ::std::size_t(glo_h),
                                  ::gl::TextureFormat::RGBA32F);

  vec3 eye(im.eye.x[0], im.eye.y[0], im.eye.z[0]);
  mat4 view = ::gl::lookAt(eye, im.target, vec3(0.0f, 1.0f, 0.0f));
  mat4 projection = ::gl::perspective(::gl::radians(T(70.0f)),
                                      T(im.width) / T(im.height), T(0.05f),
                                      T(100.0f));
  mat4 mvp = projection * view;
  im.program->uniform.set("mvp", &mvp);

  ::gl::lane::vec2 inv_target(::gl::lane::f(1.0f / float(im.width)),
                              ::gl::lane::f(1.0f / float(im.height)));
  im.program->uniform.set("invTarget", &inv_target);
  im.program->uniform.set("indirectMap", &im.indirect_map);
  im.program->uniform.set("glossyMap", &im.glossy_map);

  ::gl::lane::f pass(1.0f);
  im.program->uniform.set("passMode", &pass);

  im.context.set_target(std::size_t(ind_w), std::size_t(ind_h), low, indirect);
  im.context.clear_depth();
  im.context.draw(*im.program, im.triangles, im.state);

  pass = ::gl::lane::f(2.0f);
  im.context.set_target(std::size_t(glo_w), std::size_t(glo_h), low, reflect);
  im.context.clear_depth();
  im.context.draw(*im.program, im.triangles, im.state);

  pass = ::gl::lane::f(0.0f);
  im.context.set_target(std::size_t(im.width), std::size_t(im.height), bgra,
                        nullptr);
  ::std::fill_n(&bgra[0][0], ::std::size_t(im.width) * im.height * 4,
                0xFF141210u);
  im.context.clear_depth();
  im.context.draw(*im.program, im.triangles, im.state);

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

  auto const end = ::std::chrono::steady_clock::now();
  im.stats.frame_ms =
    ::std::chrono::duration<double, std::milli>(end - start).count();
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
