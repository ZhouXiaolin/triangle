#pragma once

// Texture sampling for 3D shader code.
//
//   Texture3D  one volume resource with a runtime format and an optional mip
//              chain. The caller owns the storage of every level.
//
// Sampling is trilinear at an explicit level. A fractional level blends the
// two nearest mip levels, so a cone trace does not show a step where its
// footprint crosses a mip boundary. The format decides how a texel becomes
// vec4, as in Texture2D.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>

#include "lane.hpp"
#include "math.hpp"
#include "texture.hpp"

namespace gl {

struct Texture3D {
  void const *data = nullptr;
  ::std::size_t width = 0, height = 0, depth = 0;
  TextureFormat format = TextureFormat::RGBA32F;
  void const *mip[8] = {};
  int levels = 0;

  Texture3D() = default;

  Texture3D(void const *data, ::std::size_t width, ::std::size_t height,
            ::std::size_t depth,
            TextureFormat format = TextureFormat::RGBA32F)
    : data(data), width(width), height(height), depth(depth), format(format) {}
};

inline
int
mip_level_count3d(::std::size_t width, ::std::size_t height,
                  ::std::size_t depth) {
  ::std::size_t n = ::std::max(width, ::std::max(height, depth));
  int levels = 1;

  while ((n >> levels) > 0 && levels < 8)
    ++levels;

  return levels;
}

namespace detail {
namespace texture3d {

// Reads one texel into four floats. The format decides the conversion.
inline
void
fetch_texel(TextureFormat format, void const *data, ::std::size_t width,
            ::std::size_t height, ::std::size_t x, ::std::size_t y,
            ::std::size_t z, float *dst) {
  ::std::size_t index = (z * height + y) * width + x;

  if (format == TextureFormat::RGBA32F) {
    float const *p = static_cast<float const *>(data) + index * 4;
    for (int k=0; k<4; ++k)
      dst[k] = p[k];
    return;
  }

  unsigned char const *p = static_cast<unsigned char const *>(data) + index * 4;

  if (format == TextureFormat::RGBA8_sRGB) {
    ::std::array<float, 256> const& lut = ::gl::detail::srgb_lut();
    dst[0] = lut[p[0]];
    dst[1] = lut[p[1]];
    dst[2] = lut[p[2]];
    dst[3] = float(p[3]) / 255.0f;
  } else {
    for (int k=0; k<4; ++k)
      dst[k] = float(p[k]) / 255.0f;
  }
}

// Reads the coverage of one texel. The shadow cone needs this channel only.
inline
float
fetch_alpha(TextureFormat format, void const *data, ::std::size_t width,
            ::std::size_t height, ::std::size_t x, ::std::size_t y,
            ::std::size_t z) {
  ::std::size_t index = (z * height + y) * width + x;

  if (format == TextureFormat::RGBA32F) {
    float const *p = static_cast<float const *>(data) + index * 4;
    return p[3];
  }

  unsigned char const *p = static_cast<unsigned char const *>(data) + index * 4;
  return float(p[3]) / 255.0f;
}

// Trilinear sampling of the coverage channel only. A walk that needs the
// opacity skips three quarters of the fetch work and all of the colour mix.
inline
float
sample_level_alpha(Texture3D const& s, int level, ::gl::vec<3,float> const& uvw) {
  ::std::size_t width = ::std::max(::std::size_t(1), s.width >> level);
  ::std::size_t height = ::std::max(::std::size_t(1), s.height >> level);
  ::std::size_t depth = ::std::max(::std::size_t(1), s.depth >> level);
  void const *data = level > 0 ? s.mip[level] : s.data;

  if (!data)
    return 0.0f;

  float x = ::std::min(::std::max(uvw.x, 0.0f), 1.0f) * float(width) - 0.5f;
  float y = ::std::min(::std::max(uvw.y, 0.0f), 1.0f) * float(height) - 0.5f;
  float z = ::std::min(::std::max(uvw.z, 0.0f), 1.0f) * float(depth) - 0.5f;

  int x0 = int(::std::floor(x)), y0 = int(::std::floor(y)), z0 = int(::std::floor(z));
  float fx = x - float(x0), fy = y - float(y0), fz = z - float(z0);
  int x1 = x0 + 1, y1 = y0 + 1, z1 = z0 + 1;

  x0 = ::std::min(::std::max(x0, 0), int(width) - 1);
  x1 = ::std::min(::std::max(x1, 0), int(width) - 1);
  y0 = ::std::min(::std::max(y0, 0), int(height) - 1);
  y1 = ::std::min(::std::max(y1, 0), int(height) - 1);
  z0 = ::std::min(::std::max(z0, 0), int(depth) - 1);
  z1 = ::std::min(::std::max(z1, 0), int(depth) - 1);

  float c000 = fetch_alpha(s.format, data, width, height,
               ::std::size_t(x0), ::std::size_t(y0),
               ::std::size_t(z0));
  float c100 = fetch_alpha(s.format, data, width, height,
               ::std::size_t(x1), ::std::size_t(y0),
               ::std::size_t(z0));
  float c010 = fetch_alpha(s.format, data, width, height,
               ::std::size_t(x0), ::std::size_t(y1),
               ::std::size_t(z0));
  float c110 = fetch_alpha(s.format, data, width, height,
               ::std::size_t(x1), ::std::size_t(y1),
               ::std::size_t(z0));
  float c001 = fetch_alpha(s.format, data, width, height,
               ::std::size_t(x0), ::std::size_t(y0),
               ::std::size_t(z1));
  float c101 = fetch_alpha(s.format, data, width, height,
               ::std::size_t(x1), ::std::size_t(y0),
               ::std::size_t(z1));
  float c011 = fetch_alpha(s.format, data, width, height,
               ::std::size_t(x0), ::std::size_t(y1),
               ::std::size_t(z1));
  float c111 = fetch_alpha(s.format, data, width, height,
               ::std::size_t(x1), ::std::size_t(y1),
               ::std::size_t(z1));

  float c00 = c000 + (c100 - c000) * fx;
  float c10 = c010 + (c110 - c010) * fx;
  float c01 = c001 + (c101 - c001) * fx;
  float c11 = c011 + (c111 - c011) * fx;
  float c0 = c00 + (c10 - c00) * fy;
  float c1 = c01 + (c11 - c01) * fy;
  return c0 + (c1 - c0) * fz;
}

// Trilinear sampling at one integer level. Coordinates use the GL convention:
// texel centres at (i + 0.5) / size, clamped to the edge.
inline ::gl::vec<4,float>
sample_level(Texture3D const& s, int level, ::gl::vec<3,float> const& uvw) {
  ::gl::vec<4,float> out(0.0f, 0.0f, 0.0f, 0.0f);

  ::std::size_t width = ::std::max(::std::size_t(1), s.width >> level);
  ::std::size_t height = ::std::max(::std::size_t(1), s.height >> level);
  ::std::size_t depth = ::std::max(::std::size_t(1), s.depth >> level);
  void const *data = level > 0 ? s.mip[level] : s.data;

  if (!data)
    return out;

  float x = ::std::min(::std::max(uvw.x, 0.0f), 1.0f) * float(width) - 0.5f;
  float y = ::std::min(::std::max(uvw.y, 0.0f), 1.0f) * float(height) - 0.5f;
  float z = ::std::min(::std::max(uvw.z, 0.0f), 1.0f) * float(depth) - 0.5f;

  int x0 = int(::std::floor(x)), y0 = int(::std::floor(y)), z0 = int(::std::floor(z));
  float fx = x - float(x0), fy = y - float(y0), fz = z - float(z0);
  int x1 = x0 + 1, y1 = y0 + 1, z1 = z0 + 1;

  x0 = ::std::min(::std::max(x0, 0), int(width) - 1);
  x1 = ::std::min(::std::max(x1, 0), int(width) - 1);
  y0 = ::std::min(::std::max(y0, 0), int(height) - 1);
  y1 = ::std::min(::std::max(y1, 0), int(height) - 1);
  z0 = ::std::min(::std::max(z0, 0), int(depth) - 1);
  z1 = ::std::min(::std::max(z1, 0), int(depth) - 1);

  float c000[4], c100[4], c010[4], c110[4];
  float c001[4], c101[4], c011[4], c111[4];

  detail::texture3d::fetch_texel(s.format, data, width, height,
                                 ::std::size_t(x0), ::std::size_t(y0),
                                 ::std::size_t(z0), c000);
  detail::texture3d::fetch_texel(s.format, data, width, height,
                                 ::std::size_t(x1), ::std::size_t(y0),
                                 ::std::size_t(z0), c100);
  detail::texture3d::fetch_texel(s.format, data, width, height,
                                 ::std::size_t(x0), ::std::size_t(y1),
                                 ::std::size_t(z0), c010);
  detail::texture3d::fetch_texel(s.format, data, width, height,
                                 ::std::size_t(x1), ::std::size_t(y1),
                                 ::std::size_t(z0), c110);
  detail::texture3d::fetch_texel(s.format, data, width, height,
                                 ::std::size_t(x0), ::std::size_t(y0),
                                 ::std::size_t(z1), c001);
  detail::texture3d::fetch_texel(s.format, data, width, height,
                                 ::std::size_t(x1), ::std::size_t(y0),
                                 ::std::size_t(z1), c101);
  detail::texture3d::fetch_texel(s.format, data, width, height,
                                 ::std::size_t(x0), ::std::size_t(y1),
                                 ::std::size_t(z1), c011);
  detail::texture3d::fetch_texel(s.format, data, width, height,
                                 ::std::size_t(x1), ::std::size_t(y1),
                                 ::std::size_t(z1), c111);

  float const *lo[4] = { c000, c100, c010, c110 };
  float const *hi[4] = { c001, c101, c011, c111 };
  float out4[4];

  for (int k=0; k<4; ++k) {
    float c00 = lo[0][k] + (lo[1][k] - lo[0][k]) * fx;
    float c10 = lo[2][k] + (lo[3][k] - lo[2][k]) * fx;
    float c01 = hi[0][k] + (hi[1][k] - hi[0][k]) * fx;
    float c11 = hi[2][k] + (hi[3][k] - hi[2][k]) * fx;
    float c0 = c00 + (c10 - c00) * fy;
    float c1 = c01 + (c11 - c01) * fy;
    out4[k] = c0 + (c1 - c0) * fz;
  }

  return ::gl::vec<4,float>(out4[0], out4[1], out4[2], out4[3]);
}

} // namespace texture3d
} // namespace detail

// Trilinear sampling with an explicit level of detail. A fractional level
// blends the two nearest mip levels, the way textureLod does.
inline ::gl::vec<4,float>
texture3d(Texture3D const& s, ::gl::vec<3,float> const& uvw, float lod) {
  if (!s.data || s.width == 0 || s.height == 0 || s.depth == 0)
    return ::gl::vec<4,float>(0.0f, 0.0f, 0.0f, 0.0f);

  int levels = s.levels > 0 ? s.levels : 1;

  // A NaN level fails the test and selects level zero.
  if (!(lod > 0.0f))
    return detail::texture3d::sample_level(s, 0, uvw);

  if (lod >= float(levels - 1))
    return detail::texture3d::sample_level(s, levels - 1, uvw);

  int level = int(lod);
  float blend = lod - float(level);
  ::gl::vec<4,float> lo = detail::texture3d::sample_level(s, level, uvw);

  if (blend < 1e-4f)
    return lo;

  ::gl::vec<4,float> hi = detail::texture3d::sample_level(s, level + 1, uvw);
  float out4[4] = { lo.x, lo.y, lo.z, lo.w };
  float up4[4] = { hi.x, hi.y, hi.z, hi.w };

  for (int k=0; k<4; ++k)
    out4[k] += (up4[k] - out4[k]) * blend;

  return ::gl::vec<4,float>(out4[0], out4[1], out4[2], out4[3]);
}

// The same level blend for the coverage channel. The shadow cone walks many
// steps and needs the opacity alone, so this path skips all colour work.
inline float
texture3d_alpha(Texture3D const& s, ::gl::vec<3,float> const& uvw, float lod) {
  if (!s.data || s.width == 0 || s.height == 0 || s.depth == 0)
    return 0.0f;

  int levels = s.levels > 0 ? s.levels : 1;

  if (!(lod > 0.0f))
    return detail::texture3d::sample_level_alpha(s, 0, uvw);

  if (lod >= float(levels - 1))
    return detail::texture3d::sample_level_alpha(s, levels - 1, uvw);

  int level = int(lod);
  float blend = lod - float(level);
  float lo = detail::texture3d::sample_level_alpha(s, level, uvw);

  if (blend < 1e-4f)
    return lo;

  float hi = detail::texture3d::sample_level_alpha(s, level + 1, uvw);
  return lo + (hi - lo) * blend;
}

namespace lane {

// Per-lane trilinear sampling. One lane may sit on a different mip level.
inline vec<4>
texture3d(Texture3D const& s, vec<3> const& uvw, f lod) {
  float u[lane::width], v[lane::width], w[lane::width], l[lane::width];
  uvw.x.store(u);
  uvw.y.store(v);
  uvw.z.store(w);
  lod.store(l);

  float out[4][lane::width];

  for (int i=0; i<lane::width; ++i) {
    ::gl::vec<4,float> t =
      ::gl::texture3d(s, ::gl::vec<3,float>(u[i], v[i], w[i]), l[i]);
    out[0][i] = t.x;
    out[1][i] = t.y;
    out[2][i] = t.z;
    out[3][i] = t.w;
  }

  return vec<4>(pack(out[0]), pack(out[1]), pack(out[2]), pack(out[3]));
}

} // namespace lane

// Convenience overload for shader code that names the texture in the gl
// namespace rather than gl::lane.
inline lane::vec4
texture3d(Texture3D const& s, lane::vec3 const& uvw, lane::f lod) {
  return lane::texture3d(s, uvw, lod);
}

} // namespace gl
