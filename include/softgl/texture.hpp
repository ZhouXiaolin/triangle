#pragma once

// Texture samplers for shader code.
//
//   Sampler2D       RGBA8 image with an optional mip chain.
//   Sampler2DFloat  RGBA32F image, used for HDR render targets and post effects.
//
// Sampling is bilinear and clamps to the edge. All functions are 4-wide so a
// fragment shader can evaluate four pixels at once.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <vector>

#include <glm/glm.hpp>

#include "lane.hpp"

namespace gl {

struct Sampler2D {
  unsigned char const *data = nullptr;
  ::std::size_t width = 0, height = 0;
  unsigned char const *mip[16] = {};
  int levels = 0;
};

struct Sampler2DFloat {
  float const *data = nullptr;
  ::std::size_t width = 0, height = 0;
};

// Builds a box-filtered mip chain for a Sampler2D. The input pixels stay owned
// by the caller; the mip levels are written to `storage`.
inline
void
build_mipmaps(Sampler2D& s, ::std::vector<unsigned char>& storage) {
  if (!s.data || s.width == 0 || s.height == 0)
    return;

  ::std::size_t levels = 1;

  while ((::std::max(s.width, s.height) >> levels) > 0 && levels < 16)
    ++levels;

  ::std::size_t total = 0;

  for (::std::size_t l=1; l<levels; ++l)
    total += ::std::max(::std::size_t(1), s.width >> l)
           * ::std::max(::std::size_t(1), s.height >> l) * 4;

  storage.assign(total, 0);

  unsigned char *p = storage.data();
  s.mip[0] = s.data;

  for (::std::size_t l=1; l<levels; ++l) {
    ::std::size_t w = ::std::max(::std::size_t(1), s.width >> l);
    ::std::size_t h = ::std::max(::std::size_t(1), s.height >> l);
    ::std::size_t pw = ::std::max(::std::size_t(1), s.width >> (l-1));
    ::std::size_t ph = ::std::max(::std::size_t(1), s.height >> (l-1));
    unsigned char const *src = s.mip[l-1];

    s.mip[l] = p;

    for (::std::size_t y=0; y<h; ++y) {
      for (::std::size_t x=0; x<w; ++x) {
        unsigned acc[4] = {};

        for (::std::size_t dy=0; dy<2; ++dy) {
          for (::std::size_t dx=0; dx<2; ++dx) {
            ::std::size_t sx = ::std::min(x*2 + dx, pw - 1);
            ::std::size_t sy = ::std::min(y*2 + dy, ph - 1);
            unsigned char const *q = src + (sy*pw + sx) * 4;

            for (int k=0; k<4; ++k)
              acc[k] += q[k];
          }
        }

        for (int k=0; k<4; ++k)
          p[k] = (acc[k] + 2) / 4;

        p += 4;
      }
    }
  }

  s.levels = int(levels);
}

namespace detail {

inline float
srgb_to_linear(unsigned char v) {
  float x = float(v) / 255.0f;
  return x <= 0.04045f ? x / 12.92f : ::std::pow((x + 0.055f) / 1.055f, 2.4f);
}

inline ::std::array<float, 256> const&
srgb_lut() {
  static ::std::array<float, 256> const lut = [] {
    ::std::array<float, 256> table {};
    for (int i=0; i<256; ++i)
      table[i] = srgb_to_linear((unsigned char)i);
    return table;
  }();
  return lut;
}

} // namespace detail

namespace lane {

// Bilinear RGBA8 sampling. Level of detail comes from the screen-space
// derivatives of the texture coordinates, so the caller must pass a packed
// quad where lanes 0..3 are the four fragment positions.
inline vec<4>
texture(Sampler2D const& s, vec<2> const& uv) {
  float u[4], v[4];
  uv.x.store(u);
  uv.y.store(v);

  ::std::size_t width = s.width, height = s.height;
  unsigned char const *data = s.data;

  if (s.levels > 1) {
    float dudx = u[1] - u[0], dvdx = v[1] - v[0];
    float dudy = u[2] - u[0], dvdy = v[2] - v[0];
    float rx = dudx * float(width), ry = dvdx * float(height);
    float ux = dudy * float(width), uy = dvdy * float(height);
    float rho2 = ::std::max(rx*rx + ry*ry, ux*ux + uy*uy);
    unsigned bits;
    ::std::memcpy(&bits, &rho2, 4);
    int e = int(bits >> 23) - 127;
    int level = e > 0 ? e >> 1 : 0;

    if (level > 0) {
      if (level >= s.levels)
        level = s.levels - 1;

      data = s.mip[level];
      width = ::std::max(::std::size_t(1), width >> level);
      height = ::std::max(::std::size_t(1), height >> level);
    }
  }

  float out[4][4];

  for (int i=0; i<4; ++i) {
    float x = ::std::min(::std::max(u[i], 0.0f), 1.0f) * float(width - 1);
    float y = ::std::min(::std::max(v[i], 0.0f), 1.0f) * float(height - 1);

    int x0 = int(x), y0 = int(y);
    int x1 = ::std::min(x0 + 1, int(width) - 1);
    int y1 = ::std::min(y0 + 1, int(height) - 1);
    float fx = x - float(x0), fy = y - float(y0);

    auto texel = [&](int tx, int ty, float *dst) {
      unsigned char const *p = data + (::std::size_t(ty) * width + ::std::size_t(tx)) * 4;
      for (int k=0; k<4; ++k)
        dst[k] = float(p[k]) / 255.0f;
    };

    float a[4], b[4], c[4], d[4];
    texel(x0, y0, a);
    texel(x1, y0, b);
    texel(x0, y1, c);
    texel(x1, y1, d);

    for (int k=0; k<4; ++k) {
      float top = a[k] + (b[k] - a[k]) * fx;
      float bottom = c[k] + (d[k] - c[k]) * fx;
      out[k][i] = top + (bottom - top) * fy;
    }
  }

  return vec<4>(f(out[0][0], out[0][1], out[0][2], out[0][3]),
                f(out[1][0], out[1][1], out[1][2], out[1][3]),
                f(out[2][0], out[2][1], out[2][2], out[2][3]),
                f(out[3][0], out[3][1], out[3][2], out[3][3]));
}

// Same as texture(), but decodes sRGB to linear light before filtering.
inline vec<4>
texture_srgb(Sampler2D const& s, vec<2> const& uv) {
  ::std::array<float, 256> const& lut = detail::srgb_lut();

  float u[4], v[4];
  uv.x.store(u);
  uv.y.store(v);

  ::std::size_t width = s.width, height = s.height;
  unsigned char const *data = s.data;

  if (s.levels > 1) {
    float dudx = u[1] - u[0], dvdx = v[1] - v[0];
    float dudy = u[2] - u[0], dvdy = v[2] - v[0];
    float rx = dudx * float(width), ry = dvdx * float(height);
    float ux = dudy * float(width), uy = dvdy * float(height);
    float rho2 = ::std::max(rx*rx + ry*ry, ux*ux + uy*uy);
    unsigned bits;
    ::std::memcpy(&bits, &rho2, 4);
    int e = int(bits >> 23) - 127;
    int level = e > 0 ? e >> 1 : 0;

    if (level > 0) {
      if (level >= s.levels)
        level = s.levels - 1;

      data = s.mip[level];
      width = ::std::max(::std::size_t(1), width >> level);
      height = ::std::max(::std::size_t(1), height >> level);
    }
  }

  float out[4][4];

  for (int i=0; i<4; ++i) {
    float x = ::std::min(::std::max(u[i], 0.0f), 1.0f) * float(width - 1);
    float y = ::std::min(::std::max(v[i], 0.0f), 1.0f) * float(height - 1);

    int x0 = int(x), y0 = int(y);
    int x1 = ::std::min(x0 + 1, int(width) - 1);
    int y1 = ::std::min(y0 + 1, int(height) - 1);
    float fx = x - float(x0), fy = y - float(y0);

    auto texel = [&](int tx, int ty, float *dst) {
      unsigned char const *p = data + (::std::size_t(ty) * width + ::std::size_t(tx)) * 4;
      dst[0] = lut[p[0]];
      dst[1] = lut[p[1]];
      dst[2] = lut[p[2]];
      dst[3] = float(p[3]) / 255.0f;
    };

    float a[4], b[4], c[4], d[4];
    texel(x0, y0, a);
    texel(x1, y0, b);
    texel(x0, y1, c);
    texel(x1, y1, d);

    for (int k=0; k<4; ++k) {
      float top = a[k] + (b[k] - a[k]) * fx;
      float bottom = c[k] + (d[k] - c[k]) * fx;
      out[k][i] = top + (bottom - top) * fy;
    }
  }

  return vec<4>(f(out[0][0], out[0][1], out[0][2], out[0][3]),
                f(out[1][0], out[1][1], out[1][2], out[1][3]),
                f(out[2][0], out[2][1], out[2][2], out[2][3]),
                f(out[3][0], out[3][1], out[3][2], out[3][3]));
}

// Bilinear RGBA32F sampling. Like texture(), it clamps to the edge, but v is
// flipped so v = 0 addresses the last row.
inline vec<4>
texture(Sampler2DFloat const& s, vec<2> const& uv) {
  float u[4], v[4];
  uv.x.store(u);
  uv.y.store(v);

  float out[4][4];

  for (int i=0; i<4; ++i) {
    float x = ::std::min(::std::max(u[i], 0.0f), 1.0f) * float(s.width - 1);
    float y = (1.0f - ::std::min(::std::max(v[i], 0.0f), 1.0f)) * float(s.height - 1);

    int x0 = int(x), y0 = int(y);
    int x1 = ::std::min(x0 + 1, int(s.width) - 1);
    int y1 = ::std::min(y0 + 1, int(s.height) - 1);
    float fx = x - float(x0), fy = y - float(y0);

    auto texel = [&](int tx, int ty, float *dst) {
      float const *p = s.data + (::std::size_t(ty) * s.width + ::std::size_t(tx)) * 4;
      for (int k=0; k<4; ++k)
        dst[k] = p[k];
    };

    float a[4], b[4], c[4], d[4];
    texel(x0, y0, a);
    texel(x1, y0, b);
    texel(x0, y1, c);
    texel(x1, y1, d);

    for (int k=0; k<4; ++k) {
      float top = a[k] + (b[k] - a[k]) * fx;
      float bottom = c[k] + (d[k] - c[k]) * fx;
      out[k][i] = top + (bottom - top) * fy;
    }
  }

  return vec<4>(f(out[0][0], out[0][1], out[0][2], out[0][3]),
                f(out[1][0], out[1][1], out[1][2], out[1][3]),
                f(out[2][0], out[2][1], out[2][2], out[2][3]),
                f(out[3][0], out[3][1], out[3][2], out[3][3]));
}

// Bilinear sampling of a float image using GL conventions: texel centers at
// (i + 0.5) / size, clamp to edge, and v = 0 is the bottom row.
inline vec<4>
texture_gl(Sampler2DFloat const& s, vec<2> const& uv) {
  float u[4], v[4];
  uv.x.store(u);
  uv.y.store(v);
  float out[4][4];
  int w = int(s.width), h = int(s.height);
  for (int i=0; i<4; ++i) {
    float x = u[i] * float(w) - 0.5f;
    float y = (1.0f - v[i]) * float(h) - 0.5f;
    int x0 = int(::std::floor(x)), y0 = int(::std::floor(y));
    float fx = x - float(x0), fy = y - float(y0);
    int x1 = x0 + 1, y1 = y0 + 1;
    x0 = ::std::min(::std::max(x0, 0), w - 1);
    x1 = ::std::min(::std::max(x1, 0), w - 1);
    y0 = ::std::min(::std::max(y0, 0), h - 1);
    y1 = ::std::min(::std::max(y1, 0), h - 1);
    float const *a = s.data + (::std::size_t(y0) * w + x0) * 4;
    float const *b = s.data + (::std::size_t(y0) * w + x1) * 4;
    float const *c = s.data + (::std::size_t(y1) * w + x0) * 4;
    float const *d = s.data + (::std::size_t(y1) * w + x1) * 4;
    for (int k=0; k<4; ++k) {
      float top = a[k] + (b[k] - a[k]) * fx;
      float bottom = c[k] + (d[k] - c[k]) * fx;
      out[k][i] = top + (bottom - top) * fy;
    }
  }
  return vec<4>(f(out[0][0], out[0][1], out[0][2], out[0][3]),
                f(out[1][0], out[1][1], out[1][2], out[1][3]),
                f(out[2][0], out[2][1], out[2][2], out[2][3]),
                f(out[3][0], out[3][1], out[3][2], out[3][3]));
}

// Nearest-neighbor sampling of a float image, GL conventions.
inline vec<4>
texture_gl_nearest(Sampler2DFloat const& s, vec<2> const& uv) {
  float u[4], v[4];
  uv.x.store(u);
  uv.y.store(v);
  float out[4][4];
  int w = int(s.width), h = int(s.height);
  for (int i=0; i<4; ++i) {
    int x = int(::std::floor(u[i] * float(w)));
    int y = int(::std::floor((1.0f - v[i]) * float(h)));
    x = ::std::min(::std::max(x, 0), w - 1);
    y = ::std::min(::std::max(y, 0), h - 1);
    float const *p = s.data + (::std::size_t(y) * w + x) * 4;
    for (int k=0; k<4; ++k)
      out[k][i] = p[k];
  }
  return vec<4>(f(out[0][0], out[0][1], out[0][2], out[0][3]),
                f(out[1][0], out[1][1], out[1][2], out[1][3]),
                f(out[2][0], out[2][1], out[2][2], out[2][3]),
                f(out[3][0], out[3][1], out[3][2], out[3][3]));
}

} // namespace lane

// Convenience overloads for shader code that names the sampler in the gl
// namespace rather than gl::lane.
inline lane::vec4
texture(Sampler2D const& s, lane::vec2 const& uv) {
  return lane::texture(s, uv);
}

inline lane::vec4
texture(Sampler2DFloat const& s, lane::vec2 const& uv) {
  return lane::texture(s, uv);
}

} // namespace gl
