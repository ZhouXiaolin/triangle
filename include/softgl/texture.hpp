#pragma once

// Texture sampling for shader code.
//
//   Texture2D  one texture resource with a runtime format and an optional mip
//              chain. RGBA8 and RGBA32F differ in format, not in type.
//
// Sampling is bilinear and clamps to the edge. All functions are 4-wide so a
// fragment shader can evaluate four pixels at once. The format decides how a
// texel becomes vec4: RGBA8 is normalized, RGBA8_sRGB is decoded to linear
// light, and RGBA32F is used as-is.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <type_traits>
#include <vector>

#include "lane.hpp"
#include "math.hpp"

namespace gl {

enum class TextureFormat {
  RGBA8,
  RGBA8_sRGB,
  RGBA32F
};

struct Texture2D {
  void const *data = nullptr;
  ::std::size_t width = 0, height = 0;
  TextureFormat format = TextureFormat::RGBA8;
  void const *mip[16] = {};
  int levels = 0;

  Texture2D() = default;

  Texture2D(void const *data, ::std::size_t width, ::std::size_t height,
            TextureFormat format = TextureFormat::RGBA8)
    : data(data), width(width), height(height), format(format) {}
};

inline
int
mip_level_count(::std::size_t width, ::std::size_t height) {
  int levels = 1;

  while ((::std::max(width, height) >> levels) > 0 && levels < 16)
    ++levels;

  return levels;
}

namespace detail {

// Builds a box-filtered mip chain. The input pixels stay
// owned by the caller; the mip levels are written to `storage`.
template<typename T>
  requires (::std::is_same_v<T, unsigned char> || ::std::is_same_v<T, float>)
inline void
build_mipmaps(Texture2D& s, ::std::vector<T>& storage) {
  if (!s.data || s.width == 0 || s.height == 0)
    return;
  if ((s.format == TextureFormat::RGBA32F) != ::std::is_same_v<T, float>)
    return;

  int levels = mip_level_count(s.width, s.height);
  ::std::size_t total = 0;

  for (int l=1; l<levels; ++l)
    total += ::std::max(::std::size_t(1), s.width >> l)
           * ::std::max(::std::size_t(1), s.height >> l) * 4;

  storage.resize(total);

  T *p = storage.data();
  s.mip[0] = s.data;

  for (int l=1; l<levels; ++l) {
    ::std::size_t w = ::std::max(::std::size_t(1), s.width >> l);
    ::std::size_t h = ::std::max(::std::size_t(1), s.height >> l);
    ::std::size_t pw = ::std::max(::std::size_t(1), s.width >> (l-1));
    ::std::size_t ph = ::std::max(::std::size_t(1), s.height >> (l-1));
    T const *src = static_cast<T const *>(s.mip[l-1]);

    s.mip[l] = p;

    for (::std::size_t y=0; y<h; ++y) {
      for (::std::size_t x=0; x<w; ++x) {
        ::std::conditional_t<::std::is_same_v<T, float>, float, unsigned> acc[4] = {};

        for (::std::size_t dy=0; dy<2; ++dy) {
          for (::std::size_t dx=0; dx<2; ++dx) {
            ::std::size_t sx = ::std::min(x*2 + dx, pw - 1);
            ::std::size_t sy = ::std::min(y*2 + dy, ph - 1);
            T const *q = src + (sy*pw + sx) * 4;

            for (int k=0; k<4; ++k)
              acc[k] += q[k];
          }
        }

        for (int k=0; k<4; ++k) {
          if constexpr (::std::is_same_v<T, float>)
            p[k] = acc[k] * 0.25f;
          else
            p[k] = (acc[k] + 2) / 4;
        }

        p += 4;
      }
    }
  }

  s.levels = levels;
}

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

template<TextureFormat Format>
inline ::gl::vec4
read_texel(void const *data, ::std::size_t index) {
  if constexpr (Format == TextureFormat::RGBA32F) {
    auto p = static_cast<float const *>(data) + index * 4;
    return {p[0], p[1], p[2], p[3]};
  } else {
    auto p = static_cast<unsigned char const *>(data) + index * 4;
    if constexpr (Format == TextureFormat::RGBA8_sRGB) {
      auto const& lut = srgb_lut();
      return {lut[p[0]], lut[p[1]], lut[p[2]], float(p[3]) / 255.0f};
    }
    return ::gl::vec4(p[0], p[1], p[2], p[3]) / 255.0f;
  }
}

template<typename Sample>
inline auto
sample_format(TextureFormat format, Sample sample) {
  switch (format) {
    case TextureFormat::RGBA32F:
      return sample.template operator()<TextureFormat::RGBA32F>();
    case TextureFormat::RGBA8_sRGB:
      return sample.template operator()<TextureFormat::RGBA8_sRGB>();
    default:
      return sample.template operator()<TextureFormat::RGBA8>();
  }
}

enum class Sampling2D { Mip, Linear, Nearest };

template<Sampling2D Mode, TextureFormat Format>
inline lane::vec4
sample_2d(void const *data, ::std::size_t width,
          ::std::size_t height, float const *u, float const *v) {
  float out[4][lane::width];
  int w = int(width), h = int(height);

  auto texel = [&](int x, int y) {
    x = ::std::clamp(x, 0, w - 1);
    y = ::std::clamp(y, 0, h - 1);
    return read_texel<Format>(data, ::std::size_t(y) * width + x);
  };

  for (int i=0; i<lane::width; ++i) {
    ::gl::vec4 color;
    if constexpr (Mode == Sampling2D::Nearest) {
      color = texel(int(::std::floor(u[i] * float(w))),
                    int(::std::floor((1.0f - v[i]) * float(h))));
    } else {
      float x, y;
      if constexpr (Mode == Sampling2D::Mip) {
        x = ::std::clamp(u[i], 0.0f, 1.0f) * float(width - 1);
        y = ::std::clamp(v[i], 0.0f, 1.0f) * float(height - 1);
      } else {
        x = u[i] * float(w) - 0.5f;
        y = (1.0f - v[i]) * float(h) - 0.5f;
      }

      int x0 = int(x), y0 = int(y);
      if constexpr (Mode == Sampling2D::Linear) {
        x0 = int(::std::floor(x));
        y0 = int(::std::floor(y));
      }
      float fx = x - float(x0), fy = y - float(y0);
      auto a = texel(x0, y0), b = texel(x0 + 1, y0);
      auto c = texel(x0, y0 + 1), d = texel(x0 + 1, y0 + 1);
      auto top = a + (b - a) * fx;
      auto bottom = c + (d - c) * fx;
      color = top + (bottom - top) * fy;
    }
    for (int k=0; k<4; ++k)
      out[k][i] = color[k];
  }
  return {lane::pack(out[0]), lane::pack(out[1]), lane::pack(out[2]), lane::pack(out[3])};
}

template<Sampling2D Mode>
inline lane::vec4
sample_2d(Texture2D const& s, lane::vec2 const& uv) {
  float u[lane::width], v[lane::width];
  uv.x.store(u);
  uv.y.store(v);
  return sample_format(s.format, [&]<TextureFormat Format> {
    return sample_2d<Mode, Format>(s.data, s.width, s.height, u, v);
  });
}

} // namespace detail

inline void
build_mipmaps(Texture2D& s, ::std::vector<unsigned char>& storage) {
  detail::build_mipmaps(s, storage);
}

inline void
build_mipmaps(Texture2D& s, ::std::vector<float>& storage) {
  detail::build_mipmaps(s, storage);
}

namespace lane {

// Bilinear sampling. Level of detail comes from the screen-space derivatives
// of the texture coordinates, so the caller must pass a packed quad where
// lanes 0..3 are the four fragment positions.
inline vec<4>
texture(Texture2D const& s, vec<2> const& uv) {
  float u[lane::width], v[lane::width];
  uv.x.store(u);
  uv.y.store(v);

  ::std::size_t width = s.width, height = s.height;
  void const *data = s.data;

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

  return detail::sample_format(s.format, [&]<TextureFormat Format> {
    return detail::sample_2d<detail::Sampling2D::Mip, Format>(data, width, height, u, v);
  });
}

// GL coordinates use texel centers and put v = 0 on the bottom row.
inline vec<4>
texture_gl(Texture2D const& s, vec<2> const& uv) {
  return detail::sample_2d<detail::Sampling2D::Linear>(s, uv);
}

inline vec<4>
texture_gl_nearest(Texture2D const& s, vec<2> const& uv) {
  return detail::sample_2d<detail::Sampling2D::Nearest>(s, uv);
}

} // namespace lane

// Convenience overload for shader code that names the texture in the gl
// namespace rather than gl::lane.
inline lane::vec4
texture(Texture2D const& s, lane::vec2 const& uv) {
  return lane::texture(s, uv);
}

} // namespace gl
