#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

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

namespace detail::texture3d {

struct Axis {
  ::std::size_t lo, hi;
  float weight;
};

inline Axis
sample_axis(float uv, ::std::size_t size) {
  float pixel = uv * float(size) - 0.5f;
  int base = int(::std::floor(pixel));
  return {::std::size_t(::std::clamp(base, 0, int(size) - 1)),
          ::std::size_t(::std::clamp(base + 1, 0, int(size) - 1)),
          pixel - float(base)};
}

template<typename Read>
inline auto
sample_level(Texture3D const& s, int level, ::gl::vec3 const& uvw, Read read) {
  using Value = decltype(read(nullptr, 0));
  void const *data = level > 0 ? s.mip[level] : s.data;
  if (!data)
    return Value{};

  auto width = ::std::max(::std::size_t(1), s.width >> level);
  auto height = ::std::max(::std::size_t(1), s.height >> level);
  auto depth = ::std::max(::std::size_t(1), s.depth >> level);
  Axis x = sample_axis(uvw.x, width);
  Axis y = sample_axis(uvw.y, height);
  Axis z = sample_axis(uvw.z, depth);

  auto row = [&](::std::size_t j, ::std::size_t k) {
    auto offset = (k * height + j) * width;
    auto lo = read(data, offset + x.lo);
    auto hi = read(data, offset + x.hi);
    return lo + (hi - lo) * x.weight;
  };
  auto slice = [&](::std::size_t k) {
    auto lo = row(y.lo, k);
    auto hi = row(y.hi, k);
    return lo + (hi - lo) * y.weight;
  };
  auto lo = slice(z.lo);
  auto hi = slice(z.hi);
  return lo + (hi - lo) * z.weight;
}

struct MipBlend {
  int level;
  float weight;
};

inline MipBlend
mip_blend(float lod, int last) {
  if (!(lod > 0.0f))
    return {0, 0.0f};
  if (lod >= float(last))
    return {last, 0.0f};
  int level = int(lod);
  float weight = lod - float(level);
  return {level, weight < 1e-4f ? 0.0f : weight};
}

template<typename Sample>
inline auto
sample_mips(Sample sample, MipBlend mip) {
  auto lo = sample(mip.level);
  return mip.weight > 0.0f
    ? lo + (sample(mip.level + 1) - lo) * mip.weight : lo;
}

template<typename Read>
inline auto
sample(Texture3D const& s, ::gl::vec3 uvw, float lod, Read read) {
  using Value = decltype(read(nullptr, 0));
  if (!s.data || !s.width || !s.height || !s.depth)
    return Value{};

  uvw = min(max(uvw, 0.0f), 1.0f);
  return sample_mips([&](int level) { return sample_level(s, level, uvw, read); },
                     mip_blend(lod, ::std::max(1, s.levels) - 1));
}

#if defined(GL_LANE_SSE) || defined(GL_LANE_AVX)
struct RgbaSimd {
  __m128 v = _mm_setzero_ps();

  RgbaSimd operator+(RgbaSimd b) const { return {_mm_add_ps(v, b.v)}; }
  RgbaSimd operator-(RgbaSimd b) const { return {_mm_sub_ps(v, b.v)}; }
  RgbaSimd operator*(float w) const { return {_mm_mul_ps(v, _mm_set1_ps(w))}; }

  ::gl::vec4 rgba() const {
    float result[4];
    _mm_storeu_ps(result, v);
    return {result[0], result[1], result[2], result[3]};
  }
};
#elif defined(GL_LANE_NEON)
struct RgbaSimd {
  float32x4_t v = vdupq_n_f32(0.0f);

  RgbaSimd operator+(RgbaSimd b) const { return {vaddq_f32(v, b.v)}; }
  RgbaSimd operator-(RgbaSimd b) const { return {vsubq_f32(v, b.v)}; }
  RgbaSimd operator*(float w) const { return {vmulq_f32(v, vdupq_n_f32(w))}; }

  ::gl::vec4 rgba() const {
    float result[4];
    vst1q_f32(result, v);
    return {result[0], result[1], result[2], result[3]};
  }
};

inline RgbaSimd
texel_rgba8_neon(void const *data, ::std::size_t index) {
  auto p = static_cast<unsigned char const *>(data) + index * 4;
  ::std::uint32_t bytes[4] = {p[0], p[1], p[2], p[3]};
  return RgbaSimd{vcvtq_f32_u32(vld1q_u32(bytes))};
}
#endif

inline ::gl::vec4
sample_rgba8(Texture3D const& s, ::gl::vec3 uvw, MipBlend mip) {
  uvw = min(max(uvw, 0.0f), 1.0f);
  auto value = sample_mips([&](int level) {
    return sample_level(s, level, uvw, [](void const *data, ::std::size_t index) {
#if defined(GL_LANE_SSE) || defined(GL_LANE_AVX)
      int rgba;
      ::std::memcpy(&rgba, static_cast<unsigned char const *>(data) + index * 4, sizeof(rgba));
      auto bytes = _mm_cvtsi32_si128(rgba);
      auto words = _mm_unpacklo_epi8(bytes, _mm_setzero_si128());
      auto channels = _mm_unpacklo_epi16(words, _mm_setzero_si128());
      return RgbaSimd{_mm_mul_ps(_mm_cvtepi32_ps(channels), _mm_set1_ps(1.0f / 255.0f))};
#elif defined(GL_LANE_NEON)
      auto value = texel_rgba8_neon(data, index);
      return RgbaSimd{vmulq_f32(value.v, vdupq_n_f32(1.0f / 255.0f))};
#else
      return detail::read_texel<TextureFormat::RGBA8>(data, index);
#endif
    });
  }, mip);
#if defined(GL_LANE_SSE) || defined(GL_LANE_AVX)
  return value.rgba();
#elif defined(GL_LANE_NEON)
  return value.rgba();
#else
  return value;
#endif
}

template<typename Read>
inline ::gl::vec2
sample_alpha_pair(Texture3D const& s, ::gl::vec3 uvw, ::gl::vec2 lod, Read read) {
  if (!s.data || !s.width || !s.height || !s.depth)
    return {};

  uvw = min(max(uvw, 0.0f), 1.0f);
  int last = ::std::max(1, s.levels) - 1;
  MipBlend first = mip_blend(lod.x, last);
  MipBlend second = mip_blend(lod.y, last);
  auto sample = [&](int level) { return sample_level(s, level, uvw, read); };
  float lo = sample(first.level);
  float hi = first.weight > 0.0f ? sample(first.level + 1) : lo;
  auto shared = [&](int level) {
    if (level == first.level)
      return lo;
    if (first.weight > 0.0f && level == first.level + 1)
      return hi;
    return sample(level);
  };
  return {first.weight > 0.0f ? lo + (hi - lo) * first.weight : lo,
          sample_mips(shared, second)};
}

inline constexpr auto read_alpha8 = [](void const *data, ::std::size_t index) {
  return float(static_cast<unsigned char const *>(data)[4 * index + 3]) / 255.0f;
};

inline constexpr auto read_alpha_float = [](void const *data, ::std::size_t index) {
  return static_cast<float const *>(data)[4 * index + 3];
};

}

inline ::gl::vec4
texture3d(Texture3D const& s, ::gl::vec3 const& uvw, float lod) {
  return detail::sample_format(s.format, [&]<TextureFormat Format> {
    return detail::texture3d::sample(s, uvw, lod, [](void const *data, ::std::size_t index) {
      return detail::read_texel<Format>(data, index);
    });
  });
}

inline float
texture3d_alpha(Texture3D const& s, ::gl::vec3 const& uvw, float lod) {
  if (s.format == TextureFormat::RGBA32F)
    return detail::texture3d::sample(s, uvw, lod, detail::texture3d::read_alpha_float);
  return detail::texture3d::sample(s, uvw, lod, detail::texture3d::read_alpha8);
}

inline ::gl::vec2
texture3d_alpha(Texture3D const& s, ::gl::vec3 const& uvw, ::gl::vec2 lod) {
  if (s.format == TextureFormat::RGBA32F)
    return detail::texture3d::sample_alpha_pair(s, uvw, lod, detail::texture3d::read_alpha_float);
  return detail::texture3d::sample_alpha_pair(s, uvw, lod, detail::texture3d::read_alpha8);
}

class Texture3DAlpha8 {
public:
  void
  build(Texture3D const& source) {
    if (source.format == TextureFormat::RGBA32F)
      throw ::std::invalid_argument("Texture3DAlpha8 needs an 8-bit source");
    count_ = ::std::clamp(source.levels, 1, int(levels_.size()));
    for (int l=0; l<count_; ++l) {
      auto& level = levels_[l];
      level.width = ::std::max(::std::size_t(1), source.width >> l);
      level.height = ::std::max(::std::size_t(1), source.height >> l);
      level.depth = ::std::max(::std::size_t(1), source.depth >> l);
#if defined(GL_LANE_SSE) || defined(GL_LANE_AVX)
      level.scale = _mm_setr_ps(float(level.width), float(level.height), float(level.depth), 0.0f);
      level.last = _mm_sub_ps(level.scale, _mm_set1_ps(1.0f));
#elif defined(GL_LANE_NEON)
      level.scale = vsetq_lane_f32(float(level.width),
                    vsetq_lane_f32(float(level.height),
                    vsetq_lane_f32(float(level.depth), vdupq_n_f32(0.0f), 2), 1), 0);
      level.last = vsubq_f32(level.scale, vdupq_n_f32(1.0f));
#endif
      auto data = static_cast<unsigned char const*>(l ? source.mip[l] : source.data);
      level.cells.clear();
      if (!source.data || !data || !source.width || !source.height || !source.depth)
        continue;
      auto row_width = level.width + 1;
      level.cells.resize(4 * row_width * level.height * level.depth);
      for (::std::size_t z=0; z<level.depth; ++z)
        for (::std::size_t y=0; y<level.height; ++y) {
          auto dy = y + 1 < level.height ? level.width : 0;
          auto dz = z + 1 < level.depth ? level.width * level.height : 0;
          auto row = z * level.height + y;
          for (::std::size_t x=0; x<row_width; ++x) {
            auto offset = row * level.width + ::std::min(x, level.width - 1);
            auto* cell = level.cells.data() + 4 * (row * row_width + x);
            for (int corner=0; corner<4; ++corner) {
              auto index = offset + (corner & 1 ? dy : 0) + (corner & 2 ? dz : 0);
              cell[corner] = data[4 * index + 3];
            }
          }
        }
    }
  }

  int levels() const { return count_; }

  float
  sample(int l, ::gl::vec3 uvw) const {
    auto const& level = levels_[l];
    if (level.cells.empty())
      return 0.0f;
#if defined(GL_LANE_SSE) || defined(GL_LANE_AVX)
    auto uv = _mm_setr_ps(uvw.x, uvw.y, uvw.z, 0.0f);
    auto pixel = _mm_max_ps(_mm_sub_ps(_mm_mul_ps(uv, level.scale), _mm_set1_ps(0.5f)),
                           _mm_setzero_ps());
    auto index = _mm_cvttps_epi32(_mm_min_ps(pixel, level.last));
    auto x = ::std::size_t(_mm_cvtsi128_si32(index));
    auto y = ::std::size_t(_mm_cvtsi128_si32(_mm_srli_si128(index, 4)));
    auto z = ::std::size_t(_mm_cvtsi128_si32(_mm_srli_si128(index, 8)));
#elif defined(GL_LANE_NEON)
    auto uv = vsetq_lane_f32(uvw.x, vsetq_lane_f32(uvw.y,
                  vsetq_lane_f32(uvw.z, vdupq_n_f32(0.0f), 2), 1), 0);
    auto pixel = vmaxq_f32(vsubq_f32(vmulq_f32(uv, level.scale), vdupq_n_f32(0.5f)),
                           vdupq_n_f32(0.0f));
    auto index = vcvtq_s32_f32(vminq_f32(pixel, level.last));
    auto x = ::std::size_t(vgetq_lane_s32(index, 0));
    auto y = ::std::size_t(vgetq_lane_s32(index, 1));
    auto z = ::std::size_t(vgetq_lane_s32(index, 2));
#else
    auto pixel = max(uvw * ::gl::vec3(float(level.width), float(level.height), float(level.depth))
                     - 0.5f, 0.0f);
    auto x = ::std::min(::std::size_t(pixel.x), level.width - 1);
    auto y = ::std::min(::std::size_t(pixel.y), level.height - 1);
    auto z = ::std::min(::std::size_t(pixel.z), level.depth - 1);
#endif
    auto row = z * level.height + y;
    auto cell = level.cells.data() + 4 * (row * (level.width + 1) + x);
    ::std::uint64_t bits;
    ::std::memcpy(&bits, cell, sizeof(bits));
    if (!bits)
      return 0.0f;

    float fx, fy, fz;
    float rows[4];
#if defined(GL_LANE_SSE) || defined(GL_LANE_AVX)
    auto weights = _mm_sub_ps(pixel, _mm_cvtepi32_ps(index));
    fx = _mm_cvtss_f32(weights);
    fy = _mm_cvtss_f32(_mm_shuffle_ps(weights, weights, 1));
    fz = _mm_cvtss_f32(_mm_movehl_ps(weights, weights));
    auto bytes = _mm_loadl_epi64(reinterpret_cast<__m128i const*>(cell));
    auto zero = _mm_setzero_si128();
    auto words = _mm_unpacklo_epi8(bytes, zero);
    auto lo = _mm_cvtepi32_ps(_mm_unpacklo_epi16(words, zero));
    auto hi = _mm_cvtepi32_ps(_mm_unpackhi_epi16(words, zero));
    _mm_storeu_ps(rows, _mm_add_ps(lo, _mm_mul_ps(_mm_sub_ps(hi, lo), _mm_set1_ps(fx))));
#elif defined(GL_LANE_NEON)
    auto weights = vsubq_f32(pixel, vcvtq_f32_s32(index));
    fx = vgetq_lane_f32(weights, 0);
    fy = vgetq_lane_f32(weights, 1);
    fz = vgetq_lane_f32(weights, 2);
    auto bytes = vld1_u8(reinterpret_cast<unsigned char const*>(cell));
    auto words = vmovl_u8(bytes);
    auto lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(words)));
    auto hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(words)));
    vst1q_f32(rows, vaddq_f32(lo, vmulq_f32(vsubq_f32(hi, lo), vdupq_n_f32(fx))));
#else
    fx = pixel.x - float(x);
    fy = pixel.y - float(y);
    fz = pixel.z - float(z);
    for (int row=0; row<4; ++row)
      rows[row] = float(cell[row]) + (float(cell[row + 4]) - float(cell[row])) * fx;
#endif
    float a = rows[0] + (rows[1] - rows[0]) * fy;
    float b = rows[2] + (rows[3] - rows[2]) * fy;
    return (a + (b - a) * fz) * (1.0f / 255.0f);
  }

private:
  struct Level {
    ::std::size_t width = 0, height = 0, depth = 0;
#if defined(GL_LANE_SSE) || defined(GL_LANE_AVX)
    __m128 scale, last;
#elif defined(GL_LANE_NEON)
    float32x4_t scale, last;
#endif
    ::std::vector<unsigned char> cells;
  };

  ::std::array<Level,8> levels_;
  int count_ = 0;
};

class Texture3DRgba8 {
public:
  void
  build(Texture3D const& source) {
    if (source.format == TextureFormat::RGBA32F)
      throw ::std::invalid_argument("Texture3DRgba8 needs an 8-bit source");
    count_ = ::std::clamp(source.levels, 1, int(levels_.size()));
    for (int l=0; l<count_; ++l) {
      auto& level = levels_[l];
      level.width = ::std::max(::std::size_t(1), source.width >> l);
      level.height = ::std::max(::std::size_t(1), source.height >> l);
      level.depth = ::std::max(::std::size_t(1), source.depth >> l);
      level.row_width = level.width + 1;
      auto data = static_cast<unsigned char const*>(l ? source.mip[l] : source.data);
      level.cells.clear();
      if (!source.data || !data || !source.width || !source.height || !source.depth)
        continue;
      level.cells.resize(16 * level.row_width * level.height * level.depth);
      for (::std::size_t z=0; z<level.depth; ++z)
        for (::std::size_t y=0; y<level.height; ++y) {
          auto dy = y + 1 < level.height ? level.width : 0;
          auto dz = z + 1 < level.depth ? level.width * level.height : 0;
          auto row = z * level.height + y;
          for (::std::size_t x=0; x<level.row_width; ++x) {
            auto offset = row * level.width + ::std::min(x, level.width - 1);
            auto* cell = level.cells.data() + 16 * (row * level.row_width + x);
            for (int corner=0; corner<4; ++corner) {
              auto index = offset + (corner & 1 ? dy : 0) + (corner & 2 ? dz : 0);
              ::std::memcpy(cell + 4 * corner, data + 4 * index, 4);
            }
          }
        }
    }
  }

  int levels() const { return count_; }

  ::gl::vec4
  sample(::gl::vec3 uvw, detail::texture3d::MipBlend mip) const {
    uvw = min(max(uvw, 0.0f), 1.0f);
    auto value = detail::texture3d::sample_mips(
      [&](int level) { return sample_level(levels_[level], uvw); }, mip);
#if defined(GL_LANE_SSE) || defined(GL_LANE_AVX)
    return value.rgba();
#elif defined(GL_LANE_NEON)
    return value.rgba();
#else
    return value;
#endif
  }

private:
  struct Level {
    ::std::size_t width = 0, height = 0, depth = 0, row_width = 0;
    ::std::vector<unsigned char> cells;
  };

  static ::std::pair<int, float>
  axis_coords(float uv, ::std::size_t size) {
    float pixel = uv * float(size) - 0.5f;
    int base = int(::std::floor(pixel));
    return { base, pixel - float(base) };
  }

#if defined(GL_LANE_SSE) || defined(GL_LANE_AVX)
  detail::texture3d::RgbaSimd
  sample_level(Level const& level, ::gl::vec3 uvw) const {
    if (level.cells.empty())
      return {};
    auto x = axis_coords(uvw.x, level.width);
    auto y = axis_coords(uvw.y, level.height);
    auto z = axis_coords(uvw.z, level.depth);
    auto x0 = ::std::max(x.first, 0);
    auto y0 = ::std::max(y.first, 0);
    auto z0 = ::std::max(z.first, 0);
    int hdx = x.first < 0 ? 0 : 1;
    int hdy = y.first < 0 ? 0 : 1;
    int hdz = z.first < 0 ? 0 : 1;
    auto row = ::std::size_t(z0) * level.height + ::std::size_t(y0);
    auto cell = level.cells.data()
              + 16 * (row * level.row_width + ::std::size_t(x0));
    __m128i block = _mm_or_si128(
        _mm_loadu_si128(reinterpret_cast<__m128i const*>(cell)),
        _mm_loadu_si128(reinterpret_cast<__m128i const*>(cell) + 1));
    if (_mm_movemask_epi8(_mm_cmpeq_epi8(block, _mm_setzero_si128())) == 0xffff)
      return {};
    auto corner = [&](int dx, int dy, int dz) {
      int rgba;
      ::std::memcpy(&rgba, cell + (dx * 4 + dy + dz * 2) * 4, sizeof(rgba));
      auto bytes = _mm_cvtsi32_si128(rgba);
      auto words = _mm_unpacklo_epi8(bytes, _mm_setzero_si128());
      auto channels = _mm_unpacklo_epi16(words, _mm_setzero_si128());
      return detail::texture3d::RgbaSimd{
        _mm_mul_ps(_mm_cvtepi32_ps(channels), _mm_set1_ps(1.0f / 255.0f))};
    };
    auto row_lerp = [&](int dy, int dz) {
      auto lo = corner(0, dy, dz);
      auto hi = corner(hdx, dy, dz);
      return lo + (hi - lo) * x.second;
    };
    auto slice = [&](int dz) {
      auto lo = row_lerp(0, dz);
      auto hi = row_lerp(hdy, dz);
      return lo + (hi - lo) * y.second;
    };
    auto lo = slice(0);
    auto hi = slice(hdz);
    return lo + (hi - lo) * z.second;
  }
#elif defined(GL_LANE_NEON)
  detail::texture3d::RgbaSimd
  sample_level(Level const& level, ::gl::vec3 uvw) const {
    if (level.cells.empty())
      return {};
    auto x = axis_coords(uvw.x, level.width);
    auto y = axis_coords(uvw.y, level.height);
    auto z = axis_coords(uvw.z, level.depth);
    auto x0 = ::std::max(x.first, 0);
    auto y0 = ::std::max(y.first, 0);
    auto z0 = ::std::max(z.first, 0);
    int hdx = x.first < 0 ? 0 : 1;
    int hdy = y.first < 0 ? 0 : 1;
    int hdz = z.first < 0 ? 0 : 1;
    auto row = ::std::size_t(z0) * level.height + ::std::size_t(y0);
    auto cell = level.cells.data()
              + 16 * (row * level.row_width + ::std::size_t(x0));
    auto block0 = vld1q_u8(reinterpret_cast<unsigned char const*>(cell));
    auto block1 = vld1q_u8(reinterpret_cast<unsigned char const*>(cell) + 16);
    auto combined = vorrq_u8(block0, block1);
    if (vmaxvq_u8(combined) == 0)
      return {};
    auto corner = [&](int dx, int dy, int dz) {
      auto value = detail::texture3d::texel_rgba8_neon(
        cell + (dx * 4 + dy + dz * 2) * 4, 0);
      return detail::texture3d::RgbaSimd{
        vmulq_f32(value.v, vdupq_n_f32(1.0f / 255.0f))};
    };
    auto row_lerp = [&](int dy, int dz) {
      auto lo = corner(0, dy, dz);
      auto hi = corner(hdx, dy, dz);
      return lo + (hi - lo) * x.second;
    };
    auto slice = [&](int dz) {
      auto lo = row_lerp(0, dz);
      auto hi = row_lerp(hdy, dz);
      return lo + (hi - lo) * y.second;
    };
    auto lo = slice(0);
    auto hi = slice(hdz);
    return lo + (hi - lo) * z.second;
  }
#else
  ::gl::vec4
  sample_level(Level const& level, ::gl::vec3 uvw) const {
    if (level.cells.empty())
      return {};
    auto x = axis_coords(uvw.x, level.width);
    auto y = axis_coords(uvw.y, level.height);
    auto z = axis_coords(uvw.z, level.depth);
    auto x0 = ::std::max(x.first, 0);
    auto y0 = ::std::max(y.first, 0);
    auto z0 = ::std::max(z.first, 0);
    int hdx = x.first < 0 ? 0 : 1;
    int hdy = y.first < 0 ? 0 : 1;
    int hdz = z.first < 0 ? 0 : 1;
    auto row = ::std::size_t(z0) * level.height + ::std::size_t(y0);
    auto cell = level.cells.data()
              + 16 * (row * level.row_width + ::std::size_t(x0));
    auto corner = [&](int dx, int dy, int dz) {
      auto p = reinterpret_cast<unsigned char const*>(cell) + (dx * 4 + dy + dz * 2) * 4;
      return ::gl::vec4(p[0], p[1], p[2], p[3]) / 255.0f;
    };
    auto row_lerp = [&](int dy, int dz) {
      auto lo = corner(0, dy, dz);
      auto hi = corner(hdx, dy, dz);
      return lo + (hi - lo) * x.second;
    };
    auto slice = [&](int dz) {
      auto lo = row_lerp(0, dz);
      auto hi = row_lerp(hdy, dz);
      return lo + (hi - lo) * y.second;
    };
    auto lo = slice(0);
    auto hi = slice(hdz);
    return lo + (hi - lo) * z.second;
  }
#endif

  ::std::array<Level,8> levels_;
  int count_ = 0;
};

namespace lane {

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

}

inline lane::vec4
texture3d(Texture3D const& s, lane::vec3 const& uvw, lane::f lod) {
  return lane::texture3d(s, uvw, lod);
}

}
