#pragma once

// Environment map (KTX1 + R11G11B10F cubemap), spherical harmonics, DFG LUT
// and the extra 4-wide math needed by the Filament-style shading model.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#include "lane.hpp"

namespace gl {

namespace lane {

// ---------------------------------------------------------------------------
// small extensions to the lane math (all 4-wide)
// ---------------------------------------------------------------------------

inline f absf(f x) {
#ifdef GL_LANE_SSE
  return f(_mm_and_ps(x.v, _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff))));
#else
  return f(::std::fabs(x.v[0]), ::std::fabs(x.v[1]), ::std::fabs(x.v[2]), ::std::fabs(x.v[3]));
#endif
}

inline f eqf(f a, f b) {
#ifdef GL_LANE_SSE
  return f(_mm_cmpeq_ps(a.v, b.v));
#else
  return f(a.v[0] == b.v[0] ? 1.0f : 0.0f, a.v[1] == b.v[1] ? 1.0f : 0.0f,
           a.v[2] == b.v[2] ? 1.0f : 0.0f, a.v[3] == b.v[3] ? 1.0f : 0.0f);
#endif
}

inline f ltf(f a, f b) {
#ifdef GL_LANE_SSE
  return f(_mm_cmplt_ps(a.v, b.v));
#else
  return f(a.v[0] < b.v[0] ? 1.0f : 0.0f, a.v[1] < b.v[1] ? 1.0f : 0.0f,
           a.v[2] < b.v[2] ? 1.0f : 0.0f, a.v[3] < b.v[3] ? 1.0f : 0.0f);
#endif
}

inline f gtf(f a, f b) {
#ifdef GL_LANE_SSE
  return f(_mm_cmpgt_ps(a.v, b.v));
#else
  return f(a.v[0] > b.v[0] ? 1.0f : 0.0f, a.v[1] > b.v[1] ? 1.0f : 0.0f,
           a.v[2] > b.v[2] ? 1.0f : 0.0f, a.v[3] > b.v[3] ? 1.0f : 0.0f);
#endif
}

inline f lef(f a, f b) {
#ifdef GL_LANE_SSE
  return f(_mm_cmple_ps(a.v, b.v));
#else
  return f(a.v[0] <= b.v[0] ? 1.0f : 0.0f, a.v[1] <= b.v[1] ? 1.0f : 0.0f,
           a.v[2] <= b.v[2] ? 1.0f : 0.0f, a.v[3] <= b.v[3] ? 1.0f : 0.0f);
#endif
}

inline f select(f m, f a, f b) {
#ifdef GL_LANE_SSE
  return f(_mm_blendv_ps(b.v, a.v, m.v));
#else
  return f(m.v[0] != 0.0f ? a.v[0] : b.v[0], m.v[1] != 0.0f ? a.v[1] : b.v[1],
           m.v[2] != 0.0f ? a.v[2] : b.v[2], m.v[3] != 0.0f ? a.v[3] : b.v[3]);
#endif
}

inline f signf(f x) { return select(ltf(x, f(0.0f)), f(-1.0f), f(1.0f)); }

inline f floorf(f x) {
#ifdef GL_LANE_SSE
  return f(_mm_round_ps(x.v, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
#else
  return f(::std::floor(x.v[0]), ::std::floor(x.v[1]), ::std::floor(x.v[2]), ::std::floor(x.v[3]));
#endif
}

inline f fractf(f x) { return x - floorf(x); }

inline f exp2f(f x) {
#ifdef GL_LANE_SSE
  f xc = clamp(x, f(-126.0f), f(126.0f));
  f n = floorf(xc + f(0.5f));
  f t = xc - n;
  // 2^t for |t| <= 0.5 (degree 6 minimax)
  f p = f(0.0001540353039338161f);
  p = p * t + f(0.0013333558146428443f);
  p = p * t + f(0.009618129107628477f);
  p = p * t + f(0.05550410866482158f);
  p = p * t + f(0.2402265069591007f);
  p = p * t + f(0.6931471805599453f);
  p = p * t + f(1.0f);
  __m128i e = _mm_slli_epi32(_mm_cvtps_epi32(n.v), 23);
  return f(_mm_mul_ps(p.v, _mm_castsi128_ps(_mm_add_epi32(e, _mm_set1_epi32(0x3f800000)))));
#else
  return f(::std::exp2(x.v[0]), ::std::exp2(x.v[1]), ::std::exp2(x.v[2]), ::std::exp2(x.v[3]));
#endif
}

inline f log2f(f x) {
#ifdef GL_LANE_SSE
  f xc = max(x, f(1e-30f));
  __m128i bits = _mm_castps_si128(xc.v);
  __m128i ei = _mm_sub_epi32(_mm_srli_epi32(bits, 23), _mm_set1_epi32(127));
  f e = f(_mm_cvtepi32_ps(ei));
  f m = f(_mm_castsi128_ps(_mm_or_si128(
      _mm_and_si128(bits, _mm_set1_epi32(0x007fffff)), _mm_set1_epi32(0x3f800000))));
  f big = gtf(m, f(1.41421356237f));
  m = select(big, m * f(0.5f), m);
  e = e + select(big, f(1.0f), f(0.0f));
  f t = (m - f(1.0f)) / (m + f(1.0f));
  f t2 = t * t;
  f s = f(1.0f / 9.0f);
  s = s * t2 + f(1.0f / 7.0f);
  s = s * t2 + f(1.0f / 5.0f);
  s = s * t2 + f(1.0f / 3.0f);
  s = s * t2 + f(1.0f);
  return e + t * s * f(2.8853900817779268f);
#else
  return f(::std::log2(x.v[0]), ::std::log2(x.v[1]), ::std::log2(x.v[2]), ::std::log2(x.v[3]));
#endif
}

inline f powf(f x, f y) { return exp2f(y * log2f(x)); }

inline f atan_poly(f z) {
  // minimax odd polynomial, |z| <= 1, error < 2e-7
  f t = z * z;
  f p = f(-0.0040540580f);
  p = p * t + f(0.0218612288f);
  p = p * t + f(-0.0559098861f);
  p = p * t + f(0.0964200441f);
  p = p * t + f(-0.1390853351f);
  p = p * t + f(0.1994653599f);
  p = p * t + f(-0.3332985605f);
  p = p * t + f(0.9999993329f);
  return z * p;
}

inline f atanf(f x) {
  f ax = absf(x);
  f inv = gtf(ax, f(1.0f));
  f z = select(inv, f(1.0f) / max(ax, f(1e-30f)), ax);
  f a = atan_poly(z);
  a = select(inv, f(1.5707963267948966f) - a, a);
  return signf(x) * a;
}

inline f atan2f(f y, f x) {
  f ax = absf(x), ay = absf(y);
  f swap = gtf(ay, ax);
  f z = select(swap, x / max(ay, f(1e-30f)), y / max(ax, f(1e-30f)));
  f a = atan_poly(clamp(z, f(-1.0f), f(1.0f)));
  f sy = select(ltf(y, f(0.0f)), f(-1.0f), f(1.0f));
  f r = select(swap, sy * f(1.5707963267948966f) - a, a);
  return select(ltf(x, f(0.0f)), r + sy * f(3.141592653589793f), r);
}

inline f acosf(f x) {
  f xc = clamp(x, f(-1.0f), f(1.0f));
  return atan2f(sqrt(max(f(1.0f) - xc * xc, f(0.0f))), xc);
}

inline f smoothstepf(f x) {
  f t = clamp(x, f(0.0f), f(1.0f));
  return t * t * (f(3.0f) - f(2.0f) * t);
}

// sRGB EOTF for a byte value.
inline float srgb_to_linear_byte(unsigned char v) {
  float x = float(v) / 255.0f;
  return x <= 0.04045f ? x / 12.92f : ::std::pow((x + 0.055f) / 1.055f, 2.4f);
}

// Same filtering as texture(sampler2D) but decodes sRGB before filtering.
inline vec<4>
texture_srgb(sampler2D const& s, vec<2> const& uv) {
  static float lut[256];
  static bool init = false;
  if (!init) {
    for (int i=0; i<256; ++i)
      lut[i] = srgb_to_linear_byte((unsigned char)i);
    init = true;
  }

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

// GL-convention bilinear sampling of an HDR buffer (texel centers at
// (i+0.5)/w, clamp to edge, v=0 is the bottom row).
inline vec<4>
texture_gl(sampler2DFloat const& s, vec<2> const& uv) {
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

// GL-convention nearest sampling of an HDR buffer.
inline vec<4>
texture_gl_nearest(sampler2DFloat const& s, vec<2> const& uv) {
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

// ---------------------------------------------------------------------------
// images
// ---------------------------------------------------------------------------

struct FloatImage {
  int width = 0;
  int height = 0;
  ::std::vector<float> data;  // width * height * 3

  void reset(int w, int h) {
    width = w;
    height = h;
    data.assign(::std::size_t(w) * h * 3, 0.0f);
  }

  float *at(int x, int y) { return data.data() + (::std::size_t(y) * width + x) * 3; }
  float const *at(int x, int y) const { return data.data() + (::std::size_t(y) * width + x) * 3; }
};

struct EnvMap {
  static constexpr int MAX_LEVELS = 8;
  FloatImage level[MAX_LEVELS];
  int count = 0;
};

struct DfgLut {
  int size = 0;
  ::std::vector<float> data;  // size * size * 2 (R, G)
};

struct SH9 {
  ::gl::lane::vec3 c[9];
  float plain[27] = {};  // same data as scalars, for direction/colour estimates
};

struct ShadowMap {
  float const *data = nullptr;   // size*size RGBA float, linear light-space depth in x
  int size = 0;
  ::glm::mat4 lightVP = ::glm::mat4(1.0f);
  float texelWorld = 0.001f;
  float constantBias = 0.001f;
  float normalBias = 1.0f;
};

// ---------------------------------------------------------------------------
// KTX1 cubemap loading
// ---------------------------------------------------------------------------

namespace detail {

struct Ktx {
  ::std::vector<unsigned char> bytes;
  ::std::vector<unsigned char> kv;
  uint32_t glType = 0, glFormat = 0, internalFormat = 0;
  uint32_t width = 0, height = 0, faces = 0, mips = 0;
  ::std::size_t data_offset = 0;
};

inline Ktx
read_ktx(char const *path) {
  Ktx k;
  ::std::ifstream in(path, ::std::ios::binary);
  if (!in)
    throw ::std::runtime_error(::std::string("cannot open ") + path);
  in.seekg(0, ::std::ios::end);
  k.bytes.resize(::std::size_t(in.tellg()));
  in.seekg(0, ::std::ios::beg);
  in.read((char *)k.bytes.data(), k.bytes.size());

  static unsigned char const magic[12] = {
    0xAB, 0x4B, 0x54, 0x58, 0x20, 0x31, 0x31, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A
  };
  if (k.bytes.size() < 64 || ::std::memcmp(k.bytes.data(), magic, 12) != 0)
    throw ::std::runtime_error("not a KTX1 file");

  uint32_t h[13];
  ::std::memcpy(h, k.bytes.data() + 12, sizeof(h));
  const uint32_t bytes_of_kv = h[12];
  k.glType = h[1];
  k.glFormat = h[3];
  k.internalFormat = h[4];
  k.width = h[6];
  k.height = h[7];
  k.faces = h[10];
  k.mips = h[11];
  if (k.mips == 0)
    k.mips = 1;

  k.kv.assign(k.bytes.begin() + 64, k.bytes.begin() + 64 + bytes_of_kv);
  k.data_offset = 64 + bytes_of_kv;

  if (k.glType != 0x8C3A)  // GL_R11F_G11F_B10F
    throw ::std::runtime_error("unsupported KTX pixel type");
  return k;
}

static inline float
decode_r11(uint32_t v) {
  unsigned e = (v >> 6) & 0x1F, m = v & 0x3F;
  return e ? ::std::ldexp(1.0f + float(m) / 64.0f, int(e) - 15)
           : ::std::ldexp(float(m) / 64.0f, -14);
}

static inline float
decode_r10(uint32_t v) {
  unsigned e = (v >> 5) & 0x1F, m = v & 0x1F;
  return e ? ::std::ldexp(1.0f + float(m) / 32.0f, int(e) - 15)
           : ::std::ldexp(float(m) / 32.0f, -14);
}

struct CubeMip {
  int dim = 0;
  ::std::vector<float> face[6];  // dim*dim*3 each
};

inline CubeMip
decode_cube_mip(Ktx const &k, uint32_t level, ::std::size_t &offset) {
  CubeMip m;
  m.dim = int(::std::max(1u, k.width >> level)) ;
  int dim = m.dim;

  if (offset + 4 > k.bytes.size())
    throw ::std::runtime_error("truncated KTX");
  uint32_t image_size;
  ::std::memcpy(&image_size, k.bytes.data() + offset, 4);
  offset += 4;

  for (uint32_t f=0; f<k.faces; ++f) {
    if (offset + image_size > k.bytes.size())
      throw ::std::runtime_error("truncated KTX face");
    uint32_t const *src = (uint32_t const *)(k.bytes.data() + offset);
    m.face[f].resize(::std::size_t(dim) * dim * 3);
    for (int i=0; i<dim*dim; ++i) {
      uint32_t v = src[i];
      m.face[f][i*3+0] = decode_r11(v & 0x7FF);
      m.face[f][i*3+1] = decode_r11((v >> 11) & 0x7FF);
      m.face[f][i*3+2] = decode_r10((v >> 22) & 0x3FF);
    }
    offset += (image_size + 3) & ~3u;
  }
  return m;
}

// Cube lookup with rotation (-x, y, -z) baked in (Filament IBL rotation of pi
// around Y). Bilinear within the face, clamped at the edges.
inline void
cube_sample(CubeMip const &m, float x, float y, float z, float *out) {
  float ax = ::std::fabs(x), ay = ::std::fabs(y), az = ::std::fabs(z);
  int f;
  float sc, tc, ma;
  if (ax >= ay && ax >= az) {
    ma = ax;
    if (x > 0) { f = 0; sc = -z; tc = -y; } else { f = 1; sc = z; tc = -y; }
  } else if (ay >= az) {
    ma = ay;
    if (y > 0) { f = 2; sc = x; tc = z; } else { f = 3; sc = x; tc = -z; }
  } else {
    ma = az;
    if (z > 0) { f = 4; sc = x; tc = -y; } else { f = 5; sc = -x; tc = -y; }
  }
  float s = (sc / ::std::max(ma, 1e-20f) + 1.0f) * 0.5f;
  float t = (tc / ::std::max(ma, 1e-20f) + 1.0f) * 0.5f;
  int dim = m.dim;
  float fx = ::std::min(::std::max(s, 0.0f), 1.0f) * float(dim - 1);
  float fy = ::std::min(::std::max(t, 0.0f), 1.0f) * float(dim - 1);
  int x0 = int(fx), y0 = int(fy);
  int x1 = ::std::min(x0 + 1, dim - 1);
  int y1 = ::std::min(y0 + 1, dim - 1);
  float dx = fx - float(x0), dy = fy - float(y0);
  float const *a = m.face[f].data();
  for (int c=0; c<3; ++c) {
    float v00 = a[(::std::size_t(y0) * dim + x0) * 3 + c];
    float v10 = a[(::std::size_t(y0) * dim + x1) * 3 + c];
    float v01 = a[(::std::size_t(y1) * dim + x0) * 3 + c];
    float v11 = a[(::std::size_t(y1) * dim + x1) * 3 + c];
    float top = v00 + (v10 - v00) * dx;
    float bottom = v01 + (v11 - v01) * dx;
    out[c] = top + (bottom - top) * dy;
  }
}

} // namespace detail

// Builds an equirectangular version of a KTX1 cubemap, using 4*dim x 2*dim
// texels per level and baking the pi-around-Y IBL rotation into the lookup.
inline EnvMap
load_env(char const *path) {
  detail::Ktx k = detail::read_ktx(path);
  if (k.faces != 6)
    throw ::std::runtime_error("env map is not a cubemap");

  EnvMap env;
  ::std::size_t offset = k.data_offset;
  for (uint32_t level=0; level<k.mips && level<EnvMap::MAX_LEVELS; ++level) {
    detail::CubeMip cube = detail::decode_cube_mip(k, level, offset);

    int w = cube.dim * 4;
    int h = cube.dim * 2;
    FloatImage &img = env.level[level];
    img.reset(w, h);

    constexpr double PI = 3.14159265358979323846;
    for (int y=0; y<h; ++y) {
      double theta = (y + 0.5) / double(h) * PI;
      double st = ::std::sin(theta), ct = ::std::cos(theta);
      for (int x=0; x<w; ++x) {
        double phi = ((x + 0.5) / double(w) - 0.5) * (2.0 * PI);
        double dx = st * ::std::cos(phi);
        double dz = st * ::std::sin(phi);
        double dy = ct;
        detail::cube_sample(cube, -float(dx), float(dy), -float(dz), img.at(x, y));
      }
    }
    env.count = int(level) + 1;
  }
  return env;
}

// Reads the 9 RGB coefficients stored in the "sh" key of an IBL KTX.
inline SH9
load_sh9(char const *path) {
  detail::Ktx k = detail::read_ktx(path);
  SH9 sh{};
  ::std::size_t p = 0;
  while (p + 4 <= k.kv.size()) {
    uint32_t size;
    ::std::memcpy(&size, k.kv.data() + p, 4);
    p += 4;
    if (p + size > k.kv.size())
      break;
    char const *key = (char const *)(k.kv.data() + p);
    ::std::size_t key_len = ::std::strlen(key);
    if (::std::string(key, key_len) == "sh") {
      char const *value = key + key_len + 1;
      char const *end = key + size;
      float v[27];
      int n = 0;
      while (n < 27 && value < end) {
        char *next = nullptr;
        float f = ::std::strtof(value, &next);
        if (next == value)
          break;
        v[n++] = f;
        value = next;
      }
      if (n >= 27) {
        for (int i=0; i<27; ++i)
          sh.plain[i] = v[i];
        for (int i=0; i<9; ++i)
          sh.c[i] = ::gl::lane::vec3(v[i*3+0], v[i*3+1], v[i*3+2]);
      }
    }
    p += (size + 3) & ~3u;
  }
  return sh;
}

// ---------------------------------------------------------------------------
// prefiltered DFG LUT (Filament multiscatter variant)
// ---------------------------------------------------------------------------

inline void
bake_dfg(DfgLut &lut, int size = 128, int num_samples = 1024) {
  lut.size = size;
  lut.data.assign(::std::size_t(size) * size * 2, 0.0f);

  auto radical_inverse = [](uint32_t bits) {
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return float(bits) * (0.5f / 2147483648.0f);
  };

  double const inv_n = 1.0 / double(num_samples);
  for (int j=0; j<size; ++j) {
    float pr = (j + 0.5f) / float(size);
    float lr = pr * pr;
    float const a = lr;
    float const a2 = a * a;
    for (int i=0; i<size; ++i) {
      float NoV = (i + 0.5f) / float(size);
      double Vx = ::std::sqrt(::std::max(0.0, 1.0 - double(NoV) * NoV));
      double rx = 0.0, ry = 0.0;
      for (int s=0; s<num_samples; ++s) {
        float u1 = float(s) * inv_n;
        float u2 = radical_inverse(uint32_t(s));
        float phi = 2.0f * float(3.14159265358979323846) * u1;
        float cos2 = (1.0f - u2) / (1.0f + (a + 1.0f) * ((a - 1.0f) * u2));
        float ct = ::std::sqrt(cos2);
        float st = ::std::sqrt(::std::max(0.0f, 1.0f - cos2));
        double Hx = st * ::std::cos(phi);
        double Hy = st * ::std::sin(phi);
        double Hz = ct;
        double VoH = Vx * Hx + double(NoV) * Hz;
        double Lx = 2.0 * VoH * Hx - Vx;
        double Ly = 2.0 * VoH * Hy;
        double Lz = 2.0 * VoH * Hz - double(NoV);
        float NoL = ::std::min(::std::max(float(Lz), 0.0f), 1.0f);
        float NoH = ::std::min(::std::max(ct, 0.0f), 1.0f);
        if (NoL > 0.0f && NoH > 0.0f) {
          float VoHf = ::std::min(::std::max(float(VoH), 0.0f), 1.0f);
          float GGXV = NoL * ::std::sqrt((NoV - NoV * a2) * NoV + a2);
          float GGXL = NoV * ::std::sqrt((NoL - NoL * a2) * NoL + a2);
          float vis = 0.5f / ::std::max(GGXV + GGXL, 1e-9f);
          float v = vis * NoL * (VoHf / NoH);
          float x = 1.0f - VoHf;
          float Fc = x * x * x * x * x;
          rx += v * Fc;
          ry += v;
        }
        (void)Lx; (void)Ly;
      }
      float const k = 4.0f / float(num_samples);
      lut.data[(::std::size_t(j) * size + i) * 2 + 0] = float(rx) * k;
      lut.data[(::std::size_t(j) * size + i) * 2 + 1] = float(ry) * k;
    }
  }
}

// ---------------------------------------------------------------------------
// sampling helpers used by the fragment shaders
// ---------------------------------------------------------------------------

inline void
sample_level(FloatImage const &img, float u, float v, float *out) {
  u = u - ::std::floor(u);
  v = ::std::min(::std::max(v, 0.0f), 1.0f);
  float fx = u * float(img.width) - 0.5f;
  float fy = v * float(img.height) - 0.5f;
  int x0 = int(::std::floor(fx));
  int y0 = int(::std::floor(fy));
  float dx = fx - float(x0), dy = fy - float(y0);
  int x1 = x0 + 1;
  int y1 = y0 + 1;
  x0 = ((x0 % img.width) + img.width) % img.width;
  x1 = ((x1 % img.width) + img.width) % img.width;
  y0 = ::std::min(::std::max(y0, 0), img.height - 1);
  y1 = ::std::min(::std::max(y1, 0), img.height - 1);
  float const *a = img.at(x0, y0);
  float const *b = img.at(x1, y0);
  float const *c = img.at(x0, y1);
  float const *d = img.at(x1, y1);
  for (int k=0; k<3; ++k) {
    float top = a[k] + (b[k] - a[k]) * dx;
    float bottom = c[k] + (d[k] - c[k]) * dx;
    out[k] = top + (bottom - top) * dy;
  }
}

inline ::gl::lane::vec3
sample_env(EnvMap const &env, ::gl::lane::vec3 const &dir, ::gl::lane::f lod) {
  using namespace ::gl::lane;
  f u = atan2f(dir.z, dir.x) * f(0.15915494309189535f) + f(0.5f);
  f v = acosf(clamp(dir.y, f(-1.0f), f(1.0f))) * f(0.3183098861837907f);

  float uu[4], vv[4], ll[4];
  u.store(uu); v.store(vv); lod.store(ll);

  float out[3][4];
  for (int i=0; i<4; ++i) {
    float l = ::std::min(::std::max(ll[i], 0.0f), float(env.count - 1));
    int l0 = int(::std::floor(l));
    int l1 = ::std::min(l0 + 1, env.count - 1);
    float t = l - float(l0);
    float a[3], b[3];
    sample_level(env.level[l0], uu[i], vv[i], a);
    sample_level(env.level[l1], uu[i], vv[i], b);
    for (int k=0; k<3; ++k)
      out[k][i] = a[k] + (b[k] - a[k]) * t;
  }
  return vec3(f(out[0][0], out[0][1], out[0][2], out[0][3]),
              f(out[1][0], out[1][1], out[1][2], out[1][3]),
              f(out[2][0], out[2][1], out[2][2], out[2][3]));
}

inline ::gl::lane::vec3
sample_env_base(EnvMap const &env, ::gl::lane::vec3 const &dir) {
  return sample_env(env, dir, ::gl::lane::f(0.0f));
}

inline ::gl::lane::vec2
sample_dfg(DfgLut const &lut, ::gl::lane::f NoV, ::gl::lane::f pr) {
  using namespace ::gl::lane;
  float uu[4], vv[4];
  NoV.store(uu);
  pr.store(vv);
  float out[2][4];
  for (int i=0; i<4; ++i) {
    float fx = ::std::min(::std::max(uu[i], 0.0f), 1.0f) * float(lut.size) - 0.5f;
    float fy = ::std::min(::std::max(vv[i], 0.0f), 1.0f) * float(lut.size) - 0.5f;
    int x0 = int(::std::floor(fx)), y0 = int(::std::floor(fy));
    int x1 = ::std::min(x0 + 1, lut.size - 1), y1 = ::std::min(y0 + 1, lut.size - 1);
    x0 = ::std::min(::std::max(x0, 0), lut.size - 1);
    y0 = ::std::min(::std::max(y0, 0), lut.size - 1);
    float dx = fx - float(x0), dy = fy - float(y0);
    for (int k=0; k<2; ++k) {
      float v00 = lut.data[(::std::size_t(y0) * lut.size + x0) * 2 + k];
      float v10 = lut.data[(::std::size_t(y0) * lut.size + x1) * 2 + k];
      float v01 = lut.data[(::std::size_t(y1) * lut.size + x0) * 2 + k];
      float v11 = lut.data[(::std::size_t(y1) * lut.size + x1) * 2 + k];
      float top = v00 + (v10 - v00) * dx;
      float bottom = v01 + (v11 - v01) * dx;
      out[k][i] = top + (bottom - top) * dy;
    }
  }
  return vec2(f(out[0][0], out[0][1], out[0][2], out[0][3]),
              f(out[1][0], out[1][1], out[1][2], out[1][3]));
}

// Filament reads the SH with the rotated normal (-x, y, -z).
inline ::gl::lane::vec3
sh_irradiance(SH9 const &sh, ::gl::lane::vec3 const &n) {
  using namespace ::gl::lane;
  f nx = -n.x, ny = n.y, nz = -n.z;
  vec3 r = sh.c[0];
  r = r + sh.c[1] * ny;
  r = r + sh.c[2] * nz;
  r = r + sh.c[3] * nx;
  r = r + sh.c[4] * (ny * nx);
  r = r + sh.c[5] * (ny * nz);
  r = r + sh.c[6] * (f(3.0f) * nz * nz - f(1.0f));
  r = r + sh.c[7] * (nz * nx);
  r = r + sh.c[8] * (nx * nx - ny * ny);
  return vec3(max(r.x, f(0.0f)), max(r.y, f(0.0f)), max(r.z, f(0.0f)));
}

inline ::gl::lane::vec4
mul(::glm::mat4 const &m, ::gl::lane::vec3 const &p, ::gl::lane::f w) {
  using namespace ::gl::lane;
  return vec4(
    m[0][0] * p.x + m[1][0] * p.y + m[2][0] * p.z + m[3][0] * w,
    m[0][1] * p.x + m[1][1] * p.y + m[2][1] * p.z + m[3][1] * w,
    m[0][2] * p.x + m[1][2] * p.y + m[2][2] * p.z + m[3][2] * w,
    m[0][3] * p.x + m[1][3] * p.y + m[2][3] * p.z + m[3][3] * w);
}

// 3x3 PCF of the light-space linear depth map.
inline ::gl::lane::f
shadow_visibility(ShadowMap const &smap, ::gl::lane::vec3 const &p,
                  ::gl::lane::vec3 const &n) {
  using namespace ::gl::lane;
  if (!smap.data || smap.size == 0)
    return f(1.0f);

  vec3 wp = p + n * f(smap.normalBias * smap.texelWorld);
  vec4 clip = mul(smap.lightVP, wp, f(1.0f));
  f invw = f(1.0f) / clip.w;
  f u = clip.x * invw * f(0.5f) + f(0.5f);
  f v = clip.y * invw * f(0.5f) + f(0.5f);
  f depth = clip.w;

  sampler2DFloat sm{smap.data, ::std::size_t(smap.size), ::std::size_t(smap.size)};
  f texel = f(1.0f / float(smap.size));
  f sum = f(0.0f);
  for (int j=-1; j<=1; ++j) {
    for (int i=-1; i<=1; ++i) {
      vec2 uv = vec2(u + f(float(i)) * texel, v + f(float(j)) * texel);
      vec4 t = texture_gl_nearest(sm, uv);
      f stored = t.x;
      f inside = ltf(f(0.0f), uv.x) * gtf(f(1.0f), uv.x)
               * ltf(f(0.0f), uv.y) * gtf(f(1.0f), uv.y);
      f lit = select(lef(depth, stored + f(smap.constantBias)), f(1.0f), f(0.0f));
      sum = sum + select(inside, lit, f(1.0f));
    }
  }
  return sum * f(1.0f / 9.0f);
}

} // namespace gl
