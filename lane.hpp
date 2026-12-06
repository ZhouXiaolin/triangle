#pragma once

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstring>

#if defined(__SSE__) || defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#define GL_LANE_SSE 1
#endif

namespace gl {
namespace lane {

struct f;
template<int L> struct vec;

struct f {
#ifdef GL_LANE_SSE
  __m128 v;

  f(): v(_mm_setzero_ps()) {}
  f(float x): v(_mm_set1_ps(x)) {}
  f(float a, float b, float c, float d): v(_mm_set_ps(d, c, b, a)) {}
  f(__m128 x): v(x) {}
  float operator[](int i) const { alignas(16) float x[4]; _mm_storeu_ps(x, v); return x[i]; }
  void store(float *p) const { _mm_storeu_ps(p, v); }
#else
  float v[4];

  f(): v{0, 0, 0, 0} {}
  f(float x): v{x, x, x, x} {}
  float operator[](int i) const { return v[i]; }
  void store(float *p) const { for (int i=0; i<4; ++i) p[i] = v[i]; }
#endif
};

inline f
operator+(f a, f b) {
#ifdef GL_LANE_SSE
  return _mm_add_ps(a.v, b.v);
#else
  return f{a.v[0] + b.v[0], a.v[1] + b.v[1], a.v[2] + b.v[2], a.v[3] + b.v[3]};
#endif
}

inline f
operator-(f a, f b) {
#ifdef GL_LANE_SSE
  return _mm_sub_ps(a.v, b.v);
#else
  return f{a.v[0] - b.v[0], a.v[1] - b.v[1], a.v[2] - b.v[2], a.v[3] - b.v[3]};
#endif
}

inline f
operator*(f a, f b) {
#ifdef GL_LANE_SSE
  return _mm_mul_ps(a.v, b.v);
#else
  return f{a.v[0] * b.v[0], a.v[1] * b.v[1], a.v[2] * b.v[2], a.v[3] * b.v[3]};
#endif
}

inline f
operator/(f a, f b) {
#ifdef GL_LANE_SSE
  return _mm_div_ps(a.v, b.v);
#else
  return f{a.v[0] / b.v[0], a.v[1] / b.v[1], a.v[2] / b.v[2], a.v[3] / b.v[3]};
#endif
}

inline f
operator-(f a) {
#ifdef GL_LANE_SSE
  return _mm_sub_ps(_mm_setzero_ps(), a.v);
#else
  return f{-a.v[0], -a.v[1], -a.v[2], -a.v[3]};
#endif
}

inline f &
operator+=(f &a, f b) { return a = a + b; }

inline f &
operator-=(f &a, f b) { return a = a - b; }

inline f &
operator*=(f &a, f b) { return a = a * b; }

inline f &
operator/=(f &a, f b) { return a = a / b; }

inline f
operator+(f a, float b) { return a + f(b); }

inline f
operator+(float a, f b) { return f(a) + b; }

inline f
operator-(f a, float b) { return a - f(b); }

inline f
operator-(float a, f b) { return f(a) - b; }

inline f
operator*(f a, float b) { return a * f(b); }

inline f
operator*(float a, f b) { return f(a) * b; }

inline f
operator/(f a, float b) { return a / f(b); }

inline f
operator/(float a, f b) { return f(a) / b; }

inline f
sqrt(f a) {
#ifdef GL_LANE_SSE
  return _mm_sqrt_ps(a.v);
#else
  return f{::std::sqrt(a.v[0]), ::std::sqrt(a.v[1]), ::std::sqrt(a.v[2]), ::std::sqrt(a.v[3])};
#endif
}

inline f
min(f a, f b) {
#ifdef GL_LANE_SSE
  return _mm_min_ps(a.v, b.v);
#else
  return f{::std::min(a.v[0], b.v[0]), ::std::min(a.v[1], b.v[1]), ::std::min(a.v[2], b.v[2]), ::std::min(a.v[3], b.v[3])};
#endif
}

inline f
max(f a, f b) {
#ifdef GL_LANE_SSE
  return _mm_max_ps(a.v, b.v);
#else
  return f{::std::max(a.v[0], b.v[0]), ::std::max(a.v[1], b.v[1]), ::std::max(a.v[2], b.v[2]), ::std::max(a.v[3], b.v[3])};
#endif
}

inline f
clamp(f x, f lo, f hi) { return min(max(x, lo), hi); }

inline f
mix(f a, f b, f t) { return a + (b - a) * t; }

template<int L>
inline vec<L>
mix(vec<L> const& a, vec<L> const& b, f t) { return a + (b - a) * t; }

template<int L> struct vec;

template<>
struct vec<2> {
  f x, y;

  vec(): x(), y() {}
  vec(f a, f b): x(a), y(b) {}
  vec(float a, float b): x(a), y(b) {}

  f & comp(int i) { return i == 0 ? x : y; }
  f const & comp(int i) const { return i == 0 ? x : y; }
};

template<>
struct vec<3> {
  f x, y, z;

  vec(): x(), y(), z() {}
  vec(f a, f b, f c): x(a), y(b), z(c) {}
  vec(float a, float b, float c): x(a), y(b), z(c) {}
  vec(vec<2> const& p, f c): x(p.x), y(p.y), z(c) {}

  f & comp(int i) { return i == 0 ? x : i == 1 ? y : z; }
  f const & comp(int i) const { return i == 0 ? x : i == 1 ? y : z; }
};

template<>
struct vec<4> {
  f x, y, z, w;

  vec(): x(), y(), z(), w() {}
  vec(f a, f b, f c, f d): x(a), y(b), z(c), w(d) {}
  vec(vec<3> const& p, f d): x(p.x), y(p.y), z(p.z), w(d) {}

  f & comp(int i) { return i == 0 ? x : i == 1 ? y : i == 2 ? z : w; }
  f const & comp(int i) const { return i == 0 ? x : i == 1 ? y : i == 2 ? z : w; }
};

using vec2 = vec<2>;
using vec3 = vec<3>;
using vec4 = vec<4>;

#define GL_LANE_VEC_OP(OP)                                              \
  template<int L>                                                       \
  inline vec<L> operator OP(vec<L> a, vec<L> b) {                       \
    vec<L> r;                                                           \
    for (int i=0; i<L; ++i)                                             \
      r.comp(i) = a.comp(i) OP b.comp(i);                                        \
    return r;                                                           \
  }                                                                     \
  template<int L>                                                       \
  inline vec<L> operator OP(vec<L> a, f b) {                            \
    vec<L> r;                                                           \
    for (int i=0; i<L; ++i)                                             \
      r.comp(i) = a.comp(i) OP b;                                             \
    return r;                                                           \
  }                                                                     \
  template<int L>                                                       \
  inline vec<L> operator OP(f a, vec<L> b) {                            \
    vec<L> r;                                                           \
    for (int i=0; i<L; ++i)                                             \
      r.comp(i) = a OP b.comp(i);                                             \
    return r;                                                           \
  }

GL_LANE_VEC_OP(+)
GL_LANE_VEC_OP(-)
GL_LANE_VEC_OP(*)
GL_LANE_VEC_OP(/)

#undef GL_LANE_VEC_OP

template<int L>
inline f
dot(vec<L> const& a, vec<L> const& b) {
  f r = a.comp(0) * b.comp(0);
  for (int i=1; i<L; ++i)
    r += a.comp(i) * b.comp(i);
  return r;
}

template<int L>
inline f
length(vec<L> const& a) { return sqrt(dot(a, a)); }

template<int L>
inline vec<L>
normalize(vec<L> const& a) { return a / sqrt(dot(a, a)); }

inline f
dFdx(f v) { return f(v[1] - v[0]); }

inline f
dFdy(f v) { return f(v[2] - v[0]); }

template<int L>
inline vec<L>
dFdx(vec<L> const& v) {
  vec<L> r;
  for (int i=0; i<L; ++i)
    r.comp(i) = dFdx(v.comp(i));
  return r;
}

template<int L>
inline vec<L>
dFdy(vec<L> const& v) {
  vec<L> r;
  for (int i=0; i<L; ++i)
    r.comp(i) = dFdy(v.comp(i));
  return r;
}

struct sampler2D {
  unsigned char const *data;
  ::std::size_t width, height;
  unsigned char const *mip[16] = {};
  int levels = 0;
};

struct sampler2DFloat {
  float const *data;
  ::std::size_t width, height;
};

inline vec<4>
texture(sampler2D const& s, vec<2> const& uv) {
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

inline vec<4>
texture(sampler2DFloat const& s, vec<2> const& uv) {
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

}

inline lane::f dFdx(lane::f v) { return lane::dFdx(v); }
inline lane::f dFdy(lane::f v) { return lane::dFdy(v); }

template<int L>
inline lane::vec<L> dFdx(lane::vec<L> const& v) { return lane::dFdx(v); }

template<int L>
inline lane::vec<L> dFdy(lane::vec<L> const& v) { return lane::dFdy(v); }

}
