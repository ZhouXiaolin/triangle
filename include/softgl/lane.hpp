#pragma once

// Four-wide scalar math used by fragment shaders. The same source compiles
// either to SSE (one 4-wide lane per register) or to a portable scalar fallback.
// The public types are lane::f, lane::vec2, lane::vec3 and lane::vec4.

#include <algorithm>
#include <cmath>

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

// ---------------------------------------------------------------------------
// scalar helpers for shader code (4-wide)
// ---------------------------------------------------------------------------

inline f
absf(f x) {
#ifdef GL_LANE_SSE
  return f(_mm_and_ps(x.v, _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff))));
#else
  return f(::std::fabs(x.v[0]), ::std::fabs(x.v[1]), ::std::fabs(x.v[2]), ::std::fabs(x.v[3]));
#endif
}

inline f
ltf(f a, f b) {
#ifdef GL_LANE_SSE
  return f(_mm_cmplt_ps(a.v, b.v));
#else
  return f(a.v[0] < b.v[0] ? 1.0f : 0.0f, a.v[1] < b.v[1] ? 1.0f : 0.0f,
           a.v[2] < b.v[2] ? 1.0f : 0.0f, a.v[3] < b.v[3] ? 1.0f : 0.0f);
#endif
}

inline f
gtf(f a, f b) {
#ifdef GL_LANE_SSE
  return f(_mm_cmpgt_ps(a.v, b.v));
#else
  return f(a.v[0] > b.v[0] ? 1.0f : 0.0f, a.v[1] > b.v[1] ? 1.0f : 0.0f,
           a.v[2] > b.v[2] ? 1.0f : 0.0f, a.v[3] > b.v[3] ? 1.0f : 0.0f);
#endif
}

inline f
lef(f a, f b) {
#ifdef GL_LANE_SSE
  return f(_mm_cmple_ps(a.v, b.v));
#else
  return f(a.v[0] <= b.v[0] ? 1.0f : 0.0f, a.v[1] <= b.v[1] ? 1.0f : 0.0f,
           a.v[2] <= b.v[2] ? 1.0f : 0.0f, a.v[3] <= b.v[3] ? 1.0f : 0.0f);
#endif
}

inline f
select(f m, f a, f b) {
#ifdef GL_LANE_SSE
  return f(_mm_or_ps(_mm_and_ps(m.v, a.v), _mm_andnot_ps(m.v, b.v)));
#else
  return f(m.v[0] != 0.0f ? a.v[0] : b.v[0], m.v[1] != 0.0f ? a.v[1] : b.v[1],
           m.v[2] != 0.0f ? a.v[2] : b.v[2], m.v[3] != 0.0f ? a.v[3] : b.v[3]);
#endif
}

inline f
signf(f x) { return select(ltf(x, f(0.0f)), f(-1.0f), f(1.0f)); }

inline f
floorf(f x) {
#if defined(GL_LANE_SSE) && defined(__SSE4_1__)
  return f(_mm_round_ps(x.v, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
#elif defined(GL_LANE_SSE)
  alignas(16) float a[4];
  _mm_storeu_ps(a, x.v);
  return f(::std::floor(a[0]), ::std::floor(a[1]), ::std::floor(a[2]), ::std::floor(a[3]));
#else
  return f(::std::floor(x.v[0]), ::std::floor(x.v[1]), ::std::floor(x.v[2]), ::std::floor(x.v[3]));
#endif
}

inline f
exp2f(f x) {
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

inline f
log2f(f x) {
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

inline f
powf(f x, f y) { return exp2f(y * log2f(x)); }

inline f
atan_poly(f z) {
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

inline f
atanf(f x) {
  f ax = absf(x);
  f inv = gtf(ax, f(1.0f));
  f z = select(inv, f(1.0f) / max(ax, f(1e-30f)), ax);
  f a = atan_poly(z);
  a = select(inv, f(1.5707963267948966f) - a, a);
  return signf(x) * a;
}

inline f
atan2f(f y, f x) {
  f ax = absf(x), ay = absf(y);
  f swap = gtf(ay, ax);
  f z = select(swap, x / max(ay, f(1e-30f)), y / max(ax, f(1e-30f)));
  f a = atan_poly(clamp(z, f(-1.0f), f(1.0f)));
  f sy = select(ltf(y, f(0.0f)), f(-1.0f), f(1.0f));
  f r = select(swap, sy * f(1.5707963267948966f) - a, a);
  return select(ltf(x, f(0.0f)), r + sy * f(3.141592653589793f), r);
}

inline f
acosf(f x) {
  f xc = clamp(x, f(-1.0f), f(1.0f));
  return atan2f(sqrt(max(f(1.0f) - xc * xc, f(0.0f))), xc);
}

inline f
smoothstepf(f x) {
  f t = clamp(x, f(0.0f), f(1.0f));
  return t * t * (f(3.0f) - f(2.0f) * t);
}

}

inline lane::f dFdx(lane::f v) { return lane::dFdx(v); }
inline lane::f dFdy(lane::f v) { return lane::dFdy(v); }

template<int L>
inline lane::vec<L> dFdx(lane::vec<L> const& v) { return lane::dFdx(v); }

template<int L>
inline lane::vec<L> dFdy(lane::vec<L> const& v) { return lane::dFdy(v); }

}
