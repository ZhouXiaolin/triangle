#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

#include "math.hpp"

#if defined(__AVX2__) && defined(SOFTGL_LANE8)
#include <immintrin.h>
#define GL_LANE_AVX 1
#elif defined(__SSE__) || defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#define GL_LANE_SSE 1
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define GL_LANE_NEON 1
#endif

namespace gl {
namespace lane {

struct f;
template<int L> struct vec;

#ifdef GL_LANE_AVX

struct avx {
  static constexpr int width = 8;

  struct reg { __m256 v; };
  struct ireg { __m256i v; };

  static reg zero() { return reg{_mm256_setzero_ps()}; }
  static reg set1(float x) { return reg{_mm256_set1_ps(x)}; }
  static reg add(reg a, reg b) { return reg{_mm256_add_ps(a.v, b.v)}; }
  static reg sub(reg a, reg b) { return reg{_mm256_sub_ps(a.v, b.v)}; }
  static reg mul(reg a, reg b) { return reg{_mm256_mul_ps(a.v, b.v)}; }
  static reg div(reg a, reg b) { return reg{_mm256_div_ps(a.v, b.v)}; }
  static reg sqrt(reg a) { return reg{_mm256_sqrt_ps(a.v)}; }
  static reg min(reg a, reg b) { return reg{_mm256_min_ps(a.v, b.v)}; }
  static reg max(reg a, reg b) { return reg{_mm256_max_ps(a.v, b.v)}; }
  static reg bitand_(reg a, reg b) { return reg{_mm256_and_ps(a.v, b.v)}; }
  static reg bitor_(reg a, reg b) { return reg{_mm256_or_ps(a.v, b.v)}; }
  static reg bitandnot(reg a, reg b) { return reg{_mm256_andnot_ps(a.v, b.v)}; }
  static reg select(reg m, reg a, reg b) {
    return reg{_mm256_or_ps(_mm256_and_ps(m.v, a.v), _mm256_andnot_ps(m.v, b.v))};
  }
  static reg lt(reg a, reg b) { return reg{_mm256_cmp_ps(a.v, b.v, _CMP_LT_OQ)}; }
  static reg gt(reg a, reg b) { return reg{_mm256_cmp_ps(a.v, b.v, _CMP_GT_OQ)}; }
  static reg le(reg a, reg b) { return reg{_mm256_cmp_ps(a.v, b.v, _CMP_LE_OQ)}; }
  static reg floor(reg a) { return reg{_mm256_floor_ps(a.v)}; }
  static reg load(float const *p) { return reg{_mm256_loadu_ps(p)}; }
  static void store(float *p, reg a) { _mm256_storeu_ps(p, a.v); }

  static ireg set1_i(int x) { return ireg{_mm256_set1_epi32(x)}; }
  static ireg f2i(reg a) { return ireg{_mm256_cvtps_epi32(a.v)}; }
  static reg i2f(ireg a) { return reg{_mm256_cvtepi32_ps(a.v)}; }
  static ireg and_i(ireg a, ireg b) { return ireg{_mm256_and_si256(a.v, b.v)}; }
  static ireg or_i(ireg a, ireg b) { return ireg{_mm256_or_si256(a.v, b.v)}; }
  static ireg add_i(ireg a, ireg b) { return ireg{_mm256_add_epi32(a.v, b.v)}; }
  static ireg sub_i(ireg a, ireg b) { return ireg{_mm256_sub_epi32(a.v, b.v)}; }
  static ireg shl(ireg a, int n) { return ireg{_mm256_slli_epi32(a.v, n)}; }
  static ireg shr(ireg a, int n) { return ireg{_mm256_srli_epi32(a.v, n)}; }
  static reg f_bits(ireg a) { return reg{_mm256_castsi256_ps(a.v)}; }
  static ireg i_bits(reg a) { return ireg{_mm256_castps_si256(a.v)}; }
  static void store_i(unsigned *p, ireg a) {
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(p), a.v);
  }
  static ireg load_i(unsigned const *p) {
    return ireg{_mm256_loadu_si256(reinterpret_cast<__m256i const *>(p))};
  }
};

#endif

#if defined(GL_LANE_SSE) || defined(GL_LANE_AVX)

struct sse {
  static constexpr int width = 4;

  struct reg { __m128 v; };
  struct ireg { __m128i v; };

  static reg zero() { return reg{_mm_setzero_ps()}; }
  static reg set1(float x) { return reg{_mm_set1_ps(x)}; }
  static reg add(reg a, reg b) { return reg{_mm_add_ps(a.v, b.v)}; }
  static reg sub(reg a, reg b) { return reg{_mm_sub_ps(a.v, b.v)}; }
  static reg mul(reg a, reg b) { return reg{_mm_mul_ps(a.v, b.v)}; }
  static reg div(reg a, reg b) { return reg{_mm_div_ps(a.v, b.v)}; }
  static reg sqrt(reg a) { return reg{_mm_sqrt_ps(a.v)}; }
  static reg min(reg a, reg b) { return reg{_mm_min_ps(a.v, b.v)}; }
  static reg max(reg a, reg b) { return reg{_mm_max_ps(a.v, b.v)}; }
  static reg bitand_(reg a, reg b) { return reg{_mm_and_ps(a.v, b.v)}; }
  static reg bitor_(reg a, reg b) { return reg{_mm_or_ps(a.v, b.v)}; }
  static reg bitandnot(reg a, reg b) { return reg{_mm_andnot_ps(a.v, b.v)}; }
  static reg select(reg m, reg a, reg b) {
    return reg{_mm_or_ps(_mm_and_ps(m.v, a.v), _mm_andnot_ps(m.v, b.v))};
  }
  static reg lt(reg a, reg b) { return reg{_mm_cmplt_ps(a.v, b.v)}; }
  static reg gt(reg a, reg b) { return reg{_mm_cmpgt_ps(a.v, b.v)}; }
  static reg le(reg a, reg b) { return reg{_mm_cmple_ps(a.v, b.v)}; }
  static reg floor(reg a) {
#if defined(__SSE4_1__)
    return reg{_mm_round_ps(a.v, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC)};
#else
    alignas(16) float x[4];
    _mm_storeu_ps(x, a.v);
    return reg{_mm_set_ps(::std::floor(x[3]), ::std::floor(x[2]),
                          ::std::floor(x[1]), ::std::floor(x[0]))};
#endif
  }
  static reg load(float const *p) { return reg{_mm_loadu_ps(p)}; }
  static void store(float *p, reg a) { _mm_storeu_ps(p, a.v); }

  static ireg set1_i(int x) { return ireg{_mm_set1_epi32(x)}; }
  static ireg f2i(reg a) { return ireg{_mm_cvtps_epi32(a.v)}; }
  static reg i2f(ireg a) { return reg{_mm_cvtepi32_ps(a.v)}; }
  static ireg and_i(ireg a, ireg b) { return ireg{_mm_and_si128(a.v, b.v)}; }
  static ireg or_i(ireg a, ireg b) { return ireg{_mm_or_si128(a.v, b.v)}; }
  static ireg add_i(ireg a, ireg b) { return ireg{_mm_add_epi32(a.v, b.v)}; }
  static ireg sub_i(ireg a, ireg b) { return ireg{_mm_sub_epi32(a.v, b.v)}; }
  static ireg shl(ireg a, int n) { return ireg{_mm_slli_epi32(a.v, n)}; }
  static ireg shr(ireg a, int n) { return ireg{_mm_srli_epi32(a.v, n)}; }
  static reg f_bits(ireg a) { return reg{_mm_castsi128_ps(a.v)}; }
  static ireg i_bits(reg a) { return ireg{_mm_castps_si128(a.v)}; }
  static void store_i(unsigned *p, ireg a) {
    _mm_storeu_si128(reinterpret_cast<__m128i *>(p), a.v);
  }
  static ireg load_i(unsigned const *p) {
    return ireg{_mm_loadu_si128(reinterpret_cast<__m128i const *>(p))};
  }
};

#ifdef GL_LANE_AVX
using backend = avx;
#else
using backend = sse;
#endif

#elif defined(GL_LANE_NEON)

struct neon {
  static constexpr int width = 4;

  struct reg { float32x4_t v; };
  struct ireg { int32x4_t v; };

  static reg zero() { return reg{vdupq_n_f32(0.0f)}; }
  static reg set1(float x) { return reg{vdupq_n_f32(x)}; }
  static reg add(reg a, reg b) { return reg{vaddq_f32(a.v, b.v)}; }
  static reg sub(reg a, reg b) { return reg{vsubq_f32(a.v, b.v)}; }
  static reg mul(reg a, reg b) { return reg{vmulq_f32(a.v, b.v)}; }
  static reg div(reg a, reg b) { return reg{vdivq_f32(a.v, b.v)}; }
  static reg sqrt(reg a) { return reg{vsqrtq_f32(a.v)}; }
  static reg min(reg a, reg b) { return reg{vminq_f32(a.v, b.v)}; }
  static reg max(reg a, reg b) { return reg{vmaxq_f32(a.v, b.v)}; }
  static reg bitand_(reg a, reg b) {
    return reg{vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a.v),
                                               vreinterpretq_u32_f32(b.v)))};
  }
  static reg bitor_(reg a, reg b) {
    return reg{vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(a.v),
                                               vreinterpretq_u32_f32(b.v)))};
  }
  static reg bitandnot(reg a, reg b) {
    return reg{vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(b.v),
                                               vreinterpretq_u32_f32(a.v)))};
  }
  static reg select(reg m, reg a, reg b) {
    return reg{vbslq_f32(vreinterpretq_u32_f32(m.v), a.v, b.v)};
  }
  static reg lt(reg a, reg b) {
    return reg{vreinterpretq_f32_u32(vcltq_f32(a.v, b.v))};
  }
  static reg gt(reg a, reg b) {
    return reg{vreinterpretq_f32_u32(vcgtq_f32(a.v, b.v))};
  }
  static reg le(reg a, reg b) {
    return reg{vreinterpretq_f32_u32(vcleq_f32(a.v, b.v))};
  }
  static reg floor(reg a) { return reg{vrndmq_f32(a.v)}; }
  static reg load(float const *p) { return reg{vld1q_f32(p)}; }
  static void store(float *p, reg a) { vst1q_f32(p, a.v); }

  static ireg set1_i(int x) { return ireg{vdupq_n_s32(x)}; }
  static ireg f2i(reg a) { return ireg{vcvtnq_s32_f32(a.v)}; }
  static reg i2f(ireg a) { return reg{vcvtq_f32_s32(a.v)}; }
  static ireg and_i(ireg a, ireg b) { return ireg{vandq_s32(a.v, b.v)}; }
  static ireg or_i(ireg a, ireg b) { return ireg{vorrq_s32(a.v, b.v)}; }
  static ireg add_i(ireg a, ireg b) { return ireg{vaddq_s32(a.v, b.v)}; }
  static ireg sub_i(ireg a, ireg b) { return ireg{vsubq_s32(a.v, b.v)}; }
  static ireg shl(ireg a, int n) {
    return ireg{vshlq_s32(a.v, vdupq_n_s32(n))};
  }
  static ireg shr(ireg a, int n) {
    auto shifted = vshlq_u32(vreinterpretq_u32_s32(a.v), vdupq_n_s32(-n));
    return ireg{vreinterpretq_s32_u32(shifted)};
  }
  static reg f_bits(ireg a) { return reg{vreinterpretq_f32_s32(a.v)}; }
  static ireg i_bits(reg a) { return ireg{vreinterpretq_s32_f32(a.v)}; }
  static void store_i(unsigned *p, ireg a) {
    vst1q_u32(p, vreinterpretq_u32_s32(a.v));
  }
  static ireg load_i(unsigned const *p) {
    return ireg{vreinterpretq_s32_u32(vld1q_u32(p))};
  }
};

using backend = neon;

#else

struct scalar {
  static constexpr int width = 4;

  struct reg { float v[4]; };
  struct ireg { int v[4]; };

  static reg zero() { return reg{{0, 0, 0, 0}}; }
  static reg set1(float x) { return reg{{x, x, x, x}}; }

  static reg add(reg a, reg b) {
    reg r;
    for (int i=0; i<4; ++i) r.v[i] = a.v[i] + b.v[i];
    return r;
  }

  static reg sub(reg a, reg b) {
    reg r;
    for (int i=0; i<4; ++i) r.v[i] = a.v[i] - b.v[i];
    return r;
  }

  static reg mul(reg a, reg b) {
    reg r;
    for (int i=0; i<4; ++i) r.v[i] = a.v[i] * b.v[i];
    return r;
  }

  static reg div(reg a, reg b) {
    reg r;
    for (int i=0; i<4; ++i) r.v[i] = a.v[i] / b.v[i];
    return r;
  }

  static reg sqrt(reg a) {
    reg r;
    for (int i=0; i<4; ++i) r.v[i] = ::std::sqrt(a.v[i]);
    return r;
  }

  static reg min(reg a, reg b) {
    reg r;
    for (int i=0; i<4; ++i) r.v[i] = ::std::min(a.v[i], b.v[i]);
    return r;
  }

  static reg max(reg a, reg b) {
    reg r;
    for (int i=0; i<4; ++i) r.v[i] = ::std::max(a.v[i], b.v[i]);
    return r;
  }

  static reg bitand_(reg a, reg b) {
    reg r;
    for (int i=0; i<4; ++i) {
      unsigned x, y;
      ::std::memcpy(&x, &a.v[i], 4);
      ::std::memcpy(&y, &b.v[i], 4);
      x &= y;
      ::std::memcpy(&r.v[i], &x, 4);
    }
    return r;
  }

  static reg bitor_(reg a, reg b) {
    reg r;
    for (int i=0; i<4; ++i) {
      unsigned x, y;
      ::std::memcpy(&x, &a.v[i], 4);
      ::std::memcpy(&y, &b.v[i], 4);
      x |= y;
      ::std::memcpy(&r.v[i], &x, 4);
    }
    return r;
  }

  static reg bitandnot(reg a, reg b) {
    reg r;
    for (int i=0; i<4; ++i) {
      unsigned x, y;
      ::std::memcpy(&x, &a.v[i], 4);
      ::std::memcpy(&y, &b.v[i], 4);
      x = ~x & y;
      ::std::memcpy(&r.v[i], &x, 4);
    }
    return r;
  }

  static reg select(reg m, reg a, reg b) {
    reg r;
    for (int i=0; i<4; ++i) r.v[i] = m.v[i] != 0.0f ? a.v[i] : b.v[i];
    return r;
  }

  static reg lt(reg a, reg b) {
    reg r;
    for (int i=0; i<4; ++i) r.v[i] = a.v[i] < b.v[i] ? 1.0f : 0.0f;
    return r;
  }

  static reg gt(reg a, reg b) {
    reg r;
    for (int i=0; i<4; ++i) r.v[i] = a.v[i] > b.v[i] ? 1.0f : 0.0f;
    return r;
  }

  static reg le(reg a, reg b) {
    reg r;
    for (int i=0; i<4; ++i) r.v[i] = a.v[i] <= b.v[i] ? 1.0f : 0.0f;
    return r;
  }

  static reg floor(reg a) {
    reg r;
    for (int i=0; i<4; ++i) r.v[i] = ::std::floor(a.v[i]);
    return r;
  }

  static reg load(float const *p) {
    reg r;
    for (int i=0; i<4; ++i) r.v[i] = p[i];
    return r;
  }

  static void store(float *p, reg a) {
    for (int i=0; i<4; ++i) p[i] = a.v[i];
  }

  static ireg set1_i(int x) { return ireg{{x, x, x, x}}; }

  static ireg f2i(reg a) {
    ireg r;
    for (int i=0; i<4; ++i) r.v[i] = int(::std::floor(a.v[i] + 0.5f));
    return r;
  }

  static reg i2f(ireg a) {
    reg r;
    for (int i=0; i<4; ++i) r.v[i] = float(a.v[i]);
    return r;
  }

  static ireg and_i(ireg a, ireg b) {
    ireg r;
    for (int i=0; i<4; ++i) r.v[i] = a.v[i] & b.v[i];
    return r;
  }

  static ireg or_i(ireg a, ireg b) {
    ireg r;
    for (int i=0; i<4; ++i) r.v[i] = a.v[i] | b.v[i];
    return r;
  }

  static ireg add_i(ireg a, ireg b) {
    ireg r;
    for (int i=0; i<4; ++i) r.v[i] = a.v[i] + b.v[i];
    return r;
  }

  static ireg sub_i(ireg a, ireg b) {
    ireg r;
    for (int i=0; i<4; ++i) r.v[i] = a.v[i] - b.v[i];
    return r;
  }

  static ireg shl(ireg a, int n) {
    ireg r;
    for (int i=0; i<4; ++i) r.v[i] = a.v[i] << n;
    return r;
  }

  static ireg shr(ireg a, int n) {
    ireg r;
    for (int i=0; i<4; ++i) r.v[i] = int(unsigned(a.v[i]) >> n);
    return r;
  }

  static reg f_bits(ireg a) {
    reg r;
    for (int i=0; i<4; ++i) ::std::memcpy(&r.v[i], &a.v[i], 4);
    return r;
  }

  static ireg i_bits(reg a) {
    ireg r;
    for (int i=0; i<4; ++i) ::std::memcpy(&r.v[i], &a.v[i], 4);
    return r;
  }

  static void store_i(unsigned *p, ireg a) {
    for (int i=0; i<4; ++i) p[i] = unsigned(a.v[i]);
  }

  static ireg load_i(unsigned const *p) {
    ireg r;
    for (int i=0; i<4; ++i) r.v[i] = int(p[i]);
    return r;
  }
};

using backend = scalar;

#endif

inline constexpr int width = backend::width;

struct f {
  backend::reg v;

  f(): v(backend::zero()) {}
  f(float x): v(backend::set1(x)) {}
  f(backend::reg x): v(x) {}
  float operator[](int i) const { alignas(32) float a[width]; backend::store(a, v); return a[i]; }
  void store(float *p) const { backend::store(p, v); }
};

inline f
load(float const* p) { return f(backend::load(p)); }

inline f
pack(float const (&a)[width]) {
  return f(backend::load(a));
}

struct u32 {
  backend::ireg v;

  u32(): v(backend::set1_i(0)) {}
  u32(unsigned x): v(backend::set1_i(int(x))) {}
  u32(backend::ireg x): v(x) {}
  unsigned operator[](int i) const {
    alignas(32) unsigned a[width];
    store(a);
    return a[i];
  }
  void store(unsigned *p) const { backend::store_i(p, v); }
};

inline u32
pack_u32(unsigned const (&a)[width]) {
  return u32(backend::load_i(a));
}

inline f
i2f(u32 a) { return f(backend::i2f(a.v)); }

inline u32
f2i(f a) { return u32(backend::f2i(a.v)); }

inline f
operator+(f a, f b) { return backend::add(a.v, b.v); }

inline f
operator-(f a, f b) { return backend::sub(a.v, b.v); }

inline f
operator*(f a, f b) { return backend::mul(a.v, b.v); }

inline f
operator/(f a, f b) { return backend::div(a.v, b.v); }

inline f
operator-(f a) { return backend::sub(backend::zero(), a.v); }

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
sqrt(f a) { return backend::sqrt(a.v); }

inline f
min(f a, f b) { return backend::min(a.v, b.v); }

inline f
max(f a, f b) { return backend::max(a.v, b.v); }

inline f
clamp(f x, f lo, f hi) { return min(max(x, lo), hi); }

inline f
mix(f a, f b, f t) { return a + (b - a) * t; }

template<int L>
inline vec<L>
mix(vec<L> const& a, vec<L> const& b, f t) { return a + (b - a) * t; }

template<int L>
inline vec<L>
mix3(vec<L> const& a, vec<L> const& b, f t) {
  return mix(a, b, clamp(t, f(0.0f), f(1.0f)));
}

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

inline vec<3>
v3(::gl::vec3 const& v) {
  return vec<3>(f(v.x), f(v.y), f(v.z));
}

inline vec<3>
mat4_v3(::gl::mat4 const& m, f x, f y, f z) {
  auto comp = [&](int i) {
    f s = f(m[0].comp(i)) * x;
    s += f(m[1].comp(i)) * y;
    s += f(m[2].comp(i)) * z;
    s += f(m[3].comp(i));
    return s;
  };
  return vec<3>(comp(0), comp(1), comp(2));
}

#define GL_LANE_VEC_OP(OP)                                              \
  template<int L>                                                       \
  inline vec<L> operator OP(vec<L> a, vec<L> b) {                       \
    vec<L> r;                                                           \
    for (int i=0; i<L; ++i)                                             \
      r.comp(i) = a.comp(i) OP b.comp(i);                               \
    return r;                                                           \
  }                                                                     \
  template<int L>                                                       \
  inline vec<L> operator OP(vec<L> a, f b) {                            \
    vec<L> r;                                                           \
    for (int i=0; i<L; ++i)                                             \
      r.comp(i) = a.comp(i) OP b;                                       \
    return r;                                                           \
  }                                                                     \
  template<int L>                                                       \
  inline vec<L> operator OP(f a, vec<L> b) {                            \
    vec<L> r;                                                           \
    for (int i=0; i<L; ++i)                                             \
      r.comp(i) = a OP b.comp(i);                                       \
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

template<int L>
inline vec<L>
reflect(vec<L> const& direction, vec<L> const& normal) {
  return direction - normal * (f(2.0f) * dot(direction, normal));
}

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

inline f
absf(f x) {
  return f(backend::bitand_(x.v, backend::f_bits(backend::set1_i(0x7fffffff))));
}

inline f
ltf(f a, f b) { return f(backend::lt(a.v, b.v)); }

inline f
gtf(f a, f b) { return f(backend::gt(a.v, b.v)); }

inline f
lef(f a, f b) { return f(backend::le(a.v, b.v)); }

inline f
select(f m, f a, f b) { return f(backend::select(m.v, a.v, b.v)); }

template<int L>
inline vec<L>
select(f mask, vec<L> const& a, vec<L> const& b) {
  vec<L> result;
  for (int i=0; i<L; ++i)
    result.comp(i) = select(mask, a.comp(i), b.comp(i));
  return result;
}

inline f
signf(f x) { return select(ltf(x, f(0.0f)), f(-1.0f), f(1.0f)); }

inline f
floorf(f x) { return backend::floor(x.v); }

inline f
exp2f(f x) {
  f xc = clamp(x, f(-126.0f), f(126.0f));
  f n = floorf(xc + f(0.5f));
  f t = xc - n;
  f p = f(0.0001540353039338161f);
  p = p * t + f(0.0013333558146428443f);
  p = p * t + f(0.009618129107628477f);
  p = p * t + f(0.05550410866482158f);
  p = p * t + f(0.2402265069591007f);
  p = p * t + f(0.6931471805599453f);
  p = p * t + f(1.0f);
  auto e = backend::shl(backend::f2i(n.v), 23);
  return f(backend::mul(p.v, backend::f_bits(backend::add_i(e, backend::set1_i(0x3f800000)))));
}

inline f
log2f(f x) {
  f xc = max(x, f(1e-30f));
  auto bits = backend::i_bits(xc.v);
  auto ei = backend::sub_i(backend::shr(bits, 23), backend::set1_i(127));
  f e = backend::i2f(ei);
  f m = backend::f_bits(backend::or_i(
      backend::and_i(bits, backend::set1_i(0x007fffff)), backend::set1_i(0x3f800000)));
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
}

inline f
powf(f x, f y) { return exp2f(y * log2f(x)); }

inline f
sample_lut(f x, float const* lut, unsigned n) {
  f t = clamp(x, f(0.0f), f(1.0f)) * f(float(n - 1u));
  alignas(32) float tv[width];
  t.store(tv);
  alignas(32) unsigned idx[width];
  f2i(floorf(t)).store(idx);
  alignas(32) float r[width];
  for (int k = 0; k < width; ++k) {
    unsigned i = idx[k];
    if (i + 1u >= n)
      r[k] = lut[n - 1u];
    else
      r[k] = lut[i] + (lut[i + 1u] - lut[i]) * (tv[k] - float(i));
  }
  return pack(r);
}

inline float
sample_lut(float x, float const* lut, unsigned n) {
  float fx = ::std::clamp(x, 0.0f, 1.0f) * float(n - 1u);
  unsigned i = unsigned(fx);
  if (i + 1u >= n)
    return lut[n - 1u];
  return lut[i] + (lut[i + 1u] - lut[i]) * (fx - float(i));
}

inline vec<3>
bilinear_rgb(float const* buf, unsigned w, unsigned h, f u, f v) {
  if (w == 0u || h == 0u)
    return vec<3>(f(0.0f), f(0.0f), f(0.0f));
  f const fw = f(float(w)), fh = f(float(h));
  f const wm1 = f(float(w - 1u)), hm1 = f(float(h - 1u));
  f px = u * fw - f(0.5f);
  f py = v * fh - f(0.5f);
  f x0f = floorf(px), y0f = floorf(py);
  f fx = px - i2f(f2i(x0f));
  f fy = py - i2f(f2i(y0f));
  f cx0 = clamp(x0f, f(0.0f), wm1), cx1 = clamp(x0f + f(1.0f), f(0.0f), wm1);
  f cy0 = clamp(y0f, f(0.0f), hm1), cy1 = clamp(y0f + f(1.0f), f(0.0f), hm1);
  f q00 = cy0 * fw + cx0, q01 = cy0 * fw + cx1, q10 = cy1 * fw + cx0, q11 = cy1 * fw + cx1;
  alignas(32) unsigned a[width], b[width], c[width], d[width];
  f2i(q00).store(a);
  f2i(q01).store(b);
  f2i(q10).store(c);
  f2i(q11).store(d);
  for (int k = 0; k < width; ++k) {
    a[k] *= 4u;
    b[k] *= 4u;
    c[k] *= 4u;
    d[k] *= 4u;
  }
  alignas(32) float ar[width], ag[width], ab[width], br[width], bg[width], bb[width],
    cr[width], cg[width], cb[width], dr[width], dg[width], db[width];
  for (int k = 0; k < width; ++k) {
    ar[k] = buf[a[k]];
    ag[k] = buf[a[k] + 1u];
    ab[k] = buf[a[k] + 2u];
    br[k] = buf[b[k]];
    bg[k] = buf[b[k] + 1u];
    bb[k] = buf[b[k] + 2u];
    cr[k] = buf[c[k]];
    cg[k] = buf[c[k] + 1u];
    cb[k] = buf[c[k] + 2u];
    dr[k] = buf[d[k]];
    dg[k] = buf[d[k] + 1u];
    db[k] = buf[d[k] + 2u];
  }
  f tl_x = pack(ar), tl_y = pack(ag), tl_z = pack(ab);
  f tr_x = pack(br), tr_y = pack(bg), tr_z = pack(bb);
  f bl_x = pack(cr), bl_y = pack(cg), bl_z = pack(cb);
  f br_x = pack(dr), br_y = pack(dg), br_z = pack(db);
  f top_x = tl_x + (tr_x - tl_x) * fx;
  f top_y = tl_y + (tr_y - tl_y) * fx;
  f top_z = tl_z + (tr_z - tl_z) * fx;
  f bot_x = bl_x + (br_x - bl_x) * fx;
  f bot_y = bl_y + (br_y - bl_y) * fx;
  f bot_z = bl_z + (br_z - bl_z) * fx;
  return vec<3>(top_x + (bot_x - top_x) * fy, top_y + (bot_y - top_y) * fy,
                top_z + (bot_z - top_z) * fy);
}

template<typename T, typename At>
inline T
bilinear_clamped(At const& at, unsigned w, unsigned h, float u, float v, T const& fallback) {
  if (w == 0u || h == 0u)
    return fallback;
  float px = u * float(w) - 0.5f;
  float py = v * float(h) - 0.5f;
  int x0 = static_cast<int>(::std::floor(px));
  int y0 = static_cast<int>(::std::floor(py));
  float fx = px - static_cast<float>(x0);
  float fy = py - static_cast<float>(y0);
  T tl = at(x0, y0), tr = at(x0 + 1, y0);
  T top = tl + (tr - tl) * fx;
  T bl = at(x0, y0 + 1), br = at(x0 + 1, y0 + 1);
  T bot = bl + (br - bl) * fx;
  return top + (bot - top) * fy;
}

inline float
ign(float px, float py) {
  float d = px * 0.06711056f + py * 0.00583715f;
  float t = d - ::std::floor(d);
  float g = 52.9829189f * t;
  return g - ::std::floor(g);
}

inline f
ign(f px, f py) {
  f d = px * f(0.06711056f) + py * f(0.00583715f);
  d = d - floorf(d);
  f g = d * f(52.9829189f);
  return g - floorf(g);
}

inline float const* gamma_22_tab() {
  constexpr unsigned kN = 4096u;
  static std::array<float, kN + 1u> const lut = [] {
    std::array<float, kN + 1u> t{};
    for (unsigned i = 0; i <= kN; ++i)
      t[i] = ::std::pow(float(i) / float(kN), 1.0f / 2.2f);
    return t;
  }();
  return lut.data();
}

inline float
gamma_22(float x) {
  constexpr unsigned kN = 4096u;
  float const* const lut = gamma_22_tab();
  float fx = (::std::clamp(x, 0.0f, 1.0f)) * float(kN);
  if (fx >= float(kN))
    return lut[kN];
  unsigned i = unsigned(fx);
  float const fr = fx - float(i);
  return lut[i] + (lut[i + 1u] - lut[i]) * fr;
}

inline f
atan_poly(f z) {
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

inline f
smoothstep(float e0, float e1, f x) {
  f const lo = f(e0);
  f const hi = f(e1);
  f t = select(ltf(x, lo), f(0.0f), select(gtf(x, hi), f(1.0f), (x - lo) / (hi - lo)));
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
