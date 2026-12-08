#pragma once

// Small float math shared by the shader stages and the examples: vectors,
// 4x4 matrices, and the camera helpers. The shader interface uses these types
// directly, so application code and shader uniforms have the same layout.

#include <algorithm>
#include <cmath>

namespace gl {

template<int N, typename T> struct vec;

template<typename T> struct vec<2,T> {
  T x, y;

  vec(): x(0), y(0) {}
  vec(T s): x(s), y(s) {}
  vec(T a, T b): x(a), y(b) {}

  template<typename U>
  vec(vec<2,U> const& v): x(T(v.x)), y(T(v.y)) {}

  template<typename U>
  vec(vec<3,U> const& v): x(T(v.x)), y(T(v.y)) {}

  template<typename U>
  vec(vec<4,U> const& v): x(T(v.x)), y(T(v.y)) {}

  T & comp(int i) { return i == 0 ? x : y; }
  T const & comp(int i) const { return i == 0 ? x : y; }

  T & operator[](int i) { return comp(i); }
  T const & operator[](int i) const { return comp(i); }
};

template<typename T> struct vec<3,T> {
  T x, y, z;

  vec(): x(0), y(0), z(0) {}
  vec(T s): x(s), y(s), z(s) {}
  vec(T a, T b, T c): x(a), y(b), z(c) {}
  vec(vec<2,T> const& p, T c): x(p.x), y(p.y), z(c) {}

  template<typename U>
  vec(vec<3,U> const& v): x(T(v.x)), y(T(v.y)), z(T(v.z)) {}

  template<typename U>
  vec(vec<4,U> const& v): x(T(v.x)), y(T(v.y)), z(T(v.z)) {}

  T & comp(int i) { return i == 0 ? x : i == 1 ? y : z; }
  T const & comp(int i) const { return i == 0 ? x : i == 1 ? y : z; }

  T & operator[](int i) { return comp(i); }
  T const & operator[](int i) const { return comp(i); }
};

template<typename T> struct vec<4,T> {
  T x, y, z, w;

  vec(): x(0), y(0), z(0), w(0) {}
  vec(T s): x(s), y(s), z(s), w(s) {}
  vec(T a, T b, T c, T d): x(a), y(b), z(c), w(d) {}
  vec(vec<3,T> const& p, T d): x(p.x), y(p.y), z(p.z), w(d) {}
  vec(vec<2,T> const& p, T c, T d): x(p.x), y(p.y), z(c), w(d) {}

  template<typename U>
  vec(vec<4,U> const& v): x(T(v.x)), y(T(v.y)), z(T(v.z)), w(T(v.w)) {}

  T & comp(int i) { return i == 0 ? x : i == 1 ? y : i == 2 ? z : w; }
  T const & comp(int i) const { return i == 0 ? x : i == 1 ? y : i == 2 ? z : w; }

  T & operator[](int i) { return comp(i); }
  T const & operator[](int i) const { return comp(i); }
};

using vec2 = vec<2,float>;
using vec3 = vec<3,float>;
using vec4 = vec<4,float>;

#define GL_MATH_VEC_OP(OP)                                              \
  template<int N, typename T>                                           \
  inline vec<N,T> operator OP(vec<N,T> a, vec<N,T> b) {                 \
    vec<N,T> r;                                                         \
    for (int i=0; i<N; ++i) r.comp(i) = a.comp(i) OP b.comp(i);         \
    return r;                                                           \
  }                                                                     \
  template<int N, typename T>                                           \
  inline vec<N,T> operator OP(vec<N,T> a, T b) {                        \
    vec<N,T> r;                                                         \
    for (int i=0; i<N; ++i) r.comp(i) = a.comp(i) OP b;                 \
    return r;                                                           \
  }                                                                     \
  template<int N, typename T>                                           \
  inline vec<N,T> operator OP(T a, vec<N,T> b) {                        \
    vec<N,T> r;                                                         \
    for (int i=0; i<N; ++i) r.comp(i) = a OP b.comp(i);                 \
    return r;                                                           \
  }                                                                     \
  template<int N, typename T>                                           \
  inline vec<N,T> & operator OP##=(vec<N,T> &a, vec<N,T> b) {           \
    a = a OP b;                                                         \
    return a;                                                           \
  }                                                                     \
  template<int N, typename T>                                           \
  inline vec<N,T> & operator OP##=(vec<N,T> &a, T b) {                  \
    a = a OP b;                                                         \
    return a;                                                           \
  }

GL_MATH_VEC_OP(+)
GL_MATH_VEC_OP(-)
GL_MATH_VEC_OP(*)
GL_MATH_VEC_OP(/)

#undef GL_MATH_VEC_OP

template<int N, typename T>
inline vec<N,T>
operator-(vec<N,T> a) {
  for (int i=0; i<N; ++i) a.comp(i) = -a.comp(i);
  return a;
}

template<int N, typename T>
inline T
dot(vec<N,T> const& a, vec<N,T> const& b) {
  T r = a.comp(0) * b.comp(0);
  for (int i=1; i<N; ++i) r += a.comp(i) * b.comp(i);
  return r;
}

template<typename T>
inline vec<3,T>
cross(vec<3,T> const& a, vec<3,T> const& b) {
  return vec<3,T>(a.y * b.z - a.z * b.y,
                  a.z * b.x - a.x * b.z,
                  a.x * b.y - a.y * b.x);
}

template<int N, typename T>
inline vec<N,T>
reflect(vec<N,T> const& direction, vec<N,T> const& normal) {
  return direction - normal * (T(2) * dot(direction, normal));
}

template<int N, typename T>
inline T
length(vec<N,T> const& a) { return ::std::sqrt(dot(a, a)); }

template<int N, typename T>
inline vec<N,T>
normalize(vec<N,T> const& a) { return a / length(a); }

template<int N, typename T>
inline vec<N,T>
min(vec<N,T> a, vec<N,T> b) {
  vec<N,T> r;
  for (int i=0; i<N; ++i) r.comp(i) = ::std::min(a.comp(i), b.comp(i));
  return r;
}

template<int N, typename T>
inline vec<N,T>
max(vec<N,T> a, vec<N,T> b) {
  vec<N,T> r;
  for (int i=0; i<N; ++i) r.comp(i) = ::std::max(a.comp(i), b.comp(i));
  return r;
}

template<int N, typename T>
inline vec<N,T>
min(vec<N,T> a, T b) {
  for (int i=0; i<N; ++i) a.comp(i) = ::std::min(a.comp(i), b);
  return a;
}

template<int N, typename T>
inline vec<N,T>
max(vec<N,T> a, T b) {
  for (int i=0; i<N; ++i) a.comp(i) = ::std::max(a.comp(i), b);
  return a;
}

template<int N, typename T>
inline vec<N,T>
abs(vec<N,T> a) {
  for (int i=0; i<N; ++i) a.comp(i) = ::std::abs(a.comp(i));
  return a;
}

// Column-major square matrix. mat<4,4,T> matches the layout of a shader
// uniform, so the pointer passes to uniform.set() unchanged.
template<int C, int R, typename T> struct mat;

template<typename T> struct mat<4,4,T> {
  vec<4,T> c[4];

  mat() {
    for (int i=0; i<4; ++i)
      for (int j=0; j<4; ++j)
        c[i].comp(j) = T(0);
  }

  // mat4(s) has s on the diagonal and zero elsewhere.
  mat(T s) {
    for (int i=0; i<4; ++i)
      for (int j=0; j<4; ++j)
        c[i].comp(j) = i == j ? s : T(0);
  }

  mat(vec<4,T> x, vec<4,T> y, vec<4,T> z, vec<4,T> w): c{x, y, z, w} {}

  vec<4,T> & operator[](int i) { return c[i]; }
  vec<4,T> const & operator[](int i) const { return c[i]; }
};

using mat4 = mat<4,4,float>;

template<int C, int R, typename T>
inline vec<C,T>
operator*(mat<C,R,T> const& m, vec<R,T> v) {
  vec<C,T> r;
  for (int i=0; i<C; ++i) {
    T s = m.c[0].comp(i) * v.comp(0);
    for (int j=1; j<R; ++j)
      s += m.c[j].comp(i) * v.comp(j);
    r.comp(i) = s;
  }
  return r;
}

template<int C, int R, typename T>
inline mat<C,R,T>
operator*(mat<C,R,T> const& a, mat<C,R,T> const& b) {
  mat<C,R,T> r;
  for (int i=0; i<C; ++i)
    r.c[i] = a * b.c[i];
  return r;
}

template<typename T>
inline T
pi() { return T(3.14159265358979323846); }

template<typename T>
inline T
radians(T degrees) { return degrees * (pi<T>() / T(180)); }

// Right-handed view matrix.
template<typename T>
inline mat<4,4,T>
lookAt(vec<3,T> const& eye, vec<3,T> const& center, vec<3,T> const& up) {
  vec<3,T> f = normalize(center - eye);
  vec<3,T> s = normalize(cross(f, up));
  vec<3,T> u = cross(s, f);

  mat<4,4,T> r(T(1));
  r[0][0] = s.x;
  r[1][0] = s.y;
  r[2][0] = s.z;
  r[0][1] = u.x;
  r[1][1] = u.y;
  r[2][1] = u.z;
  r[0][2] = -f.x;
  r[1][2] = -f.y;
  r[2][2] = -f.z;
  r[3][0] = -dot(s, eye);
  r[3][1] = -dot(u, eye);
  r[3][2] = dot(f, eye);
  return r;
}

// Right-handed projection with a [-1, 1] depth range.
template<typename T>
inline mat<4,4,T>
perspective(T fovy, T aspect, T near, T far) {
  T const tanHalfFovy = ::std::tan(fovy / T(2));

  mat<4,4,T> r(T(0));
  r[0][0] = T(1) / (aspect * tanHalfFovy);
  r[1][1] = T(1) / tanHalfFovy;
  r[2][2] = -(far + near) / (far - near);
  r[2][3] = -T(1);
  r[3][2] = -(T(2) * far * near) / (far - near);
  return r;
}

// rotation by `angle` radians around `axis`, applied to `m`.
template<typename T>
inline mat<4,4,T>
rotate(mat<4,4,T> const& m, T angle, vec<3,T> const& axis) {
  T const a = angle;
  T const c = ::std::cos(a);
  T const s = ::std::sin(a);

  vec<3,T> n = normalize(axis);
  vec<3,T> t = n * (T(1) - c);

  mat<4,4,T> r(T(1));
  r[0][0] = c + t[0] * n[0];
  r[0][1] = t[0] * n[1] + s * n[2];
  r[0][2] = t[0] * n[2] - s * n[1];
  r[1][0] = t[1] * n[0] - s * n[2];
  r[1][1] = c + t[1] * n[1];
  r[1][2] = t[1] * n[2] + s * n[0];
  r[2][0] = t[2] * n[0] + s * n[1];
  r[2][1] = t[2] * n[1] - s * n[0];
  r[2][2] = c + t[2] * n[2];
  return m * r;
}

} // namespace gl
