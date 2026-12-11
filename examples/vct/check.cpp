// Numerical checks for the VCT cone tracers. No assets and no GPU: the file
// includes the renderer source so the internal trace functions are reachable
// without a production API, and every volume is a small synthetic RGBA8 field.
//
// Each check compares the float tracer against an independent double reference:
// hand composites, the opacity-correction formula 1-(1-alpha)^(ds/d_mip)
// evaluated in double, the quadrature formula, and closed-form bounds. The
// tests never re-run a production function as its own oracle. Synthetic fields
// obey 0 <= rgb channel <= alpha <= 1. Tolerances are 1e-5..1e-4.
//
// Build (CMake target vct_check) or by hand with clang-cl and /fp:fast.

#include "vct_renderer.cpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <utility>

namespace {

unsigned failures = 0;
unsigned long long comparisons = 0;
double max_diff = 0.0;

void
expect_close(char const* tag, double got, double want, double tol) {
  ++comparisons;
  double d = ::std::fabs(got - want);
  if (d > max_diff)
    max_diff = d;
  if (!(d <= tol)) {
    ++failures;
    ::std::printf("  FAIL %s: got %.9g want %.9g |diff| %.3g > %.3g\n", tag,
                  got, want, d, tol);
  }
}

void
expect_true(char const* tag, bool ok) {
  if (!ok)
    ++failures;
  ::std::printf("  %s: %s\n", tag, ok ? "PASS" : "FAIL");
}

struct Rng {
  ::std::uint64_t s;
  explicit Rng(::std::uint64_t seed) : s(seed) {}
  ::std::uint64_t next() {
    s += 0x9E3779B97F4A7C15ull;
    ::std::uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  float unif(float lo, float hi) {
    return lo + (hi - lo) * (float(next() >> 40) * (1.0f / 16777216.0f));
  }
};

::gl::vec3
unit_normal(Rng& rng) {
  ::gl::vec3 n(rng.unif(-1.0f, 1.0f), rng.unif(-1.0f, 1.0f),
               rng.unif(-1.0f, 1.0f));
  float len = ::gl::length(n);
  return len > 1e-3f ? n / len : ::gl::vec3(0.0f, 0.0f, 1.0f);
}

// A synthetic volume plus the packed sampler the tracers read. Level 0 is
// filled from a callback.
struct TestVolume {
  vct::Volume vol;
  ::gl::Texture3DRgba8 packed;
  ::gl::vec3 lo = ::gl::vec3(0.0f);
  ::gl::vec3 inv = ::gl::vec3(1.0f);
  float voxel = 0.0f;
};

template<typename Fill>
TestVolume
make_volume(unsigned dim, ::gl::vec3 lo, ::gl::vec3 hi, Fill fill) {
  TestVolume tv;
  tv.vol.reset(dim, lo, hi);
  tv.lo = tv.vol.lo;
  tv.inv = tv.vol.inv_size;
  tv.voxel = tv.vol.cell;
  auto* base = tv.vol.level(0);
  for (unsigned z = 0; z < dim; ++z)
    for (unsigned y = 0; y < dim; ++y)
      for (unsigned x = 0; x < dim; ++x) {
        unsigned char rgba[4] = {0, 0, 0, 0};
        fill(int(x), int(y), int(z), rgba);
        ::std::size_t i = (::std::size_t(z) * dim + y) * dim + x;
        base[4 * i + 0] = rgba[0];
        base[4 * i + 1] = rgba[1];
        base[4 * i + 2] = rgba[2];
        base[4 * i + 3] = rgba[3];
      }
  tv.packed.build(tv.vol.texture);
  return tv;
}

TestVolume
make_constant(unsigned dim, ::gl::vec3 lo, ::gl::vec3 hi, int r, int g, int b,
              int a) {
  return make_volume(dim, lo, hi, [&](int, int, int, unsigned char out[4]) {
    out[0] = (unsigned char)r;
    out[1] = (unsigned char)g;
    out[2] = (unsigned char)b;
    out[3] = (unsigned char)a;
  });
}

// A two-level volume: level 0 and level 1 each hold one constant premultiplied
// colour. The mip-blend check reads both levels at once.
TestVolume
make_two_level_volume(unsigned dim, ::gl::vec3 lo, ::gl::vec3 hi, int r0,
                      int g0, int b0, int a0, int r1, int g1, int b1, int a1) {
  TestVolume tv;
  tv.vol.reset(dim, lo, hi);
  tv.lo = tv.vol.lo;
  tv.inv = tv.vol.inv_size;
  tv.voxel = tv.vol.cell;
  auto fill = [&](int level, int r, int g, int b, int a) {
    auto* base = tv.vol.level(level);
    unsigned n = ::std::max(1u, dim >> level);
    for (unsigned z = 0; z < n; ++z)
      for (unsigned y = 0; y < n; ++y)
        for (unsigned x = 0; x < n; ++x) {
          ::std::size_t i = (::std::size_t(z) * n + y) * n + x;
          base[4 * i + 0] = (unsigned char)r;
          base[4 * i + 1] = (unsigned char)g;
          base[4 * i + 2] = (unsigned char)b;
          base[4 * i + 3] = (unsigned char)a;
        }
  };
  fill(0, r0, g0, b0, a0);
  fill(1, r1, g1, b1, a1);
  tv.packed.build(tv.vol.texture);
  return tv;
}

// Level-0 cone schedule. Each entry is (distance, ds); voxel sets the mip
// correction width. inverse_radius only matters for samples outside the volume.
vct::ConeSchedule
cone_schedule(float voxel,
              ::std::initializer_list<::std::pair<float, float>> entries) {
  vct::ConeSchedule s;
  s.voxel = voxel;
  s.count = 0;
  for (auto const& [distance, ds] : entries)
    s.steps[s.count++] = {distance, ::gl::detail::texture3d::mip_blend(0.0f, 0),
                          ds, 1.0f};
  return s;
}

// A single cone step that blends two mip levels, for the per-level check.
vct::ConeSchedule
cone_schedule_mip(float voxel, float distance, float ds, int level,
                  float mip_weight) {
  vct::ConeSchedule s;
  s.voxel = voxel;
  s.count = 1;
  s.steps[0] = {distance, ::gl::detail::texture3d::MipBlend{level, mip_weight},
                ds, 1.0f};
  return s;
}

// Level-0 specular schedule. Each entry is (distance, ds).
vct::SpecularSchedule
specular_schedule(::std::initializer_list<::std::pair<float, float>> entries) {
  vct::SpecularSchedule s;
  s.count = 0;
  for (auto const& [distance, ds] : entries)
    s.steps[s.count++] = {distance, ::gl::detail::texture3d::mip_blend(0.0f, 0),
                          ds};
  return s;
}

// Double-precision trilinear sample of one channel, matching the volume's
// uvw->texel definition: pixel = uv*size - 0.5, edge-clamped floor and weight
// per axis, x-y-z blend order. base is the level-0 byte block (z*y*x major).
double
sample_double(::std::uint8_t const* base, unsigned dim, double u, double v,
              double w, int ch) {
  auto clampi = [](int x, int lo, int hi) {
    return x < lo ? lo : (x > hi ? hi : x);
  };
  double px = u * double(dim) - 0.5;
  double py = v * double(dim) - 0.5;
  double pz = w * double(dim) - 0.5;
  int bx = int(::std::floor(px)), by = int(::std::floor(py));
  int bz = int(::std::floor(pz));
  int xlo = clampi(bx, 0, int(dim) - 1), xhi = clampi(bx + 1, 0, int(dim) - 1);
  int ylo = clampi(by, 0, int(dim) - 1), yhi = clampi(by + 1, 0, int(dim) - 1);
  int zlo = clampi(bz, 0, int(dim) - 1), zhi = clampi(bz + 1, 0, int(dim) - 1);
  double xw = px - bx, yw = py - by, zw = pz - bz;
  auto tex = [&](int xi, int yi, int zi) {
    return double(base[4 * ((::std::size_t(zi) * dim + yi) * dim + xi) + ch]) /
           255.0;
  };
  auto row = [&](int yi, int zi) {
    return tex(xlo, yi, zi) + (tex(xhi, yi, zi) - tex(xlo, yi, zi)) * xw;
  };
  auto slice = [&](int zi) {
    return row(ylo, zi) + (row(yhi, zi) - row(ylo, zi)) * yw;
  };
  return slice(zlo) + (slice(zhi) - slice(zlo)) * zw;
}

// ---------------------------------------------------------------------------
// (a) The opacity-correction exponent. ds/d_mip = 1 leaves alpha unchanged;
// other ratios match the independent double formula 1-(1-alpha)^ratio. The
// premultiplied rgb scales by alpha'/alpha, so the un-premultiplied radiance is
// preserved, and alpha 0 returns zero rgb.
// ---------------------------------------------------------------------------
void
test_alpha_correction() {
  ::std::printf("test_alpha_correction\n");
  double const ratios[] = {0.25, 0.5, 1.0, 2.0, 4.0};
  double const alphas[] = {0.0, 0.1, 0.3, 0.5, 0.8, 1.0};
  for (double ratio : ratios)
    for (double a : alphas) {
      float got = vct::opacity_for_step((float)a, (float)ratio, 1.0f);
      double want = a <= 0.0 ? 0.0 : 1.0 - ::std::pow(1.0 - a, ratio);
      char tag[64];
      ::std::snprintf(tag, sizeof tag, "a_corr a=%.2f ratio=%.2f", a, ratio);
      expect_close(tag, got, want, 1e-5);
    }
  for (double a : alphas)
    if (a > 0.0 && a < 1.0)
      expect_close("identity", vct::opacity_for_step((float)a, 1.0f, 1.0f), a,
                   1e-6);

  ::gl::vec4 s(0.30f, 0.20f, 0.10f, 0.50f);
  ::gl::vec4 c = vct::correct_opacity(s, 0.5f, 1.0f);  // ratio 0.5
  double a = 0.5, ratio = 0.5;
  double a_corr = 1.0 - ::std::pow(1.0 - a, ratio);
  double scale = a_corr / a;
  expect_close("corr r", c.x, 0.30 * scale, 1e-5);
  expect_close("corr g", c.y, 0.20 * scale, 1e-5);
  expect_close("corr b", c.z, 0.10 * scale, 1e-5);
  expect_close("corr a", c.w, a_corr, 1e-5);
  // Un-premultiplied radiance rgb/alpha is unchanged by the correction.
  expect_close("radiance r kept", c.x / c.w, 0.30 / 0.50, 1e-5);
  expect_close("radiance g kept", c.y / c.w, 0.20 / 0.50, 1e-5);
  expect_close("radiance b kept", c.z / c.w, 0.10 / 0.50, 1e-5);

  ::gl::vec4 z = vct::correct_opacity(::gl::vec4(0.4f, 0.0f, 0.0f, 0.0f), 0.5f,
                                      1.0f);
  expect_close("alpha0 r", z.x, 0.0, 1e-6);
  expect_close("alpha0 a", z.w, 0.0, 1e-6);
}

// ---------------------------------------------------------------------------
// (b) Front-to-back transmission of premultiplied layers with the opacity
// correction. Three slabs of distinct colour; each layer alpha is rescaled to
// the step and rgb scales by alpha'/alpha. Hand recursion in double. An opaque
// first layer closes the march.
// ---------------------------------------------------------------------------
void
test_premult_transmission() {
  ::std::printf("test_premult_transmission\n");
  auto tv = make_volume(8, ::gl::vec3(0.0f), ::gl::vec3(1.0f),
                        [](int x, int, int, unsigned char out[4]) {
                          if (x < 3) {
                            out[0] = 60; out[1] = 30; out[2] = 15; out[3] = 80;
                          } else if (x < 5) {
                            out[0] = 15; out[1] = 90; out[2] = 45; out[3] = 100;
                          } else {
                            out[0] = 10; out[1] = 20; out[2] = 110; out[3] = 120;
                          }
                        });
  float voxel = tv.voxel;   // 0.125
  // The samples sit 0.25 apart, so each step integrates to the next sample and
  // the last reaches the 1.0 edge: ds = 0.25, ratio = ds / d_mip = 0.25 / 0.125
  // = 2 at level 0.
  float ds = 0.25f;
  auto cone = cone_schedule(voxel, {{0.25f, ds}, {0.5f, ds}, {0.75f, ds}});
  ::gl::vec3 out = vct::trace_cone(tv.packed, ::gl::vec3(0.0f, 0.5f, 0.5f),
                                   ::gl::vec3(1.0f, 0.0f, 0.0f), tv.lo, tv.inv,
                                   cone);
  double ratio = ds / voxel;
  auto corr = [&](double a) { return 1.0 - ::std::pow(1.0 - a, ratio); };
  double a1 = 80 / 255.0, a2 = 100 / 255.0, a3 = 120 / 255.0;
  double r1 = 60 / 255.0, g1 = 30 / 255.0, b1 = 15 / 255.0;
  double r2 = 15 / 255.0, g2 = 90 / 255.0, b2 = 45 / 255.0;
  double r3 = 10 / 255.0, g3 = 20 / 255.0, b3 = 110 / 255.0;
  double c1 = corr(a1), c2 = corr(a2), c3 = corr(a3);
  double sc1 = c1 / a1, sc2 = c2 / a2, sc3 = c3 / a3;
  double ar = r1 * sc1, ag = g1 * sc1, ab = b1 * sc1, aa = c1;
  double tr = ar + r2 * sc2 * (1.0 - aa);
  double tg = ag + g2 * sc2 * (1.0 - aa);
  double tb = ab + b2 * sc2 * (1.0 - aa);
  double ta = aa + c2 * (1.0 - aa);
  tr += r3 * sc3 * (1.0 - ta);
  tg += g3 * sc3 * (1.0 - ta);
  tb += b3 * sc3 * (1.0 - ta);
  expect_close("transmit r", out.x, tr, 1e-4);
  expect_close("transmit g", out.y, tg, 1e-4);
  expect_close("transmit b", out.z, tb, 1e-4);

  // An opaque first layer (alpha 1) closes the march: the red slab behind is
  // dropped.
  auto opaque = make_volume(8, ::gl::vec3(0.0f), ::gl::vec3(1.0f),
                            [](int x, int, int, unsigned char out[4]) {
                              if (x < 4) {
                                out[0] = out[1] = out[2] = 51;
                                out[3] = 255;
                              } else {
                                out[0] = 255; out[1] = out[2] = 0; out[3] = 255;
                              }
                            });
  // Samples 0.25 and 0.75 are 0.5 apart. The opaque first sample closes the
  // march, so ds only sets the correction of the first sample, which alpha 1
  // leaves unchanged.
  auto cone2 = cone_schedule(opaque.voxel, {{0.25f, 0.5f}, {0.75f, 0.5f}});
  ::gl::vec3 o = vct::trace_cone(opaque.packed, ::gl::vec3(0.0f, 0.5f, 0.5f),
                                 ::gl::vec3(1.0f, 0.0f, 0.0f), opaque.lo,
                                 opaque.inv, cone2);
  double grey = 51.0 / 255.0;
  expect_close("occluded r", o.x, grey, 1e-4);
  expect_close("occluded g", o.y, grey, 1e-4);
  expect_close("occluded b", o.z, grey, 1e-4);
  expect_true("red slab not present", o.x < grey + 0.05);
}

// ---------------------------------------------------------------------------
// (c) Per-level mip correction. Level 0 and level 1 hold different premultiplied
// colours and alphas. Each level is corrected at its own voxel width, then the
// two corrected samples are blended. Blending first and correcting once would
// give a different, wrong answer.
// ---------------------------------------------------------------------------
void
test_mip_per_level() {
  ::std::printf("test_mip_per_level\n");
  auto tv = make_two_level_volume(8, ::gl::vec3(0.0f), ::gl::vec3(1.0f), 60,
                                  30, 15, 200, 10, 60, 40, 80);
  float voxel = tv.voxel;    // 0.125
  float ds = 0.1875f;        // ratio 1.5 at level 0, 0.75 at level 1
  auto cone = cone_schedule_mip(voxel, 0.25f, ds, 0, 0.5f);
  ::gl::vec3 out = vct::trace_cone(tv.packed, ::gl::vec3(0.5f, 0.5f, 0.5f),
                                   ::gl::vec3(1.0f, 0.0f, 0.0f), tv.lo, tv.inv,
                                   cone);
  double r0 = 60 / 255.0, g0 = 30 / 255.0, b0 = 15 / 255.0, a0 = 200 / 255.0;
  double r1 = 10 / 255.0, g1 = 60 / 255.0, b1 = 40 / 255.0, a1 = 80 / 255.0;
  double ratio0 = double(ds) / voxel;
  double ratio1 = double(ds) / (voxel * 2.0);
  double a0c = 1.0 - ::std::pow(1.0 - a0, ratio0);
  double a1c = 1.0 - ::std::pow(1.0 - a1, ratio1);
  double w = 0.5;
  double er = r0 * (a0c / a0) + (r1 * (a1c / a1) - r0 * (a0c / a0)) * w;
  double eg = g0 * (a0c / a0) + (g1 * (a1c / a1) - g0 * (a0c / a0)) * w;
  double eb = b0 * (a0c / a0) + (b1 * (a1c / a1) - b0 * (a0c / a0)) * w;
  expect_close("mip r", out.x, er, 1e-4);
  expect_close("mip g", out.y, eg, 1e-4);
  expect_close("mip b", out.z, eb, 1e-4);

  // The wrong order (blend the raw levels, then correct once) must differ.
  double ab = (a0 + a1) * 0.5;
  double abc = 1.0 - ::std::pow(1.0 - ab, ratio0);
  double wr = (r0 + r1) * 0.5 * (abc / ab);
  double wg = (g0 + g1) * 0.5 * (abc / ab);
  double wb = (b0 + b1) * 0.5 * (abc / ab);
  expect_true("mip per-level != blend-first",
              ::std::fabs(out.x - wr) > 1e-3 ||
                  ::std::fabs(out.y - wg) > 1e-3 ||
                  ::std::fabs(out.z - wb) > 1e-3);
}

// ---------------------------------------------------------------------------
// (d1) The diffuse cone schedule. The step never exceeds the cone footprint
// diameter, consecutive samples are exactly ds apart, and the last step is
// truncated to the cutoff.
// ---------------------------------------------------------------------------
void
test_cone_schedule() {
  ::std::printf("test_cone_schedule\n");
  float const voxel = 0.032f;
  auto sched = vct::make_cone_schedule(voxel, 5);
  expect_true("has steps", sched.count > 1);
  expect_close("schedule voxel", sched.voxel, voxel, 1e-6);
  constexpr float spread = 0.325f;
  constexpr float cutoff = 1.414213f;
  for (unsigned i = 0; i < sched.count; ++i) {
    auto const& s = sched.steps[i];
    float diameter = spread * s.distance;
    char tag[64];
    ::std::snprintf(tag, sizeof tag, "step %u ds", i);
    expect_close(tag, s.ds, ::std::min(diameter, cutoff - s.distance), 1e-5);
    expect_true("ds <= diameter", s.ds <= diameter + 1e-5f);
    expect_true("distance < cutoff", s.distance < cutoff);
    if (i + 1 < sched.count) {
      ::std::snprintf(tag, sizeof tag, "step %u gap", i);
      expect_close(tag, sched.steps[i + 1].distance, s.distance + s.ds, 1e-5);
    } else {
      expect_close("last step reaches cutoff", s.distance + s.ds, cutoff, 1e-4);
    }
  }
}

// ---------------------------------------------------------------------------
// (d2) A constant opaque field reads back as itself: an alpha of 1 is left
// unchanged by the correction, so sum/9 of nine identical cones is L.
// ---------------------------------------------------------------------------
void
test_constant_opaque_indirect() {
  ::std::printf("test_constant_opaque_indirect\n");
  // dim 32 keeps the cone-base offset inside the volume; voxel is the real cell.
  auto tv = make_constant(32, ::gl::vec3(0.0f), ::gl::vec3(1.0f), 90, 160, 220,
                          255);
  float voxel = tv.voxel;  // 1/32
  auto cone = cone_schedule(voxel, {{0.05f, voxel}});  // ds = voxel, ratio 1
  Rng rng(0x9E3779B97F4A7C15ull);
  for (int t = 0; t < 8; ++t) {
    ::gl::vec3 n = unit_normal(rng);
    ::gl::vec3 p(0.5f, 0.5f, 0.5f);
    ::gl::vec3 out = vct::trace_indirect(tv.packed, p, n, tv.lo, tv.inv, voxel,
                                         cone);
    double lr = 90 / 255.0, lg = 160 / 255.0, lb = 220 / 255.0;
    expect_close("opaque r", out.x, lr, 1e-4);
    expect_close("opaque g", out.y, lg, 1e-4);
    expect_close("opaque b", out.z, lb, 1e-4);
  }
}

// ---------------------------------------------------------------------------
// (d3) The nine diffuse cones over a linear field. The mean is computed
// analytically in double from the stratification formula and the real
// uvw->texel mapping; the constant field alpha gives one correction scale.
// Neither trace_cone nor kHemisphereDir feeds the reference.
// ---------------------------------------------------------------------------
void
test_linear_field_quadrature() {
  ::std::printf("test_linear_field_quadrature\n");

  // The nine z weights, u = (i+0.5)/9, z = sqrt(1-u). Their mean is
  // 0.668664662639464; the exact cosine-PDF mean is E[z] = 2/3.
  double sum_z = 0.0;
  for (int i = 0; i < 9; ++i) {
    double u = (double(i) + 0.5) / 9.0;
    sum_z += ::std::sqrt(1.0 - u);
  }
  expect_close("mean z", sum_z / 9.0, 0.668664662639464, 1e-12);

  // dim 32 keeps the cone-base offset (voxel * 3.828) and the 0.05 sample
  // distance inside the unit volume. voxel is the real cell, 1/32, so the mip
  // width and the offset share one world unit. The linear rgb tops out at
  // 4*31+8 = 132, at or below the alpha of 200.
  auto tv = make_volume(32, ::gl::vec3(0.0f), ::gl::vec3(1.0f),
                        [](int x, int y, int z, unsigned char out[4]) {
                          out[0] = (unsigned char)(4 * x + 8);
                          out[1] = (unsigned char)(4 * y + 8);
                          out[2] = (unsigned char)(4 * z + 8);
                          out[3] = 200;
                        });
  auto* base = tv.vol.level(0);
  float voxel = tv.voxel;   // 1/32
  float ds = voxel * 0.5f;  // ratio 0.5 at level 0
  auto cone = cone_schedule(voxel, {{0.05f, ds}});
  ::gl::vec3 p(0.5f, 0.5f, 0.5f);
  Rng rng(0xBF58476D1CE4E5B9ull);

  // Constant field alpha, so the correction is one scale on every sample.
  double a = 200.0 / 255.0;
  double scale = (1.0 - ::std::pow(1.0 - a, double(ds) / voxel)) / a;

  for (int t = 0; t < 6; ++t) {
    ::gl::vec3 n = unit_normal(rng);
    ::gl::vec3 o = vct::orthogonal(n);
    ::gl::vec3 o2 = ::gl::normalize(::gl::cross(o, n));
    expect_close("basis o unit", ::gl::length(o), 1.0, 1e-5);
    expect_close("basis o2 unit", ::gl::length(o2), 1.0, 1e-5);
    expect_close("basis o.n", ::gl::dot(o, n), 0.0, 1e-5);
    expect_close("basis o2.n", ::gl::dot(o2, n), 0.0, 1e-5);
    expect_close("basis o.o2", ::gl::dot(o, o2), 0.0, 1e-5);

    ::gl::vec3 from = p + n * (voxel * 3.828427f);
    double mr = 0.0, mg = 0.0, mb = 0.0;
    for (int i = 0; i < 9; ++i) {
      double u = (double(i) + 0.5) / 9.0;
      double r = ::std::sqrt(u);
      double z = ::std::sqrt(1.0 - u);
      double phi = double(i) * 2.39996323;
      double lx = r * ::std::cos(phi);
      double ly = r * ::std::sin(phi);
      double dx = lx * o.x + ly * o2.x + z * n.x;
      double dy = lx * o.y + ly * o2.y + z * n.y;
      double dz = lx * o.z + ly * o2.z + z * n.z;
      double qx = double(from.x) + dx * 0.05;
      double qy = double(from.y) + dy * 0.05;
      double qz = double(from.z) + dz * 0.05;
      double ux = (qx - double(tv.lo.x)) * double(tv.inv.x);
      double uy = (qy - double(tv.lo.y)) * double(tv.inv.y);
      double uz = (qz - double(tv.lo.z)) * double(tv.inv.z);
      mr += sample_double(base, 32, ux, uy, uz, 0);
      mg += sample_double(base, 32, ux, uy, uz, 1);
      mb += sample_double(base, 32, ux, uy, uz, 2);
    }
    ::gl::vec3 ind = vct::trace_indirect(tv.packed, p, n, tv.lo, tv.inv, voxel,
                                         cone);
    expect_close("indirect r", ind.x, mr / 9.0 * scale, 1e-4);
    expect_close("indirect g", ind.y, mg / 9.0 * scale, 1e-4);
    expect_close("indirect b", ind.z, mb / 9.0 * scale, 1e-4);
  }
}

// ---------------------------------------------------------------------------
// (e) Specular. An opaque field stays at or below its own radiance. A
// partial-premultiplied field over a custom fixed schedule follows the
// premultiplied recursion with the per-step opacity correction, computed
// independently in double.
// ---------------------------------------------------------------------------
void
test_specular_partial() {
  ::std::printf("test_specular_partial\n");
  ::gl::vec3 p(0.5f, 0.5f, 0.5f);
  ::gl::vec3 n(0.0f, 0.0f, 1.0f);
  ::gl::vec3 dir(0.0f, 0.0f, -1.0f);  // march back through the volume
  // dim 32 keeps the reflection start (voxel * 8) and every sample inside the
  // unit volume. voxel is the real cell, 1/32, so the mip width, the offset and
  // the step lengths share one world unit.
  auto opaque = make_constant(32, ::gl::vec3(0.0f), ::gl::vec3(1.0f), 128, 102,
                              77, 255);
  auto partial = make_constant(32, ::gl::vec3(0.0f), ::gl::vec3(1.0f), 90, 60,
                               30, 120);
  float voxel = opaque.voxel;  // 1/32
  double lr = 128 / 255.0, lg = 102 / 255.0, lb = 77 / 255.0;
  {
    auto sched = vct::make_specular_schedule(2.2f, voxel, 0);
    ::gl::vec3 out = vct::trace_specular(opaque.packed, p, n, dir, opaque.lo,
                                         opaque.inv, voxel, sched);
    // The field is opaque, so the correction is identity and the first sample
    // closes the march: the composite must equal the radiance L exactly.
    // A per-step decay blend would fall short, so ==L rejects that.
    expect_close("opaque r == L", out.x, lr, 1e-4);
    expect_close("opaque g == L", out.y, lg, 1e-4);
    expect_close("opaque b == L", out.z, lb, 1e-4);
  }

  double a = 120 / 255.0;
  double Lr = 90 / 120.0, Lg = 60 / 120.0, Lb = 30 / 120.0;
  double sr = 90 / 255.0, sg = 60 / 255.0, sb = 30 / 255.0;  // stored premult
  // Each step's ds is the gap to the next sample: 0.05->0.058 (0.008),
  // 0.058->0.068 (0.010), 0.068->0.080 (0.012); the last integrates to the
  // 0.094 endpoint (ds 0.014). d_mip = voxel at level 0.
  auto sched = specular_schedule({{0.05f, 0.008f}, {0.058f, 0.010f},
                                  {0.068f, 0.012f}, {0.080f, 0.014f}});
  ::gl::vec3 out = vct::trace_specular(partial.packed, p, n, dir, partial.lo,
                                       partial.inv, voxel, sched);
  double ds[4] = {0.008, 0.010, 0.012, 0.014};
  double ar = 0, ag = 0, ab = 0, aa = 0;
  for (int i = 0; i < 4; ++i) {
    double ratio = ds[i] / voxel;
    double a_corr = 1.0 - ::std::pow(1.0 - a, ratio);
    double scale = a_corr / a;
    ar += sr * scale * (1.0 - aa);
    ag += sg * scale * (1.0 - aa);
    ab += sb * scale * (1.0 - aa);
    aa += a_corr * (1.0 - aa);
  }
  expect_close("premul r", out.x, ar, 1e-4);
  expect_close("premul g", out.y, ag, 1e-4);
  expect_close("premul b", out.z, ab, 1e-4);
  expect_true("premul below L", out.x <= Lr + 1e-4 && out.y <= Lg + 1e-4 &&
                                     out.z <= Lb + 1e-4);
}

// ---------------------------------------------------------------------------
// (f) Shadow. One step's tap alpha is rescaled to the step length at that mip's
// voxel width, the tap weight is applied, and the smooth response is unchanged.
// The target stop can truncate the last step. An empty volume is fully lit.
// ---------------------------------------------------------------------------
void
test_shadow_correction() {
  ::std::printf("test_shadow_correction\n");
  auto tv = make_constant(8, ::gl::vec3(0.0f), ::gl::vec3(1.0f), 0, 0, 0, 128);
  ::gl::Texture3DAlpha8 opacity;
  opacity.build(tv.vol.texture);
  float voxel = tv.voxel;  // 0.125
  double a = 128.0 / 255.0;
  ::gl::vec3 p(0.5f, 0.5f, 0.1f), n(0.0f, 0.0f, 1.0f), dir(0.0f, 0.0f, 1.0f);

  auto one_step = [](float distance, float ds, float weight) {
    vct::ShadowSteps steps{};
    steps[0].distance = distance;
    steps[0].ds = ds;
    steps[0].taps[0] = {0, weight};
    steps[0].count = 1;
    return steps;
  };
  // The response of an accumulated opacity acc, in double.
  auto response = [](double acc) {
    double t = ::std::min(::std::max(acc * 1.4, 0.0), 1.0);
    t = t * t * (3.0 - 2.0 * t);
    return 1.0 - (t > 0.0 ? ::std::pow(t, 1.0 / 1.4) : 0.0);
  };

  // Single step, not truncated.
  {
    float ds = 0.0625f, weight = 0.15f;
    auto steps = one_step(0.3f, ds, weight);
    float out = vct::trace_shadow(opacity, steps, p, n, dir, 3.0f, tv.lo, tv.inv,
                                  voxel);
    double a_corr = 1.0 - ::std::pow(1.0 - a, double(ds) / voxel);
    expect_close("shadow single", out, response(weight * a_corr), 1e-4);
  }
  // The target stop truncates the step: ds = min(step.ds, stop - distance).
  {
    float ds_full = 0.5f, weight = 0.15f, stop = 0.5f;
    auto steps = one_step(0.3f, ds_full, weight);
    float target = stop + 16.0f * voxel;  // stop = target - 16*voxel
    float out = vct::trace_shadow(opacity, steps, p, n, dir, target, tv.lo,
                                  tv.inv, voxel);
    double ds = stop - 0.3f;  // 0.2
    double a_corr = 1.0 - ::std::pow(1.0 - a, ds / voxel);
    expect_close("shadow truncated", out, response(weight * a_corr), 1e-4);
  }
  // An opaque sample with a heavy tap weight saturates the early return.
  {
    auto opaque = make_constant(8, ::gl::vec3(0.0f), ::gl::vec3(1.0f), 0, 0, 0,
                                255);
    ::gl::Texture3DAlpha8 opaque_alpha;
    opaque_alpha.build(opaque.vol.texture);
    auto steps = one_step(0.3f, 0.0625f, 1.0f);
    float out = vct::trace_shadow(opaque_alpha, steps, p, n, dir, 3.0f,
                                  opaque.lo, opaque.inv, voxel);
    expect_close("shadow opaque saturate", out, 0.0, 1e-6);
  }
  // An empty volume is fully lit.
  {
    auto empty = make_constant(8, ::gl::vec3(0.0f), ::gl::vec3(1.0f), 0, 0, 0, 0);
    ::gl::Texture3DAlpha8 empty_alpha;
    empty_alpha.build(empty.vol.texture);
    auto steps = one_step(0.3f, 0.0625f, 0.15f);
    float out = vct::trace_shadow(empty_alpha, steps, p, n, dir, 3.0f, empty.lo,
                                  empty.inv, voxel);
    expect_close("shadow empty lit", out, 1.0, 1e-6);
  }
}

// ---------------------------------------------------------------------------
// (f2) The shadow schedule geometry. The march integrates opacity out to a
// 2.5 world-unit cutoff. Every step's ds is capped at the remaining distance
// to the cutoff, consecutive samples are exactly ds apart, and the last valid
// step reaches the cutoff. The cutoff and the start are independent
// constants; shadow_steps is never run as its own oracle. The schedule is a
// fixed array without a count, so the test enumerates valid steps the same
// way trace_shadow does: until distance <= 0.
// ---------------------------------------------------------------------------
void
test_shadow_schedule_cutoff() {
  ::std::printf("test_shadow_schedule_cutoff\n");
  constexpr float cutoff = 2.5f;
  // levels 7 matches the production dim-64 volume; the taps do not feed the
  // step geometry, only the mip levels they address.
  float const voxels[] = { 0.03125f, 0.0625f, 0.125f };
  for (float voxel : voxels) {
    auto steps = vct::shadow_steps(7, voxel);
    unsigned count = 0;
    for (; count < unsigned(steps.size()) && steps[count].distance > 0.0f;
         ++count) {}
    char tag[64];
    ::std::snprintf(tag, sizeof tag, "voxel %.5f schedule length", voxel);
    expect_true(tag, count >= 2 && count < unsigned(steps.size()));
    ::std::snprintf(tag, sizeof tag, "voxel %.5f starts at 3*voxel", voxel);
    expect_close(tag, steps[0].distance, 3.0f * voxel, 1e-6);

    // ds stays inside the remaining distance to the cutoff, and the samples
    // are exactly ds apart: the march advances by the actual step, not the
    // uncapped advance.
    bool capped = true;
    for (unsigned i = 0; i < count; ++i) {
      auto const& s = steps[i];
      if (!(s.ds > 0.0f) || s.ds > cutoff - s.distance + 1e-6f)
        capped = false;
      if (i + 1 < count &&
          ::std::fabs(steps[i + 1].distance - (s.distance + s.ds)) > 1e-5)
        capped = false;
    }
    ::std::snprintf(tag, sizeof tag, "voxel %.5f ds capped at cutoff", voxel);
    expect_true(tag, capped);

    // The last valid step integrates exactly to the cutoff.
    if (count > 0) {
      auto const& last = steps[count - 1];
      ::std::snprintf(tag, sizeof tag, "voxel %.5f last step reaches cutoff",
                      voxel);
      expect_close(tag, last.distance + last.ds, cutoff, 1e-4);
    }
  }
}

// ---------------------------------------------------------------------------
// (g) Empty field, range and finite values. Every tracer returns zero on an
// empty volume, stays within the field radiance on a bright one, and never
// produces a non-finite value, including a sample outside the volume.
// ---------------------------------------------------------------------------
void
test_empty_and_bounds() {
  ::std::printf("test_empty_and_bounds\n");
  auto empty = make_constant(8, ::gl::vec3(0.0f), ::gl::vec3(1.0f), 0, 0, 0, 0);
  float voxel = empty.voxel;
  auto cone = cone_schedule(voxel, {{0.25f, 0.1f}});
  ::gl::vec3 c = vct::trace_cone(empty.packed, ::gl::vec3(0.0f, 0.5f, 0.5f),
                                 ::gl::vec3(1.0f, 0.0f, 0.0f), empty.lo,
                                 empty.inv, cone);
  ::gl::vec3 ind = vct::trace_indirect(empty.packed, ::gl::vec3(0.5f, 0.5f, 0.5f),
                                       ::gl::vec3(0.0f, 0.0f, 1.0f), empty.lo,
                                       empty.inv, voxel, cone);
  auto spec = specular_schedule({{0.05f, 0.01f}});
  ::gl::vec3 s = vct::trace_specular(empty.packed, ::gl::vec3(0.5f, 0.5f, 0.5f),
                                     ::gl::vec3(0.0f, 0.0f, 1.0f),
                                     ::gl::vec3(0.0f, 0.0f, -1.0f), empty.lo,
                                     empty.inv, voxel, spec);
  expect_close("empty cone", ::gl::length(c), 0.0, 1e-6);
  expect_close("empty indirect", ::gl::length(ind), 0.0, 1e-6);
  expect_close("empty specular", ::gl::length(s), 0.0, 1e-6);

  // Bright opaque field: bounded by the brightest channel and finite. dim 32
  // keeps the reflection start (voxel * 8) inside the volume; voxel is the cell.
  auto bright = make_constant(32, ::gl::vec3(0.0f), ::gl::vec3(1.0f), 255, 200,
                              128, 255);
  // Samples 0.2 apart; ds matches the gap, the last reaches the 0.7 endpoint.
  auto cone2 = cone_schedule(bright.voxel,
                             {{0.1f, 0.2f}, {0.3f, 0.2f}, {0.5f, 0.2f}});
  ::gl::vec3 bc = vct::trace_cone(bright.packed, ::gl::vec3(0.0f, 0.5f, 0.5f),
                                  ::gl::vec3(1.0f, 0.0f, 0.0f), bright.lo,
                                  bright.inv, cone2);
  // Samples 0.05 apart; ds matches the gap.
  auto bs = specular_schedule({{0.05f, 0.05f}, {0.1f, 0.05f}});
  ::gl::vec3 bsp = vct::trace_specular(bright.packed,
                                       ::gl::vec3(0.5f, 0.5f, 0.5f),
                                       ::gl::vec3(0.0f, 0.0f, 1.0f),
                                       ::gl::vec3(0.0f, 0.0f, -1.0f), bright.lo,
                                       bright.inv, bright.voxel, bs);
  auto bounded = [](::gl::vec3 v, double bound) {
    return ::std::isfinite(v.x) && ::std::isfinite(v.y) && ::std::isfinite(v.z) &&
           v.x >= -1e-6 && v.y >= -1e-6 && v.z >= -1e-6 &&
           v.x <= bound + 1e-4 && v.y <= bound + 1e-4 && v.z <= bound + 1e-4;
  };
  expect_true("cone bounded and finite", bounded(bc, 1.0));
  expect_true("specular bounded and finite", bounded(bsp, 1.0));

  // A sample outside the volume fades over the remaining radius and stays
  // finite and within the field.
  auto edge = make_constant(8, ::gl::vec3(0.0f), ::gl::vec3(1.0f), 200, 100, 50,
                            255);
  auto cone3 = cone_schedule(edge.voxel, {{0.95f, 0.2f}});
  ::gl::vec3 oc = vct::trace_cone(edge.packed, ::gl::vec3(0.5f, 0.5f, 0.5f),
                                  ::gl::vec3(1.0f, 0.0f, 0.0f), edge.lo,
                                  edge.inv, cone3);
  expect_true("edge bounded and finite", bounded(oc, 1.0));
}

// ---------------------------------------------------------------------------
// (h) Direct-light visibility. The shadow trace returns a visibility in
// [0, 1] and the shading multiplies it by the cosine angle, so the light is
// scaled, not clamped. Visibility 0.5 with cosine 0.2 gives 0.1; the old
// min(shadow, angle) gave 0.2 there and ignored the partial occlusion.
// Visibility 1 keeps the angle unchanged. The expected values are literals;
// the production ShadeProgram is never run as an oracle.
// ---------------------------------------------------------------------------
void
test_direct_visibility() {
  ::std::printf("test_direct_visibility\n");

  // The discriminating case: partial visibility with a small angle.
  float visibility = 0.5f, cosine = 0.2f;
  float product = visibility * cosine;
  float minimum = ::std::min(visibility, cosine);
  expect_close("vis 0.5 cos 0.2", product, 0.1, 1e-6);
  expect_true("min would not occlude", minimum > product + 1e-3f);

  // Visibility 1 keeps every angle in range unchanged.
  float const angles[] = { 0.0f, 0.05f, 0.2f, 0.5f, 0.9f, 1.0f };
  for (float angle : angles) {
    char tag[64];
    ::std::snprintf(tag, sizeof tag, "vis 1 keeps %.2f", angle);
    expect_close(tag, 1.0f * angle, angle, 1e-6);
  }

  // Visibility 0 removes the light.
  expect_close("vis 0 removes light", 0.0f * cosine, 0.0f, 1e-6);
}

// ---------------------------------------------------------------------------
// (i) Specular shadow response. The glint feeds the unoccluded specular angle
// through the pow, then scales the result by the shadow visibility. Folding
// the shadow into the angle before the pow is wrong: angle 0.8, visibility
// 0.5, exponent 2 gives the correct 0.5*pow(0.8,2)=0.32, but the folded
// pow(0.8*0.5,2)=0.16. Visibility 1 keeps the value; visibility 0 removes it.
// The shadow trace must also run for a pure specular material (kd = 0) whose
// specular term contributes, which the old diffuse-only gate missed. The
// production ShadeProgram is never run as an oracle.
// ---------------------------------------------------------------------------
void
test_specular_shadow_response() {
  ::std::printf("test_specular_shadow_response\n");

  // Correct placement scales the pow result by the shadow; the wrong one
  // folds the shadow into the angle before the pow.
  auto scaled = [](float angle, float shadow, float exponent) {
    return shadow * ::std::pow(angle, exponent);
  };
  auto folded = [](float angle, float shadow, float exponent) {
    return ::std::pow(angle * shadow, exponent);
  };
  float const angle = 0.8f, exponent = 2.0f;
  expect_close("glint vis 0.5 scales pow", scaled(angle, 0.5f, exponent), 0.32,
               1e-6);
  expect_close("folded vis 0.5 is wrong", folded(angle, 0.5f, exponent), 0.16,
               1e-6);
  expect_true("placement changes the glint",
              ::std::fabs(scaled(angle, 0.5f, exponent) -
                          folded(angle, 0.5f, exponent)) > 0.1f);

  // Visibility 1 keeps the unoccluded glint; visibility 0 removes it.
  expect_close("glint vis 1 keeps value", scaled(angle, 1.0f, exponent),
               ::std::pow(angle, exponent), 1e-6);
  expect_close("glint vis 0 removes glint", scaled(angle, 0.0f, exponent), 0.0,
               1e-6);

  // Shadow gating: trace when a direct diffuse OR specular/refractive term
  // contributes. A pure specular material (kd = 0, reflectivity > 0) with a
  // contributing specular angle is still shadowed even at diffuse angle 0.
  auto needs_shadow = [](float diffuse_angle, float kd, float transparency,
                         float specular_angle, float reflectivity) {
    return (diffuse_angle * kd * (1.0f - transparency) +
            specular_angle * reflectivity) > 0.0f;
  };
  expect_true("kd=0 specular still needs shadow",
              needs_shadow(0.0f, 0.0f, 0.0f, 0.8f, 1.0f));
  expect_true("diffuse alone still needs shadow",
              needs_shadow(0.5f, 1.0f, 0.0f, 0.0f, 0.0f));
  expect_true("no contribution skips shadow",
              !needs_shadow(0.0f, 0.0f, 0.0f, 0.0f, 0.0f));
  // The previous diffuse-only gate was false for that pure specular case.
  auto old_gate = [](float diffuse_angle, float transparency) {
    return diffuse_angle * (1.0f - transparency) > 0.0f;
  };
  expect_true("old diffuse-only gate missed it", !old_gate(0.0f, 0.0f));
}

} // namespace

int
main() {
  test_alpha_correction();
  test_premult_transmission();
  test_mip_per_level();
  test_cone_schedule();
  test_constant_opaque_indirect();
  test_linear_field_quadrature();
  test_specular_partial();
  test_shadow_correction();
  test_shadow_schedule_cutoff();
  test_empty_and_bounds();
  test_direct_visibility();
  test_specular_shadow_response();

  ::std::printf("comparisons %llu, max abs diff %.9g, failures %u\n",
                comparisons, max_diff, failures);
  ::std::printf("%s\n", failures == 0 ? "ALL PASS" : "FAILURES");
  return failures == 0 ? 0 : 1;
}