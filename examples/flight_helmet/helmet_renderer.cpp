#include "helmet_renderer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <softgl/softgl.hpp>

#include "ibl.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace {
  constexpr size_t TRIANGLES_PER_TASK = 256;
  constexpr size_t MATERIAL_COUNT = 6;

  // Filament defaults for the helmet sample.
  constexpr float EXPOSURE = 1.0f / (1.2f * 32000.0f);   // f/16, 1/125s, ISO 100
  constexpr float IBL_INTENSITY = 20000.0f;
  constexpr float SUN_ANGULAR_RADIUS = 1.9f * 3.14159265358979f / 180.0f;
  constexpr float SUN_HALO_SIZE = 10.0f;
  constexpr float SUN_HALO_FALLOFF = 80.0f;

  constexpr int BLOOM_LEVELS = 6;
  constexpr int BLOOM_BASE = 384;
  constexpr float BLOOM_STRENGTH = 0.2f;
  constexpr float BLOOM_HIGHLIGHT = 1000.0f;

  constexpr int SHADOW_SIZE = 1024;
}

namespace {

template<typename T>
class Task {
public:
  TASK_SHADER(Task, T);

  UNIFORM(mvp, mat4);
  ATTRIBUTE(bounds_min, vec3);
  ATTRIBUTE(bounds_max, vec3);

  void
  main() {
    unsigned inside = 0;
    for (int i=0; i<8; ++i) {
      vec3 corner(i & 1 ? bounds_max.x : bounds_min.x,
                  i & 2 ? bounds_max.y : bounds_min.y,
                  i & 4 ? bounds_max.z : bounds_min.z);
      auto c = mvp * vec4(corner, T(1.0));
      inside |= unsigned(c.x >= -c.w) << 0;
      inside |= unsigned(c.x <=  c.w) << 1;
      inside |= unsigned(c.y >= -c.w) << 2;
      inside |= unsigned(c.y <=  c.w) << 3;
      inside |= unsigned(c.z >= -c.w) << 4;
      inside |= unsigned(c.z <=  c.w) << 5;
    }
    gl_TaskCount = inside == 0x3F;
  }
};

template<typename T>
class Mesh {
public:
  MESH_SHADER(Mesh, T);
  static constexpr size_t gl_MaxVertices = 3;

  UNIFORM(mvp, mat4);
  ATTRIBUTE_IN(position, vec3);
  ATTRIBUTE_IN(normal, vec3);
  ATTRIBUTE_IN(texcoord, vec2);
  ATTRIBUTE_IN(tangent, vec4);
  VARYING_OUT(vPosition, vec3);
  VARYING_OUT(vNormal, vec3);
  VARYING_OUT(vTangent, vec4);
  VARYING_OUT(vTexcoord, vec2);

  void
  main() {
    vec4 c0 = mvp * vec4(position[0], 1.0);
    vec4 c1 = mvp * vec4(position[1], 1.0);
    vec4 c2 = mvp * vec4(position[2], 1.0);
    if (::gl::area2<T>(vec2(c0), vec2(c1), vec2(c2)) <= 0) {
      gl_VertexCount = 0;
      return;
    }
    for (size_t i=0; i<3; ++i) {
      gl_Position[i] = i == 0 ? c0 : i == 1 ? c1 : c2;
      vPosition[i] = position[i];
      vNormal[i] = normal[i];
      vTangent[i] = tangent[i];
      vTexcoord[i] = texcoord[i];
    }
    gl_VertexCount = 3;
  }
};

namespace {
  using namespace ::gl::lane;

  inline f
  sqr(f x) { return x * x; }

  inline f
  pow5(f x) {
    f x2 = sqr(x);
    return x2 * x2 * x;
  }

  inline vec3
  cross3(vec3 const& a, vec3 const& b) {
    return vec3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x);
  }

  inline vec3
  tex3(::gl::lane::vec4 const& c) {
    return vec3(c.x, c.y, c.z);
  }

  inline f
  max3(vec3 const& c) { return max(max(c.x, c.y), c.z); }

  inline f
  min3(vec3 const& c) { return min(min(c.x, c.y), c.z); }

  inline vec3
  vselect(f m, vec3 const& a, vec3 const& b) {
    return ::gl::lane::select(m, a, b);
  }

  inline vec3
  mix3(vec3 const& a, vec3 const& b, f t) { return a + (b - a) * t; }

  inline vec3
  clamp3(vec3 const& c, f lo, f hi) {
    return vec3(clamp(c.x, lo, hi), clamp(c.y, lo, hi), clamp(c.z, lo, hi));
  }

  // Filament's gtaoMultiBounce.
  inline vec3
  gtao_multibounce(f v, vec3 const& albedo) {
    vec3 a = albedo * f(2.0404f) - vec3(f(0.3324f), f(0.3324f), f(0.3324f));
    vec3 b = vec3(f(0.6417f), f(0.6417f), f(0.6417f)) - albedo * f(4.7951f);
    vec3 c = albedo * f(2.7552f) + vec3(f(0.6903f), f(0.6903f), f(0.6903f));
    vec3 r = ((a * v + b) * v + c) * v;
    return vec3(max(r.x, v), max(r.y, v), max(r.z, v));
  }

  // -------------------------------------------------------------------------
  // colour spaces and Filament's ACES_LEGACY tone mapper
  // -------------------------------------------------------------------------

  inline vec3
  srgb_to_rec2020(vec3 const& c) {
    return vec3(
      0.6275074181f*c.x + 0.3292777095f*c.y + 0.04330387124f*c.z,
      0.06910773697f*c.x + 0.9195044313f*c.y + 0.01135908159f*c.z,
      0.0163964798f*c.x + 0.08802434089f*c.y + 0.8955135244f*c.z);
  }

  inline vec3
  rec2020_to_srgb(vec3 const& c) {
    return vec3(
      1.660213353f*c.x - 0.5875643107f*c.y - 0.07282758224f*c.z,
      -0.1245520386f*c.x + 1.132946193f*c.y - 0.008348329956f*c.z,
      -0.01815502653f*c.x - 0.1006047909f*c.y + 1.118831672f*c.z);
  }

  inline vec3
  rec2020_to_ap0(vec3 const& c) {
    return vec3(
      0.6686802771f*c.x + 0.1518176783f*c.y + 0.177163265f*c.z,
      0.04490008429f*c.x + 0.8621602747f*c.y + 0.1019073138f*c.z,
      0.0f*c.x + 0.02782751702f*c.y + 1.051547103f*c.z);
  }

  inline vec3
  ap0_to_ap1(vec3 const& c) {
    return vec3(
      1.4514393161f*c.x - 0.2365107469f*c.y - 0.2149285693f*c.z,
      -0.0765537734f*c.x + 1.1762296998f*c.y - 0.0996759264f*c.z,
      0.0083161484f*c.x - 0.0060324498f*c.y + 0.9977163014f*c.z);
  }

  inline vec3
  ap1_to_ap0(vec3 const& c) {
    return vec3(
      0.6954522414f*c.x + 0.1406786965f*c.y + 0.1638690622f*c.z,
      0.0447945634f*c.x + 0.8596711185f*c.y + 0.0955343182f*c.z,
      -0.0055258826f*c.x + 0.0040252103f*c.y + 1.0015006723f*c.z);
  }

  inline vec3
  ap1_to_xyz(vec3 const& c) {
    return vec3(
      0.6624541811f*c.x + 0.1340042065f*c.y + 0.1561876870f*c.z,
      0.2722287168f*c.x + 0.6740817658f*c.y + 0.0536895174f*c.z,
      -0.0055746495f*c.x + 0.0040607335f*c.y + 1.0103391003f*c.z);
  }

  inline vec3
  xyz_to_ap1(vec3 const& c) {
    return vec3(
      1.6410233797f*c.x - 0.3248032942f*c.y - 0.2364246952f*c.z,
      -0.6636628587f*c.x + 1.6153315917f*c.y + 0.0167563477f*c.z,
      0.0117218943f*c.x - 0.0082844420f*c.y + 0.9883948585f*c.z);
  }

  inline vec3
  ap1_to_rec2020(vec3 const& c) {
    return vec3(
      1.041798799f*c.x - 0.0107416297f*c.y - 0.006961940224f*c.z,
      -0.00168308801f*c.x + 1.00035025f*c.y - 0.001408182339f*c.z,
      -0.00521045607f*c.x - 0.02264482755f*c.y + 0.9524441128f*c.z);
  }

  inline f
  rgb_2_saturation(vec3 const& c) {
    f mi = min3(c), ma = max3(c);
    return (max(ma, f(1e-5f)) - max(mi, f(1e-5f))) / max(ma, f(1e-2f));
  }

  inline f
  rgb_2_yc(vec3 const& c) {
    f r = c.x, g = c.y, b = c.z;
    f chroma = sqrt(b*(b - g) + g*(g - r) + r*(r - b));
    return (b + g + r + f(1.75f) * chroma) * f(1.0f / 3.0f);
  }

  inline f
  sigmoid_shaper(f x) {
    f t = max(f(1.0f) - absf(x * f(0.5f)), f(0.0f));
    f y = f(1.0f) + signf(x) * (f(1.0f) - t * t);
    return y * f(0.5f);
  }

  inline f
  glow_fwd(f yc, f gain, f mid) {
    f lo = gain;
    f midv = gain * (mid / max(yc, f(1e-10f)) - f(0.5f));
    f r = select(lef(yc, mid * f(2.0f / 3.0f)), lo, midv);
    return select(gtf(yc, mid * f(2.0f)), f(0.0f), r);
  }

  inline f
  rgb_2_hue(vec3 const& c) {
    f r = c.x, g = c.y, b = c.z;
    f hue = atan2f(sqrt(f(3.0f)) * (g - b), f(2.0f) * r - g - b) * f(57.29577951308232f);
    return select(ltf(hue, f(0.0f)), hue + f(360.0f), hue);
  }

  inline f
  center_hue(f hue) {
    return select(gtf(hue, f(180.0f)), hue - f(360.0f), hue);
  }

  inline vec3
  dark_surround_to_dim_surround(vec3 const& v) {
    vec3 xyz = ap1_to_xyz(v);
    f sum = max(xyz.x + xyz.y + xyz.z, f(1e-5f));
    f x = xyz.x / sum;
    f y = xyz.y / sum;
    f Y = clamp(xyz.y, f(0.0f), f(65504.0f));
    Y = powf(Y, f(0.9811f));
    f a = Y / max(y, f(1e-5f));
    vec3 o(x * a, Y, (f(1.0f) - x - y) * a);
    return xyz_to_ap1(o);
  }

  inline vec3
  aces_legacy(vec3 const& color) {
    vec3 ap0 = rec2020_to_ap0(color);

    f saturation = rgb_2_saturation(ap0);
    f ycIn = rgb_2_yc(ap0);
    f s = sigmoid_shaper((saturation - f(0.4f)) / f(0.2f));
    f addedGlow = f(1.0f) + glow_fwd(ycIn, f(0.05f) * s, f(0.08f));
    ap0 = ap0 * addedGlow;

    f hue = rgb_2_hue(ap0);
    f centered = center_hue(hue);
    f hueWeight = smoothstepf(f(1.0f) - absf(f(2.0f) * centered / f(135.0f)));
    hueWeight = hueWeight * hueWeight;

    f redMod = hueWeight * saturation * (f(0.03f) - ap0.x) * f(0.18f);
    ap0 = vec3(ap0.x + redMod, ap0.y, ap0.z);

    vec3 ap1 = clamp3(ap0_to_ap1(ap0), f(0.0f), f(65504.0f));
    f lum = dot(ap1, vec3(f(0.272229f), f(0.674082f), f(0.0536895f)));
    ap1 = mix3(vec3(lum, lum, lum), ap1, f(0.96f));
    ap1 = ap1 * f(1.0f / 0.6f);

    vec3 rgbPost(
      (ap1.x * (f(2.785085f) * ap1.x + f(0.107772f))) /
        (ap1.x * (f(2.936045f) * ap1.x + f(0.887122f)) + f(0.806889f)),
      (ap1.y * (f(2.785085f) * ap1.y + f(0.107772f))) /
        (ap1.y * (f(2.936045f) * ap1.y + f(0.887122f)) + f(0.806889f)),
      (ap1.z * (f(2.785085f) * ap1.z + f(0.107772f))) /
        (ap1.z * (f(2.936045f) * ap1.z + f(0.887122f)) + f(0.806889f)));

    vec3 linearCV = dark_surround_to_dim_surround(rgbPost);
    f lum2 = dot(linearCV, vec3(f(0.272229f), f(0.674082f), f(0.0536895f)));
    linearCV = mix3(vec3(lum2, lum2, lum2), linearCV, f(0.93f));
    return ap1_to_rec2020(linearCV);
  }

  inline vec3
  oetf_srgb(vec3 const& c) {
    vec3 lo = c * f(12.92f);
    vec3 hi = vec3(powf(c.x, f(1.0f / 2.4f)),
                   powf(c.y, f(1.0f / 2.4f)),
                   powf(c.z, f(1.0f / 2.4f))) * f(1.055f)
            - vec3(f(0.055f), f(0.055f), f(0.055f));
    return vec3(select(lef(c.x, f(0.0031308f)), lo.x, hi.x),
                select(lef(c.y, f(0.0031308f)), lo.y, hi.y),
                select(lef(c.z, f(0.0031308f)), lo.z, hi.z));
  }
}

template<typename T>
class ShadowMesh {
public:
  MESH_SHADER(ShadowMesh, T);
  static constexpr size_t gl_MaxVertices = 3;

  UNIFORM(mvp, mat4);
  ATTRIBUTE_IN(position, vec3);
  VARYING_OUT(vDepth, float);

  void
  main() {
    vec4 c0 = mvp * vec4(position[0], 1.0);
    vec4 c1 = mvp * vec4(position[1], 1.0);
    vec4 c2 = mvp * vec4(position[2], 1.0);
    if (::gl::area2<T>(vec2(c0), vec2(c1), vec2(c2)) <= 0) {
      gl_VertexCount = 0;
      return;
    }
    gl_Position[0] = c0;
    gl_Position[1] = c1;
    gl_Position[2] = c2;
    vDepth[0] = c0.w;
    vDepth[1] = c1.w;
    vDepth[2] = c2.w;
    gl_VertexCount = 3;
  }
};

template<typename T>
class ShadowFragment {
public:
  FRAGMENT_SHADER(ShadowFragment, T);

  VARYING(vDepth, f);

  void
  main() {
    gl_FragColor = vec4(vDepth, vDepth, vDepth, f(1.0f));
  }
};

template<typename T>
class Fragment {
public:
  FRAGMENT_SHADER(Fragment, T);

  UNIFORM(baseColor, ::gl::Texture2D);
  UNIFORM(normalMap, ::gl::Texture2D);
  UNIFORM(ormMap, ::gl::Texture2D);
  UNIFORM(cameraPos, vec3);
  UNIFORM(sunDir, vec3);
  UNIFORM(sunColor, vec3);
  UNIFORM(sunIntensity, f);
  UNIFORM(sunArea, vec4);
  UNIFORM(iblLuminance, f);
  UNIFORM(sh, ::gl::SH9);
  UNIFORM(env, ::gl::EnvMap);
  UNIFORM(dfg, ::gl::DfgLut);
  UNIFORM(shadowMap, ::gl::ShadowMap);
  VARYING(vPosition, vec3);
  VARYING(vNormal, vec3);
  VARYING(vTangent, vec4);
  VARYING(vTexcoord, vec2);

  void
  main() {
    vec4 bc = ::gl::texture(baseColor, vTexcoord);
    vec4 nm = ::gl::texture(normalMap, vTexcoord);
    vec4 orm = ::gl::texture(ormMap, vTexcoord);

    // Filament: n and t are unnormalized interpolated values.
    vec3 n = vNormal;
    vec3 t = vec3(vTangent.x, vTangent.y, vTangent.z);
    vec3 b = cross3(n, t) * signf(vTangent.w);
    vec3 nmTS = vec3(nm.x * f(2.0f) - f(1.0f),
                     nm.y * f(2.0f) - f(1.0f),
                     nm.z);
    vec3 N = normalize(t * nmTS.x + b * nmTS.y + n * nmTS.z);

    vec3 V = normalize(cameraPos - vPosition);
    f NoVraw = dot(N, V);
    vec3 reflected = N * NoVraw * f(2.0f) - V;
    f NoV = max(NoVraw, f(1e-4f));

    vec3 base(bc.x, bc.y, bc.z);
    vec3 one(f(1.0f), f(1.0f), f(1.0f));
    f pr = clamp(orm.y, f(0.045f), f(1.0f));
    f metallic = orm.z;
    f roughness = pr * pr;
    f ao = orm.x;

    vec3 diffuseColor = base * (one - metallic);
    vec3 f0 = base * metallic + vec3(f(0.04f), f(0.04f), f(0.04f)) * (one - metallic);

    // ---- sun (directional light with area-light specular) ----------------
    f LoR = dot(sunDir, reflected);
    vec3 shalf = reflected - sunDir * LoR;
    vec3 Larea = normalize(sunDir * sunArea.x + normalize(shalf) * sunArea.y);
    vec3 L = vselect(ltf(LoR, sunArea.x) * gtf(sunArea.w, f(-1.0f)), Larea, reflected);

    f NoL = clamp(dot(N, L), f(0.0f), f(1.0f));
    f aperture = f(1.0f) / sqrt(f(1.0f) - min(ao, f(0.9999f)));
    f micro = clamp(NoL * aperture, f(0.0f), f(1.0f));
    f visibility = micro * micro;
    f vis_dbg = ::gl::shadow_visibility(shadowMap, vPosition, N);
    visibility = visibility * vis_dbg;
    vec3 H = normalize(V + L);
    f NoH = clamp(dot(N, H), f(0.0f), f(1.0f));
    f LoH = clamp(dot(L, H), f(0.0f), f(1.0f));

    f oneMinusNoH2 = f(1.0f) - NoH * NoH;
    f ah = NoH * roughness;
    f dk = min(roughness / (oneMinusNoH2 + ah * ah), f(453.5f));
    f D = dk * (dk * f(0.3183098861837907f));

    f a2 = roughness * roughness;
    f lambdaV = NoL * sqrt((NoV - a2 * NoV) * NoV + a2);
    f lambdaL = NoV * sqrt((NoL - a2 * NoL) * NoL + a2);
    f Vis = f(0.5f) / max(lambdaV + lambdaL, f(7.7e-6f));

    f f90s = clamp((f0.x + f0.y + f0.z) * f(16.5f), f(0.0f), f(1.0f));
    vec3 f90v(f90s, f90s, f90s);
    vec3 F = f0 + (f90v - f0) * pow5(f(1.0f) - LoH);

    vec2 dfgv = ::gl::sample_dfg(dfg, NoV, pr);
    vec3 energyCompensation = one + f0 * (f(1.0f) / dfgv.y - f(1.0f));
    vec3 Fr = F * (D * Vis) * energyCompensation;
    vec3 Fd = diffuseColor * f(0.3183098861837907f);
    vec3 direct = (Fd + Fr) * sunColor * (NoL * visibility * sunIntensity);

    // ---- image based lighting --------------------------------------------
    vec3 dfgx(dfgv.x, dfgv.x, dfgv.x);
    vec3 dfgy(dfgv.y, dfgv.y, dfgv.y);
    vec3 E = dfgx + (dfgy - dfgx) * f0;

    f pr4 = pr * pr * pr * pr;
    vec3 rdir = mix3(reflected, N, pr4);
    f lod = f(4.0f) * pr * (f(2.0f) - pr);
    vec3 prefiltered = ::gl::sample_env(env, rdir, lod);
    vec3 specularIBL = E * prefiltered * energyCompensation;

    f specAO = clamp(powf(NoV + ao, exp2f(f(-16.0f) * roughness - f(1.0f)))
                     - f(1.0f) + ao, f(0.0f), f(1.0f));
    vec3 diffuseIBL = diffuseColor * ::gl::sh_irradiance(sh, N) * (one - E);
    diffuseIBL = diffuseIBL * gtao_multibounce(ao, diffuseColor);
    specularIBL = specularIBL * gtao_multibounce(specAO, f0);
    specularIBL = specularIBL * iblLuminance;
    diffuseIBL = diffuseIBL * iblLuminance;

    vec3 color = direct + specularIBL + diffuseIBL;
    gl_FragColor = vec4(color, f(1.0f));
  }
};

template<typename T>
class SkyTask {
public:
  TASK_SHADER(SkyTask, T);

  void
  main() {
    gl_TaskCount = 1;
  }
};

template<typename T>
class SkyMesh {
public:
  MESH_SHADER(SkyMesh, T);
  static constexpr size_t gl_MaxVertices = 3;

  VARYING_OUT(vUv, vec2);

  void
  main() {
    vec4 corner[3] = {
      vec4(T(-1), T(-1), T(0), T(1)),
      vec4(T(3),  T(-1), T(0), T(1)),
      vec4(T(-1), T(3),  T(0), T(1))
    };

    for (size_t i=0; i<3; ++i) {
      vec2 q = corner[i];
      vUv[i] = q * T(0.5) + T(0.5);
      gl_Position[i] = corner[i];
    }
    gl_VertexCount = 3;
  }
};

template<typename T>
class SkyFragment {
public:
  FRAGMENT_SHADER(SkyFragment, T);

  UNIFORM(cameraRight, vec3);
  UNIFORM(cameraUp, vec3);
  UNIFORM(cameraForward, vec3);
  UNIFORM(env, ::gl::EnvMap);
  UNIFORM(iblLuminance, f);
  VARYING(vUv, vec2);

  void
  main() {
    vec2 q = vUv * f(2.0f) - f(1.0f);
    vec3 d = normalize(cameraForward
                     + cameraRight * (q.x * f(0.26794919f))
                     + cameraUp * (q.y * f(0.26794919f)));
    vec3 c = ::gl::sample_env_base(env, d);
    gl_FragColor = vec4(c * iblLuminance, f(1.0f));
  }
};

template<typename T>
class PostTask {
public:
  TASK_SHADER(PostTask, T);

  void
  main() {
    gl_TaskCount = 1;
  }
};

template<typename T>
class PostMesh {
public:
  MESH_SHADER(PostMesh, T);
  static constexpr size_t gl_MaxVertices = 3;

  VARYING_OUT(vUv, vec2);

  void
  main() {
    vec2 corner[3] = {vec2(T(-1), T(-1)), vec2(T(3), T(-1)), vec2(T(-1), T(3))};
    for (size_t i=0; i<3; ++i) {
      gl_Position[i] = vec4(corner[i], T(1), T(1));
      vUv[i] = corner[i] * T(0.5) + T(0.5);
    }
    gl_VertexCount = 3;
  }
};

// Filament bloomDownsample2x: Castano 3x3 gaussian, threshold and fireflies.
template<typename T>
class Downsample2xFragment {
public:
  FRAGMENT_SHADER(Downsample2xFragment, T);

  UNIFORM(source, ::gl::Texture2D);
  UNIFORM(texelSize, vec2);
  UNIFORM(threshold, f);
  UNIFORM(fireflies, f);
  UNIFORM(invHighlight, f);
  VARYING(vUv, vec2);

  void
  main() {
    vec2 invSize = texelSize;
    vec2 size(f(1.0f) / invSize.x, f(1.0f) / invSize.y);

    vec2 uv = vUv * size + f(0.5f);
    vec2 uvf(floorf(uv.x), floorf(uv.y));
    vec2 base = (uvf - f(0.5f)) * invSize;
    vec2 st = uv - uvf;
    vec2 uw = vec2(f(3.0f) - f(2.0f) * st.x, f(1.0f) + f(2.0f) * st.x);
    vec2 vw = vec2(f(3.0f) - f(2.0f) * st.y, f(1.0f) + f(2.0f) * st.y);
    vec2 u = vec2((f(2.0f) - st.x) / uw.x - f(1.0f), st.x / uw.y + f(1.0f)) * invSize.x;
    vec2 v = vec2((f(2.0f) - st.y) / vw.x - f(1.0f), st.y / vw.y + f(1.0f)) * invSize.y;

    vec3 c0 = tex3(::gl::lane::texture_gl(source, base + vec2(u.x, v.x)));
    vec3 c1 = tex3(::gl::lane::texture_gl(source, base + vec2(u.y, v.x)));
    vec3 c2 = tex3(::gl::lane::texture_gl(source, base + vec2(u.x, v.y)));
    vec3 c3 = tex3(::gl::lane::texture_gl(source, base + vec2(u.y, v.y)));

    f w0 = uw.x * vw.x * f(1.0f / 16.0f);
    f w1 = uw.y * vw.x * f(1.0f / 16.0f);
    f w2 = uw.x * vw.y * f(1.0f / 16.0f);
    f w3 = uw.y * vw.y * f(1.0f / 16.0f);

    f ff = gtf(fireflies, f(0.0f));
    w0 = w0 / select(ff, f(1.0f) + max3(c0), f(1.0f));
    w1 = w1 / select(ff, f(1.0f) + max3(c1), f(1.0f));
    w2 = w2 / select(ff, f(1.0f) + max3(c2), f(1.0f));
    w3 = w3 / select(ff, f(1.0f) + max3(c3), f(1.0f));
    f wsum = f(1.0f) / (w0 + w1 + w2 + w3);
    w0 = w0 * wsum;
    w1 = w1 * wsum;
    w2 = w2 * wsum;
    w3 = w3 * wsum;

    vec3 c = c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3;

    f use = gtf(threshold, f(0.0f));
    vec3 t = vec3(max(c.x - f(1.0f), f(0.0f)),
                  max(c.y - f(1.0f), f(0.0f)),
                  max(c.z - f(1.0f), f(0.0f)));
    f fm = max3(t);
    t = t * (f(1.0f) / (f(1.0f) + fm * invHighlight));
    c = vselect(use, t, c);

    gl_FragColor = vec4(c, f(1.0f));
  }
};

// Filament bloomDownsample9: 6x6 kernel in 9 bilinear taps.
template<typename T>
class Downsample9Fragment {
public:
  FRAGMENT_SHADER(Downsample9Fragment, T);

  UNIFORM(source, ::gl::Texture2D);
  UNIFORM(texelSize, vec2);
  VARYING(vUv, vec2);

  void
  main() {
    f o = f(1.5f + 0.261629f);
    f wa = f(7.46602f / 32.0f);
    f wb = f(1.0f) - wa * f(2.0f);
    f wab = wa * wb;
    f waa = wa * wa;
    f wbb = wb * wb;

    vec2 ts = texelSize * o;

    vec3 c = tex3(::gl::lane::texture_gl(source, vUv));
    vec3 l = tex3(::gl::lane::texture_gl(source, vUv + vec2(-ts.x, f(0.0f))));
    vec3 r = tex3(::gl::lane::texture_gl(source, vUv + vec2( ts.x, f(0.0f))));
    vec3 b = tex3(::gl::lane::texture_gl(source, vUv + vec2(f(0.0f), -ts.y)));
    vec3 t = tex3(::gl::lane::texture_gl(source, vUv + vec2(f(0.0f),  ts.y)));
    vec3 lb = tex3(::gl::lane::texture_gl(source, vUv + vec2(-ts.x, -ts.y)));
    vec3 rb = tex3(::gl::lane::texture_gl(source, vUv + vec2( ts.x, -ts.y)));
    vec3 lt = tex3(::gl::lane::texture_gl(source, vUv + vec2(-ts.x,  ts.y)));
    vec3 rt = tex3(::gl::lane::texture_gl(source, vUv + vec2( ts.x,  ts.y)));

    vec3 out = c * wbb
             + (l + r + b + t) * wab
             + (lb + rb + lt + rt) * waa;
    gl_FragColor = vec4(out, f(1.0f));
  }
};

// Filament bloomUpsample (LOW quality): 4-tap box, one/one into the finer level.
template<typename T>
class UpsampleFragment {
public:
  FRAGMENT_SHADER(UpsampleFragment, T);

  UNIFORM(source, ::gl::Texture2D);
  UNIFORM(base, ::gl::Texture2D);
  UNIFORM(resolution, vec4);
  VARYING(vUv, vec2);

  void
  main() {
    f hx = resolution.z * f(0.5f);
    f hy = resolution.w * f(0.5f);

    vec3 c = tex3(::gl::lane::texture_gl_nearest(base, vUv));
    c = c + tex3(::gl::lane::texture_gl(source, vUv + vec2(-hx, -hy))) * f(0.25f);
    c = c + tex3(::gl::lane::texture_gl(source, vUv + vec2( hx, -hy))) * f(0.25f);
    c = c + tex3(::gl::lane::texture_gl(source, vUv + vec2( hx,  hy))) * f(0.25f);
    c = c + tex3(::gl::lane::texture_gl(source, vUv + vec2(-hx,  hy))) * f(0.25f);
    gl_FragColor = vec4(c, f(1.0f));
  }
};

template<typename T>
class CompositeFragment {
public:
  FRAGMENT_SHADER(CompositeFragment, T);

  UNIFORM(source, ::gl::Texture2D);
  UNIFORM(bloom, ::gl::Texture2D);
  UNIFORM(bloomStrength, f);
  UNIFORM(vignetteParams, vec4);
  VARYING(vUv, vec2);

  void
  main() {
    vec3 c = tex3(::gl::lane::texture_gl(source, vUv));
    vec3 bl = tex3(::gl::lane::texture_gl(bloom, vUv));
    c = bl * bloomStrength + c;

    // Filament inline_vignette.fs
    vec2 d = vec2(absf(vUv.x - f(0.5f)), absf(vUv.y - f(0.5f))) * vignetteParams.x;
    d.x = d.x * vignetteParams.z;
    f amount = powf(clamp(f(1.0f) - dot(d, d), f(0.0f), f(1.0f)),
                    vignetteParams.w * f(5.0f));
    c = c * amount;
    // Filament colour grading chain for ACES_LEGACY.
    c = srgb_to_rec2020(c);
    c = aces_legacy(c);
    c = rec2020_to_srgb(c);
    c = clamp3(c, f(0.0f), f(1.0f));
    c = oetf_srgb(c);

    gl_FragColor = vec4(c, f(1.0f));
  }
};

using T = float;
using vec3 = ::gl::vec<3,T>;
  using vec2 = ::gl::vec<2,T>;
  using vec4 = ::gl::vec<4,T>;
  using mat4 = ::gl::mat<4,4,T>;
  using ShadowProgram = ::gl::RenderProgram<T, Task, ShadowMesh, ShadowFragment>;
  using Program = ::gl::RenderProgram<T, Task, Mesh, Fragment>;
  using SkyProgram = ::gl::RenderProgram<T, SkyTask, SkyMesh, SkyFragment>;
  using Down2Program = ::gl::RenderProgram<T, PostTask, PostMesh, Downsample2xFragment>;
  using Down9Program = ::gl::RenderProgram<T, PostTask, PostMesh, Downsample9Fragment>;
  using UpProgram = ::gl::RenderProgram<T, PostTask, PostMesh, UpsampleFragment>;
  using CompositeProgram = ::gl::RenderProgram<T, PostTask, PostMesh, CompositeFragment>;

  struct TextureSet {
    ::gl::Texture2D base, normal, orm;
    std::vector<unsigned char> data[3];
    std::vector<unsigned char> mip[3];
  };

  struct MaterialRange {
    size_t begin;
    size_t count;
    size_t tasks;
  };
} // namespace

namespace helmet {

struct Renderer::Impl {
    using vec2 = ::gl::vec<2,float>;
    using vec3 = ::gl::vec<3,float>;
    using vec4 = ::gl::vec<4,float>;

    std::string asset_dir;
    size_t width, height;
    std::vector<vec3> position, normal;
    std::vector<vec4> tangent;
    std::vector<vec2> texcoord;
    std::vector<std::vector<vec3>> bounds_min, bounds_max;
    std::vector<MaterialRange> ranges;
    // Pipelines own their programs and stay at stable addresses: the
    // command buffer records pointers to them. Descriptor sets hold the
    // binding addresses of the stable members below; both are filled once
    // in the constructor and never resized afterwards.
    std::vector<std::unique_ptr< ::gl::GraphicsPipeline<Program>>> pipelines;
    std::vector<std::unique_ptr< ::gl::GraphicsPipeline<ShadowProgram>>> shadow_pipelines;
    std::vector< ::gl::DescriptorSet<Program>> descriptors;
    std::vector< ::gl::DescriptorSet<ShadowProgram>> shadow_descriptors;
    std::unique_ptr< ::gl::GraphicsPipeline<SkyProgram>> sky_pipeline;
    std::unique_ptr< ::gl::GraphicsPipeline<Down2Program>> down2_pipeline;
    std::unique_ptr< ::gl::GraphicsPipeline<Down9Program>> down9_pipeline;
    std::unique_ptr< ::gl::GraphicsPipeline<UpProgram>> upsample_pipeline;
    std::unique_ptr< ::gl::GraphicsPipeline<CompositeProgram>> composite_pipeline;
    ::gl::DescriptorSet<SkyProgram> sky_descriptors;
    ::gl::DescriptorSet<Down2Program> down2_descriptors;
    std::vector< ::gl::DescriptorSet<Down9Program>> down9_descriptors;
    std::vector< ::gl::DescriptorSet<UpProgram>> upsample_descriptors;
    ::gl::DescriptorSet<CompositeProgram> composite_descriptors;
    mat4 mvp;
    ::gl::lane::vec3 cameraPos;
    ::gl::lane::vec3 cameraRight, cameraUp, cameraForward;
    ::gl::lane::vec3 sunDir, sunColor;
    ::gl::lane::f sunIntensity;
    ::gl::lane::vec4 sunArea;
    ::gl::lane::f iblLuminance;
    ::gl::EnvMap env, skybox;
    ::gl::SH9 sh;
    ::gl::DfgLut dfg;
    ::gl::ShadowMap shadow;
    ::std::vector<float> shadow_pixels;
    ::std::vector<float> shadow_depth;
    mat4 lightVP;
    TextureSet textures[MATERIAL_COUNT];
    vec3 center, eye, up;
    T radius;
    mutable std::mutex mutex;
    float azimuth = 0.0f;
    float last_x = 0.0f;

    void drag(float x) {
      std::lock_guard<std::mutex> lock(mutex);
      azimuth += (x - last_x) * 0.01f;
      last_x = x;
    }

    void start_drag(float x) {
      std::lock_guard<std::mutex> lock(mutex);
      last_x = x;
    }

    ::std::vector<float> hdr_color;
    ::std::vector<float> bloom_data[BLOOM_LEVELS];
    // Depth of the main pass. Cleared to the far plane 1.0f at the start
    // of every geometry pass, the standard Less clear value.
    ::std::vector<float> main_depth;
    // The shadow pass is recorded once in the constructor; the main/post
    // chain is reset and re-recorded every frame because render() receives
    // a new BGRA target. Both submit through the synchronous queue.
    ::gl::CommandBuffer shadow_commands, commands;
    ::gl::Queue queue;
    ::gl::Texture2D sceneSampler;
    ::gl::Texture2D bloomSamplers[BLOOM_LEVELS];
    ::gl::lane::vec2 bloomTexel[BLOOM_LEVELS];
    int bloom_w[BLOOM_LEVELS], bloom_h[BLOOM_LEVELS];
    ::gl::lane::vec2 sceneTexel;
    // One resolution vector per bloom level. The upsample descriptor sets
    // bind these stable addresses, so every level reads its own size at
    // submit time.
    ::gl::lane::vec4 bloom_resolutions[BLOOM_LEVELS];
    ::gl::lane::vec4 vignetteParams;
    ::gl::lane::f bloomStrength;
    ::gl::lane::f bloomThreshold, bloomFireflies, bloomInvHighlight;

    Impl(std::string directory, size_t width, size_t height)
      :
        asset_dir(std::move(directory)),
        width(width),
        height(height),
        bloomStrength(::gl::lane::f(BLOOM_STRENGTH / float(BLOOM_LEVELS))),
        bloomThreshold(::gl::lane::f(1.0f)),
        bloomFireflies(::gl::lane::f(1.0f)),
        bloomInvHighlight(::gl::lane::f(1.0f / BLOOM_HIGHLIGHT)) {

      hdr_color.assign(width * height * 4, 0.0f);
      main_depth.resize(width * height);
      sceneSampler = {hdr_color.data(), width, height, ::gl::TextureFormat::RGBA32F};
      sceneTexel = ::gl::lane::vec2(::gl::lane::f(1.0f / float(width)),
                                    ::gl::lane::f(1.0f / float(height)));

      for (int l=0; l<BLOOM_LEVELS; ++l) {
        bloom_w[l] = ::std::max(1, BLOOM_BASE >> l);
        bloom_h[l] = ::std::max(1, BLOOM_BASE >> l);
        bloom_data[l].assign(::std::size_t(bloom_w[l]) * bloom_h[l] * 4, 0.0f);
        bloomSamplers[l] = {bloom_data[l].data(), ::std::size_t(bloom_w[l]),
                            ::std::size_t(bloom_h[l]),
                            ::gl::TextureFormat::RGBA32F};
        bloomTexel[l] = ::gl::lane::vec2(::gl::lane::f(1.0f / float(bloom_w[l])),
                                         ::gl::lane::f(1.0f / float(bloom_h[l])));
        // The upsample into this level reads the resolution of this level.
        bloom_resolutions[l] = ::gl::lane::vec4(
          ::gl::lane::f(0.0f), ::gl::lane::f(0.0f),
          ::gl::lane::f(1.0f / float(bloom_w[l])),
          ::gl::lane::f(1.0f / float(bloom_h[l])));
      }

      // Filament sample: midPoint 0.8, roundness 0.5, feather 0.5 -> 0.57, 1, 1, 0.5
      vignetteParams = ::gl::lane::vec4(::gl::lane::f(0.57f), ::gl::lane::f(1.0f),
                                        ::gl::lane::f(1.0f), ::gl::lane::f(0.5f));

      std::string dir = asset_dir;
      if (!dir.empty() && dir.back() != '/')
        dir += '/';
      std::ifstream in(dir + "helmet.bin", std::ios::binary);
      if (!in) throw std::runtime_error("cannot open helmet.bin");
      uint32_t nv, ni;
      in.read((char*)&nv, 4); in.read((char*)&ni, 4);
      std::vector<vec3> srcP(nv), srcN(nv);
      std::vector<vec4> srcTan(nv);
      std::vector<vec2> srcUV(nv);
      std::vector<int> srcMaterial(nv);
      float v[13];
      for (uint32_t i=0; i<nv; ++i) {
        in.read((char*)v, sizeof(v));
        srcP[i] = vec3(v[0],v[1],v[2]);
        srcN[i] = vec3(v[3],v[4],v[5]);
        srcUV[i] = vec2(v[6],v[7]);
        srcTan[i] = vec4(v[8],v[9],v[10],v[11]);
        srcMaterial[i] = int(v[12] + 0.5f);
      }
      std::vector<uint32_t> index(ni);
      in.read((char*)index.data(), ni * 4);

      struct Vertex {
        vec3 position, normal;
        vec4 tangent;
        vec2 texcoord;
        int material;
      };
      std::vector<Vertex> src(nv);
      for (uint32_t i=0; i<nv; ++i) {
        src[i] = {srcP[i], srcN[i], srcTan[i], srcUV[i], srcMaterial[i]};
      }

      std::vector<std::vector<Vertex>> grouped(MATERIAL_COUNT);
      for (uint32_t i=0; i<ni; i+=3) {
        int m = src[index[i]].material;
        if (m < 0 || m >= int(MATERIAL_COUNT))
          m = 0;
        Vertex const &a = src[index[i+0]];
        Vertex const &b = src[index[i+1]];
        Vertex const &c = src[index[i+2]];
        grouped[m].push_back(a);
        grouped[m].push_back(b);
        grouped[m].push_back(c);

        // HoseMat is double sided: add the reversed triangle with flipped
        // normal and tangent (matches Filament's back-face TBN flip).
        if (m == 0) {
          Vertex a2 = a, b2 = b, c2 = c;
          for (Vertex *vv : {&a2, &b2, &c2}) {
            vv->normal = -vv->normal;
            vv->tangent = vec4(-vv->tangent.x, -vv->tangent.y,
                               -vv->tangent.z, -vv->tangent.w);
          }
          grouped[m].push_back(a2);
          grouped[m].push_back(c2);
          grouped[m].push_back(b2);
        }
      }

      ranges.resize(MATERIAL_COUNT);
      for (size_t m=0; m<MATERIAL_COUNT; ++m) {
        auto& g = grouped[m];
        ranges[m].begin = position.size();
        ranges[m].count = g.size();
        ranges[m].tasks = (g.size() / 3 + TRIANGLES_PER_TASK - 1) / TRIANGLES_PER_TASK;

        for (auto const& vertex : g) {
          position.push_back(vertex.position);
          normal.push_back(vertex.normal);
          texcoord.push_back(vertex.texcoord);
          tangent.push_back(vertex.tangent);
        }
      }

      bounds_min.resize(MATERIAL_COUNT);
      bounds_max.resize(MATERIAL_COUNT);
      pipelines.resize(MATERIAL_COUNT);
      shadow_pipelines.resize(MATERIAL_COUNT);
      descriptors.resize(MATERIAL_COUNT);
      shadow_descriptors.resize(MATERIAL_COUNT);
      constexpr ::gl::PipelineState geometry_state {
        ::gl::Cull::Back, true, true
      };
      for (size_t m=0; m<MATERIAL_COUNT; ++m) {
        size_t begin = ranges[m].begin;
        size_t count = ranges[m].count;
        size_t tasks = ranges[m].tasks;
        if (count == 0) {
          // No geometry: the pipeline stays null and the draw loops skip
          // this material, as before.
          continue;
        }
        pipelines[m] = ::std::make_unique<::gl::GraphicsPipeline<Program>>(
            Program(count / 3, tasks), geometry_state);
        bounds_min[m].resize(tasks);
        bounds_max[m].resize(tasks);
        for (size_t t=0; t<tasks; ++t) {
          size_t b = begin + t * TRIANGLES_PER_TASK * 3;
          size_t e = ::std::min(b + TRIANGLES_PER_TASK * 3, begin + count);
          vec3 lo = position[b], hi = lo;
          for (size_t i=b+1; i<e; ++i) {
            lo = ::gl::min(lo, position[i]);
            hi = ::gl::max(hi, position[i]);
          }
          bounds_min[m][t] = lo;
          bounds_max[m][t] = hi;
        }
      }

      char const* names[MATERIAL_COUNT] = {
        "FlightHelmet_Materials_RubberWoodMat",
        "FlightHelmet_Materials_RubberWoodMat",
        "FlightHelmet_Materials_GlassPlasticMat",
        "FlightHelmet_Materials_MetalPartsMat",
        "FlightHelmet_Materials_LeatherPartsMat",
        "FlightHelmet_Materials_LensesMat"
      };
      char const* suffix[3] = {"_BaseColor.png", "_Normal.png", "_OcclusionRoughMetal.png"};
      for (int m=0; m<MATERIAL_COUNT; ++m) {
        for (int k=0; k<3; ++k) {
          int w=0,h=0;
          unsigned char* img = stbi_load((dir + names[m] + suffix[k]).c_str(), &w, &h, nullptr, 4);
          if (!img) throw std::runtime_error("cannot load texture");
          textures[m].data[k].assign(img, img + size_t(w)*h*4);
          stbi_image_free(img);
          ::gl::Texture2D s = {textures[m].data[k].data(), size_t(w), size_t(h),
                               k == 0 ? ::gl::TextureFormat::RGBA8_sRGB
                                      : ::gl::TextureFormat::RGBA8};
          ::gl::build_mipmaps(s, textures[m].mip[k]);
          if (k == 0) textures[m].base = s;
          else if (k == 1) textures[m].normal = s;
          else textures[m].orm = s;
        }
      }

      // Environment: Filament default_env, rotated 180 degrees around Y
      // (the rotation is baked into the equirectangular conversion).
      std::string envDir = dir + "env/";
      env = ::gl::load_env((envDir + "default_env_ibl.ktx").c_str());
      skybox = ::gl::load_env((envDir + "default_env_skybox.ktx").c_str());
      sh = ::gl::load_sh9((envDir + "default_env_ibl.ktx").c_str());
      ::gl::bake_dfg(dfg, 128, 1024);

      iblLuminance = ::gl::lane::f(IBL_INTENSITY * EXPOSURE);

      // Sun direction and intensity estimated from the unrotated SH,
      // exactly like Filament's IndirectLight.
      ::gl::vec3 sc[9];
      for (int i=0; i<9; ++i)
        sc[i] = ::gl::vec3(sh.plain[i*3+0], sh.plain[i*3+1], sh.plain[i*3+2]);
      ::gl::vec3 wr = 0.2126f * sc[3] + 0.7152f * sc[1] + 0.0722f * sc[2];
      ::gl::vec3 dirEstimate = -::gl::normalize(wr);
      ::gl::vec3 toLight = -dirEstimate;
      float Ld[9] = {1.0f, toLight.y, toLight.z, toLight.x,
                     toLight.y * toLight.x, toLight.y * toLight.z,
                     3.0f * toLight.z * toLight.z - 1.0f,
                     toLight.z * toLight.x,
                     toLight.x * toLight.x - toLight.y * toLight.y};
      ::gl::vec3 LdDotLe(0.0f);
      for (int i=0; i<9; ++i)
        LdDotLe += Ld[i] * sc[i];
      LdDotLe *= 3.14159265358979f;
      LdDotLe = ::gl::max(LdDotLe, ::gl::vec3(0.0f));
      float sunEstIntensity = std::max(LdDotLe.x, std::max(LdDotLe.y, LdDotLe.z));
      ::gl::vec3 sunEstColor = LdDotLe / sunEstIntensity;

      sunDir = ::gl::lane::vec3(::gl::lane::f(toLight.x), ::gl::lane::f(toLight.y),
                                ::gl::lane::f(toLight.z));
      sunColor = ::gl::lane::vec3(::gl::lane::f(sunEstColor.x), ::gl::lane::f(sunEstColor.y),
                                  ::gl::lane::f(sunEstColor.z));
      sunIntensity = ::gl::lane::f(sunEstIntensity * IBL_INTENSITY * EXPOSURE);

      float cosR = ::std::cos(SUN_ANGULAR_RADIUS);
      float sinR = ::std::sin(SUN_ANGULAR_RADIUS);
      float halo = ::std::min(SUN_ANGULAR_RADIUS * SUN_HALO_SIZE, 1.5707963f);
      sunArea = ::gl::lane::vec4(
        ::gl::lane::f(cosR),
        ::gl::lane::f(sinR),
        ::gl::lane::f(1.0f / -::std::max(1e-5f, cosR - ::std::cos(halo))),
        ::gl::lane::f(SUN_HALO_FALLOFF));

      vec3 lo = position.front(), hi = lo;
      for (auto const& p : position)
        for (size_t i=0; i<3; ++i) { lo[i]=::std::min(lo[i],p[i]); hi[i]=::std::max(hi[i],p[i]); }
      center = (lo+hi) * T(0.5);
      radius = length(hi-lo) * T(0.5);
      up = vec3(0.0f, 1.0f, 0.0f);

      // Every binding address points at an Impl member or a stable vector
      // that never resizes after this point. render() writes mvp and the
      // camera values per frame; the shaders read them at submit time.
      for (size_t m=0; m<MATERIAL_COUNT; ++m) {
        if (ranges[m].count == 0)
          continue;
        ::gl::DescriptorSet<Program> &d = descriptors[m];
        d.set_uniform("mvp", &mvp);
        d.set_uniform("cameraPos", &cameraPos);
        d.set_uniform("sunDir", &sunDir);
        d.set_uniform("sunColor", &sunColor);
        d.set_uniform("sunIntensity", &sunIntensity);
        d.set_uniform("sunArea", &sunArea);
        d.set_uniform("iblLuminance", &iblLuminance);
        d.set_uniform("sh", &sh);
        d.set_uniform("env", &env);
        d.set_uniform("dfg", &dfg);
        d.set_uniform("shadowMap", &shadow);
        d.set_uniform("baseColor", &textures[m].base);
        d.set_uniform("normalMap", &textures[m].normal);
        d.set_uniform("ormMap", &textures[m].orm);
        d.set_task_attribute("bounds_min", bounds_min[m].data());
        d.set_task_attribute("bounds_max", bounds_max[m].data());
        size_t offset = ranges[m].begin;
        d.set_mesh_attribute("position", position.data() + offset);
        d.set_mesh_attribute("normal", normal.data() + offset);
        d.set_mesh_attribute("texcoord", texcoord.data() + offset);
        d.set_mesh_attribute("tangent", tangent.data() + offset);
      }

      // ---- sun shadow map (light and model are static: render once) -------
      {
        vec3 L = ::gl::normalize(toLight);
        T dist = radius * T(3.0f);
        vec3 lightPos = center + L * dist;
        mat4 lightView = ::gl::lookAt(lightPos, center, vec3(T(0), T(1), T(0)));
        T fov = T(2) * ::std::atan(radius * T(1.3f) / dist);
        mat4 lightProj = ::gl::perspective(fov, T(1.0),
                                            dist - radius * T(2),
                                            dist + radius * T(2));
        lightVP = lightProj * lightView;
        shadow.lightVP = lightVP;
        shadow.size = SHADOW_SIZE;
        shadow.texelWorld = (T(2) * radius * T(1.3f)) / T(SHADOW_SIZE);
        shadow.constantBias = T(0.001f);
        shadow.normalBias = T(1.0f);

        for (size_t m=0; m<MATERIAL_COUNT; ++m) {
          if (ranges[m].count == 0)
            continue;
          // Default pipeline state: {Cull::Back, true, true}, as before.
          shadow_pipelines[m] = ::std::make_unique<
              ::gl::GraphicsPipeline<ShadowProgram>>(
                  ShadowProgram(ranges[m].count / 3, ranges[m].tasks));
          ::gl::DescriptorSet<ShadowProgram> &d = shadow_descriptors[m];
          d.set_uniform("mvp", &lightVP);
          d.set_task_attribute("bounds_min", bounds_min[m].data());
          d.set_task_attribute("bounds_max", bounds_max[m].data());
          d.set_mesh_attribute("position", position.data() + ranges[m].begin);
        }

        std::size_t pixels = std::size_t(SHADOW_SIZE) * SHADOW_SIZE;
        shadow_pixels.assign(pixels * 4, 1e30f);
        shadow_depth.assign(pixels, 1.0f);

        // The color load keeps the 1e30 sentinel for every pixel the
        // shadow pass never touches; the depth buffer starts at the far
        // plane 1.0, the standard Less clear value.
        // Record once and submit once: the
        // attachments and the pipelines are static.
        shadow_commands.begin_rendering(
            ::gl::ImageView::rgba32(SHADOW_SIZE, SHADOW_SIZE,
                reinterpret_cast<float (*)[4]>(shadow_pixels.data())),
            ::gl::DepthView{SHADOW_SIZE, SHADOW_SIZE, shadow_depth.data()},
            ::gl::LoadOp::Load, ::gl::LoadOp::Load);
        for (size_t m=0; m<MATERIAL_COUNT; ++m)
          if (ranges[m].count) {
            shadow_commands.bind_pipeline(*shadow_pipelines[m]);
            shadow_commands.bind_descriptor_set(shadow_descriptors[m]);
            shadow_commands.draw(TRIANGLES_PER_TASK);
          }
        shadow_commands.end_rendering();
        queue.submit(shadow_commands);
        shadow.data = shadow_pixels.data();
      }

      constexpr ::gl::PipelineState no_depth {
        ::gl::Cull::None, false, false
      };

      sky_pipeline = ::std::make_unique<::gl::GraphicsPipeline<SkyProgram>>(
          SkyProgram(1, 1), no_depth);
      sky_descriptors.set_uniform("cameraRight", &cameraRight);
      sky_descriptors.set_uniform("cameraUp", &cameraUp);
      sky_descriptors.set_uniform("cameraForward", &cameraForward);
      sky_descriptors.set_uniform("env", &skybox);
      sky_descriptors.set_uniform("iblLuminance", &iblLuminance);

      down2_pipeline = ::std::make_unique<::gl::GraphicsPipeline<Down2Program>>(
          Down2Program(1, 1), no_depth);
      down2_descriptors.set_uniform("source", &sceneSampler);
      down2_descriptors.set_uniform("texelSize", &sceneTexel);
      down2_descriptors.set_uniform("threshold", &bloomThreshold);
      down2_descriptors.set_uniform("fireflies", &bloomFireflies);
      down2_descriptors.set_uniform("invHighlight", &bloomInvHighlight);

      // One descriptor set per bloom level: every set binds its own stable
      // source, base and texel addresses instead of one shared slot that
      // would be overwritten before the submit reads it.
      down9_pipeline = ::std::make_unique<::gl::GraphicsPipeline<Down9Program>>(
          Down9Program(1, 1), no_depth);
      down9_descriptors.resize(BLOOM_LEVELS - 1);
      for (int l=1; l<BLOOM_LEVELS; ++l) {
        ::gl::DescriptorSet<Down9Program> &d = down9_descriptors[l - 1];
        d.set_uniform("source", &bloomSamplers[l - 1]);
        d.set_uniform("texelSize", &bloomTexel[l - 1]);
      }

      upsample_pipeline = ::std::make_unique<::gl::GraphicsPipeline<UpProgram>>(
          UpProgram(1, 1), no_depth);
      upsample_descriptors.resize(BLOOM_LEVELS - 1);
      for (int l=1; l<BLOOM_LEVELS; ++l) {
        ::gl::DescriptorSet<UpProgram> &d = upsample_descriptors[l - 1];
        d.set_uniform("source", &bloomSamplers[l]);
        d.set_uniform("base", &bloomSamplers[l - 1]);
        d.set_uniform("resolution", &bloom_resolutions[l - 1]);
      }

      composite_pipeline = ::std::make_unique<
          ::gl::GraphicsPipeline<CompositeProgram>>(
              CompositeProgram(1, 1), no_depth);
      composite_descriptors.set_uniform("source", &sceneSampler);
      composite_descriptors.set_uniform("bloom", &bloomSamplers[0]);
      composite_descriptors.set_uniform("bloomStrength", &bloomStrength);
      composite_descriptors.set_uniform("vignetteParams", &vignetteParams);

      update_camera();
    }

    void update_camera() {
      float a = azimuth;
      vec3 dir(::std::sin(a) * 0.6f,
               T(0.09f),
               ::std::cos(a) * 0.6f);
      vec3 forward = normalize(dir);
      vec3 target = center;
      eye = target + forward * (radius * T(2.8f));
      vec3 look = normalize(target - eye);
      cameraPos = ::gl::lane::vec3(eye.x,eye.y,eye.z);
      vec3 right = normalize(cross(look, up));
      vec3 trueUp = cross(right, look);
      cameraRight = ::gl::lane::vec3(right.x,right.y,right.z);
      cameraUp = ::gl::lane::vec3(trueUp.x,trueUp.y,trueUp.z);
      cameraForward = ::gl::lane::vec3(look.x,look.y,look.z);
      T aspect = T(width) / T(height);
      mat4 projection = ::gl::perspective(::gl::pi<T>() / T(6.0f), aspect, T(0.05), T(50.0));
      mat4 view = ::gl::lookAt(eye, target, up);
      mvp = projection * view;
    }

    void render(unsigned char (*buffer)[4]) {
      {
        std::lock_guard<std::mutex> lock(mutex);
        update_camera();
      }

      // The sky pass and every post pass cover their target completely, so
      // no color clear is needed. The geometry pass clears depth to the far
      // plane 1.0f, the standard Less clear value.
      //
      // Attachments are snapshotted when a command is recorded and
      // render() receives a new BGRA target every frame, so the whole
      // main/post chain is reset and recorded fresh per frame, then
      // submitted synchronously. The HDR, bloom and scene data live in
      // stable Impl members and never move.
      commands.reset();

      auto hdr_view = ::gl::ImageView::rgba32(
          width, height,
          reinterpret_cast<float (*)[4]>(hdr_color.data()));

      // Sky first. It writes no depth, so it never occludes geometry.
      commands.begin_rendering(hdr_view, ::gl::DepthView{},
                               ::gl::LoadOp::Load, ::gl::LoadOp::Load);
      commands.bind_pipeline(*sky_pipeline);
      commands.bind_descriptor_set(sky_descriptors);
      commands.draw_fullscreen();
      commands.end_rendering();

      // Geometry over the sky's HDR target, with the depth cleared.
      commands.begin_rendering(hdr_view,
                               ::gl::DepthView{width, height,
                                               main_depth.data()},
                               ::gl::LoadOp::Load, ::gl::LoadOp::Clear);
      for (size_t m=0; m<MATERIAL_COUNT; ++m)
        if (ranges[m].count) {
          commands.bind_pipeline(*pipelines[m]);
          commands.bind_descriptor_set(descriptors[m]);
          commands.draw(TRIANGLES_PER_TASK);
        }
      commands.end_rendering();

      // level 0: 512 -> 384 (threshold + fireflies)
      commands.begin_rendering(
          ::gl::ImageView::rgba32(::std::size_t(bloom_w[0]),
                                  ::std::size_t(bloom_h[0]),
                                  reinterpret_cast<float (*)[4]>(
                                      bloom_data[0].data())),
          ::gl::DepthView{}, ::gl::LoadOp::Load, ::gl::LoadOp::Load);
      commands.bind_pipeline(*down2_pipeline);
      commands.bind_descriptor_set(down2_descriptors);
      commands.draw_fullscreen();
      commands.end_rendering();

      // levels 1..5: 9-tap downsample
      for (int l=1; l<BLOOM_LEVELS; ++l) {
        commands.begin_rendering(
            ::gl::ImageView::rgba32(::std::size_t(bloom_w[l]),
                                    ::std::size_t(bloom_h[l]),
                                    reinterpret_cast<float (*)[4]>(
                                        bloom_data[l].data())),
            ::gl::DepthView{}, ::gl::LoadOp::Load, ::gl::LoadOp::Load);
        commands.bind_pipeline(*down9_pipeline);
        commands.bind_descriptor_set(down9_descriptors[l - 1]);
        commands.draw_fullscreen();
        commands.end_rendering();
      }

      // upsample: additive 4-tap from level l into level l-1
      for (int l=BLOOM_LEVELS-1; l>=1; --l) {
        commands.begin_rendering(
            ::gl::ImageView::rgba32(::std::size_t(bloom_w[l - 1]),
                                    ::std::size_t(bloom_h[l - 1]),
                                    reinterpret_cast<float (*)[4]>(
                                        bloom_data[l - 1].data())),
            ::gl::DepthView{}, ::gl::LoadOp::Load, ::gl::LoadOp::Load);
        commands.bind_pipeline(*upsample_pipeline);
        commands.bind_descriptor_set(upsample_descriptors[l - 1]);
        commands.draw_fullscreen();
        commands.end_rendering();
      }

      // Final composite into the caller's BGRA8 target.
      commands.begin_rendering(::gl::ImageView::bgra8(width, height, buffer),
                               ::gl::DepthView{},
                               ::gl::LoadOp::Load, ::gl::LoadOp::Load);
      commands.bind_pipeline(*composite_pipeline);
      commands.bind_descriptor_set(composite_descriptors);
      commands.draw_fullscreen();
      commands.end_rendering();

      queue.submit(commands);
    }
};

} // namespace helmet

namespace helmet {

Renderer::Renderer(std::string asset_dir, int width, int height)
  : impl_(::std::make_unique<Impl>(::std::move(asset_dir),
                                   static_cast<::std::size_t>(width),
                                   static_cast<::std::size_t>(height))) {
}

Renderer::~Renderer() = default;

void
Renderer::render(unsigned char (*bgra)[4]) {
  impl_->render(bgra);
}

void
Renderer::start_drag(float x) {
  impl_->start_drag(x);
}

void
Renderer::drag(float x) {
  impl_->drag(x);
}

int
Renderer::width() const {
  return static_cast<int>(impl_->width);
}

int
Renderer::height() const {
  return static_cast<int>(impl_->height);
}

} // namespace helmet
