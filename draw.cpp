#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include "gl.hpp"
#include "texture.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

extern "C" {
  extern const size_t width = 512;
  extern const size_t height = 512;
}

namespace {
  constexpr size_t TRIANGLES_PER_TASK = 256;
  constexpr size_t MATERIAL_COUNT = 6;
  constexpr char const *ASSET_DIR = "assets/flight_helmet/";
}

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
  ATTRIBUTE_IN(tangent, vec3);
  VARYING_OUT(vPosition, vec3);
  VARYING_OUT(vNormal, vec3);
  VARYING_OUT(vTangent, vec3);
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

  inline vec3
  aces(vec3 color) {
    color = color * f(0.6f);
    vec3 result(
      (color.x * (f(2.51f) * color.x + f(0.03f))) /
        (color.x * (f(2.43f) * color.x + f(0.59f)) + f(0.14f)),
      (color.y * (f(2.51f) * color.y + f(0.03f))) /
        (color.y * (f(2.43f) * color.y + f(0.59f)) + f(0.14f)),
      (color.z * (f(2.51f) * color.z + f(0.03f))) /
        (color.z * (f(2.43f) * color.z + f(0.59f)) + f(0.14f)));
    return vec3(clamp(result.x, f(0.0f), f(1.0f)),
                clamp(result.y, f(0.0f), f(1.0f)),
                clamp(result.z, f(0.0f), f(1.0f)));
  }
}

template<typename T>
class Fragment {
public:
  FRAGMENT_SHADER(Fragment, T);

  UNIFORM(baseColor, ::gl::sampler2D);
  UNIFORM(normalMap, ::gl::sampler2D);
  UNIFORM(ormMap, ::gl::sampler2D);
  UNIFORM(cameraPos, vec3);
  UNIFORM(lightDir, vec3);
  UNIFORM(lightColor, vec3);
  UNIFORM(skyTop, vec3);
  UNIFORM(skyHorizon, vec3);
  UNIFORM(skyGround, vec3);
  UNIFORM(fillColor, vec3);
  VARYING(vPosition, vec3);
  VARYING(vNormal, vec3);
  VARYING(vTangent, vec3);
  VARYING(vTexcoord, vec2);

  void
  main() {
    vec4 bc = ::gl::texture(baseColor, vTexcoord);
    vec4 nm = ::gl::texture(normalMap, vTexcoord);
    vec4 orm = ::gl::texture(ormMap, vTexcoord);

    vec3 N = normalize(vNormal);
    vec3 tangent = normalize(vTangent - N * dot(N, vTangent));
    vec3 B = cross3(N, tangent);
    vec3 n = normalize(tangent * (nm.x * f(2.0f) - f(1.0f))
                     + B * (nm.y * f(2.0f) - f(1.0f))
                     + N * nm.z);

    vec3 V = normalize(cameraPos - vPosition);
    vec3 L = normalize(lightDir);
    vec3 H = normalize(V + L);

    f rough = ::clamp(orm.y, f(0.052f), f(1.0f));
    f metal = orm.z;
    f ao = orm.x;

    vec3 albedo = vec3(bc.x, bc.y, bc.z);
    vec3 one = vec3(f(1.0f), f(1.0f), f(1.0f));
    vec3 F0 = mix(vec3(f(0.04f), f(0.04f), f(0.04f)), albedo, metal);
    f NdotL = ::clamp(dot(n, L), f(0.0f), f(1.0f));
    f NdotV = ::max(dot(n, V), f(0.003f));
    f NdotH = ::clamp(dot(n, H), f(0.0f), f(1.0f));
    f VdotH = ::clamp(dot(V, H), f(0.0f), f(1.0f));

    f a = sqr(rough);
    f a2 = sqr(a);
    f d = NdotH * NdotH * (a2 - f(1.0f)) + f(1.0f);
    f D = a2 / (f(3.14159265f) * d * d + f(1e-6f));

    f k = (rough + f(1.0f)) * (rough + f(1.0f)) / f(8.0f);
    f Gv = NdotV / (NdotV * (f(1.0f) - k) + k);
    f Gl = NdotL / (NdotL * (f(1.0f) - k) + k);
    f G = Gv * Gl;

    vec3 F = F0 + (one - F0) * pow5(f(1.0f) - VdotH);
    vec3 spec = F * (D * G / (f(4.0f) * NdotV * NdotL + f(1e-4f)));
    vec3 kd = (one - F) * (f(1.0f) - metal);
    vec3 diffuse = kd * albedo / f(3.14159265f);
    vec3 direct = (diffuse + spec) * lightColor * NdotL;

    f up = f(0.5f) + f(0.5f) * n.y;
    vec3 env = mix(skyHorizon, skyTop, up * up);
    env = mix(skyGround, env, ::clamp(f(0.5f) + f(2.0f) * n.y, f(0.0f), f(1.0f)));
    f rim = f(1.0f) - ::clamp(dot(n, V), f(0.0f), f(1.0f));
    f gloss = f(1.0f) - rough;
    vec3 iblSpec = env * (F0 + (one - F0) * pow5(f(1.0f) - NdotV))
                 * (f(0.25f) + f(1.5f) * gloss * gloss) * (f(0.75f) + f(0.5f) * rim);
    vec3 iblDiffuse = albedo * env * f(0.55f) * (one - metal * f(0.7f));
    vec3 ambient = (iblDiffuse + iblSpec) * ao + albedo * fillColor;

    vec3 color = direct + ambient;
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
  UNIFORM(skyTop, vec3);
  UNIFORM(skyHorizon, vec3);
  UNIFORM(skyGround, vec3);
  VARYING(vUv, vec2);

  void
  main() {
    vec2 q = vUv * T(2) - T(1);
    vec3 d = normalize(cameraForward
                     + cameraRight * q.x * T(0.26794919)
                     + cameraUp * q.y * T(0.26794919));
    f up = f(0.5f) + f(0.5f) * d.y;
    vec3 c = mix(skyHorizon, skyTop, up * up);
    c = mix(skyGround, c, ::clamp(f(0.5f) + f(2.0f) * d.y, f(0.0f), f(1.0f)));
    f sun = ::max(dot(d, normalize(vec3(f(-0.3f), f(0.4f), f(-0.86f)))), f(0.0f));
    c = c + vec3(f(1.0f), f(0.86f), f(0.7f)) * pow5(sun) * f(4.0f);
    gl_FragColor = vec4(c * f(0.6f), f(1.0f));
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

template<typename T>
class BrightFragment {
public:
  FRAGMENT_SHADER(BrightFragment, T);

  UNIFORM(source, ::gl::sampler2DFloat);
  UNIFORM(texelSize, ::gl::lane::vec2);
  VARYING(vUv, vec2);

  void
  main() {
    vec2 uv = vUv;
    ::gl::lane::vec4 s = ::gl::texture(source, uv);
    vec3 c = vec3(s.x, s.y, s.z);
    f y = dot(c, vec3(f(0.2126f), f(0.7152f), f(0.0722f)));
    f knee = f(0.7f);
    f w = ::clamp((y - knee) / (f(1.0f) - knee), f(0.0f), f(1.0f));
    gl_FragColor = vec4(c * w * w, f(1.0f));
    (void)texelSize;
  }
};

template<typename T>
class BlurFragment {
public:
  FRAGMENT_SHADER(BlurFragment, T);

  UNIFORM(source, ::gl::sampler2DFloat);
  UNIFORM(texelSize, ::gl::lane::vec2);
  UNIFORM(direction, ::gl::lane::vec2);
  VARYING(vUv, vec2);

  void
  main() {
    vec2 d = texelSize * direction * f(2.0f);
    vec3 sum = vec3(f(0.0f), f(0.0f), f(0.0f));
    sum = sum + tex3(::gl::texture(source, vUv + d * f(-4.0f))) * f(0.051f);
    sum = sum + tex3(::gl::texture(source, vUv + d * f(-3.0f))) * f(0.091f);
    sum = sum + tex3(::gl::texture(source, vUv + d * f(-2.0f))) * f(0.118f);
    sum = sum + tex3(::gl::texture(source, vUv + d * f(-1.0f))) * f(0.142f);
    sum = sum + tex3(::gl::texture(source, vUv)) * f(0.196f);
    sum = sum + tex3(::gl::texture(source, vUv + d * f(1.0f))) * f(0.142f);
    sum = sum + tex3(::gl::texture(source, vUv + d * f(2.0f))) * f(0.118f);
    sum = sum + tex3(::gl::texture(source, vUv + d * f(3.0f))) * f(0.091f);
    sum = sum + tex3(::gl::texture(source, vUv + d * f(4.0f))) * f(0.051f);
    gl_FragColor = vec4(sum, f(1.0f));
  }
};

template<typename T>
class CompositeFragment {
public:
  FRAGMENT_SHADER(CompositeFragment, T);

  UNIFORM(source, ::gl::sampler2DFloat);
  UNIFORM(bloom, ::gl::sampler2DFloat);
  UNIFORM(texelSize, ::gl::lane::vec2);
  VARYING(vUv, vec2);

  void
  main() {
    ::gl::lane::vec4 s = ::gl::texture(source, vUv);
    ::gl::lane::vec4 b = ::gl::texture(bloom, vUv);
    vec3 c = vec3(s.x, s.y, s.z);
    vec2 q = (vUv - vec2(f(0.5f), f(0.5f))) * vec2(f(2.0f), f(2.0f));
    f r2 = dot(q, q);
    f vignette = ::clamp(f(1.0f) - f(0.25f) * r2 * r2, f(0.0f), f(1.0f));
    vec3 bloomColor = vec3(b.x, b.y, b.z);
    c = c + bloomColor * f(0.2f);
    c = c * vignette;
    gl_FragColor = vec4(aces(c * f(0.85f)), f(1.0f));
    (void)texelSize;
  }
};

namespace {
  using T = float;
  using vec3 = ::glm::vec<3,T>;
  using vec2 = ::glm::vec<2,T>;
  using mat4 = ::glm::mat<4,4,T>;
  using Program = ::gl::Link<T, Task, Mesh, Fragment>;
  using SkyProgram = ::gl::Link<T, SkyTask, SkyMesh, SkyFragment>;
  using BrightProgram = ::gl::Link<T, PostTask, PostMesh, BrightFragment>;
  using BlurProgram = ::gl::Link<T, PostTask, PostMesh, BlurFragment>;
  using CompositeProgram = ::gl::Link<T, PostTask, PostMesh, CompositeFragment>;

  struct TextureSet {
    ::gl::sampler2D base, normal, orm;
    std::vector<unsigned char> data[3];
    std::vector<unsigned char> mip[3];
  };

  struct MaterialRange {
    size_t begin;
    size_t count;
    size_t tasks;
  };

  struct Scene {
    std::vector<vec3> position, normal, tangent;
    std::vector<vec2> texcoord;
    std::vector<std::vector<vec3>> bounds_min, bounds_max;
    std::vector<MaterialRange> ranges;
    std::vector<Program> programs;
    SkyProgram skyProgram;
    mat4 mvp;
    ::gl::lane::vec3 cameraPos, lightDir, lightColor;
    ::gl::lane::vec3 cameraRight, cameraUp, cameraForward;
    ::gl::lane::vec3 skyTop, skyHorizon, skyGround, fillColor;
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

    ::std::vector<float> hdr_color, bright_color, blur_a, blur_b;
    ::gl::sampler2DFloat sceneSampler, brightSampler, blurSamplerA, blurSamplerB;
    ::gl::lane::vec2 texelSize, blurDirH, blurDirV;

    explicit Scene(char const*)
      :
        hdr_color(width * height * 4),
        bright_color(width * height * 4),
        blur_a(width * height * 4),
        blur_b(width * height * 4),
        sceneSampler({hdr_color.data(), width, height}),
        brightSampler({bright_color.data(), width, height}),
        blurSamplerA({blur_a.data(), width, height}),
        blurSamplerB({blur_b.data(), width, height}),
        skyProgram(3, 1),
        texelSize(::gl::lane::f(1.0f / float(width)), ::gl::lane::f(1.0f / float(height))),
        blurDirH(::gl::lane::f(1.0f), ::gl::lane::f(0.0f)),
        blurDirV(::gl::lane::f(0.0f), ::gl::lane::f(1.0f)) {
      std::string dir = ASSET_DIR;
      std::ifstream in(dir + "helmet.bin", std::ios::binary);
      if (!in) throw std::runtime_error("cannot open helmet.bin");
      uint32_t nv, ni;
      in.read((char*)&nv, 4); in.read((char*)&ni, 4);
      std::vector<vec3> srcP(nv), srcN(nv), srcTan(nv);
      std::vector<vec2> srcUV(nv);
      std::vector<int> srcMaterial(nv);
      float v[13];
      for (uint32_t i=0; i<nv; ++i) {
        in.read((char*)v, sizeof(v));
        srcP[i] = vec3(v[0],v[1],v[2]);
        srcN[i] = vec3(v[3],v[4],v[5]);
        srcUV[i] = vec2(v[6],v[7]);
        srcTan[i] = vec3(v[8],v[9],v[10]);
        srcMaterial[i] = int(v[12] + 0.5f);
      }
      std::vector<uint32_t> index(ni);
      in.read((char*)index.data(), ni * 4);

      struct Vertex {
        vec3 position, normal, tangent;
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
        for (uint32_t k=0; k<3; ++k)
          grouped[m].push_back(src[index[i+k]]);
      }

      position.reserve(ni); normal.reserve(ni); tangent.reserve(ni);
      texcoord.reserve(ni);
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
      programs.reserve(MATERIAL_COUNT);
      for (size_t m=0; m<MATERIAL_COUNT; ++m) {
        size_t begin = ranges[m].begin;
        size_t count = ranges[m].count;
        size_t tasks = ranges[m].tasks;
        if (count == 0) {
          programs.emplace_back(0, 0);
          continue;
        }
        programs.emplace_back(count, tasks);
        bounds_min[m].resize(tasks);
        bounds_max[m].resize(tasks);
        for (size_t t=0; t<tasks; ++t) {
          size_t b = begin + t * TRIANGLES_PER_TASK * 3;
          size_t e = ::std::min(b + TRIANGLES_PER_TASK * 3, begin + count);
          vec3 lo = position[b], hi = lo;
          for (size_t i=b+1; i<e; ++i) {
            lo = ::glm::min(lo, position[i]);
            hi = ::glm::max(hi, position[i]);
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
          ::gl::sampler2D s = {textures[m].data[k].data(), size_t(w), size_t(h)};
          ::gl::build_mipmaps(s, textures[m].mip[k]);
          if (k == 0) textures[m].base = s;
          else if (k == 1) textures[m].normal = s;
          else textures[m].orm = s;
        }
      }

      vec3 lo = position.front(), hi = lo;
      for (auto const& p : position)
        for (size_t i=0; i<3; ++i) { lo[i]=::std::min(lo[i],p[i]); hi[i]=::std::max(hi[i],p[i]); }
      center = (lo+hi) * T(0.5);
      radius = length(hi-lo) * T(0.5);
      up = vec3(0.0f, 1.0f, 0.0f);

      lightDir = ::gl::lane::normalize(::gl::lane::vec3(T(-0.4f), T(0.7f), T(0.6f)));
      lightColor = ::gl::lane::vec3(T(3.2f), T(3.0f), T(2.7f));
      skyTop = ::gl::lane::vec3(T(0.16f), T(0.28f), T(0.48f));
      skyHorizon = ::gl::lane::vec3(T(0.58f), T(0.61f), T(0.66f));
      skyGround = ::gl::lane::vec3(T(0.12f), T(0.13f), T(0.16f));
      fillColor = ::gl::lane::vec3(T(0.22f), T(0.24f), T(0.28f));

      for (size_t m=0; m<MATERIAL_COUNT; ++m) {
        if (ranges[m].count == 0)
          continue;
        Program& prog = programs[m];
        prog.uniform.set("mvp", &mvp);
        prog.uniform.set("cameraPos", &cameraPos);
        prog.uniform.set("lightDir", &lightDir);
        prog.uniform.set("lightColor", &lightColor);
        prog.uniform.set("skyTop", &skyTop);
        prog.uniform.set("skyHorizon", &skyHorizon);
        prog.uniform.set("skyGround", &skyGround);
        prog.uniform.set("fillColor", &fillColor);
        prog.uniform.set("baseColor", &textures[m].base);
        prog.uniform.set("normalMap", &textures[m].normal);
        prog.uniform.set("ormMap", &textures[m].orm);
        prog.task_attribute.set("bounds_min", bounds_min[m].data());
        prog.task_attribute.set("bounds_max", bounds_max[m].data());
        size_t offset = ranges[m].begin;
        prog.mesh_attribute.set("position", position.data() + offset);
        prog.mesh_attribute.set("normal", normal.data() + offset);
        prog.mesh_attribute.set("texcoord", texcoord.data() + offset);
        prog.mesh_attribute.set("tangent", tangent.data() + offset);
      }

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
      mat4 projection = ::glm::perspective(::glm::pi<T>() / T(6.0f), aspect, T(0.05), T(50.0));
      mat4 view = ::glm::lookAt(eye, target, up);
      mvp = projection * view;
    }

    void render(unsigned char (*buffer)[4]) {
      {
        std::lock_guard<std::mutex> lock(mutex);
        update_camera();
      }
      ::std::fill(hdr_color.begin(), hdr_color.end(), 0.0f);
      ::gl::Context context(width, height, buffer, (float (*)[4])hdr_color.data());
      for (size_t m=0; m<MATERIAL_COUNT; ++m)
        if (ranges[m].count)
          context.draw(programs[m], TRIANGLES_PER_TASK);

      static BrightProgram bright(3, 1);
      static BlurProgram blur_h(3, 1), blur_v(3, 1);
      static CompositeProgram composite(3, 1);
      static bool bound = false;
      if (!bound) {
        bright.uniform.set("source", &sceneSampler);
        bright.uniform.set("texelSize", &texelSize);
        blur_h.uniform.set("source", &brightSampler);
        blur_h.uniform.set("texelSize", &texelSize);
        blur_h.uniform.set("direction", &blurDirH);
        blur_v.uniform.set("source", &blurSamplerA);
        blur_v.uniform.set("texelSize", &texelSize);
        blur_v.uniform.set("direction", &blurDirV);
        composite.uniform.set("source", &sceneSampler);
        composite.uniform.set("bloom", &blurSamplerB);
        composite.uniform.set("texelSize", &texelSize);
        bound = true;
      }

      ::std::fill(bright_color.begin(), bright_color.end(), 0.0f);
      ::gl::Context bright_context(width, height, buffer, (float (*)[4])bright_color.data());
      bright_context.draw(bright, 1);

      ::std::fill(blur_a.begin(), blur_a.end(), 0.0f);
      ::gl::Context blur_context_h(width, height, buffer, (float (*)[4])blur_a.data());
      blur_context_h.draw(blur_h, 1);

      ::std::fill(blur_b.begin(), blur_b.end(), 0.0f);
      ::gl::Context blur_context_v(width, height, buffer, (float (*)[4])blur_b.data());
      blur_context_v.draw(blur_v, 1);

      ::gl::Context composite_context(width, height, buffer);
      composite_context.draw(composite, 1);
    }
  };
}

namespace {
  Scene* scene_instance = nullptr;

  Scene& scene() {
    if (!scene_instance)
      scene_instance = new Scene("");
    return *scene_instance;
  }
}

extern "C" void draw(unsigned char buffer[][4], char const* path) {
  (void)path;
  scene().render(buffer);
}

extern "C" void start_drag(float x) {
  scene().start_drag(x);
}

extern "C" void drag(float x) {
  scene().drag(x);
}
