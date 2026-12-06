#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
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
  pow2(f x) { return x * x; }

  inline vec3
  cross3(vec3 const& a, vec3 const& b) {
    return vec3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x);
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
    vec3 Tangent = normalize(vTangent - N * dot(N, vTangent));
    vec3 B = cross3(N, Tangent);
    vec3 n = normalize(Tangent * (nm.x * 2.0f - 1.0f)
                     + B * (nm.y * 2.0f - 1.0f)
                     + N * (nm.z * 2.0f - 1.0f));

    vec3 V = normalize(cameraPos - vPosition);
    vec3 L = normalize(lightDir);
    vec3 H = normalize(V + L);

    f rough = ::clamp(orm.y, f(0.05f), f(1.0f));
    f metal = orm.z;
    f ao = orm.x;

    vec3 albedo = vec3(bc.x, bc.y, bc.z);
    vec3 one = vec3(f(1.0f), f(1.0f), f(1.0f));
    vec3 F0 = vec3(f(0.04f), f(0.04f), f(0.04f)) * (f(1.0f) - metal) + albedo * metal;
    f NdotL = ::clamp(dot(n, L), f(0.0f), f(1.0f));
    f NdotV = ::clamp(dot(n, V), f(0.0f), f(1.0f));
    f NdotH = ::clamp(dot(n, H), f(0.0f), f(1.0f));
    f VdotH = ::clamp(dot(V, H), f(0.0f), f(1.0f));

    f a2 = pow2(rough) * pow2(rough);
    f d = NdotH * NdotH * (a2 - 1.0f) + 1.0f;
    f D = a2 / (3.14159265f * d * d + 1e-6f);

    f k = (rough + 1.0f) * (rough + 1.0f) / 8.0f;
    f Gv = NdotV / (NdotV * (1.0f - k) + k);
    f Gl = NdotL / (NdotL * (1.0f - k) + k);
    f G = Gv * Gl;

    f Fc = pow2(1.0f - VdotH);
    vec3 F = F0 + (one - F0) * Fc * Fc * Fc * Fc;

    vec3 spec = F * (D * G / (4.0f * NdotV * NdotL + 1e-4f));
    vec3 kd = (one - F) * (1.0f - metal);
    vec3 diffuse = kd * albedo / 3.14159265f;
    vec3 direct = (diffuse + spec) * lightColor * NdotL;

    vec3 ambient = albedo * 0.25f * ao * (one - metal * 0.5f);
    vec3 color = direct + ambient;
    color = color / (color + 1.0f);

    gl_FragColor = vec4(color, 1.0f);
  }
};

namespace {
  using T = float;
  using vec3 = ::glm::vec<3,T>;
  using vec2 = ::glm::vec<2,T>;
  using mat4 = ::glm::mat<4,4,T>;
  using Program = ::gl::Link<T, Task, Mesh, Fragment>;

  struct TextureSet {
    ::gl::sampler2D base, normal, orm;
    std::vector<unsigned char> data[3];
    std::vector<unsigned char> mip[3];
  };

  struct Scene {
    std::vector<vec3> position, normal, tangent;
    std::vector<vec2> texcoord;
    std::vector<vec3> bounds_min, bounds_max;
    size_t tasks;
    Program prog;
    mat4 mvp;
    ::gl::lane::vec3 cameraPos, lightDir, lightColor;
    TextureSet textures[6];

    explicit Scene(char const*)
      : prog(size_t(0), size_t(0)) {
      std::string dir = ASSET_DIR;
      std::ifstream in(dir + "helmet.bin", std::ios::binary);
      if (!in) throw std::runtime_error("cannot open helmet.bin");
      uint32_t nv, ni;
      in.read((char*)&nv, 4); in.read((char*)&ni, 4);
      std::vector<vec3> srcP(nv), srcN(nv), srcTan(nv);
      std::vector<vec2> srcUV(nv);
      float v[13];
      for (uint32_t i=0; i<nv; ++i) {
        in.read((char*)v, sizeof(v));
        srcP[i] = vec3(v[0],v[1],v[2]);
        srcN[i] = vec3(v[3],v[4],v[5]);
        srcUV[i] = vec2(v[6],v[7]);
        srcTan[i] = vec3(v[8],v[9],v[10]);
      }
      std::vector<uint32_t> index(ni);
      in.read((char*)index.data(), ni * 4);

      position.resize(ni); normal.resize(ni); tangent.resize(ni);
      texcoord.resize(ni);
      for (uint32_t i=0; i<ni; ++i) {
        uint32_t j = index[i];
        position[i] = srcP[j];
        normal[i] = srcN[j];
        texcoord[i] = srcUV[j];
        tangent[i] = srcTan[j];
      }

      tasks = (ni / 3 + TRIANGLES_PER_TASK - 1) / TRIANGLES_PER_TASK;
      prog.~Program();
      new (&prog) Program(ni, tasks);

      for (size_t t=0; t<tasks; ++t) {
        size_t b = t * TRIANGLES_PER_TASK * 3;
        size_t e = ::std::min(b + TRIANGLES_PER_TASK * 3, size_t(ni));
        vec3 lo = position[b], hi = lo;
        for (size_t i=b+1; i<e; ++i) {
          vec3 p = position[i];
          lo = ::glm::min(lo, p); hi = ::glm::max(hi, p);
        }
        bounds_min.push_back(lo); bounds_max.push_back(hi);
      }

      char const* names[6] = {
        "FlightHelmet_Materials_RubberWoodMat",
        "FlightHelmet_Materials_GlassPlasticMat",
        "FlightHelmet_Materials_MetalPartsMat",
        "FlightHelmet_Materials_LeatherPartsMat",
        "FlightHelmet_Materials_LensesMat",
        "FlightHelmet_Materials_RubberWoodMat"
      };
      char const* suffix[3] = {"_BaseColor.png", "_Normal.png", "_OcclusionRoughMetal.png"};
      for (int m=0; m<6; ++m) {
        for (int k=0; k<3; ++k) {
          int w=0,h=0;
          stbi_set_flip_vertically_on_load(1);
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
      textures[0] = textures[3];

      vec3 lo = position.front(), hi = lo;
      for (auto const& p : position)
        for (size_t i=0; i<3; ++i) { lo[i]=::std::min(lo[i],p[i]); hi[i]=::std::max(hi[i],p[i]); }
      vec3 center = (lo+hi) * T(0.5);
      T radius = length(hi-lo) * T(0.5);
      vec3 eye = center + normalize(vec3(0.6f,-1.0f,0.35f)) * (radius * T(2.4));
      cameraPos = ::gl::lane::vec3(eye.x,eye.y,eye.z);
      lightDir = ::gl::lane::normalize(::gl::lane::vec3(0.4f,-0.8f,0.6f));
      lightColor = ::gl::lane::vec3(6.0f,5.7f,5.2f);
      mvp = ::glm::perspective(::glm::pi<T>()*T(0.25), T(width)/T(height), radius*T(0.01), radius*T(10.0))
          * ::glm::lookAt(eye, center, vec3(0.0f,-1.0f,0.0f));

      prog.uniform.set("mvp", &mvp);
      prog.uniform.set("cameraPos", &cameraPos);
      prog.uniform.set("lightDir", &lightDir);
      prog.uniform.set("lightColor", &lightColor);
      prog.uniform.set("baseColor", &textures[0].base);
      prog.uniform.set("normalMap", &textures[0].normal);
      prog.uniform.set("ormMap", &textures[0].orm);
      prog.task_attribute.set("bounds_min", bounds_min.data());
      prog.task_attribute.set("bounds_max", bounds_max.data());
      prog.mesh_attribute.set("position", position.data());
      prog.mesh_attribute.set("normal", normal.data());
      prog.mesh_attribute.set("texcoord", texcoord.data());
      prog.mesh_attribute.set("tangent", tangent.data());
    }

    void render(unsigned char (*buffer)[4]) {
      memset(buffer, 0, width*height*4);
      ::gl::Context(width, height, buffer).draw(prog, TRIANGLES_PER_TASK);
    }
  };
}

extern "C" void draw(unsigned char buffer[][4], char const* path) {
  static Scene scene(path);
  scene.render(buffer);
}
