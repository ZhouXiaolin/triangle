#include <algorithm>
#include <cstring>
#include <vector>
#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include "gl.hpp"
#include "texture.hpp"
#include "obj.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

extern "C" {
  extern const size_t width = 512;
  extern const size_t height = 512;
}

namespace {
  constexpr size_t TRIANGLES_PER_TASK = 256;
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
  static constexpr size_t gl_MaxVertices = 12;

  UNIFORM(mvp, mat4);
  UNIFORM(detail, T);
  ATTRIBUTE_IN(position, vec3);
  ATTRIBUTE_IN(aTexcoord, vec2);
  ATTRIBUTE_IN(aNormal, vec3);
  VARYING_OUT(vTexcoord, vec2);
  VARYING_OUT(vNormal, vec3);

  void
  main() {
    auto c0 = mvp * vec4(position[0], 1.0);
    auto c1 = mvp * vec4(position[1], 1.0);
    auto c2 = mvp * vec4(position[2], 1.0);

    auto s0 = vec3(c0) / c0.w, s1 = vec3(c1) / c1.w, s2 = vec3(c2) / c2.w;
    if ((s1.x - s0.x) * (s2.y - s0.y) - (s1.y - s0.y) * (s2.x - s0.x) <= T(0)) {
      gl_VertexCount = 0;
      return;
    }

    auto t0 = aTexcoord[0], t1 = aTexcoord[1], t2 = aTexcoord[2];
    auto n0 = aNormal[0], n1 = aNormal[1], n2 = aNormal[2];

    if (detail < T(0.5)) {
      emit(0, c0, t0, n0);
      emit(1, c1, t1, n1);
      emit(2, c2, t2, n2);
      gl_VertexCount = 3;
      return;
    }

    auto c01 = (c0 + c1) * T(0.5), c12 = (c1 + c2) * T(0.5), c20 = (c2 + c0) * T(0.5);
    auto t01 = (t0 + t1) * T(0.5), t12 = (t1 + t2) * T(0.5), t20 = (t2 + t0) * T(0.5);
    auto n01 = (n0 + n1) * T(0.5), n12 = (n1 + n2) * T(0.5), n20 = (n2 + n0) * T(0.5);

    emit(0, c0, t0, n0);
    emit(1, c01, t01, n01);
    emit(2, c20, t20, n20);
    emit(3, c01, t01, n01);
    emit(4, c1, t1, n1);
    emit(5, c12, t12, n12);
    emit(6, c20, t20, n20);
    emit(7, c12, t12, n12);
    emit(8, c2, t2, n2);
    emit(9, c01, t01, n01);
    emit(10, c12, t12, n12);
    emit(11, c20, t20, n20);

    gl_VertexCount = 12;
  }

private:
  void
  emit(size_t i, vec4 const& c, vec2 const& t, vec3 const& n) {
    gl_Position[i] = c;
    vTexcoord[i] = t;
    vNormal[i] = n;
  }
};

template<typename T>
class Fragment {
public:
  FRAGMENT_SHADER(Fragment, T);

  UNIFORM(diffuse, ::gl::sampler2D);
  UNIFORM(light, vec3);
  VARYING(vTexcoord, vec2);
  VARYING(vNormal, vec3);

  void
  main() {
    auto texel = ::gl::texture(diffuse, vTexcoord);
    auto shade = ::gl::lane::max(dot(normalize(vNormal), normalize(light)), T(0.0));
    gl_FragColor = vec4(vec3(texel.x, texel.y, texel.z) * (T(0.35) + T(0.65) * shade), 1.0);
  }
};

namespace {
  using T = float;
  using vec3 = ::glm::vec<3,T>;
  using mat4 = ::glm::mat<4,4,T>;
  using Program = ::gl::Link<float, Task, Mesh, Fragment>;

  struct Scene {
    obj::Mesh mesh;
    size_t tasks;
    Program prog;
    std::vector<vec3> bounds_min, bounds_max;
    mat4 mvp;
    ::gl::lane::vec3 light;
    T detail = T(1.0);
    ::gl::sampler2D diffuse;
    unsigned char *image = nullptr;
    std::vector<unsigned char> mip_storage;

    explicit
    Scene(char const *path)
      : mesh(obj::load(path)),
        tasks((mesh.position.size() / 3 + TRIANGLES_PER_TASK - 1) / TRIANGLES_PER_TASK),
        prog(mesh.position.size(), tasks),
        bounds_min(tasks),
        bounds_max(tasks),
        light(::gl::lane::normalize(::gl::lane::vec3(1.0f, -1.5f, 1.0f))) {
      auto tex_path = obj::texture_path(path);
      int tex_width = 0, tex_height = 0;
      if (!tex_path.empty()) {
        stbi_set_flip_vertically_on_load(1);
        image = stbi_load(tex_path.c_str(), &tex_width, &tex_height, nullptr, 4);
      }
      diffuse = {image, size_t(tex_width), size_t(tex_height)};

      if (image)
        ::gl::build_mipmaps(diffuse, mip_storage);

      vec3 lo = mesh.position.front(), hi = lo;
      for (auto const& p : mesh.position)
        for (size_t i=0; i<3; ++i) {
          lo[i] = ::std::min(lo[i], p[i]);
          hi[i] = ::std::max(hi[i], p[i]);
        }

      auto center = (lo + hi) * T(0.5);
      auto radius = length(hi - lo) * T(0.5);
      auto eye = center + normalize(vec3(1.0f, -1.2f, 0.6f)) * (radius * T(2.2));

      mvp = ::glm::perspective(::glm::pi<T>() * T(0.25), T(width) / T(height), radius * T(0.01), radius * T(10.0))
          * ::glm::lookAt(eye, center, vec3(0.0f, 0.0f, 1.0f));

      for (size_t t=0; t<tasks; ++t) {
        size_t begin = t * TRIANGLES_PER_TASK * 3;
        size_t end = ::std::min(begin + TRIANGLES_PER_TASK * 3, mesh.position.size());

        vec3 task_lo = mesh.position[begin], task_hi = task_lo;
        for (size_t i=begin+1; i<end; ++i) {
          task_lo = ::glm::min(task_lo, mesh.position[i]);
          task_hi = ::glm::max(task_hi, mesh.position[i]);
        }

        bounds_min[t] = task_lo;
        bounds_max[t] = task_hi;
      }

      prog.uniform.set("mvp", &mvp);
      prog.uniform.set("light", &light);
      prog.uniform.set("detail", &detail);
      prog.uniform.set("diffuse", &diffuse);
      prog.task_attribute.set("bounds_min", bounds_min.data());
      prog.task_attribute.set("bounds_max", bounds_max.data());
      prog.mesh_attribute.set("position", mesh.position.data());
      prog.mesh_attribute.set("aTexcoord", mesh.texcoord.data());
      prog.mesh_attribute.set("aNormal", mesh.normal.data());
    }

    ~Scene() {
      stbi_image_free(image);
    }

    void
    render(unsigned char (*buffer)[4]) {
      memset(buffer, 0, sizeof(unsigned char) * width * height * 4);
      ::gl::Context(width, height, buffer).draw(prog, TRIANGLES_PER_TASK);
    }
  };
}

extern "C" void
draw(unsigned char buffer[][4], char const *path) {
  static Scene scene(path);
  scene.render(buffer);
}
