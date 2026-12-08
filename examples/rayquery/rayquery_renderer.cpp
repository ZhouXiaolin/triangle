#include "rayquery_renderer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

namespace rayquery {
namespace {

constexpr int SPHERE_RINGS = 16;
constexpr int SPHERE_SEGMENTS = 24;
constexpr std::uint32_t SPHERE_TRIANGLES =
  std::uint32_t(SPHERE_RINGS * SPHERE_SEGMENTS * 2);
constexpr float GROUND_HALF_EXTENT = 9.0f;

using T = float;
using vec3 = ::gl::vec<3,T>;
using vec4 = ::gl::vec<4,T>;
using mat4 = ::gl::mat<4,4,T>;

template<typename T>
class Task {
public:
  TASK_SHADER(Task, T);

  void
  main() {
    gl_TaskCount = 1;
  }
};

template<typename T>
class Mesh {
public:
  MESH_SHADER(Mesh, T);
  static constexpr std::size_t gl_MaxVertices = 3;

  UNIFORM(mvp, mat4);
  UNIFORM(model, mat4);
  ATTRIBUTE_IN(position, vec3);
  ATTRIBUTE_IN(normal, vec3);
  VARYING_OUT(vPosition, vec3);
  VARYING_OUT(vNormal, vec3);

  void
  main() {
    for (std::size_t i=0; i<3; ++i) {
      gl_Position[i] = mvp * vec4(position[i], T(1.0));
      vec3 p = model * vec4(position[i], T(1.0));
      vec3 n = model * vec4(normal[i], T(0.0));
      vPosition[i] = p;
      vNormal[i] = n;
    }
    gl_VertexCount = 3;
  }
};

template<typename T>
class Fragment {
public:
  FRAGMENT_SHADER(Fragment, T);
  using f = ::gl::lane::f;

  UNIFORM(tracing, ::gl::Tracing);
  UNIFORM(lightDir, vec3);
  UNIFORM(objectColor, vec3);
  UNIFORM(shadowAmount, f);
  VARYING(vPosition, vec3);
  VARYING(vNormal, vec3);

  void
  main() {
    vec3 n = normalize(vNormal);
    f ndl = max(dot(n, lightDir), f(0.0f));

    f shadow = f(1.0f);
    if (shadowAmount[0] > 0.0f) {
      // Offset along the normal so the surface does not shadow itself.
      vec3 origin = vPosition + n * f(0.01f);

      ::gl::RayQueryLanes query;
      query.initialize(tracing, ::gl::RayQuery::FlagTerminateOnFirstHit, 0xFFu,
                       origin, f(0.001f), lightDir, f(1e30f));
      while (query.proceed() != 0)
        query.confirm();

      shadow = (f(1.0f) - query.committed()) * shadowAmount;
    }

    vec3 down = vec3(f(0.14f), f(0.13f), f(0.12f));
    vec3 up = vec3(f(0.56f), f(0.64f), f(0.76f));
    f sky_t = clamp(n.y * f(0.5f) + f(0.5f), f(0.0f), f(1.0f));
    vec3 ambient = mix(down, up, sky_t);

    vec3 sun = vec3(ndl, ndl, ndl) * (shadow * f(0.85f));
    vec3 color = objectColor * (ambient * f(0.45f) + sun);

    gl_FragColor = vec4(color, f(1.0f));
  }
};

using Program = ::gl::RenderProgram<T, Task, Mesh, Fragment>;

void
add_triangle(std::vector<vec3> &positions, std::vector<vec3> &normals,
             vec3 const &a, vec3 const &b, vec3 const &c) {
  positions.push_back(a);
  positions.push_back(b);
  positions.push_back(c);
  normals.push_back(a);
  normals.push_back(b);
  normals.push_back(c);
}

// Triangle soup with unit normals. Culling is off, so the winding is free.
void
make_sphere(std::vector<vec3> &positions, std::vector<vec3> &normals) {
  auto point = [](float v, float u) {
    float sv = ::std::sin(v);
    return vec3(sv * ::std::cos(u), ::std::cos(v), sv * ::std::sin(u));
  };

  for (int r=0; r<SPHERE_RINGS; ++r) {
    float v0 = float(r) / SPHERE_RINGS * ::gl::pi<T>();
    float v1 = float(r + 1) / SPHERE_RINGS * ::gl::pi<T>();
    for (int s=0; s<SPHERE_SEGMENTS; ++s) {
      float u0 = float(s) / SPHERE_SEGMENTS * (::gl::pi<T>() * T(2.0));
      float u1 = float(s + 1) / SPHERE_SEGMENTS * (::gl::pi<T>() * T(2.0));
      vec3 p00 = point(v0, u0);
      vec3 p01 = point(v0, u1);
      vec3 p10 = point(v1, u0);
      vec3 p11 = point(v1, u1);
      add_triangle(positions, normals, p00, p10, p11);
      add_triangle(positions, normals, p00, p11, p01);
    }
  }
}

mat4
make_model(float x, float y, float z, float scale, float angle) {
  mat4 m(T(1.0));
  m[0][0] = scale;
  m[1][1] = scale;
  m[2][2] = scale;
  m = ::gl::rotate(m, angle, vec3(T(0), T(1), T(0)));
  m[3] = vec4(x, y, z, T(1));
  return m;
}

vec3 const PALETTE[] = {
  vec3(0.85f, 0.26f, 0.22f), vec3(0.92f, 0.62f, 0.18f),
  vec3(0.30f, 0.72f, 0.42f), vec3(0.24f, 0.55f, 0.85f),
  vec3(0.68f, 0.38f, 0.86f), vec3(0.88f, 0.88f, 0.90f)
};

} // namespace

struct Renderer::Impl {
  int width = 0;
  int height = 0;
  int grid = 0;

  std::vector<vec3> ground_positions;
  std::vector<vec3> ground_normals;
  std::vector<vec3> sphere_positions;
  std::vector<vec3> sphere_normals;
  std::vector<std::uint32_t> sphere_indices;
  std::vector<mat4> transforms;
  std::vector<vec3> colors;
  std::vector<WorldTriangle> world;

  ::gl::TracingBuilder builder;
  ::gl::Tracing tracing;

  // Uniforms keep the pointer they are set from, so these live as long as the
  // renderer does.
  ::gl::lane::vec3 light;

  Program ground_program{2, 2};
  Program sphere_program{SPHERE_TRIANGLES, SPHERE_TRIANGLES};

  ::gl::Context context;
  ::gl::PipelineState state;

  float yaw = 0.65f;
  float pitch = 0.35f;
  float distance = 14.0f;
  bool auto_rotate = true;
  float shadow_amount = 1.0f;
  float shadow_target = 1.0f;
  Stats stats;

  void build();
};

void
Renderer::Impl::build() {
  // Ground.
  vec3 const ground_vertices[6] = {
    vec3(-GROUND_HALF_EXTENT, T(0), -GROUND_HALF_EXTENT),
    vec3(GROUND_HALF_EXTENT, T(0), -GROUND_HALF_EXTENT),
    vec3(GROUND_HALF_EXTENT, T(0), GROUND_HALF_EXTENT),
    vec3(-GROUND_HALF_EXTENT, T(0), -GROUND_HALF_EXTENT),
    vec3(GROUND_HALF_EXTENT, T(0), GROUND_HALF_EXTENT),
    vec3(-GROUND_HALF_EXTENT, T(0), GROUND_HALF_EXTENT)
  };
  vec3 const ground_normal(T(0), T(1), T(0));
  for (vec3 const &v : ground_vertices) {
    ground_positions.push_back(v);
    ground_normals.push_back(ground_normal);
  }

  // Sphere.
  make_sphere(sphere_positions, sphere_normals);
  sphere_indices.resize(sphere_positions.size());
  for (std::uint32_t i=0; i<std::uint32_t(sphere_indices.size()); ++i)
    sphere_indices[i] = i;

  // Transforms. Instance order is ground first, then the sphere grid.
  transforms.push_back(mat4(T(1.0)));
  colors.push_back(vec3(0.42f, 0.40f, 0.36f));

  for (int z=0; z<grid; ++z) {
    for (int x=0; x<grid; ++x) {
      float px = (float(x) - (grid - 1) * 0.5f) * 2.2f;
      float pz = (float(z) - (grid - 1) * 0.5f) * 2.2f;
      float scale = 0.55f + 0.25f * float((x * 3 + z * 5) % 5) / 4.0f;
      transforms.push_back(make_model(px, scale, pz, scale,
                                      float(x * 7 + z * 3) * 0.4f));
      colors.push_back(PALETTE[(x + z * 2) % 6]);
    }
  }

  // Two-level scene: one BVH for the ground mesh, one for the sphere mesh,
  // and one over all instances.
  std::uint32_t ground_indices[6] = { 0, 1, 2, 3, 4, 5 };
  std::uint32_t ground_mesh = builder.add_mesh(
    ground_positions.data(), std::uint32_t(ground_positions.size()),
    ground_indices, 2, ground_normals.data());
  std::uint32_t sphere_mesh = builder.add_mesh(
    sphere_positions.data(), std::uint32_t(sphere_positions.size()),
    sphere_indices.data(), SPHERE_TRIANGLES, sphere_normals.data());

  builder.add_instance(ground_mesh, transforms[0]);
  for (std::size_t i=1; i<transforms.size(); ++i)
    builder.add_instance(sphere_mesh, transforms[i]);
  builder.build();
  tracing = builder.tracing();

  // The same triangles in world space, for the linear scan in the bench.
  auto bake = [this](std::vector<vec3> const &positions, mat4 const &model,
                     std::uint32_t instance) {
    for (std::size_t i=0; i+2<positions.size(); i+=3) {
      vec3 p[3];
      for (int k=0; k<3; ++k)
        p[k] = model * vec4(positions[i + k], T(1.0));
      world.push_back({ p[0], p[1], p[2], instance });
    }
  };
  bake(ground_positions, transforms[0], 0);
  for (std::size_t i=1; i<transforms.size(); ++i)
    bake(sphere_positions, transforms[i], std::uint32_t(i));

  // Programs bind the acceleration structure like any other uniform.
  ground_program.uniform.set("tracing", &tracing);
  sphere_program.uniform.set("tracing", &tracing);

  light = ::gl::lane::vec3(-0.45f, 0.85f, 0.36f);
  light = ::gl::lane::normalize(light);
  ground_program.uniform.set("lightDir", &light);
  sphere_program.uniform.set("lightDir", &light);

  state.cull = ::gl::Cull::None;
}

Renderer::Renderer(int width, int height, int grid)
  : impl_(new Impl) {
  impl_->width = width;
  impl_->height = height;
  impl_->grid = grid > 0 ? grid : 1;
  impl_->build();
}

Renderer::~Renderer() = default;

void
Renderer::render(unsigned char (*bgra)[4], float dt) {
  Impl &im = *impl_;

  auto const start = ::std::chrono::steady_clock::now();

  if (im.auto_rotate)
    im.yaw += dt * 0.25f;
  im.shadow_amount += (im.shadow_target - im.shadow_amount)
                    * ::std::min(1.0f, dt * 8.0f);

  auto pixels = reinterpret_cast<std::uint32_t*>(bgra);
  ::std::fill(pixels, pixels + std::size_t(im.width) * im.height, 0xFF201A18u);
  im.context.set_target(std::size_t(im.width), std::size_t(im.height), bgra);
  im.context.clear_depth();

  vec3 center(T(0), T(1.0), T(0));
  vec3 eye(center.x + im.distance * ::std::cos(im.pitch) * ::std::sin(im.yaw),
           center.y + im.distance * ::std::sin(im.pitch),
           center.z + im.distance * ::std::cos(im.pitch) * ::std::cos(im.yaw));
  mat4 view = ::gl::lookAt(eye, center, vec3(T(0), T(1), T(0)));
  mat4 projection = ::gl::perspective(::gl::radians(T(38.0)),
                                      T(im.width) / T(im.height), T(0.1), T(100.0));

  ::gl::lane::f shadow(im.shadow_amount);
  im.ground_program.uniform.set("shadowAmount", &shadow);
  im.sphere_program.uniform.set("shadowAmount", &shadow);

  auto draw = [&](Program &program, mat4 model, vec3 const &color,
                  std::vector<vec3> &positions, std::vector<vec3> &normals) {
    mat4 mvp = projection * view * model;
    ::gl::lane::vec3 object_color(color.x, color.y, color.z);
    program.uniform.set("model", &model);
    program.uniform.set("mvp", &mvp);
    program.uniform.set("objectColor", &object_color);
    program.mesh_attribute.set("position", positions.data());
    program.mesh_attribute.set("normal", normals.data());
    im.context.draw(program, 1, im.state);
  };

  draw(im.ground_program, im.transforms[0], im.colors[0],
       im.ground_positions, im.ground_normals);
  for (std::size_t i=1; i<im.transforms.size(); ++i)
    draw(im.sphere_program, im.transforms[i], im.colors[i],
         im.sphere_positions, im.sphere_normals);

  auto const end = ::std::chrono::steady_clock::now();
  im.stats.frame_ms = ::std::chrono::duration<double, std::milli>(end - start).count();
}

void
Renderer::orbit(float dx, float dy) {
  impl_->yaw -= dx * 0.005f;
  impl_->pitch = ::std::clamp(impl_->pitch + dy * 0.005f, -1.3f, 1.3f);
}

void
Renderer::zoom(float amount) {
  impl_->distance = ::std::clamp(impl_->distance * (1.0f - amount * 0.1f), 6.0f, 80.0f);
}

void
Renderer::set_auto_rotate(bool on) {
  impl_->auto_rotate = on;
}

bool
Renderer::auto_rotate() const {
  return impl_->auto_rotate;
}

void
Renderer::set_shadows(bool on) {
  impl_->shadow_target = on ? 1.0f : 0.0f;
}

bool
Renderer::shadows() const {
  return impl_->shadow_target > 0.5f;
}

int
Renderer::width() const {
  return impl_->width;
}

int
Renderer::height() const {
  return impl_->height;
}

Renderer::Info
Renderer::info() const {
  Info info;
  info.instances = impl_->transforms.size();
  info.triangles = impl_->world.size();
  return info;
}

Renderer::Stats
Renderer::stats() const {
  return impl_->stats;
}

::gl::Tracing const &
Renderer::tracing() const {
  return impl_->tracing;
}

std::vector<WorldTriangle> const &
Renderer::triangles() const {
  return impl_->world;
}

} // namespace rayquery
