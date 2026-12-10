#include "cornell_renderer.hpp"

#include "obj.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace cbox {
namespace {

using T = float;
using vec3 = ::gl::vec<3,T>;
using vec4 = ::gl::vec<4,T>;
using mat4 = ::gl::mat<4,4,T>;

// Material order. The instance index in the BVH is the same value, so a
// traced hit tells the shader which material it landed on.
enum Material : std::uint32_t {
  WALL = 0,
  RIGHT_WALL = 1,
  LEFT_WALL = 2,
  METAL = 3,
  GLASS = 4,
  LIGHT = 5,
  MATERIAL_COUNT = 6
};

// Instance masks. Shadow rays skip the glass and the light.
constexpr std::uint32_t MASK_SOLID = 1u;
constexpr std::uint32_t MASK_GLASS = 2u;
constexpr std::uint32_t MASK_LIGHT = 4u;
constexpr std::uint32_t MASK_ALL = 7u;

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
  ATTRIBUTE_IN(position, vec3);
  ATTRIBUTE_IN(normal, vec3);
  ATTRIBUTE_IN(materialId, T);
  VARYING_OUT(vPosition, vec3);
  VARYING_OUT(vNormal, vec3);
  VARYING_OUT(vMaterial, T);

  void
  main() {
    for (std::size_t i=0; i<3; ++i) {
      gl_Position[i] = mvp * vec4(position[i], T(1.0));
      vPosition[i] = position[i];
      vNormal[i] = normal[i];
      vMaterial[i] = materialId[i];
    }
    gl_VertexCount = 3;
  }
};

// Per-lane colour select. The mask is a comparison result, so it stays a bit
// mask and the select stays exact.
template<typename T>
class Fragment {
public:
  FRAGMENT_SHADER(Fragment, T);
  using f = ::gl::lane::f;

  UNIFORM(tracing, ::gl::Tracing);
  UNIFORM(eye, vec3);
  UNIFORM(lightCenter, vec3);
  UNIFORM(lightHalf, vec3);
  UNIFORM(lightRadiance, f);
  UNIFORM(ambient, f);
  UNIFORM(exposure, f);
  UNIFORM(shadowOn, f);
  UNIFORM(bounceOn, f);
  VARYING(vPosition, vec3);
  VARYING(vNormal, vec3);
  VARYING(vMaterial, f);

  void
  main() {
    vec3 p = vPosition;
    vec3 i = normalize(p - eye);
    vec3 n = normalize(vNormal);

    // Two sided shading: the box is seen from the inside and the walls only
    // store one normal.
    n = ::gl::lane::select(gtf(dot(n, i), f(0.0f)), n * f(-1.0f), n);

    f id = vMaterial;
    // Lanes outside the triangle still run this shader with extrapolated
    // varyings. Clear them so their garbage never reaches a ray.
    f covered = gtf(gl_CoverageMask, f(0.5f));
    f metal = select(band(id, f(2.5f), f(3.5f)), covered, f(0.0f));
    f glass = select(band(id, f(3.5f), f(4.5f)), covered, f(0.0f));
    f emitter = band(id, f(4.5f), f(5.5f));

    ::gl::RayQueryLanes query;

    vec3 alb = albedo(id);

    vec3 color = shade(query, p, n, alb, true);

    if (bounceOn[0] > 0.5f) {
      vec3 r = normalize(::gl::lane::reflect(i, n));

      if (any_lane(metal)) {
        vec3 mirror = trace_color(query, p + n * f(0.003f), r, metal);
        color = ::gl::lane::select(metal, alb * mirror, color);
      }

      if (any_lane(glass)) {
        f cos_i = max(-dot(i, n), f(0.0f));
        f fresnel = f(0.04f) + f(0.96f) * powf(f(1.0f) - cos_i, f(5.0f));
        vec3 reflected = trace_color(query, p + n * f(0.003f), r, glass);
        vec3 refracted = refract_through(query, p, n, i, glass);
        vec3 glass_color = reflected * fresnel + refracted * (f(1.0f) - fresnel);
        color = ::gl::lane::select(glass, glass_color, color);
      }
    }

    color = ::gl::lane::select(emitter, vec3(lightRadiance, lightRadiance, lightRadiance), color);

    // Reinhard-style shoulder, then a 2.2 gamma.
    f scale = exposure * f(1.442695f);
    color = vec3(f(1.0f), f(1.0f), f(1.0f))
          - vec3(exp2f(-color.x * scale), exp2f(-color.y * scale),
                 exp2f(-color.z * scale));
    f gamma = f(1.0f / 2.2f);
    color = vec3(powf(color.x, gamma), powf(color.y, gamma), powf(color.z, gamma));

    gl_FragColor = vec4(color, f(1.0f));
  }

private:
  static vec3
  albedo(f id) {
    vec3 c(0.725f, 0.710f, 0.680f);
    c = ::gl::lane::select(band(id, f(0.5f), f(1.5f)), vec3(0.161f, 0.133f, 0.427f), c);
    c = ::gl::lane::select(band(id, f(1.5f), f(2.5f)), vec3(0.630f, 0.065f, 0.050f), c);
    c = ::gl::lane::select(band(id, f(2.5f), f(3.5f)), vec3(0.900f, 0.910f, 0.930f), c);
    c = ::gl::lane::select(band(id, f(3.5f), f(4.5f)), vec3(0.960f, 0.985f, 0.975f), c);
    c = ::gl::lane::select(band(id, f(4.5f), f(5.5f)), vec3(1.0f, 1.0f, 1.0f), c);
    return c;
  }

  // A comparison mask, all bits set inside the band.
  static f
  band(f id, f lo, f hi) {
    return select(gtf(id, lo), ltf(id, hi), f(0.0f));
  }

  static bool
  any_lane(f m) {
    for (int l=0; l<::gl::lane::width; ++l)
      if (m[l] != 0.0f)
        return true;
    return false;
  }

  // Instance index of each lane, or -1 when the lane missed.
  static f
  pack_instance(::gl::RayQueryLanes const& query) {
    alignas(32) float value[::gl::lane::width];
    for (int l=0; l<::gl::lane::width; ++l)
      value[l] = query[l].committed() ? float(query[l].instance()) : -1.0f;
    return ::gl::lane::pack(value);
  }

  // Irradiance from the area light. The sample point is the closest point of
  // the light quad, so the shading stays smooth; a single shadow ray adds the
  // hard cast shadow.
  f
  direct(::gl::RayQueryLanes& query, vec3 p, vec3 n, bool shadows) {
    vec3 sample = vec3(min(max(p.x, lightCenter.x - lightHalf.x),
                           lightCenter.x + lightHalf.x),
                       lightCenter.y,
                       min(max(p.z, lightCenter.z - lightHalf.z),
                           lightCenter.z + lightHalf.z));

    vec3 d = sample - p;
    f distance2 = dot(d, d);
    f distance = sqrt(distance2);
    vec3 l = d / distance;

    f cos_surface = max(dot(n, l), f(0.0f));
    f cos_light = max(l.y, f(0.0f));
    f area = lightHalf.x * lightHalf.z * f(4.0f);
    f e = lightRadiance * area * cos_light * cos_surface / max(distance2, f(1e-4f));

    if (shadows && shadowOn[0] > 0.5f) {
      // No shadow ray where the lane owns no pixel, or the surface faces away
      // from the light.
      f live = select(gtf(gl_CoverageMask, f(0.5f)), gtf(cos_surface, f(0.0f)), f(0.0f));
      f range = select(live, distance - f(0.01f), f(0.0f));
      query.initialize(tracing, ::gl::RayQuery::FlagTerminateOnFirstHit, MASK_SOLID,
                       p + n * f(0.002f), f(0.001f), l, range);
      while (query.proceed() != 0)
        query.confirm();
      e = e * (f(1.0f) - query.committed());
    }

    return e;
  }

  // Diffuse outgoing radiance: direct light plus a constant ambient stand-in
  // for the interreflection of the box.
  vec3
  shade(::gl::RayQueryLanes& query, vec3 p, vec3 n, vec3 alb, bool shadows) {
    f e = direct(query, p, n, shadows);
    f sky = f(0.65f) + f(0.35f) * max(n.y, f(0.0f));
    return alb * (e * f(0.318309886f) + ambient * sky);
  }

  // Nearest-hit colour, used by the mirror and by the glass exit ray. Lanes
  // outside `active` get a zero ray range, so they cost one node test and can
  // never leave a NaN direction in the traversal.
  vec3
  trace_color(::gl::RayQueryLanes& query, vec3 origin, vec3 dir, f active) {
    query.initialize(tracing, ::gl::RayQuery::FlagNone, MASK_ALL,
                     origin, f(0.001f), dir,
                     select(active, f(1e30f), f(0.0f)));
    while (query.proceed() != 0)
      query.confirm();

    f hit = gtf(query.committed(), f(0.5f));
    vec3 p = query.position();
    vec3 n = normalize(query.normal());
    n = ::gl::lane::select(gtf(dot(n, dir), f(0.0f)), n * f(-1.0f), n);

    f id = pack_instance(query);
    vec3 alb = albedo(id);
    vec3 c = shade(query, p, n, alb, false);
    c = ::gl::lane::select(band(id, f(4.5f), f(5.5f)), vec3(lightRadiance, lightRadiance, lightRadiance), c);

    return ::gl::lane::select(hit, c, vec3(0.02f, 0.02f, 0.02f));
  }

  // One refraction step into the glass, the march to the far surface, one
  // step out, then the room behind it.
  vec3
  refract_through(::gl::RayQueryLanes& query, vec3 p, vec3 n, vec3 i, f active) {
    f eta_in = f(1.0f) / f(1.5f);
    f cos_i = max(-dot(i, n), f(0.0f));
    f k = f(1.0f) - eta_in * eta_in * (f(1.0f) - cos_i * cos_i);
    vec3 inside = normalize(eta_in * i + n * (eta_in * cos_i - sqrt(max(k, f(0.0f)))));

    query.initialize(tracing, ::gl::RayQuery::FlagNone, MASK_GLASS,
                     p - n * f(0.002f), f(0.001f), inside,
                     select(active, f(1e30f), f(0.0f)));
    while (query.proceed() != 0)
      query.confirm();

    f hit = gtf(query.committed(), f(0.5f));
    vec3 exit_p = query.position();
    // A missed exit ray leaves a zero normal, which normalizes to NaN.
    vec3 exit_n = ::gl::lane::select(hit, normalize(query.normal()), vec3(0.0f, 1.0f, 0.0f));
    f cos_exit = max(dot(inside, exit_n), f(0.0f));

    f eta_out = f(1.5f);
    f k2 = f(1.0f) - eta_out * eta_out * (f(1.0f) - cos_exit * cos_exit);
    vec3 outside = normalize(eta_out * inside
                             - exit_n * (eta_out * cos_exit - sqrt(max(k2, f(0.0f)))));

    vec3 c = trace_color(query, exit_p + exit_n * f(0.002f), outside,
                         select(hit, active, f(0.0f)));
    c = c * vec3(0.930f, 0.970f, 0.950f);

    return ::gl::lane::select(hit, c, vec3(0.02f, 0.02f, 0.02f));
  }
};

using Program = ::gl::RenderProgram<T, Task, Mesh, Fragment>;

::gl::vec3
bounds_center(cbox::Mesh const &mesh) {
  ::gl::vec3 lo(1e30f), hi(-1e30f);
  for (::gl::vec3 const &p : mesh.position) {
    lo.x = ::std::min(lo.x, p.x); lo.y = ::std::min(lo.y, p.y); lo.z = ::std::min(lo.z, p.z);
    hi.x = ::std::max(hi.x, p.x); hi.y = ::std::max(hi.y, p.y); hi.z = ::std::max(hi.z, p.z);
  }
  return (lo + hi) * 0.5f;
}

::gl::vec3
bounds_half(cbox::Mesh const &mesh) {
  ::gl::vec3 lo(1e30f), hi(-1e30f);
  for (::gl::vec3 const &p : mesh.position) {
    lo.x = ::std::min(lo.x, p.x); lo.y = ::std::min(lo.y, p.y); lo.z = ::std::min(lo.z, p.z);
    hi.x = ::std::max(hi.x, p.x); hi.y = ::std::max(hi.y, p.y); hi.z = ::std::max(hi.z, p.z);
  }
  return (hi - lo) * 0.5f;
}

} // namespace

struct Renderer::Impl {
  std::string asset_dir;
  int width = 0;
  int height = 0;

  cbox::Mesh meshes[MATERIAL_COUNT];
  std::vector<vec3> positions;
  std::vector<vec3> normals;
  std::vector<float> materials;
  std::size_t triangles = 0;

  ::gl::TracingBuilder builder;
  ::gl::Tracing tracing;

  // Uniform storage. The descriptor set points at these members, so they
  // must stay valid through every submit. mvp is written per frame.
  mat4 mvp;
  ::gl::lane::vec3 eye;
  ::gl::lane::vec3 light_center;
  ::gl::lane::vec3 light_half;
  ::gl::lane::f light_radiance;
  ::gl::lane::f ambient;
  ::gl::lane::f exposure;
  ::gl::lane::f shadow_on;
  ::gl::lane::f bounce_on;

  // The pipeline owns the program; the descriptor set holds the binding
  // addresses of the members above. Each frame records the pass against the
  // caller's attachments and the queue replays it; the depth pixels live
  // here and the caller owns the color pixels.
  ::std::unique_ptr<::gl::GraphicsPipeline<Program>> pipeline;
  ::gl::DescriptorSet<Program> descriptors;
  ::gl::CommandBuffer commands;
  ::gl::Queue queue;
  ::std::vector<float> depth;

  ::gl::vec3 target = ::gl::vec3(0.0f, 0.80f, 0.0f);
  float yaw = 0.0f;
  float pitch = 0.03f;
  float distance = 4.5f;
  bool auto_rotate = false;
  bool shadows = true;
  bool bounce = true;

  Stats stats;

  void build();
  void update_uniforms();
};

void
Renderer::Impl::build() {
  static char const *const FILES[MATERIAL_COUNT] = {
    "walls.obj", "rightwall.obj", "leftwall.obj",
    "sphere1.obj", "sphere2.obj", "light.obj"
  };

  std::string dir = asset_dir;
  if (!dir.empty() && dir.back() != '/')
    dir += '/';

  for (std::uint32_t m=0; m<MATERIAL_COUNT; ++m) {
    if (!cbox::load_obj(dir + FILES[m], meshes[m]))
      throw ::std::runtime_error("cannot load " + dir + FILES[m]);

    builder.add_mesh(meshes[m].position.data(),
                     std::uint32_t(meshes[m].position.size()),
                     meshes[m].index.data(),
                     std::uint32_t(meshes[m].triangles()),
                     meshes[m].normal.data());

    std::uint32_t mask = m == GLASS ? MASK_GLASS
                       : m == LIGHT ? MASK_LIGHT : MASK_SOLID;
    builder.add_instance(m, mat4(1.0f), mask);

    // The same geometry feeds the rasterizer as a triangle soup.
    for (std::size_t t=0; t<meshes[m].triangles(); ++t) {
      for (std::size_t c=0; c<3; ++c) {
        std::uint32_t index = meshes[m].index[t * 3 + c];
        positions.push_back(meshes[m].position[index]);
        normals.push_back(meshes[m].normal[index]);
        materials.push_back(float(m));
      }
    }
  }

  builder.build();
  tracing = builder.tracing();
  triangles = positions.size() / 3;

  ::gl::vec3 center = bounds_center(meshes[LIGHT]);
  ::gl::vec3 half = bounds_half(meshes[LIGHT]);
  light_center = ::gl::lane::vec3(center.x, center.y, center.z);
  light_half = ::gl::lane::vec3(half.x, 0.0f, half.z);
  light_radiance = ::gl::lane::f(40.0f);

  ambient = ::gl::lane::f(0.50f);
  exposure = ::gl::lane::f(0.26f);
  shadow_on = ::gl::lane::f(1.0f);
  bounce_on = ::gl::lane::f(1.0f);

  depth.resize(std::size_t(width) * std::size_t(height));

  ::gl::PipelineState state;
  state.cull = ::gl::Cull::None;
  pipeline = ::std::make_unique<::gl::GraphicsPipeline<Program>>(Program(triangles, 1),
                                                                 state);

  descriptors.set_uniform("mvp", &mvp);
  descriptors.set_uniform("tracing", &tracing);
  descriptors.set_uniform("lightCenter", &light_center);
  descriptors.set_uniform("lightHalf", &light_half);
  descriptors.set_uniform("lightRadiance", &light_radiance);
  descriptors.set_uniform("ambient", &ambient);
  descriptors.set_uniform("exposure", &exposure);
  descriptors.set_uniform("shadowOn", &shadow_on);
  descriptors.set_uniform("bounceOn", &bounce_on);
  descriptors.set_uniform("eye", &eye);
  descriptors.set_mesh_attribute("position", positions.data());
  descriptors.set_mesh_attribute("normal", normals.data());
  descriptors.set_mesh_attribute("materialId", materials.data());
}

void
Renderer::Impl::update_uniforms() {
  float const cp = ::std::cos(pitch);
  eye = ::gl::lane::vec3(target.x + distance * cp * ::std::sin(yaw),
                         target.y + distance * ::std::sin(pitch),
                         target.z + distance * cp * ::std::cos(yaw));
  shadow_on = ::gl::lane::f(shadows ? 1.0f : 0.0f);
  bounce_on = ::gl::lane::f(bounce ? 1.0f : 0.0f);
}

Renderer::Renderer(std::string asset_dir, int width, int height)
  : impl_(new Impl) {
  impl_->asset_dir = ::std::move(asset_dir);
  impl_->width = width;
  impl_->height = height;
  impl_->build();
}

Renderer::~Renderer() = default;

void
Renderer::render(unsigned char (*bgra)[4], float dt) {
  Impl &im = *impl_;

  auto const start = ::std::chrono::steady_clock::now();

  if (im.auto_rotate)
    im.yaw += dt * 0.2f;
  im.update_uniforms();

  auto pixels = reinterpret_cast<std::uint32_t *>(bgra);
  ::std::fill(pixels, pixels + std::size_t(im.width) * im.height, 0xFF141210u);

  vec3 eye(im.eye.x[0], im.eye.y[0], im.eye.z[0]);
  mat4 view = ::gl::lookAt(eye, im.target, vec3(0.0f, 1.0f, 0.0f));
  mat4 projection = ::gl::perspective(::gl::radians(T(27.7856f)),
                                      T(im.width) / T(im.height), T(0.1f), T(100.0f));
  im.mvp = projection * view;

  // The command buffer snapshots the attachments at record time, so the pass
  // is recorded fresh against the caller's current target every frame and
  // then submitted. The dynamic values travel through the descriptor
  // pointers, so re-recording never bakes in a stale mvp or eye.
  im.commands.reset();
  im.commands.begin_rendering(
    ::gl::ImageView::bgra8(std::size_t(im.width), std::size_t(im.height), bgra),
    ::gl::DepthView{std::size_t(im.width), std::size_t(im.height), im.depth.data()},
    ::gl::LoadOp::Load, ::gl::LoadOp::Clear);
  im.commands.bind_pipeline(*im.pipeline);
  im.commands.bind_descriptor_set(im.descriptors);
  im.commands.draw(im.triangles);
  im.commands.end_rendering();

  im.queue.submit(im.commands);

  auto const end = ::std::chrono::steady_clock::now();
  im.stats.frame_ms =
    ::std::chrono::duration<double, std::milli>(end - start).count();
}

void
Renderer::orbit(float dx, float dy) {
  impl_->yaw -= dx * 0.005f;
  impl_->pitch = ::std::clamp(impl_->pitch + dy * 0.005f, -0.5f, 0.9f);
}

void
Renderer::zoom(float amount) {
  impl_->distance = ::std::clamp(impl_->distance * (1.0f - amount * 0.1f), 2.2f, 9.0f);
}

void
Renderer::set_auto_rotate(bool on) { impl_->auto_rotate = on; }
bool
Renderer::auto_rotate() const { return impl_->auto_rotate; }

void
Renderer::set_shadows(bool on) { impl_->shadows = on; }
bool
Renderer::shadows() const { return impl_->shadows; }

void
Renderer::set_bounce(bool on) { impl_->bounce = on; }
bool
Renderer::bounce() const { return impl_->bounce; }

int
Renderer::width() const { return impl_->width; }

int
Renderer::height() const { return impl_->height; }

Renderer::Info
Renderer::info() const {
  return { MATERIAL_COUNT, impl_->triangles };
}

Renderer::Stats
Renderer::stats() const { return impl_->stats; }

::gl::Tracing const &
Renderer::tracing() const { return impl_->tracing; }

} // namespace cbox
