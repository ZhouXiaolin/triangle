#include "ddgi_renderer.hpp"
#include "probes.hpp"
#include "../vct/scene.hpp"

#include <softgl/softgl.hpp>
#include <chrono>
#include <stdexcept>

namespace ddgi {
namespace {

using ::gl::vec4;
using ::gl::mat4;
using Clock = std::chrono::steady_clock;
constexpr unsigned MASK_SOLID = 1;
constexpr unsigned MASK_GLASS = 2;
constexpr unsigned MASK_LIGHT = 4;
constexpr unsigned MASK_OCCLUDER = MASK_SOLID | MASK_GLASS;
constexpr unsigned MASK_ALL = MASK_OCCLUDER | MASK_LIGHT;
constexpr float EPSILON = 0.0001f;

double milliseconds(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

vec3 albedo(unsigned id) {
  return vec3(vct::ALBEDO[id][0], vct::ALBEDO[id][1], vct::ALBEDO[id][2]);
}

vec3 refract(vec3 direction, vec3 normal, float eta) {
  float cosine = ::gl::dot(normal, direction);
  float k = 1.0f - eta * eta * (1.0f - cosine * cosine);
  return k < 0.0f ? vec3(0.0f)
                  : direction * eta - normal * (eta * cosine + std::sqrt(k));
}

vec3 offset_origin(vec3 p, vec3 geometric_normal, vec3 outgoing) {
  float side = ::gl::dot(geometric_normal, outgoing) < 0.0f ? -1.0f : 1.0f;
  return p + geometric_normal * (side * 4.0f * EPSILON);
}

bool trace(::gl::RayQuery& query, ::gl::Tracing const& scene,
           vec3 origin, vec3 direction, unsigned mask = MASK_ALL,
           float distance = MAX_DISTANCE) {
  query.initialize(scene, ::gl::RayQuery::FlagOpaque, mask, origin,
                   EPSILON, direction, distance);
  query.proceed();
  return query.committed();
}

constexpr unsigned LIGHT_SAMPLES = 32;
constexpr unsigned GLOSSY_SAMPLES = 16;
constexpr unsigned HISTORY_FRAMES = 4;
// Calibrate the emitter to the shared scene's exposure at the default intensity.
constexpr float LAMP_RADIANCE = 16.0f;

// Cache material-local lobe samples. Only the tangent frame depends on a hit.
auto const GLOSSY_DIRECTIONS = [] {
  std::array<std::array<vec3, GLOSSY_SAMPLES>, vct::MATERIAL_COUNT> result;
  for (unsigned id = 0; id < vct::MATERIAL_COUNT; ++id) {
    float exponent = 65.0f / (1.0f + 0.25f * vct::SPECULAR_DIFFUSION[id]);
    for (unsigned i = 0; i < GLOSSY_SAMPLES; ++i) {
      float cosine = std::pow((float(i) + 0.5f) / GLOSSY_SAMPLES, 1.0f / (exponent + 1.0f));
      float sine = std::sqrt(std::max(1.0f - cosine * cosine, 0.0f));
      float angle = float(i) * 2.39996323f;
      result[id][i] = vec3(sine * std::cos(angle), sine * std::sin(angle), cosine);
    }
  }
  return result;
}();

struct Lighting {
  ::gl::Tracing scene;
  ProbeGrid grid;
  std::array<vec3, LIGHT_SAMPLES> light_points;
  vec3 light_normal;
  float light_area = 0.0f;
  float intensity = 1.0f;
  bool shadows = true;
  bool gi = true;
  bool specular = true;
  unsigned frame_slot = 0;
  unsigned frame_count = 1;

  vec3 transmittance(vec3 p, vec3 direction, float distance) const {
    if (!shadows) return vec3(1.0f);
    // Tinted opacity per glass interface. The straight segment approximates
    // transmission through the head; it carries no refracted caustics.
    auto const glass = vct::GLASS_BUNNY;
    vec3 glass_layer = vec3(1.0f) - (vec3(2.0f) - albedo(glass)) * vct::OPACITY[glass];
    vec3 transmission(1.0f);
    ::gl::RayQuery query;
    float start = 4.0f * EPSILON;
    while (start < distance - EPSILON) {
      query.initialize(scene, ::gl::RayQuery::FlagOpaque, MASK_OCCLUDER, p,
                       start, direction, distance - EPSILON);
      query.proceed();
      if (!query.committed()) break;
      if (query.instance() != glass) return vec3(0.0f);
      transmission *= glass_layer;
      start = query.t() + 4.0f * EPSILON;
    }
    return transmission;
  }

  // Uniform area samples. The emitter cosine and inverse square distance
  // convert the area measure to solid angle at the receiving surface.
  vec3 direct(vec3 p, vec3 n, unsigned count, unsigned offset,
              float diffuse, float specular_weight = 0.0f, float exponent = 1.0f,
              vec3 reflected = vec3(0.0f), vec3 refracted = vec3(0.0f)) const {
    if (intensity == 0.0f) return vec3(0.0f);
    vec3 sum(0.0f);
    for (unsigned i = 0; i < count; ++i) {
      vec3 delta = light_points[offset + i] - p;
      float r2 = ::gl::dot(delta, delta);
      if (r2 <= EPSILON * EPSILON) continue;
      float distance = std::sqrt(r2);
      vec3 direction = delta / distance;
      float lamp_cosine = -::gl::dot(light_normal, direction);
      if (lamp_cosine <= 0.0f) continue;
      float response = diffuse * std::max(::gl::dot(n, direction), 0.0f);
      if (specular_weight > 0.0f) {
        float angle = std::max(::gl::dot(reflected, direction), ::gl::dot(refracted, direction));
        response += specular_weight * std::pow(std::max(angle, 0.0f), exponent);
      }
      if (response > 0.0f)
        sum += transmittance(p, direction, distance) * (lamp_cosine * response / r2);
    }
    return sum * (intensity * LAMP_RADIANCE * light_area / (PI * float(count)));
  }

  // VCT's radiance cache stores lit surface colour for every material,
  // including the metal and translucent body. Use that same approximation
  // at secondary hits, with DDGI supplying its diffuse incident light.
  // Recursive perfect mirrors would change the reference materials.
  vec3 hit_radiance(Probe const* probes, vec3 p, vec3 n, vec3 view,
                    unsigned id, bool indirect, unsigned count, unsigned offset) const {
    if (id == vct::LIGHT)
      return ::gl::dot(light_normal, view) > 0.0f ? vec3(intensity * LAMP_RADIANCE) : vec3(0.0f);
    vec3 light = direct(p, n, count, offset, 1.0f);
    if (indirect)
      light += grid.sample(probes, p, n, view) / PI;
    return albedo(id) * light;
  }

  vec3 radiance(Probe const* probes, vec3 origin, vec3 direction,
                bool indirect, unsigned light_offset, float* probe_distance = nullptr) const {
    vec3 result(0.0f);
    float transmission = 1.0f;
    for (unsigned layer = 0; layer < 4; ++layer) {
      ::gl::RayQuery query;
      if (!trace(query, scene, origin, direction)) break;
      vec3 geometric = query.normal();
      bool backface = ::gl::dot(geometric, direction) > 0.0f;
      if (layer == 0 && probe_distance) {
        *probe_distance = backface ? query.t() * 0.2f : query.t();
        if (backface) break;
      }
      vec3 n = query.shading_normal();
      if (::gl::dot(n, direction) > 0.0f) n = -n;
      unsigned id = query.instance();
      if (probe_distance && id == vct::LIGHT) break;
      float opacity = vct::OPACITY[id];
      float diffuse = probe_distance ? vct::DIFFUSE_REFLECTIVITY[id] : 1.0f;
      if (diffuse > 0.0f)
        result += hit_radiance(probes, query.position(), n, -direction, id, indirect,
                               probe_distance ? 4u : 1u, light_offset)
                * (transmission * opacity * diffuse);
      transmission *= 1.0f - opacity;
      if (transmission <= 0.01f) break;
      origin = offset_origin(query.position(), geometric, direction);
    }
    return result;
  }

  vec3 surface(Probe const* probes, vec3 eye, vec3 p, vec3 n, vec3 wi,
                unsigned id) const {
    if (id == vct::LIGHT)
      return ::gl::dot(light_normal, wi) < 0.0f ? vec3(intensity * LAMP_RADIANCE) : vec3(0.0f);
    vec3 geometric = n;
    if (specular && vct::REFLECTIVITY[id] > 0.0f) {
      ::gl::RayQuery query;
      if (trace(query, scene, eye, wi, MASK_ALL, 10.0f)) {
        p = query.position();
        geometric = query.normal();
        n = query.shading_normal();
      }
    }
    if (::gl::dot(geometric, wi) > 0.0f) geometric = -geometric;
    if (::gl::dot(n, wi) > 0.0f) n = -n;
    float diffusion = vct::SPECULAR_DIFFUSION[id];
    float kd = vct::DIFFUSE_REFLECTIVITY[id];
    float transparency = vct::TRANSPARENCY[id];
    vec3 reflected = ::gl::normalize(::gl::reflect(wi, n));
    vec3 refracted = refract(wi, n, 1.0f / 1.4f);
    unsigned light_count = LIGHT_SAMPLES / frame_count;
    unsigned light_offset = frame_slot * light_count;
    vec3 color = albedo(id) * direct(p, n, light_count, light_offset,
      kd * (1.0f - transparency), 4.0f * vct::REFLECTIVITY[id],
      65.0f / (1.0f + 0.25f * diffusion), reflected, refracted * transparency);
    if (gi && kd > 0.0f)
      color += albedo(id) * grid.sample(probes, p, n, -wi) * (kd / PI);
    if (!specular || vct::REFLECTIVITY[id] <= 0.0f) return color;

    bool glass = id == vct::GLASS_BUNNY;
    vec3 axis = glass ? ::gl::normalize(refracted) : reflected;
    vec3 origin = offset_origin(p, geometric, axis);
    vec3 glossy(0.0f);
    vec3 tangent = ::gl::normalize(::gl::cross(axis,
      std::fabs(axis.y) < 0.9f ? vec3(0.0f, 1.0f, 0.0f) : vec3(1.0f, 0.0f, 0.0f)));
    vec3 bitangent = ::gl::cross(axis, tangent);
    unsigned glossy_count = GLOSSY_SAMPLES / frame_count;
    for (unsigned i = 0; i < glossy_count; ++i) {
      unsigned sample = frame_slot * glossy_count + i;
      vec3 local = GLOSSY_DIRECTIONS[id][sample];
      vec3 direction = tangent * local.x + bitangent * local.y + axis * local.z;
      if (!glass && ::gl::dot(direction, geometric) <= 0.0f)
        direction = ::gl::reflect(direction, geometric);
      glossy += radiance(probes, origin, direction, gi, sample * (LIGHT_SAMPLES / GLOSSY_SAMPLES));
    }
    glossy = glossy / float(glossy_count);
    if (id == vct::DRAGON)
      glossy *= 0.25f * std::pow(1.0f + diffusion, 1.8f);
    vec3 tint = glass ? (albedo(id) + vec3(1.0f)) * 0.5f
                      : albedo(id) * vct::REFLECTIVITY[id];
    return color + tint * glossy;
  }
};

struct RaySample {
  vec3 radiance = vec3(0.0f);
  float distance = MAX_DISTANCE;
};

template<typename T>
struct TraceProbes {
  COMPUTE_SHADER(TraceProbes, T, 32);
  UNIFORM(lighting, Lighting);
  UNIFORM(rayCount, unsigned);
  BUFFER(previous, Probe const*);
  BUFFER(directions, ::gl::vec3 const*);
  BUFFER(samples, RaySample*);

  GROUP_MAIN() {
    unsigned i = gl_GlobalInvocationID.x;
    unsigned probe = i / rayCount;
    if (probe >= lighting.grid.count())
      co_return;
    samples[i] = RaySample();
    if (!previous[probe].active)
      co_return;
    vec3 origin = lighting.grid.position(probe);
    vec3 direction = directions[i % rayCount];
    // Back faces close the distance field but contribute no radiance.
    unsigned light_offset = (i % rayCount) % (LIGHT_SAMPLES / 4) * 4;
    samples[i].radiance = lighting.radiance(previous, origin, direction, true, light_offset,
                                            &samples[i].distance);
    co_return;
  }
};

template<typename T>
struct BlendProbes {
  COMPUTE_SHADER(BlendProbes, T, 32);
  UNIFORM(probeCount, unsigned);
  UNIFORM(rayCount, unsigned);
  UNIFORM(hysteresis, float);
  BUFFER(previous, Probe const*);
  BUFFER(next, Probe*);
  BUFFER(samples, RaySample const*);
  BUFFER(weights, float const*);

  GROUP_MAIN() {
    unsigned p = gl_GlobalInvocationID.x;
    if (p >= probeCount)
      co_return;
    next[p].active = previous[p].active;
    if (!next[p].active)
      co_return;
    auto blend = [&]<unsigned N, typename V>(OctMap<N, V> const& old,
                                              OctMap<N, V>& output,
                                              unsigned offset, auto read) {
      for (unsigned texel = 0; texel < N * N; ++texel) {
        V value(0.0f);
        for (unsigned ray = 0; ray < rayCount; ++ray)
          value += read(samples[p * rayCount + ray]) * weights[(offset + texel) * rayCount + ray];
        output.texels[texel] = old.texels[texel] * hysteresis + value * (1.0f - hysteresis);
      }
    };
    blend(previous[p].irradiance, next[p].irradiance, 0,
          [](RaySample const& s) { return s.radiance; });
    blend(previous[p].distance, next[p].distance, IRRADIANCE_RES * IRRADIANCE_RES,
          [](RaySample const& s) { return vec2(s.distance, s.distance * s.distance); });
    co_return;
  }
};

struct Camera {
  vec3 eye, right, up, forward;
  float tan_half = std::tan(70.0f * PI / 360.0f);
  float aspect = 1.0f;
  unsigned width = 660, height = 660;

  vec3 ray(unsigned i, unsigned j) const {
    float x = (2.0f * (float(i) + 0.5f) / width - 1.0f) * tan_half * aspect;
    float y = (1.0f - 2.0f * (float(j) + 0.5f) / height) * tan_half;
    return right * x + up * y + forward;
  }
};

template<typename T>
struct Task {
  TASK_SHADER(Task, T);
  void main() { gl_TaskCount = 1; }
};

template<typename T>
struct Mesh {
  MESH_SHADER(Mesh, T);
  static constexpr unsigned triangles_per_group = 32;
  static constexpr unsigned gl_MaxVertices = 3 * triangles_per_group;
  UNIFORM(mvp, mat4);
  UNIFORM(positions, vec3*);
  UNIFORM(normals, vec3*);
  UNIFORM(materials, float*);
  UNIFORM(triangleCount, unsigned);
  VARYING_OUT(vNormal, vec3);
  VARYING_OUT(vMaterial, T);

  void main() {
    unsigned start = gl_WorkGroupID.x * triangles_per_group;
    unsigned count = std::min(triangles_per_group, triangleCount - start);
    gl_VertexCount = count * 3;
    for (unsigned i = 0; i < count * 3; ++i) {
      unsigned v = start * 3 + i;
      gl_Position[i] = mvp * vec4(positions[v], T(1.0));
      vNormal[i] = normals[v];
      vMaterial[i] = materials[v];
    }
  }
};

template<typename T>
struct Fragment {
  FRAGMENT_SHADER(Fragment, T);
  VARYING(vNormal, vec3);
  VARYING(vMaterial, ::gl::lane::f);
  void main() { gl_FragColor = vec4(vNormal, vMaterial); }
};

void write_color(unsigned char* dst, vec3 color) {
  // Match the reference VCT display transform: gamma only.
  for (int c = 0; c < 3; ++c) {
    float x = std::max(color.comp(c), 0.0f);
    dst[2 - c] = ::gl::unorm8(std::pow(x, 1.0f / 2.2f));
  }
  dst[3] = 255;
}

template<typename T>
struct Shade {
  COMPUTE_SHADER(Shade, T, 32);
  UNIFORM(camera, Camera);
  UNIFORM(lighting, Lighting);
  BUFFER(probes, Probe const*);
  BUFFER(gbuffer, float const*);
  BUFFER(depth, float const*);
  BUFFER(color, unsigned char*);
  BUFFER(history, vec3*);
  UNIFORM(historyAge, unsigned);
  static constexpr unsigned pixels_per_invocation = 8;

  GROUP_MAIN() {
    unsigned start = gl_GlobalInvocationID.x * pixels_per_invocation;
    unsigned end = std::min(start + pixels_per_invocation, camera.width * camera.height);
    for (unsigned i = start; i < end; ++i) {
      unsigned x = i % camera.width, y = i / camera.width;
      float inv = depth[(camera.height - 1 - y) * camera.width + x];
      if (inv <= 0.0f) {
        color[i * 4] = 16; color[i * 4 + 1] = 18;
        color[i * 4 + 2] = 20; color[i * 4 + 3] = 255;
        continue;
      }
      vec3 ray = camera.ray(x, y);
      vec3 p = camera.eye + ray / inv;
      vec3 n = ::gl::normalize(vec3(gbuffer[i * 4], gbuffer[i * 4 + 1], gbuffer[i * 4 + 2]));
      unsigned id = unsigned(std::clamp(gbuffer[i * 4 + 3], 0.0f, float(vct::MATERIAL_COUNT - 1)) + 0.5f);
      vec3 value = lighting.surface(probes, camera.eye, p, n, ::gl::normalize(ray), id);
      if (lighting.frame_count > 1) {
        unsigned slot = historyAge % HISTORY_FRAMES;
        history[slot * camera.width * camera.height + i] = value;
        unsigned count = std::min(historyAge + 1, HISTORY_FRAMES);
        value = vec3(0.0f);
        for (unsigned h = 0; h < count; ++h)
          value += history[h * camera.width * camera.height + i];
        value = value / float(count);
      }
      write_color(color + i * 4, value);
    }
    co_return;
  }
};

using Program = ::gl::RenderProgram<float, Task, Mesh, Fragment>;

} // namespace

struct Renderer::Impl {
  unsigned width, height, ray_count, triangle_count = 0, probe_count = 0;
  unsigned updates = 0, active_probes = 0;
  std::vector<vec3> positions, normals, directions;
  std::vector<float> materials, gbuffer, weights;
  std::vector<Probe> history[2];
  std::vector<RaySample> samples;
  std::vector<vec3> shade_history;
  vec3* shade_history_ptr = nullptr;
  unsigned shade_age = 0;
  bool temporal = true, camera_dirty = false;
  unsigned current = 0;
  ::gl::TracingBuilder builder;
  Lighting lighting;
  Camera camera;
  ::gl::Context context;
  ::gl::PipelineState state;
  std::unique_ptr<Program> geometry;
  ::gl::ComputeProgram<float, TraceProbes> trace_pass;
  ::gl::ComputeProgram<float, BlendProbes> blend_pass;
  ::gl::ComputeProgram<float, Shade> shade_pass;
  vec3* positions_ptr = nullptr;
  vec3* normals_ptr = nullptr;
  float* materials_ptr = nullptr;
  Probe const* previous_ptr = nullptr;
  Probe* next_ptr = nullptr;
  RaySample* samples_ptr = nullptr;
  RaySample const* samples_read = nullptr;
  vec3 const* directions_ptr = nullptr;
  float const* weights_ptr = nullptr;
  float const* gbuffer_ptr = nullptr;
  float const* depth_ptr = nullptr;
  unsigned char* color_ptr = nullptr;
  float hysteresis = 0.0f;
  float yaw = 0.0f, pitch = 0.0f, distance = 2.4f;
  bool auto_rotate = false, show_probes = false;
  Stats stats;

  void build(std::string const& assets);
  void reset();
  void update();
  void overlay();
};

void Renderer::Impl::build(std::string const& assets) {
  auto start = Clock::now();
  cbox::Mesh meshes[vct::MATERIAL_COUNT];
  if (!vct::load_scene(assets, vct::REFERENCE_PLACEMENTS,
                       std::size(vct::REFERENCE_PLACEMENTS), meshes))
    throw std::runtime_error("ddgi: cannot load VCT assets from " + assets);
  for (unsigned m = 0; m < vct::MATERIAL_COUNT; ++m) {
    auto const& mesh = meshes[m];
    if (mesh.triangles() == 0)
      throw std::runtime_error("ddgi: empty scene material " + std::to_string(m));
    unsigned id = builder.add_mesh(mesh.position.data(), unsigned(mesh.position.size()),
                                  mesh.index.data(), unsigned(mesh.triangles()), mesh.normal.data());
    unsigned mask = m == vct::LIGHT ? MASK_LIGHT
                  : m == vct::GLASS_BUNNY ? MASK_GLASS : MASK_SOLID;
    builder.add_instance(id, mat4(1.0f), mask);
    for (unsigned index : mesh.index) {
      positions.push_back(mesh.position[index]);
      normals.push_back(mesh.normal[index]);
      materials.push_back(float(m));
    }
  }
  auto const& lamp = meshes[vct::LIGHT];
  // The shared lamp mesh is a rectangle split across its diagonal.
  vec3 const corners[] = {lamp.position[lamp.index[0]], lamp.position[lamp.index[1]],
                          lamp.position[lamp.index[2]]};
  unsigned corner = 0;
  float longest = 0.0f;
  for (unsigned i = 0; i < 3; ++i) {
    vec3 diagonal = corners[(i + 1) % 3] - corners[(i + 2) % 3];
    float length_sq = ::gl::dot(diagonal, diagonal);
    if (length_sq > longest) {
      longest = length_sq;
      corner = i;
    }
  }
  vec3 edge_u = corners[(corner + 1) % 3] - corners[corner];
  vec3 edge_v = corners[(corner + 2) % 3] - corners[corner];
  vec3 area_normal = ::gl::cross(edge_u, edge_v);
  lighting.light_area = ::gl::length(area_normal);
  if (lighting.light_area <= EPSILON)
    throw std::runtime_error("ddgi: degenerate lamp mesh");
  lighting.light_normal = area_normal / lighting.light_area;
  for (unsigned i = 0; i < LIGHT_SAMPLES; ++i) {
    // Low-discrepancy sequence. Each temporal subset spans both lamp axes.
    float u = std::fmod(0.5f + float(i + 1) * 0.754877666f, 1.0f);
    float v = std::fmod(0.5f + float(i + 1) * 0.569840291f, 1.0f);
    lighting.light_points[i] = corners[corner] + edge_u * u + edge_v * v;
  }
  auto loaded = Clock::now();
  builder.build();
  lighting.scene = builder.tracing();
  stats.load_ms = milliseconds(start, loaded);
  triangle_count = unsigned(positions.size() / 3);
  unsigned groups = (triangle_count + Mesh<float>::triangles_per_group - 1) / Mesh<float>::triangles_per_group;
  geometry = std::make_unique<Program>(groups, 1);
  positions_ptr = positions.data(); normals_ptr = normals.data(); materials_ptr = materials.data();
  geometry->uniform.set("positions", &positions_ptr);
  geometry->uniform.set("normals", &normals_ptr);
  geometry->uniform.set("materials", &materials_ptr);
  geometry->uniform.set("triangleCount", &triangle_count);
  state.cull = ::gl::Cull::None;

  probe_count = lighting.grid.count();
  for (auto& h : history)
    h.resize(probe_count);
  // Fixed rays classify probes inside geometry once. The scene is static;
  // lighting remains dynamic. Inactive probes never enter interpolation.
  for (unsigned p = 0; p < probe_count; ++p) {
    unsigned backfaces = 0;
    for (unsigned r = 0; r < 32; ++r) {
      vec3 dir = fibonacci_direction(r, 32);
      ::gl::RayQuery query;
      if (trace(query, lighting.scene, lighting.grid.position(p), dir)
          && ::gl::dot(query.normal(), dir) > 0.0f)
        ++backfaces;
    }
    history[0][p].active = backfaces <= 8;
    active_probes += history[0][p].active ? 1 : 0;
  }
  reset();
  directions.resize(ray_count);
  samples.resize(std::size_t(probe_count) * ray_count);
  weights.resize((IRRADIANCE_RES * IRRADIANCE_RES + DISTANCE_RES * DISTANCE_RES) * ray_count);
  samples_ptr = samples.data(); samples_read = samples.data();
  directions_ptr = directions.data(); weights_ptr = weights.data();
  trace_pass.uniform.set("lighting", &lighting);
  trace_pass.uniform.set("rayCount", &ray_count);
  trace_pass.buffer.set("previous", &previous_ptr);
  trace_pass.buffer.set("directions", &directions_ptr);
  trace_pass.buffer.set("samples", &samples_ptr);
  blend_pass.uniform.set("probeCount", &probe_count);
  blend_pass.uniform.set("rayCount", &ray_count);
  blend_pass.uniform.set("hysteresis", &hysteresis);
  blend_pass.buffer.set("previous", &previous_ptr);
  blend_pass.buffer.set("next", &next_ptr);
  blend_pass.buffer.set("samples", &samples_read);
  blend_pass.buffer.set("weights", &weights_ptr);
  shade_pass.uniform.set("camera", &camera);
  shade_pass.uniform.set("lighting", &lighting);
  shade_pass.buffer.set("probes", &previous_ptr);
  shade_pass.buffer.set("gbuffer", &gbuffer_ptr);
  shade_pass.buffer.set("depth", &depth_ptr);
  shade_pass.buffer.set("color", &color_ptr);
  shade_history.resize(std::size_t(width) * height * HISTORY_FRAMES);
  shade_history_ptr = shade_history.data();
  shade_pass.buffer.set("history", &shade_history_ptr);
  shade_pass.uniform.set("historyAge", &shade_age);
  gbuffer.resize(std::size_t(width) * height * 4);
  stats.build_ms = milliseconds(loaded, Clock::now());
}

void Renderer::Impl::reset() {
  for (unsigned p = 0; p < probe_count; ++p) {
    bool active = history[0][p].active;
    for (auto& h : history) {
      h[p] = Probe();
      h[p].active = active;
      h[p].distance.texels.fill(vec2(MAX_DISTANCE, MAX_DISTANCE * MAX_DISTANCE));
    }
  }
  current = 0;
  updates = 0;
  shade_age = 0;
}

void Renderer::Impl::update() {
  auto start = Clock::now();
  // A deterministic rotation changes the samples without shared random state.
  mat4 rotation = ::gl::rotate(mat4(1.0f), float(updates % 1024) * 2.399963f,
                                ::gl::normalize(vec3(0.3f, 0.7f, 0.2f)));
  for (unsigned r = 0; r < ray_count; ++r)
    directions[r] = rotation * vec4(fibonacci_direction(r, ray_count), 0.0f);
  constexpr unsigned irr_texels = IRRADIANCE_RES * IRRADIANCE_RES;
  for (unsigned t = 0; t < irr_texels + DISTANCE_RES * DISTANCE_RES; ++t) {
    vec3 n = t < irr_texels ? OctMap<IRRADIANCE_RES, vec3>::direction(t)
                           : OctMap<DISTANCE_RES, vec2>::direction(t - irr_texels);
    float total = 0.0f;
    for (unsigned r = 0; r < ray_count; ++r) {
      float w = std::max(::gl::dot(n, directions[r]), 0.0f);
      // Sharper distance lobes preserve occluders around each probe.
      weights[t * ray_count + r] = t < irr_texels ? w : std::pow(w, 32.0f);
      total += weights[t * ray_count + r];
    }
    // Irradiance uses the sphere Monte Carlo measure. Distance uses a
    // normalized directional average. Both factors are shared by all probes.
    float scale = t < irr_texels ? 4.0f * PI / float(ray_count) : 1.0f / total;
    for (unsigned r = 0; r < ray_count; ++r)
      weights[t * ray_count + r] *= scale;
  }
  previous_ptr = history[current].data();
  next_ptr = history[1 - current].data();
  hysteresis = updates == 0 ? 0.0f : 0.9f;
  context.dispatch(trace_pass, (probe_count * ray_count + 31) / 32);
  // Dispatch completes before blending, which reads only the old field.
  context.dispatch(blend_pass, (probe_count + 31) / 32);
  current = 1 - current;
  previous_ptr = history[current].data();
  ++updates;
  stats.probe_ms = milliseconds(start, Clock::now());
}

void Renderer::Impl::overlay() {
  // Small depth-tested markers show active probes and their stored light.
  for (unsigned p = 0; p < probe_count; ++p) {
    vec3 relative = lighting.grid.position(p) - camera.eye;
    float z = ::gl::dot(relative, camera.forward);
    if (z <= 0.05f)
      continue;
    int cx = int((::gl::dot(relative, camera.right) / (z * camera.tan_half * camera.aspect) + 1.0f) * width * 0.5f);
    int cy = int((1.0f - ::gl::dot(relative, camera.up) / (z * camera.tan_half)) * height * 0.5f);
    for (int y = std::max(cy - 3, 0); y <= std::min(cy + 3, int(height) - 1); ++y) {
      for (int x = std::max(cx - 3, 0); x <= std::min(cx + 3, int(width) - 1); ++x) {
        if ((x - cx) * (x - cx) + (y - cy) * (y - cy) > 9)
          continue;
        if (depth_ptr[(height - 1 - y) * width + x] > 1.0f / (z - 0.02f))
          continue;
        vec3 c = previous_ptr[p].active
          ? previous_ptr[p].irradiance.sample(::gl::normalize(-relative)) / PI + vec3(0.08f)
          : vec3(1.0f, 0.0f, 0.0f);
        write_color(color_ptr + (y * width + x) * 4, c);
      }
    }
  }
}

Renderer::Renderer(std::string assets, int width, int height, unsigned dim, unsigned rays)
  : impl_(std::make_unique<Impl>()) {
  if (width <= 0 || height <= 0 || width > 4096 || height > 4096)
    throw std::invalid_argument("ddgi: image dimensions must be in [1, 4096]");
  if (dim < 2 || dim > 24 || rays < 32 || rays > 512)
    throw std::invalid_argument("ddgi: probe dimension must be in [2, 24], rays in [32, 512]");
  impl_->width = unsigned(width); impl_->height = unsigned(height);
  impl_->ray_count = rays;
  impl_->lighting.grid.dim = dim;
  impl_->lighting.grid.spacing = 1.84f / float(dim - 1);
  impl_->build(assets);
}
Renderer::~Renderer() = default;

void Renderer::render(unsigned char (*bgra)[4], float dt) {
  if (!bgra)
    throw std::invalid_argument("ddgi: null output buffer");
  auto& im = *impl_;
  auto start = Clock::now();
  im.update();
  if (im.auto_rotate)
    im.yaw += std::clamp(dt, 0.0f, 0.1f) * 0.2f;
  vec3 target(0.0f, 0.06f, 0.0f);
  float cp = std::cos(im.pitch);
  im.camera.eye = target + vec3(cp * std::sin(im.yaw), std::sin(im.pitch), cp * std::cos(im.yaw)) * im.distance;
  im.camera.forward = ::gl::normalize(target - im.camera.eye);
  im.camera.right = ::gl::normalize(::gl::cross(im.camera.forward, vec3(0.0f, 1.0f, 0.0f)));
  im.camera.up = ::gl::cross(im.camera.right, im.camera.forward);
  im.camera.aspect = float(im.width) / im.height;
  im.camera.width = im.width; im.camera.height = im.height;
  mat4 mvp = ::gl::perspective(70.0f * PI / 180.0f, im.camera.aspect, 0.05f, 100.0f)
           * ::gl::lookAt(im.camera.eye, target, vec3(0.0f, 1.0f, 0.0f));
  im.geometry->uniform.set("mvp", &mvp);
  im.color_ptr = &bgra[0][0]; im.gbuffer_ptr = im.gbuffer.data();
  auto raster_start = Clock::now();
  im.context.set_target(im.width, im.height, nullptr, reinterpret_cast<float (*)[4]>(im.gbuffer.data()));
  im.depth_ptr = im.context.depth.data();
  im.context.clear_depth();
  im.context.draw(*im.geometry, im.geometry->mesh_groups, im.state);
  auto raster_end = Clock::now();
  im.lighting.frame_count = im.temporal && !im.camera_dirty && !im.auto_rotate ? HISTORY_FRAMES : 1;
  im.lighting.frame_slot = im.shade_age % im.lighting.frame_count;
  constexpr unsigned group_pixels = Shade<float>::gl_LocalSize * Shade<float>::pixels_per_invocation;
  im.context.dispatch(im.shade_pass, (im.width * im.height + group_pixels - 1) / group_pixels);
  // Keep four valid slots after warmup while cycling through the sample sets.
  if (im.lighting.frame_count == 1)
    im.shade_age = 0;
  else if (im.shade_age == 2 * HISTORY_FRAMES - 1)
    im.shade_age = HISTORY_FRAMES;
  else
    ++im.shade_age;
  im.camera_dirty = false;
  if (im.show_probes)
    im.overlay();
  auto end = Clock::now();
  im.stats.raster_ms = milliseconds(raster_start, raster_end);
  im.stats.shade_ms = milliseconds(raster_end, end);
  im.stats.frame_ms = milliseconds(start, end);
}

void Renderer::update_probes() {
  impl_->update();
  impl_->shade_age = 0;
}
void Renderer::reset_probes() { impl_->reset(); }
void Renderer::orbit(float dx, float dy) {
  impl_->shade_age = 0;
  impl_->camera_dirty = true;
  impl_->yaw -= dx * 0.005f;
  impl_->pitch = std::clamp(impl_->pitch + dy * 0.005f, -0.5f, 0.9f);
}
void Renderer::zoom(float amount) {
  impl_->shade_age = 0;
  impl_->camera_dirty = true;
  impl_->distance = std::clamp(impl_->distance * (1.0f - amount * 0.1f), 1.2f, 4.0f);
}
void Renderer::set_auto_rotate(bool on) { impl_->auto_rotate = on; }
bool Renderer::auto_rotate() const { return impl_->auto_rotate; }
void Renderer::set_gi(bool on) {
  if (impl_->lighting.gi != on)
    impl_->shade_age = 0;
  impl_->lighting.gi = on;
}
bool Renderer::gi() const { return impl_->lighting.gi; }
void Renderer::set_shadows(bool on) {
  if (impl_->lighting.shadows != on)
    impl_->shade_age = 0;
  impl_->lighting.shadows = on;
}
bool Renderer::shadows() const { return impl_->lighting.shadows; }
void Renderer::set_specular(bool on) {
  if (impl_->lighting.specular != on)
    impl_->shade_age = 0;
  impl_->lighting.specular = on;
}
bool Renderer::specular() const { return impl_->lighting.specular; }
void Renderer::set_show_probes(bool on) { impl_->show_probes = on; }
bool Renderer::show_probes() const { return impl_->show_probes; }
void Renderer::set_temporal(bool on) {
  impl_->temporal = on;
  impl_->shade_age = 0;
}
bool Renderer::temporal() const { return impl_->temporal; }
void Renderer::set_light(float intensity) {
  if (!std::isfinite(intensity) || intensity < 0.0f || intensity > 20.0f)
    throw std::invalid_argument("ddgi: light intensity must be in [0, 20]");
  if (impl_->lighting.intensity != intensity)
    impl_->shade_age = 0;
  impl_->lighting.intensity = intensity;
}
float Renderer::light() const { return impl_->lighting.intensity; }
int Renderer::width() const { return int(impl_->width); }
int Renderer::height() const { return int(impl_->height); }
Renderer::Info Renderer::info() const {
  auto const& im = *impl_;
  return {im.triangle_count, im.lighting.grid.dim, im.probe_count,
          im.active_probes, im.ray_count, im.updates};
}
Renderer::Stats Renderer::stats() const { return impl_->stats; }

} // namespace ddgi
