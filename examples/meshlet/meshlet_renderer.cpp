#include "meshlet_renderer.hpp"

#include "meshlet_builder.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

#include <softgl/softgl.hpp>

namespace meshlet {
namespace {

using vec3 = ::gl::vec3;
using vec4 = ::gl::vec4;
using mat4 = ::gl::mat4;

constexpr std::uint32_t kMaxClusterVertices = 64;
constexpr std::uint32_t kMaxClusterPrimitives = 126;

// One task workgroup handles one instance. It culls the clusters and emits
// one mesh workgroup per visible cluster, or one per visible primitive in
// the primitive pipeline. The payload carries the work item identity.
struct MeshPayload {
  unsigned instance;
  unsigned cluster;
};

inline vec3
palette(std::uint32_t cluster) {
  float seed = ::std::fmod(float(cluster) * 93.7351f, 1024.0f);
  vec3 color(::std::cos(seed) * 0.5f + 0.5f,
             ::std::cos(1.5707963f + seed) * 0.5f + 0.5f,
             ::std::cos(3.1415926f + seed) * 0.5f + 0.5f);
  return color * 0.7f + 0.18f;
}

inline mat4
translation(vec3 const& t) {
  mat4 m(1.0f);
  m[3] = vec4(t, 1.0f);
  return m;
}

inline void
extract_planes(mat4 const& m, vec4* planes) {
  auto row = [&](int r) {
    return vec4(m[0][r], m[1][r], m[2][r], m[3][r]);
  };

  vec4 r0 = row(0), r1 = row(1), r2 = row(2), r3 = row(3);

  planes[0] = r3 + r0;
  planes[1] = r3 - r0;
  planes[2] = r3 + r1;
  planes[3] = r3 - r1;
  planes[4] = r3 + r2;
  planes[5] = r3 - r2;

  for (int i = 0; i < 6; ++i)
    planes[i] = planes[i] / ::gl::length(vec3(planes[i]));
}

// Task stage: one workgroup per instance. The 32 invocations cull clusters in
// a strided loop and compact the survivors into shared memory. Invocation 0
// then emits one mesh workgroup per survivor. The payload copies the work item
// identity into the mesh queue.
template<typename T>
struct TaskStage {
  TASK_SHADER_GROUP(TaskStage, T, 32, 1, 1);
  TASK_PAYLOAD(meshlet::MeshPayload);

  static constexpr unsigned kMaxVisible = 256;

  UNIFORM(clusters, meshlet::Cluster const*);
  UNIFORM(models, mat4 const*);
  UNIFORM(camera, vec3);
  UNIFORM(planes, vec4 const*);
  UNIFORM(culling, unsigned);
  UNIFORM(cluster_count, unsigned);
  UNIFORM(primitive_mode, unsigned);
  UNIFORM(visible_out, unsigned*);

  SHARED(visible_flag, kMaxVisible, unsigned);
  SHARED(visible_list, kMaxVisible, unsigned);
  SHARED(visible_count, 1, unsigned);

  GROUP_MAIN() {
    // The indirect record supplies the base instance. gl_WorkGroupID.x is
    // local to that record, and gl_DrawID selects the record.
    unsigned instance = gl_BaseInstance + gl_WorkGroupID.x;
    unsigned local = gl_LocalInvocationIndex;

    mat4 model = models[instance];

    for (unsigned cluster_id = local;
         cluster_id < cluster_count && cluster_id < kMaxVisible;
         cluster_id += unsigned(gl_LocalSizeX)) {
      meshlet::Cluster const& cluster = clusters[cluster_id];

      vec3 center = vec3(model * vec4(vec3(cluster.bound_sphere), T(1)));
      float radius = cluster.bound_sphere.w;

      bool visible = true;

      if (culling & 2) {
        for (int i = 0; i < 6; ++i) {
          vec4 plane = planes[i];
          float distance = plane.x * center.x + plane.y * center.y
                         + plane.z * center.z + plane.w;
          if (distance + radius < 0.0f) {
            visible = false;
            break;
          }
        }
      }

      // Cull when the whole cone points away: dot(direction, axis) below
      // -sin(cone angle) means every normal in the cone faces away.
      if (visible && (culling & 1)) {
        float bound = cluster.normal_angle.w;
        if (bound > -1.0f) {
          vec3 axis = vec3(model * vec4(vec3(cluster.normal_angle), T(0)));
          vec3 direction = camera - center;
          if (::gl::dot(::gl::normalize(direction), ::gl::normalize(axis)) < bound)
            visible = false;
        }
      }

      visible_flag[cluster_id] = visible ? 1u : 0u;
    }

    co_await barrier();

    if (local == 0) {
      // Compact in cluster order, so the emission order matches a serial
      // scan. The expensive culling above is spread over the workgroup.
      unsigned count = 0;
      for (unsigned cluster_id = 0;
           cluster_id < cluster_count && cluster_id < kMaxVisible;
           ++cluster_id)
        if (visible_flag[cluster_id])
          visible_list[count++] = cluster_id;
      visible_count[0] = count;
    }

    co_await barrier();

    if (local != 0)
      co_return;

    unsigned count = visible_count[0];
    visible_out[instance] = count;

    for (unsigned i = 0; i < count; ++i) {
      unsigned cluster_id = visible_list[i];

      taskPayloadSharedEXT.instance = instance;
      taskPayloadSharedEXT.cluster = cluster_id;

      if (primitive_mode) {
        // One emission batch: the mesh workgroup index selects the primitive.
        EmitMeshTasks(clusters[cluster_id].num_primitives, 1, 1);
      } else {
        EmitMeshTasks(1, 1, 1);
      }
    }

    co_return;
  }
};

// Mesh stage: one mesh workgroup per visible cluster. The 8 invocations write
// disjoint vertices and primitives. Invocation 0 declares the output sizes,
// and the barrier orders that write before the other invocations proceed. The
// 64 vertices and 126 primitives are independent limits, and the rasterizer
// sees a triangle list only after clipping.
template<typename T>
struct MeshStage {
  MESH_SHADER_INDEXED_GROUP(MeshStage, T, 8, 1, 1);
  MESH_PAYLOAD(meshlet::MeshPayload);

  static constexpr std::size_t gl_MaxVertices = kMaxClusterVertices;
  static constexpr std::size_t gl_MaxPrimitives = kMaxClusterPrimitives;

  UNIFORM(clusters, meshlet::Cluster const*);
  UNIFORM(vertices, meshlet::ClusterVertex const*);
  UNIFORM(indices, unsigned const*);
  UNIFORM(models, mat4 const*);
  UNIFORM(mvps, mat4 const*);
  UNIFORM(camera, vec3);

  VARYING_OUT(vDirection, vec3);
  VARYING_OUT(vNormal, vec3);
  VARYING_OUT(vColor, vec3);

  GROUP_MAIN() {
    unsigned instance = taskPayloadSharedEXT.instance;
    unsigned cluster_id = taskPayloadSharedEXT.cluster;
    unsigned local = gl_LocalInvocationIndex;

    unsigned vertex_count = clusters[cluster_id].num_vertices;
    if (vertex_count > kMaxClusterVertices)
      vertex_count = kMaxClusterVertices;

    unsigned primitive_count = clusters[cluster_id].num_primitives;
    if (primitive_count > kMaxClusterPrimitives)
      primitive_count = kMaxClusterPrimitives;

    if (local == 0)
      SetMeshOutputsEXT(vertex_count, primitive_count);

    co_await barrier();

    meshlet::Cluster const& cluster = clusters[cluster_id];
    mat4 model = models[instance];
    mat4 mvp = mvps[instance];
    vec3 color = palette(cluster_id);

    for (unsigned v = local; v < vertex_count; v += unsigned(gl_LocalSizeX)) {
      meshlet::ClusterVertex const& cv = vertices[cluster.base_vertex + v];

      vec4 position = cv.position;
      vec4 world = model * position;

      gl_Position[v] = mvp * position;
      vDirection[v] = camera - vec3(world);
      vNormal[v] = vec3(model * vec4(vec3(cv.normal), T(0)));
      vColor[v] = color;
    }

    for (unsigned p = local; p < primitive_count; p += unsigned(gl_LocalSizeX)) {
      unsigned const* words = indices + cluster.base_index + (p >> 2) * 3;
      unsigned base = (p & 3) * 3;
      unsigned local_index[3];

      for (unsigned c = 0; c < 3; ++c) {
        unsigned byte = base + c;
        local_index[c] = (words[byte >> 2] >> ((byte & 3) * 8)) & 0xff;
      }

      gl_PrimitiveTriangleIndicesEXT[p] =
        uvec3(local_index[0], local_index[1], local_index[2]);
    }

    co_return;
  }
};

// Primitive stage: one mesh workgroup per triangle. The task emits a
// workgroup for every primitive of a visible cluster, so this path draws the
// same geometry with a different amount of work per workgroup.
template<typename T>
struct PrimitiveMeshStage {
  MESH_SHADER_INDEXED(PrimitiveMeshStage, T);
  MESH_PAYLOAD(meshlet::MeshPayload);

  static constexpr std::size_t gl_MaxVertices = 3;
  static constexpr std::size_t gl_MaxPrimitives = 1;

  UNIFORM(clusters, meshlet::Cluster const*);
  UNIFORM(vertices, meshlet::ClusterVertex const*);
  UNIFORM(indices, unsigned const*);
  UNIFORM(models, mat4 const*);
  UNIFORM(mvps, mat4 const*);
  UNIFORM(camera, vec3);

  VARYING_OUT(vDirection, vec3);
  VARYING_OUT(vNormal, vec3);
  VARYING_OUT(vColor, vec3);

  void
  main() {
    unsigned instance = taskPayloadSharedEXT.instance;
    unsigned cluster_id = taskPayloadSharedEXT.cluster;
    unsigned primitive_index = gl_WorkGroupID.x;

    meshlet::Cluster const& cluster = clusters[cluster_id];
    if (primitive_index >= cluster.num_primitives) {
      gl_VertexCount = 0;
      gl_PrimitiveCount = 0;
      return;
    }

    mat4 model = models[instance];
    mat4 mvp = mvps[instance];
    vec3 color = palette(cluster_id);

    unsigned const* words = indices + cluster.base_index + (primitive_index >> 2) * 3;
    unsigned w[3] = {words[0], words[1], words[2]};

    unsigned base = (primitive_index & 3) * 3;
    unsigned local[3];
    for (unsigned c = 0; c < 3; ++c) {
      unsigned byte = base + c;
      local[c] = (w[byte >> 2] >> ((byte & 3) * 8)) & 0xff;
    }

    for (unsigned c = 0; c < 3; ++c) {
      meshlet::ClusterVertex const& v = vertices[cluster.base_vertex + local[c]];

      vec4 position = v.position;
      vec4 world = model * position;

      gl_Position[c] = mvp * position;
      vDirection[c] = camera - vec3(world);
      vNormal[c] = vec3(model * vec4(vec3(v.normal), T(0)));
      vColor[c] = color;
    }

    gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);
    gl_VertexCount = 3;
    gl_PrimitiveCount = 1;
  }
};

template<typename T>
struct FragmentStage {
  FRAGMENT_SHADER(FragmentStage, T);

  VARYING(vDirection, vec3);
  VARYING(vNormal, vec3);
  VARYING(vColor, vec3);

  void
  main() {
    using ::gl::lane::f;

    auto direction = ::gl::lane::normalize(vDirection);
    auto normal = ::gl::lane::normalize(vNormal);
    auto nd = ::gl::lane::dot(normal, direction);
    auto diffuse = ::gl::lane::max(nd, f(T(0)));
    auto reflected = normal * (nd * T(2)) - direction;

    // (max(dot(r, d), 0))^16 by repeated squaring.
    auto s = ::gl::lane::max(::gl::lane::dot(reflected, direction), f(T(0)));
    auto s2 = s * s;
    auto s4 = s2 * s2;
    auto specular = s4 * s4;

    auto lit = vColor * (f(T(0.16)) + f(T(0.84)) * diffuse);
    auto gloss = specular * f(T(0.55));

    gl_FragColor = ::gl::lane::vec<4>(lit.x + gloss, lit.y + gloss,
                                      lit.z + gloss, f(T(1)));
  }
};

using ClusterProgram = ::gl::RenderProgram<float, TaskStage, MeshStage, FragmentStage>;
using PrimitiveProgram = ::gl::RenderProgram<float, TaskStage, PrimitiveMeshStage, FragmentStage>;

} // namespace

struct Renderer::Impl {
  int width;
  int height;
  int grid;

  meshlet::ClusterMesh clusters;

  // The two pipelines own the two programs, each with its own descriptor
  // set. The command buffer records the pass against the caller's
  // attachments every frame; the queue replays it. The depth pixels live
  // here and the caller owns the color pixels.
  std::unique_ptr<::gl::GraphicsPipeline<ClusterProgram>> cluster_pipeline;
  std::unique_ptr<::gl::GraphicsPipeline<PrimitiveProgram>> primitive_pipeline;
  ::gl::DescriptorSet<ClusterProgram> cluster_descriptors;
  ::gl::DescriptorSet<PrimitiveProgram> primitive_descriptors;
  ::gl::CommandBuffer commands;
  ::gl::Queue queue;
  std::vector<float> depth;

  std::size_t clusters_per_instance = 0;
  std::size_t instances = 0;
  std::size_t total_clusters = 0;
  std::size_t total_triangles = 0;

  std::vector<mat4> models;
  std::vector<mat4> mvps;
  std::vector<vec4> planes = std::vector<vec4>(6);
  vec3 camera;

  std::vector<unsigned> visible_counts;
  unsigned* visible_counts_ptr = nullptr;

  // The task dispatch comes from this buffer, not from the draw call.
  std::vector<::gl::MeshTasksIndirect> dispatch;

  meshlet::Cluster const* clusters_ptr = nullptr;
  meshlet::ClusterVertex const* vertices_ptr = nullptr;
  unsigned const* indices_ptr = nullptr;
  mat4 const* models_ptr = nullptr;
  mat4 const* mvps_ptr = nullptr;
  vec4 const* planes_ptr = nullptr;

  unsigned cluster_count = 0;
  unsigned cluster_mode = 0;
  unsigned primitive_mode = 1;
  unsigned culling = 3;
  int mode = 0;
  bool auto_rotate = true;
  float time = 0.0f;
  float azimuth = 1.45f;
  float elevation = 0.62f;
  float distance = 62.0f;

  Stats stats;

  Impl(int w, int h, int g)
    : width(w), height(h), grid(g) {
    // The ring and tube resolution gives one instance about nine thousand
    // triangles, so the 5x5 grid shows a few hundred thousand.
    clusters = meshlet::build_clusters(meshlet::make_torus(96, 48),
                                       kMaxClusterVertices, kMaxClusterPrimitives);

    clusters_per_instance = clusters.clusters.size();
    instances = std::size_t(grid) * std::size_t(grid);
    total_clusters = clusters_per_instance * instances;
    total_triangles = clusters.primitives() * instances;

    visible_counts.assign(instances, 0);
    visible_counts_ptr = visible_counts.data();

    // Two indirect records exercise gl_DrawID, gl_BaseInstance and the local
    // task index inside each record.
    unsigned first = unsigned(instances / 2);
    dispatch.assign({
      ::gl::MeshTasksIndirect{first, 0u},
      ::gl::MeshTasksIndirect{unsigned(instances) - first, first}
    });
    cluster_count = unsigned(clusters_per_instance);

    // Every vector keeps this size for the life of the renderer, so the
    // descriptor addresses below never dangle. update() only writes
    // elements and never resizes.
    models.resize(instances);
    mvps.resize(instances);
    depth.resize(std::size_t(width) * std::size_t(height));

    clusters_ptr = clusters.clusters.data();
    vertices_ptr = clusters.vertices.data();
    indices_ptr = clusters.indices.data();
    models_ptr = models.data();
    mvps_ptr = mvps.data();
    planes_ptr = planes.data();

    // Cap the work queue at one mesh workgroup per cluster and one per
    // primitive. The task shader emits fewer when culling rejects items.
    // Both programs stay dynamic and emitting; the draw stays indirect.
    ::gl::PipelineState state;
    state.cull = ::gl::Cull::Back;
    cluster_pipeline = std::make_unique<::gl::GraphicsPipeline<ClusterProgram>>(
        ClusterProgram(total_clusters, instances), state);
    primitive_pipeline = std::make_unique<::gl::GraphicsPipeline<PrimitiveProgram>>(
        PrimitiveProgram(total_clusters * std::size_t(kMaxClusterPrimitives),
                         instances),
        state);

    // Every set binds the full uniform interface: the shared bindings, the
    // task-stage bindings and the mesh-stage bindings. The addresses are the
    // stable members and pointer variables above; bind_descriptor_set
    // snapshots them when the frame is recorded.
    auto bind_uniforms = [&](auto& set) {
      set.set_uniform("clusters", &clusters_ptr);
      set.set_uniform("vertices", &vertices_ptr);
      set.set_uniform("indices", &indices_ptr);
      set.set_uniform("models", &models_ptr);
      set.set_uniform("mvps", &mvps_ptr);
      set.set_uniform("planes", &planes_ptr);
      set.set_uniform("camera", &camera);
      set.set_uniform("culling", &culling);
      set.set_uniform("cluster_count", &cluster_count);
      set.set_uniform("visible_out", &visible_counts_ptr);
    };

    bind_uniforms(cluster_descriptors);
    bind_uniforms(primitive_descriptors);

    cluster_descriptors.set_uniform("primitive_mode", &cluster_mode);
    primitive_descriptors.set_uniform("primitive_mode", &primitive_mode);
  }

  void
  update(float dt) {
    time += dt;
    if (auto_rotate)
      azimuth += dt * 0.18f;

    float ce = ::std::cos(elevation), se = ::std::sin(elevation);
    camera = vec3(distance * ce * ::std::cos(azimuth),
                  distance * ce * ::std::sin(azimuth),
                  distance * se);

    mat4 view = ::gl::lookAt(camera, vec3(0.0f), vec3(0.0f, 0.0f, 1.0f));
    mat4 projection = ::gl::perspective(::gl::radians(45.0f),
                                        float(width) / float(height),
                                        0.5f, 300.0f);
    mat4 view_projection = projection * view;

    extract_planes(view_projection, planes.data());

    float spacing = 9.5f;

    for (std::size_t i = 0; i < instances; ++i) {
      int ix = int(i % std::size_t(grid)) - grid / 2;
      int iy = int(i / std::size_t(grid)) - grid / 2;
      float phase = float(i) * 1.7f;

      vec3 position(ix * spacing, iy * spacing,
                    0.9f * ::std::sin(time * 0.8f + phase));

      mat4 model = translation(position);
      model = ::gl::rotate(model, time * 0.5f + phase, vec3(0.0f, 0.0f, 1.0f));
      model = ::gl::rotate(model, 0.35f * ::std::sin(time * 0.4f + phase * 0.5f),
                           vec3(1.0f, 0.0f, 0.0f));

      models[i] = model;
      mvps[i] = view_projection * model;
    }
  }

  void
  render(unsigned char (*bgra)[4], float dt) {
    auto const begin = ::std::chrono::high_resolution_clock::now();

    update(dt);

    std::fill(visible_counts.begin(), visible_counts.end(), 0u);

    std::uint32_t* pixels = reinterpret_cast<std::uint32_t*>(bgra);
    std::fill(pixels, pixels + std::size_t(width) * height, std::uint32_t(0xFF2A2418));

    // The command buffer snapshots the attachments at record time, so the
    // pass is recorded fresh against the caller's current target every
    // frame and the depth pixels clear with the pass. The indirect records
    // live in the dispatch vector, which keeps its storage until the
    // renderer dies; the rasterizer reads them in order and never copies
    // them. The dynamic values travel through the descriptor pointers, so
    // re-recording never bakes in a stale camera or model matrix.
    commands.reset();
    commands.begin_rendering(
        ::gl::ImageView::bgra8(std::size_t(width), std::size_t(height), bgra),
        ::gl::DepthView{std::size_t(width), std::size_t(height), depth.data()},
        ::gl::LoadOp::Load, ::gl::LoadOp::Clear);

    if (mode == 0) {
      commands.bind_pipeline(*cluster_pipeline);
      commands.bind_descriptor_set(cluster_descriptors);
    } else {
      commands.bind_pipeline(*primitive_pipeline);
      commands.bind_descriptor_set(primitive_descriptors);
    }
    commands.draw_indirect(dispatch.data(), dispatch.size());
    commands.end_rendering();

    queue.submit(commands);

    stats.visible_clusters = 0;
    for (unsigned count : visible_counts)
      stats.visible_clusters += count;

    stats.visible_triangles = mode == 0
      ? cluster_pipeline->rendered_triangles()
      : primitive_pipeline->rendered_triangles();

    auto const end = ::std::chrono::high_resolution_clock::now();
    stats.frame_ms = ::std::chrono::duration<double, ::std::milli>(end - begin).count();
  }
};

Renderer::Renderer(int width, int height, int grid)
  : impl_(std::make_unique<Impl>(width, height, grid)) {}

Renderer::~Renderer() = default;

void
Renderer::render(unsigned char (*bgra)[4], float dt) {
  impl_->render(bgra, dt);
}

void
Renderer::orbit(float dx, float dy) {
  impl_->azimuth -= dx * 0.005f;
  impl_->elevation = std::clamp(impl_->elevation + dy * 0.005f, -1.3f, 1.3f);
}

void
Renderer::zoom(float amount) {
  impl_->distance = std::clamp(impl_->distance * (1.0f - amount * 0.1f), 6.0f, 80.0f);
}

void
Renderer::set_culling(unsigned flags) {
  impl_->culling = flags;
}

unsigned
Renderer::culling() const {
  return impl_->culling;
}

void
Renderer::set_mode(int mode) {
  impl_->mode = mode == 0 ? 0 : 1;
}

int
Renderer::mode() const {
  return impl_->mode;
}

void
Renderer::set_auto_rotate(bool on) {
  impl_->auto_rotate = on;
}

bool
Renderer::auto_rotate() const {
  return impl_->auto_rotate;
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
  info.clusters_per_instance = impl_->clusters_per_instance;
  info.instances = impl_->instances;
  info.clusters = impl_->total_clusters;
  info.triangles = impl_->total_triangles;
  info.vertices = impl_->clusters.vertices.size();
  return info;
}

Renderer::Stats
Renderer::stats() const {
  return impl_->stats;
}

} // namespace meshlet
