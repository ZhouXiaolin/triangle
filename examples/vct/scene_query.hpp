#pragma once

#include "scene.hpp"
#include <softgl/tracing.hpp>

namespace vct {

constexpr unsigned MASK_SOLID = 1;
constexpr unsigned MASK_GLASS = 2;
constexpr unsigned MASK_LIGHT = 4;
constexpr unsigned MASK_OCCLUDER = MASK_SOLID | MASK_GLASS;
constexpr unsigned MASK_ALL = MASK_OCCLUDER | MASK_LIGHT;

struct Camera {
  static constexpr float near_depth = 0.05f;
  static constexpr float far_depth = 100.0f;
  ::gl::vec3 eye, right, up, forward;
  float tan_half = std::tan(::gl::radians(35.0f));
  float aspect = 1.0f;
  unsigned width = 1, height = 1;

  ::gl::vec3 ray(unsigned x, unsigned y) const {
    float u = (2.0f * (float(x) + 0.5f) / width - 1.0f) * tan_half * aspect;
    float v = (1.0f - 2.0f * (float(y) + 0.5f) / height) * tan_half;
    return right * u + up * v + forward;
  }
};

inline ::gl::Tracing
build_tracing(::gl::TracingBuilder& builder, cbox::Mesh const (&meshes)[MATERIAL_COUNT]) {
  // Add one instance per material so the hit instance identifies the material.
  for (unsigned m = 0; m < MATERIAL_COUNT; ++m) {
    auto const& mesh = meshes[m];
    if (mesh.triangles() == 0)
      throw std::runtime_error("scene has no geometry for material " + std::to_string(m));
    unsigned id = builder.add_mesh(mesh.position.data(), unsigned(mesh.position.size()),
                                   mesh.index.data(), unsigned(mesh.triangles()), mesh.normal.data());
    unsigned mask = m == LIGHT ? MASK_LIGHT : m == GLASS_BUNNY ? MASK_GLASS : MASK_SOLID;
    builder.add_instance(id, ::gl::mat4(1.0f), mask);
  }
  builder.build();
  return builder.tracing();
}

inline bool
trace_closest(::gl::RayQuery& query, ::gl::Tracing const& scene,
              ::gl::vec3 const& origin, ::gl::vec3 const& direction,
              float near, float far, unsigned mask = MASK_ALL) {
  query.initialize(scene, ::gl::RayQuery::FlagOpaque, mask, origin, near, direction, far);
  query.proceed();
  return query.committed();
}

inline bool
trace_primary(::gl::RayQuery& query, ::gl::Tracing const& scene,
              ::gl::vec3 const& eye, ::gl::vec3 const& ray) {
  // The unnormalized camera ray advances one view-depth unit per unit of t.
  return trace_closest(query, scene, eye, ray, Camera::near_depth, Camera::far_depth);
}

} // namespace vct
