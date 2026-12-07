#pragma once

// Meshlet construction for the meshlet example.
//
// A source mesh is split into clusters of at most 64 vertices and 126
// triangles, using the layout of the Tellusim SDK meshlet sample:
//
//   Cluster   12 words: counts, offsets, bounding sphere, normal cone
//   Vertex    two vec4s: position, normal
//   Indices   four triangles packed into three words of 8-bit local indices
//
// Clusters grow greedily over triangle adjacency, so each cluster covers a
// contiguous patch of the surface. The bounding sphere and the normal cone
// let the task shader reject a cluster before the mesh stage runs.
//
// The example mesh is a bumpy torus. It is smooth, closed and easy to
// instance, and its clusters have narrow normal cones, so cone culling has
// something to do.

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

#include "softgl/math.hpp"

namespace meshlet {

struct ClusterVertex {
  ::gl::vec4 position;
  ::gl::vec4 normal;
};

struct Cluster {
  std::uint32_t num_primitives;
  std::uint32_t num_vertices;
  std::uint32_t base_index;
  std::uint32_t base_vertex;
  ::gl::vec4 bound_sphere;
  ::gl::vec4 normal_angle;
};

static_assert(sizeof(ClusterVertex) == 32);
static_assert(sizeof(Cluster) == 48);

struct SourceMesh {
  std::vector<::gl::vec3> positions;
  std::vector<::gl::vec3> normals;
  std::vector<std::uint32_t> indices;

  std::size_t triangles() const { return indices.size() / 3; }
};

struct ClusterMesh {
  std::vector<ClusterVertex> vertices;
  std::vector<std::uint32_t> indices;
  std::vector<Cluster> clusters;
  std::uint32_t max_vertices = 0;
  std::uint32_t max_primitives = 0;

  std::size_t primitives() const {
    std::size_t n = 0;
    for (Cluster const& c : clusters)
      n += c.num_primitives;
    return n;
  }
};

// A torus whose ring radius, tube radius and height vary with the angles.
// Finite differences give the normals, so position and normal always agree.
inline SourceMesh
make_torus(std::uint32_t around, std::uint32_t tube) {
  SourceMesh mesh;
  mesh.positions.reserve(std::size_t(around) * tube);
  mesh.normals.reserve(std::size_t(around) * tube);
  mesh.indices.reserve(std::size_t(around) * tube * 6);

  auto surface = [](float u, float v) {
    float ring = 2.0f + 0.30f * ::std::sin(2.0f * u + 0.7f);
    float height = 0.35f * ::std::sin(2.0f * u);
    float radius = 0.60f + 0.06f * ::std::sin(3.0f * u + 2.0f * v);
    float d = ring + radius * ::std::cos(v);
    return ::gl::vec3(d * ::std::cos(u), d * ::std::sin(u),
                      height + radius * ::std::sin(v));
  };

  float const pi = ::gl::pi<float>();
  float const step_u = 2.0f * pi / float(around);
  float const step_v = 2.0f * pi / float(tube);
  float const e = 1.0e-3f;

  for (std::uint32_t i = 0; i < around; ++i) {
    float u = step_u * float(i);
    for (std::uint32_t j = 0; j < tube; ++j) {
      float v = step_v * float(j);
      ::gl::vec3 du = surface(u + e, v) - surface(u - e, v);
      ::gl::vec3 dv = surface(u, v + e) - surface(u, v - e);
      mesh.positions.push_back(surface(u, v));
      mesh.normals.push_back(::gl::normalize(::gl::cross(du, dv)));
    }
  }

  for (std::uint32_t i = 0; i < around; ++i) {
    std::uint32_t i1 = (i + 1) % around;
    for (std::uint32_t j = 0; j < tube; ++j) {
      std::uint32_t j1 = (j + 1) % tube;
      std::uint32_t a = i * tube + j;
      std::uint32_t b = i1 * tube + j;
      std::uint32_t c = i1 * tube + j1;
      std::uint32_t d = i * tube + j1;
      mesh.indices.push_back(a);
      mesh.indices.push_back(b);
      mesh.indices.push_back(c);
      mesh.indices.push_back(a);
      mesh.indices.push_back(c);
      mesh.indices.push_back(d);
    }
  }

  return mesh;
}

inline ClusterMesh
build_clusters(SourceMesh const& mesh, std::uint32_t max_vertices,
               std::uint32_t max_primitives) {
  // Cluster local indices are stored in one byte.
  assert(max_vertices <= 255);

  ClusterMesh out;
  out.max_vertices = max_vertices;
  out.max_primitives = max_primitives;

  std::size_t const num_tris = mesh.triangles();
  std::size_t const num_verts = mesh.positions.size();
  std::uint32_t const none = ::std::numeric_limits<std::uint32_t>::max();

  // Triangle adjacency over shared edges. An edge stores the first triangle
  // and its edge slot; the second triangle links both sides.
  std::vector<std::array<std::uint32_t, 3>> adjacent(num_tris);
  for (auto& a : adjacent)
    a = {none, none, none};

  {
    std::unordered_map<std::uint64_t, std::uint32_t> edges;
    edges.reserve(num_tris * 3);

    auto key = [](std::uint32_t a, std::uint32_t b) {
      if (a > b) { std::uint32_t t = a; a = b; b = t; }
      return (std::uint64_t(a) << 32) | std::uint64_t(b);
    };

    for (std::size_t t = 0; t < num_tris; ++t) {
      for (std::uint32_t e = 0; e < 3; ++e) {
        std::uint32_t a = mesh.indices[t * 3 + e];
        std::uint32_t b = mesh.indices[t * 3 + (e + 1) % 3];
        auto [it, inserted] = edges.try_emplace(key(a, b), std::uint32_t(t) * 3 + e);
        if (!inserted) {
          std::uint32_t other = it->second;
          adjacent[t][e] = other / 3;
          adjacent[other / 3][other % 3] = std::uint32_t(t);
        }
      }
    }
  }

  std::vector<char> used(num_tris, 0);
  std::vector<std::uint32_t> stamp(num_verts, 0);
  std::vector<std::uint32_t> local(num_verts, 0);
  std::uint32_t generation = 0;

  std::vector<std::uint32_t> prims;
  std::vector<std::uint32_t> verts;
  std::vector<std::uint32_t> queue;
  prims.reserve(max_primitives);
  verts.reserve(max_vertices);
  queue.reserve(std::size_t(max_primitives) * 4);

  for (std::size_t seed = 0; seed < num_tris; ++seed) {
    if (used[seed])
      continue;

    if (++generation == 0) {
      std::fill(stamp.begin(), stamp.end(), 0);
      generation = 1;
    }

    prims.clear();
    verts.clear();
    queue.clear();
    queue.push_back(std::uint32_t(seed));

    for (std::size_t head = 0; head < queue.size() && prims.size() < max_primitives; ++head) {
      std::uint32_t t = queue[head];
      if (used[t])
        continue;

      std::uint32_t added = 0;
      for (std::uint32_t k = 0; k < 3; ++k)
        if (stamp[mesh.indices[t * 3 + k]] != generation)
          ++added;

      // A candidate that does not fit now cannot fit later, because only
      // more vertices can be added.
      if (verts.size() + added > max_vertices)
        continue;

      for (std::uint32_t k = 0; k < 3; ++k) {
        std::uint32_t v = mesh.indices[t * 3 + k];
        if (stamp[v] != generation) {
          stamp[v] = generation;
          local[v] = std::uint32_t(verts.size());
          verts.push_back(v);
        }
      }

      used[t] = 1;
      prims.push_back(t);

      for (std::uint32_t n : adjacent[t])
        if (n != none && !used[n])
          queue.push_back(n);
    }

    Cluster cluster{};
    cluster.num_primitives = std::uint32_t(prims.size());
    cluster.num_vertices = std::uint32_t(verts.size());
    cluster.base_vertex = std::uint32_t(out.vertices.size());
    cluster.base_index = std::uint32_t(out.indices.size());

    for (std::uint32_t v : verts) {
      ClusterVertex cv;
      cv.position = ::gl::vec4(mesh.positions[v], 1.0f);
      cv.normal = ::gl::vec4(mesh.normals[v], 0.0f);
      out.vertices.push_back(cv);
    }

    // Four triangles fill three words, twelve bytes of local indices.
    for (std::size_t g = 0; g < prims.size(); g += 4) {
      std::uint32_t word[3] = {0, 0, 0};
      for (std::uint32_t k = 0; k < 4; ++k) {
        std::size_t i = g + k;
        for (std::uint32_t c = 0; c < 3; ++c) {
          std::uint32_t value = 0;
          if (i < prims.size())
            value = local[mesh.indices[prims[i] * 3 + c]];
          std::size_t byte = k * 3 + c;
          word[byte / 4] |= value << ((byte % 4) * 8);
        }
      }
      out.indices.push_back(word[0]);
      out.indices.push_back(word[1]);
      out.indices.push_back(word[2]);
    }

    // Bounding sphere.
    ::gl::vec3 lo = mesh.positions[verts[0]];
    ::gl::vec3 hi = lo;
    for (std::uint32_t v : verts) {
      lo = ::gl::min(lo, mesh.positions[v]);
      hi = ::gl::max(hi, mesh.positions[v]);
    }
    ::gl::vec3 center = (lo + hi) * 0.5f;
    float radius = 0.0f;
    for (std::uint32_t v : verts)
      radius = ::std::max(radius, ::gl::length(mesh.positions[v] - center));
    cluster.bound_sphere = ::gl::vec4(center, radius + 1.0e-4f);

    // Normal cone. The axis is the area weighted face normal sum. A cluster
    // whose normals spread past 80 degrees would cull too eagerly near the
    // silhouette, so its bound disables the test.
    ::gl::vec3 axis(0.0f);
    for (std::uint32_t t : prims) {
      ::gl::vec3 a = mesh.positions[mesh.indices[t * 3 + 0]];
      ::gl::vec3 b = mesh.positions[mesh.indices[t * 3 + 1]];
      ::gl::vec3 c = mesh.positions[mesh.indices[t * 3 + 2]];
      axis += ::gl::cross(b - a, c - a);
    }

    float axis_length = ::gl::length(axis);
    float min_cos = 1.0f;
    if (axis_length > 1.0e-12f) {
      axis = axis / axis_length;
      for (std::uint32_t t : prims) {
        ::gl::vec3 a = mesh.positions[mesh.indices[t * 3 + 0]];
        ::gl::vec3 b = mesh.positions[mesh.indices[t * 3 + 1]];
        ::gl::vec3 c = mesh.positions[mesh.indices[t * 3 + 2]];
        ::gl::vec3 n = ::gl::cross(b - a, c - a);
        float l = ::gl::length(n);
        if (l > 0.0f)
          min_cos = ::std::min(min_cos, ::gl::dot(n / l, axis));
      }
    } else {
      axis = ::gl::vec3(0.0f);
    }

    // Cull when the axis points away by more than 90 degrees plus the cone
    // angle: every normal in the cone then faces away. The shader compares
    // dot(view, axis) against this bound.
    float bound = -2.0f;
    if (min_cos > 0.1736482f)
      bound = -::std::sqrt(::std::max(0.0f, 1.0f - min_cos * min_cos));

    cluster.normal_angle = ::gl::vec4(axis, bound);
    out.clusters.push_back(cluster);
  }

  return out;
}

} // namespace meshlet
