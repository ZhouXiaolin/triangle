#pragma once

// Ray queries against a two-level BVH.
//
// A Tracing is a plain view of a built scene: one bottom-level BVH per mesh
// and one top-level BVH over instances. The view holds pointers, so it copies
// like a uniform and a fragment shader can declare it:
//
//   UNIFORM(tracing, ::gl::Tracing);
//
// Then a shader traces rays with RayQuery (compute stage) or RayQueryLanes
// (fragment stage, one ray per lane). The query follows the GLSL ray query
// state machine: initialize, proceed until a candidate arrives, confirm the
// candidate, and read the committed hit after the traversal ends.
//
//   gl::RayQuery query;
//   query.initialize(tracing, gl::RayQuery::FlagTerminateOnFirstHit,
//                    0xFFu, origin, 0.001f, direction, 1e30f);
//   while (query.proceed())
//     query.confirm();
//   bool blocked = query.committed();
//
// The builder copies the mesh data and builds both BVHs with binned SAH.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <numeric>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "job_system.hpp"
#include "lane.hpp"
#include "math.hpp"

namespace gl {

  // A built scene: bottom-level BVHs for meshes, a top-level BVH for
  // instances. Every pointer refers to storage owned by the TracingBuilder.
  struct Tracing {
    // Four child boxes in structure-of-arrays order. Zero is an empty child.
    // Positive references index nodes. Negative references encode leaf ranges.
    struct alignas(16) Node {
      float min[3][4], max[3][4];
      std::int32_t child[4];
    };

    struct Geometry {
      float const *positions;        // three floats per vertex
      float const *normals;          // three floats per vertex, may be null
      std::uint32_t const *indices;  // three indices per primitive
      Node const *nodes;
      std::uint32_t const *order;    // BVH primitive order
      std::uint32_t primitive_count;
      float bounds[6];               // min xyz, max xyz
    };

    struct Instance {
      float world_to_object[12];     // row-major 3x4
      float object_to_world[12];
      float normal_to_world[9];      // row-major 3x3, inverse transpose
      float bounds[6];               // world-space bounds
      std::uint32_t geometry;
      std::uint32_t mask;
      bool identity = false;
    };

    Geometry const *geometries;
    Instance const *instances;
    std::uint32_t geometry_count;
    std::uint32_t instance_count;
    Node const *top_nodes;
    std::uint32_t const *instance_order;
    std::uint32_t top_count;
  };

  namespace detail {
    namespace tracing {

      struct Bounds {
        float min[3] = { 1e30f, 1e30f, 1e30f };
        float max[3] = { -1e30f, -1e30f, -1e30f };
      };

      inline void
      expand(Bounds &b, float const *lo, float const *hi) {
        for (int i=0; i<3; ++i) {
          b.min[i] = ::std::min(b.min[i], lo[i]);
          b.max[i] = ::std::max(b.max[i], hi[i]);
        }
      }

      inline void
      expand(Bounds &b, Bounds const &o) {
        expand(b, o.min, o.max);
      }

      inline void
      expand(Bounds &b, vec3 const &p) {
        float const v[3] = { p.x, p.y, p.z };
        expand(b, v, v);
      }

      inline float
      area(Bounds const &b) {
        float dx = b.max[0] - b.min[0];
        float dy = b.max[1] - b.min[1];
        float dz = b.max[2] - b.min[2];
        return 2.0f * (dx * dy + dy * dz + dz * dx);
      }

      inline vec3
      center(Bounds const &b) {
        return vec3(0.5f * (b.min[0] + b.max[0]),
                    0.5f * (b.min[1] + b.max[1]),
                    0.5f * (b.min[2] + b.max[2]));
      }

      // Large ranges are reduced in parallel, then independent subtrees
      // share the renderer's work-stealing pool. All writes are disjoint.
      struct BvhBuilder {
        static constexpr unsigned BINS = 16;
        static constexpr unsigned BUILD_GRAIN = 4096;
        static constexpr unsigned BIN_GRAIN = 32768;
        std::vector<Bounds> const &bounds;
        std::vector<vec3> const &centers;
        std::uint32_t leaf_size;
        struct BinaryNode {
          Bounds box;
          std::int32_t left, right;
        };
        std::vector<BinaryNode> nodes;
        std::vector<std::uint32_t> order;
        std::atomic<std::int32_t> next_node {1};

        struct Range {
          Bounds box, centroids;
        };
        struct Bin {
          Bounds box;
          unsigned count = 0;
        };
        using Bins = std::array<std::array<Bin, BINS>, 3>;
        struct BuildBlock {
          Range range;
          Bins bins;
        };
        std::vector<BuildBlock> scratch;

        template<class F>
        void blocks(unsigned first, unsigned count, unsigned block_count, F const &f) {
          auto block = [&](std::size_t i) {
            unsigned begin = first + unsigned(std::size_t(count) * i / block_count);
            unsigned end = first + unsigned(std::size_t(count) * (i + 1) / block_count);
            f(i, begin, end);
          };
          if (block_count == 1)
            block(0);
          else
            job_system().parallel_for(block_count, block);
        }

        void build(std::int32_t index, unsigned first, unsigned count, unsigned depth) {
          unsigned block_count = count < 2 * BIN_GRAIN ? 1 :
            std::min(count / BIN_GRAIN, unsigned(job_system().threads() + 1));
          // A range uses at most one slot per complete BIN_GRAIN primitives.
          // Its children can reuse those slots after this node is split.
          unsigned scratch_begin = first / BIN_GRAIN;
          auto summarize = [&](Range &range, unsigned begin, unsigned end) {
            for (unsigned i = begin; i < end; ++i) {
              unsigned id = order[i];
              expand(range.box, bounds[id]);
              expand(range.centroids, centers[id]);
            }
          };
          Range range;
          if (block_count == 1) {
            summarize(range, first, first + count);
          } else {
            blocks(first, count, block_count, [&](std::size_t block, unsigned begin, unsigned end) {
              auto &part = scratch[scratch_begin + block].range;
              part = Range();
              summarize(part, begin, end);
            });
            for (unsigned i = 0; i < block_count; ++i) {
              auto const &part = scratch[scratch_begin + i].range;
              expand(range.box, part.box);
              expand(range.centroids, part.centroids);
            }
          }
          auto &node = nodes[index];
          node.box = range.box;
          if (count <= leaf_size) {
            node.left = std::int32_t(first);
            node.right = -std::int32_t(count);
            return;
          }

          int best_axis = -1;
          unsigned best_split = 0;
          float best_cost = 1e30f;
          float scale[3];
          for (int axis = 0; axis < 3; ++axis) {
            float extent = range.centroids.max[axis] - range.centroids.min[axis];
            scale[axis] = extent > 0.0f ? float(BINS) / extent : 0.0f;
          }
          auto bin_index = [&](unsigned id, int axis) {
            return std::clamp(int((centers[id][axis] - range.centroids.min[axis]) * scale[axis]),
                              0, int(BINS - 1));
          };

          // Cap the SAH depth so even pathological scenes fit the query stack.
          if (depth < 24) {
            Bins bins;
            auto fill = [&](Bins &out, unsigned begin, unsigned end) {
              for (unsigned i = begin; i < end; ++i) {
                unsigned id = order[i];
                for (int axis = 0; axis < 3; ++axis) {
                  auto &bin = out[axis][bin_index(id, axis)];
                  ++bin.count;
                  expand(bin.box, bounds[id]);
                }
              }
            };
            if (block_count == 1) {
              fill(bins, first, first + count);
            } else {
              blocks(first, count, block_count, [&](std::size_t block, unsigned begin, unsigned end) {
                auto &part = scratch[scratch_begin + block].bins;
                part = Bins();
                fill(part, begin, end);
              });
              for (unsigned b = 0; b < block_count; ++b) {
                auto const &part = scratch[scratch_begin + b].bins;
                for (int axis = 0; axis < 3; ++axis)
                  for (unsigned i = 0; i < BINS; ++i) {
                    expand(bins[axis][i].box, part[axis][i].box);
                    bins[axis][i].count += part[axis][i].count;
                  }
              }
            }
            for (int axis = 0; axis < 3; ++axis) {
              if (scale[axis] == 0.0f)
                continue;
              Bin right;
              float right_cost[BINS];
              unsigned right_count[BINS];
              for (unsigned i = BINS; i-- > 0;) {
                auto const &bin = bins[axis][i];
                expand(right.box, bin.box);
                right.count += bin.count;
                right_count[i] = right.count;
                right_cost[i] = right.count ? area(right.box) * float(right.count) : 0.0f;
              }
              Bin left;
              for (unsigned i = 0; i + 1 < BINS; ++i) {
                auto const &bin = bins[axis][i];
                expand(left.box, bin.box);
                left.count += bin.count;
                if (!left.count || !right_count[i + 1])
                  continue;
                float cost = area(left.box) * float(left.count) + right_cost[i + 1];
                if (cost < best_cost) {
                  best_cost = cost;
                  best_axis = axis;
                  best_split = i + 1;
                }
              }
            }
          }

          auto begin = order.begin() + first;
          unsigned left_count = 0;
          if (best_axis >= 0)
            left_count = unsigned(std::partition(begin, begin + count, [&](unsigned id) {
              return unsigned(bin_index(id, best_axis)) < best_split;
            }) - begin);
          if (left_count == 0 || left_count == count) {
            int axis = 0;
            for (int i = 1; i < 3; ++i)
              if (range.centroids.max[i] - range.centroids.min[i] >
                  range.centroids.max[axis] - range.centroids.min[axis])
                axis = i;
            left_count = count / 2;
            std::nth_element(begin, begin + left_count, begin + count, [&](unsigned a, unsigned b) {
              return centers[a][axis] < centers[b][axis];
            });
          }
          node.left = next_node.fetch_add(2, std::memory_order_relaxed);
          node.right = node.left + 1;
          auto child = [&](std::size_t i) {
            if (i == 0)
              build(node.left, first, left_count, depth + 1);
            else
              build(node.right, first + left_count, count - left_count, depth + 1);
          };
          if (count >= BUILD_GRAIN)
            job_system().parallel_for(2, child);
          else {
            child(0);
            child(1);
          }
        }

        void run() {
          order.resize(bounds.size());
          std::iota(order.begin(), order.end(), 0u);
          if (order.empty())
            return;
          nodes.resize(order.size() * 2 - 1);
          scratch.resize(order.size() / BIN_GRAIN);
          build(0, 0, unsigned(order.size()), 0);
          nodes.resize(next_node.load(std::memory_order_relaxed));
        }
      };

      // Expand the largest internal child until the node has four children.
      // Finish the collapse after the parallel builder has joined.
      inline std::vector<Tracing::Node>
      widen(std::vector<BvhBuilder::BinaryNode> const &binary) {
        std::vector<Tracing::Node> nodes;
        if (binary.empty())
          return nodes;
        nodes.reserve(binary.size() / 2 + 1);
        auto append = [&](auto const &self, int root) -> int {
          int index = int(nodes.size());
          nodes.emplace_back();
          auto const &node = binary[root];
          int children[4] = {root};
          unsigned count = 1;
          if (node.right > 0) {
            children[0] = node.left;
            children[1] = node.right;
            count = 2;
          }
          while (count < 4) {
            float largest = -1.0f;
            int slot = -1;
            for (unsigned i = 0; i < count; ++i) {
              auto const &child = binary[children[i]];
              if (child.right > 0 && area(child.box) > largest) {
                largest = area(child.box);
                slot = int(i);
              }
            }
            if (slot < 0)
              break;
            auto const &child = binary[children[slot]];
            for (int i = int(count); i > slot + 1; --i)
              children[i] = children[i - 1];
            children[slot] = child.left;
            children[slot + 1] = child.right;
            ++count;
          }
          for (unsigned i = 0; i < count; ++i) {
            auto const &child = binary[children[i]];
            auto reference = child.right > 0 ? self(self, children[i]) :
              std::int32_t(0x80000000u | (std::uint32_t(child.left) << 2) | unsigned(-child.right - 1));
            auto &out = nodes[index];
            out.child[i] = reference;
            for (int axis = 0; axis < 3; ++axis) {
              out.min[axis][i] = child.box.min[axis];
              out.max[axis][i] = child.box.max[axis];
            }
          }
          return index;
        };
        append(append, 0);
        return nodes;
      }

      // Inverse of an affine matrix. Both transform rows and the normal
      // matrix (inverse transpose) are written for the shader.
      inline bool
      invert_affine(mat4 const &m, float w[12], float o[12], float n[9]) {
        float a00 = m.c[0][0], a01 = m.c[1][0], a02 = m.c[2][0];
        float a10 = m.c[0][1], a11 = m.c[1][1], a12 = m.c[2][1];
        float a20 = m.c[0][2], a21 = m.c[1][2], a22 = m.c[2][2];
        float tx = m.c[3][0], ty = m.c[3][1], tz = m.c[3][2];

        float det = a00 * (a11 * a22 - a12 * a21)
                  - a01 * (a10 * a22 - a12 * a20)
                  + a02 * (a10 * a21 - a11 * a20);
        if (::std::fabs(det) < 1e-12f)
          return false;

        float inv = 1.0f / det;
        float b00 = (a11 * a22 - a12 * a21) * inv;
        float b01 = (a02 * a21 - a01 * a22) * inv;
        float b02 = (a01 * a12 - a02 * a11) * inv;
        float b10 = (a12 * a20 - a10 * a22) * inv;
        float b11 = (a00 * a22 - a02 * a20) * inv;
        float b12 = (a02 * a10 - a00 * a12) * inv;
        float b20 = (a10 * a21 - a11 * a20) * inv;
        float b21 = (a01 * a20 - a00 * a21) * inv;
        float b22 = (a00 * a11 - a01 * a10) * inv;

        w[0] = b00; w[1] = b01; w[2] = b02;
        w[3] = -(b00 * tx + b01 * ty + b02 * tz);
        w[4] = b10; w[5] = b11; w[6] = b12;
        w[7] = -(b10 * tx + b11 * ty + b12 * tz);
        w[8] = b20; w[9] = b21; w[10] = b22;
        w[11] = -(b20 * tx + b21 * ty + b22 * tz);

        o[0] = a00; o[1] = a01; o[2] = a02; o[3] = tx;
        o[4] = a10; o[5] = a11; o[6] = a12; o[7] = ty;
        o[8] = a20; o[9] = a21; o[10] = a22; o[11] = tz;

        // B transposed.
        n[0] = b00; n[1] = b10; n[2] = b20;
        n[3] = b01; n[4] = b11; n[5] = b21;
        n[6] = b02; n[7] = b12; n[8] = b22;
        return true;
      }

      inline vec3
      point(float const m[12], vec3 const &p) {
        return vec3(m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3],
                    m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
                    m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]);
      }

      inline vec3
      direction(float const m[12], vec3 const &d) {
        return vec3(m[0] * d.x + m[1] * d.y + m[2] * d.z,
                    m[4] * d.x + m[5] * d.y + m[6] * d.z,
                    m[8] * d.x + m[9] * d.y + m[10] * d.z);
      }

      inline Bounds
      transform_bounds(float const m[12], float const lo[3], float const hi[3]) {
        Bounds result;
        for (int row = 0; row < 3; ++row) {
          float const *r = m + row * 4;
          float x0 = r[0] * lo[0], x1 = r[0] * hi[0];
          float y0 = r[1] * lo[1], y1 = r[1] * hi[1];
          float z0 = r[2] * lo[2], z1 = r[2] * hi[2];
          result.min[row] = std::min(x0, x1) + std::min(y0, y1) + std::min(z0, z1) + r[3];
          result.max[row] = std::max(x0, x1) + std::max(y0, y1) + std::max(z0, z1) + r[3];
        }
        return result;
      }

      inline vec3
      load_vec3(float const *p) {
        return {p[0], p[1], p[2]};
      }

      inline vec3
      vertex(Tracing::Geometry const &geometry, std::uint32_t index) {
        return load_vec3(geometry.positions + std::size_t(index) * 3);
      }

      inline std::array<vec3, 3>
      triangle(Tracing::Geometry const &geometry, unsigned primitive) {
        auto const *indices = geometry.indices + std::size_t(primitive) * 3;
        return {vertex(geometry, indices[0]), vertex(geometry, indices[1]),
                vertex(geometry, indices[2])};
      }

      struct Traversal {
        struct Entry {
          int reference, instance;
          float t;
        };
        struct Leaf { unsigned first, count, instance; };
        // Each wide node adds at most three pending entries. Binary build
        // depth is bounded by 24 SAH levels plus a balanced median tail.
        Entry stack[320];
        unsigned size = 0;

        void start(Tracing const &scene, bool valid, float near = 0.0f) {
          size = valid && scene.top_count ? 1 : 0;
          stack[0] = {0, -1, near};
        }

        template<class Query>
        bool next(Tracing const &scene, unsigned mask, Query &query, Leaf &leaf) {
          while (size) {
            Entry entry = stack[--size];
            if (!query.accept(entry.t))
              continue;
            auto const *object = entry.instance < 0 ? nullptr : &scene.instances[entry.instance];
            auto const *geometry = object ? &scene.geometries[object->geometry] : nullptr;
            if (entry.reference >= 0) {
              auto const &node = (geometry ? geometry->nodes : scene.top_nodes)[entry.reference];
              float distance[4];
              unsigned hits = query.children(node, object, entry.instance, distance);
              if (!hits)
                continue;
              if constexpr (!Query::ordered) {
                while (hits) {
                  unsigned i = std::countr_zero(hits);
                  hits &= hits - 1;
                  stack[size++] = {node.child[i], entry.instance, distance[i]};
                }
                continue;
              }
              if (std::has_single_bit(hits)) {
                unsigned i = std::countr_zero(hits);
                stack[size++] = {node.child[i], entry.instance, distance[i]};
                continue;
              }
              unsigned ordered[4], count = 0;
              while (hits) {
                unsigned i = std::countr_zero(hits);
                hits &= hits - 1;
                unsigned j = count++;
                while (j && distance[i] < distance[ordered[j - 1]]) {
                  ordered[j] = ordered[j - 1];
                  --j;
                }
                ordered[j] = i;
              }
              while (count) {
                unsigned i = ordered[--count];
                stack[size++] = {node.child[i], entry.instance, distance[i]};
              }
            } else {
              unsigned bits = unsigned(entry.reference);
              unsigned first = (bits & 0x7fffffffu) >> 2;
              unsigned count = (bits & 3) + 1;
              if (geometry) {
                query.enter(*object, entry.instance);
                leaf = {first, count, unsigned(entry.instance)};
                return true;
              }
              // Every TLAS leaf is a single instance with a tested world box.
              unsigned id = scene.instance_order[first];
              if (scene.instances[id].mask & mask)
                stack[size++] = {0, int(id), entry.t};
            }
          }
          return false;
        }
      };

      // Reuse the four-wide SSE operations even with eight fragment lanes.
      namespace simd {
#if defined(GL_LANE_SSE) || defined(GL_LANE_AVX)
        using Ops = lane::sse;
#else
        using Ops = lane::scalar;
#endif
        inline unsigned mask(Ops::reg x) {
#if defined(GL_LANE_SSE) || defined(GL_LANE_AVX)
          return unsigned(_mm_movemask_ps(x.v));
#else
          unsigned result = 0;
          for (unsigned i = 0; i < 4; ++i)
            if (x.v[i] != 0.0f)
              result |= 1u << i;
          return result;
#endif
        }

        inline unsigned present(Tracing::Node const &node) {
#if defined(GL_LANE_SSE) || defined(GL_LANE_AVX)
          auto refs = _mm_load_si128(reinterpret_cast<__m128i const *>(node.child));
          return unsigned(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(refs, _mm_setzero_si128())))) ^ 15u;
#else
          unsigned active = 0;
          for (unsigned i = 0; i < 4; ++i)
            if (node.child[i])
              active |= 1u << i;
          return active;
#endif
        }
      }

      // Separating axis test for a world-space AABB and a triangle. Touching
      // surfaces and degenerate triangles count as intersections.
      inline bool
      triangle_box(Bounds const &box, vec3 a, vec3 b, vec3 c) {
        for (int i = 0; i < 3; ++i)
          if (std::min({a[i], b[i], c[i]}) > box.max[i] ||
              std::max({a[i], b[i], c[i]}) < box.min[i])
            return false;
        vec3 origin = center(box);
        vec3 half = (load_vec3(box.max) - load_vec3(box.min)) * 0.5f;
        a -= origin;
        b -= origin;
        c -= origin;
        auto separated = [&](vec3 axis) {
          float radius = std::fabs(axis.x) * half.x + std::fabs(axis.y) * half.y +
                         std::fabs(axis.z) * half.z;
          float pa = dot(axis, a), pb = dot(axis, b), pc = dot(axis, c);
          return std::min({pa, pb, pc}) > radius || std::max({pa, pb, pc}) < -radius;
        };
        vec3 ab = b - a, bc = c - b, ca = a - c;
        if (separated(cross(ab, bc)))
          return false;
        for (vec3 edge : {ab, bc, ca})
          if (separated(vec3(0.0f, edge.z, -edge.y)) ||
              separated(vec3(-edge.z, 0.0f, edge.x)) ||
              separated(vec3(edge.y, -edge.x, 0.0f)))
            return false;
        return true;
      }

      inline vec3
      normal(float const m[9], vec3 const &n) {
        return vec3(m[0] * n.x + m[1] * n.y + m[2] * n.z,
                    m[3] * n.x + m[4] * n.y + m[5] * n.z,
                    m[6] * n.x + m[7] * n.y + m[8] * n.z);
      }

    } // namespace tracing
  } // namespace detail

  // Owns the BVH and vertex storage. build() must run after the last
  // add_mesh/add_instance call; tracing() then stays valid until the builder
  // changes again.
  class TracingBuilder {
  public:
    TracingBuilder() = default;
    TracingBuilder(TracingBuilder const &) = delete;
    TracingBuilder &operator=(TracingBuilder const &) = delete;

    std::uint32_t
    add_mesh(vec3 const *positions, std::uint32_t vertex_count,
             std::uint32_t const *indices, std::uint32_t primitive_count,
             vec3 const *normals = nullptr) {
      if (primitive_count > (1u << 29))
        throw std::runtime_error("tracing mesh exceeds BVH leaf index range");
      if (!positions || !indices || vertex_count == 0 || primitive_count == 0)
        throw ::std::runtime_error("tracing mesh has no data");

      Mesh mesh;
      mesh.positions.resize(::std::size_t(vertex_count) * 3);
      mesh.normals.resize(normals ? ::std::size_t(vertex_count) * 3 : 0);
      for (std::uint32_t i=0; i<vertex_count; ++i) {
        mesh.positions[i * 3 + 0] = positions[i].x;
        mesh.positions[i * 3 + 1] = positions[i].y;
        mesh.positions[i * 3 + 2] = positions[i].z;
        if (normals) {
          mesh.normals[i * 3 + 0] = normals[i].x;
          mesh.normals[i * 3 + 1] = normals[i].y;
          mesh.normals[i * 3 + 2] = normals[i].z;
        }
      }
      mesh.indices.assign(indices, indices + ::std::size_t(primitive_count) * 3);

      for (std::uint32_t index : mesh.indices)
        if (index >= vertex_count)
          throw ::std::runtime_error("tracing mesh index is out of range");

      meshes_.push_back(::std::move(mesh));
      built_ = false;
      return std::uint32_t(meshes_.size() - 1);
    }

    std::uint32_t
    add_instance(std::uint32_t mesh, mat4 const &transform,
                 std::uint32_t mask = 0xFFu) {
      if (sources_.size() >= (1u << 29))
        throw ::std::runtime_error("tracing scene exceeds BVH leaf index range");
      if (mesh >= meshes_.size())
        throw ::std::runtime_error("tracing instance uses an unknown mesh");

      Source source;
      source.mesh = mesh;
      source.transform = transform;
      source.mask = mask;
      sources_.push_back(source);
      built_ = false;
      return std::uint32_t(sources_.size() - 1);
    }

    void
    build() {
      built_ = false;
      geometry_nodes_.clear();
      geometry_orders_.clear();
      build_geometries();
      build_instances();
      built_ = true;
    }

    Tracing
    tracing() const {
      if (!built_)
        throw ::std::runtime_error("tracing scene is not built");

      Tracing view = {};
      view.geometries = geometry_views_.empty() ? nullptr : geometry_views_.data();
      view.instances = instance_views_.empty() ? nullptr : instance_views_.data();
      view.geometry_count = std::uint32_t(geometry_views_.size());
      view.instance_count = std::uint32_t(instance_views_.size());
      view.top_nodes = top_nodes_.empty() ? nullptr : top_nodes_.data();
      view.instance_order = instance_order_.empty() ? nullptr : instance_order_.data();
      view.top_count = std::uint32_t(top_nodes_.size());
      return view;
    }

    std::size_t mesh_count() const { return meshes_.size(); }
    std::size_t instance_count() const { return sources_.size(); }

  private:
    struct Mesh {
      ::std::vector<float> positions;
      ::std::vector<float> normals;
      ::std::vector<std::uint32_t> indices;
    };

    struct Source {
      std::uint32_t mesh;
      mat4 transform;
      std::uint32_t mask;
    };

    void
    build_geometries() {
      std::size_t count = meshes_.size();

      geometry_views_.assign(count, Tracing::Geometry());

      for (std::size_t m=0; m<count; ++m) {
        Mesh const &mesh = meshes_[m];
        std::uint32_t primitives = std::uint32_t(mesh.indices.size() / 3);
        std::vector<detail::tracing::Bounds> bounds(primitives);
        std::vector<vec3> centers(primitives);

        auto primitive_bounds = [&](std::size_t p) {
          float const *a = mesh.positions.data() + std::size_t(mesh.indices[p * 3 + 0]) * 3;
          float const *b = mesh.positions.data() + std::size_t(mesh.indices[p * 3 + 1]) * 3;
          float const *c = mesh.positions.data() + std::size_t(mesh.indices[p * 3 + 2]) * 3;
          detail::tracing::expand(bounds[p], a, a);
          detail::tracing::expand(bounds[p], b, b);
          detail::tracing::expand(bounds[p], c, c);
          centers[p] = detail::tracing::center(bounds[p]);
        };
        if (primitives >= 4096)
          job_system().parallel_for(primitives, primitive_bounds, 1024);
        else
          for (unsigned p = 0; p < primitives; ++p)
            primitive_bounds(p);

        detail::tracing::BvhBuilder builder = { bounds, centers, 4 };
        builder.run();
        geometry_nodes_.push_back(detail::tracing::widen(builder.nodes));
        geometry_orders_.push_back(::std::move(builder.order));

        Tracing::Geometry &view = geometry_views_[m];
        view.positions = mesh.positions.data();
        view.normals = mesh.normals.empty() ? nullptr : mesh.normals.data();
        view.indices = mesh.indices.data();
        view.nodes = geometry_nodes_.back().data();
        view.order = geometry_orders_.back().data();
        view.primitive_count = primitives;
        for (int i=0; i<3; ++i) {
          view.bounds[i] = builder.nodes[0].box.min[i];
          view.bounds[3+i] = builder.nodes[0].box.max[i];
        }
      }
    }

    void
    build_instances() {
      std::size_t count = sources_.size();

      instance_views_.assign(count, Tracing::Instance());
      std::vector<detail::tracing::Bounds> bounds(count);
      std::vector<vec3> centers(count);

      for (std::size_t i=0; i<count; ++i) {
        Source const &source = sources_[i];
        Tracing::Instance &view = instance_views_[i];

        if (!detail::tracing::invert_affine(source.transform, view.world_to_object,
                                            view.object_to_world, view.normal_to_world))
          throw ::std::runtime_error("tracing instance transform is not invertible");

        view.geometry = source.mesh;
        view.mask = source.mask;

        float const *mesh_bounds = geometry_views_[source.mesh].bounds;
        constexpr float identity[] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
        view.identity = std::equal(identity, identity + 12, view.object_to_world);
        bounds[i] = detail::tracing::transform_bounds(view.object_to_world, mesh_bounds, mesh_bounds + 3);
        centers[i] = detail::tracing::center(bounds[i]);

        for (int k=0; k<3; ++k) {
          view.bounds[k] = bounds[i].min[k];
          view.bounds[3+k] = bounds[i].max[k];
        }
      }

      detail::tracing::BvhBuilder builder = { bounds, centers, 1 };
      builder.run();
      top_nodes_ = detail::tracing::widen(builder.nodes);
      instance_order_ = ::std::move(builder.order);
    }

    ::std::vector<Mesh> meshes_;
    ::std::vector<Source> sources_;
    ::std::vector<::std::vector<Tracing::Node>> geometry_nodes_;
    ::std::vector<::std::vector<std::uint32_t>> geometry_orders_;
    ::std::vector<Tracing::Geometry> geometry_views_;
    ::std::vector<Tracing::Instance> instance_views_;
    ::std::vector<Tracing::Node> top_nodes_;
    ::std::vector<std::uint32_t> instance_order_;
    bool built_ = false;
  };

  // One scalar ray. The shader API mirrors GLSL ray queries without the
  // extension names: initialize, proceed, confirm, committed.
  class RayQuery {
  public:
    static constexpr std::uint32_t FlagNone = 0;
    static constexpr std::uint32_t FlagOpaque = 1u << 0;
    static constexpr std::uint32_t FlagTerminateOnFirstHit = 1u << 1;

    void
    initialize(Tracing const &tracing, std::uint32_t flags, std::uint32_t mask,
               vec3 const &origin, float tmin, vec3 const &direction, float tmax) {
      tracing_ = &tracing;
      flags_ = flags;
      mask_ = mask;
      origin_ = origin;
      direction_ = direction;
      world_slabs_ = SlabRay(origin, direction);
      tmin_ = tmin;
      best_t_ = tmax;
      traversal_.start(tracing, tmin <= tmax, tmin);
      leaf_next_ = leaf_end_ = 0;
      instance_ = -1;
      committed_ = Hit();
      candidate_ = Hit();
      candidate_valid_ = false;
      done_ = false;
    }

    // Continues the traversal. Returns true when an uncommitted candidate
    // waits for confirm(). FlagOpaque commits hits internally and returns
    // after finding the nearest hit. FlagTerminateOnFirstHit stops at any hit.
    bool
    proceed() {
      candidate_valid_ = false;
      if (done_)
        return false;

      while (leaf_next_ < leaf_end_ || next_leaf()) {
        auto const &geometry = tracing_->geometries[tracing_->instances[instance_].geometry];
        unsigned primitive = geometry.order[leaf_next_++];
        float hit_t, u, v;
        if (!intersect_triangle(geometry, primitive, object_origin_, object_direction_,
                                tmin_, best_t_, hit_t, u, v))
          continue;
        candidate_ = {hit_t, u, v, std::uint32_t(instance_), primitive, true};
        candidate_valid_ = true;
        if (!(flags_ & (FlagOpaque | FlagTerminateOnFirstHit)))
          return true;
        confirm();
        if (flags_ & FlagTerminateOnFirstHit) {
          done_ = true;
          return false;
        }
      }
      done_ = true;
      return false;
    }

    void
    confirm() {
      if (!candidate_valid_)
        return;
      committed_ = candidate_;
      best_t_ = candidate_.t;
      candidate_valid_ = false;
    }

    bool committed() const { return committed_.valid; }
    bool candidate() const { return candidate_valid_; }
    float t() const { return committed_.t; }
    float candidate_t() const { return candidate_.t; }
    std::uint32_t instance() const { return committed_.instance; }
    std::uint32_t primitive() const { return committed_.primitive; }

    vec2
    barycentrics() const {
      return vec2(committed_.u, committed_.v);
    }

    vec3
    position() const {
      return origin_ + direction_ * committed_.t;
    }

    vec3
    normal() const {
      if (!committed_.valid)
        return vec3();

      Tracing::Instance const &object = tracing_->instances[committed_.instance];
      Tracing::Geometry const &geometry = tracing_->geometries[object.geometry];
      auto [a, b, c] = detail::tracing::triangle(geometry, committed_.primitive);
      vec3 n = cross(b - a, c - a);
      return normalize(object.identity ? n : detail::tracing::normal(object.normal_to_world, n));
    }

    vec3
    shading_normal() const {
      if (!committed_.valid)
        return vec3();

      Tracing::Instance const &object = tracing_->instances[committed_.instance];
      Tracing::Geometry const &geometry = tracing_->geometries[object.geometry];
      if (!geometry.normals)
        return normal();

      std::uint32_t primitive = committed_.primitive;
      std::uint32_t i0 = geometry.indices[primitive * 3 + 0];
      std::uint32_t i1 = geometry.indices[primitive * 3 + 1];
      std::uint32_t i2 = geometry.indices[primitive * 3 + 2];
      vec3 n0 = detail::tracing::load_vec3(geometry.normals + std::size_t(i0) * 3);
      vec3 n1 = detail::tracing::load_vec3(geometry.normals + std::size_t(i1) * 3);
      vec3 n2 = detail::tracing::load_vec3(geometry.normals + std::size_t(i2) * 3);
      float w = 1.0f - committed_.u - committed_.v;
      vec3 n = n0 * w + n1 * committed_.u + n2 * committed_.v;
      return normalize(object.identity ? n : detail::tracing::normal(object.normal_to_world, n));
    }

  private:
    struct Hit {
      float t = 0.0f;
      float u = 0.0f;
      float v = 0.0f;
      std::uint32_t instance = 0;
      std::uint32_t primitive = 0;
      bool valid = false;
    };

    static constexpr bool ordered = true;
    friend struct detail::tracing::Traversal;

    struct SlabRay {
      vec3 origin, inverse;

      SlabRay() = default;
      SlabRay(vec3 o, vec3 d) : origin(o) {
        for (int i=0; i<3; ++i) {
          bool zero = d[i] == 0.0f;
          inverse[i] = zero ? 0.0f : 1.0f / d[i];
        }
      }
    };

    bool next_leaf() {
      detail::tracing::Traversal::Leaf leaf;
      if (!traversal_.next(*tracing_, mask_, *this, leaf))
        return false;
      leaf_next_ = leaf.first;
      leaf_end_ = leaf.first + leaf.count;
      return true;
    }

    bool accept(float distance) const { return distance <= best_t_; }

    void enter(Tracing::Instance const &object, int instance) {
      if (instance == instance_)
        return;
      instance_ = instance;
      object_origin_ = object.identity ? origin_ : detail::tracing::point(object.world_to_object, origin_);
      object_direction_ = object.identity ? direction_ :
        detail::tracing::direction(object.world_to_object, direction_);
      object_slabs_ = object.identity ? world_slabs_ : SlabRay(object_origin_, object_direction_);
    }

    unsigned children(Tracing::Node const &node, Tracing::Instance const *object,
                      int instance, float distance[4]) {
      using namespace detail::tracing::simd;
      if (object)
        enter(*object, instance);
      auto const &ray = object ? object_slabs_ : world_slabs_;
      auto near = Ops::set1(tmin_), far = Ops::set1(best_t_);
      unsigned active = present(node);
      for (int axis = 0; axis < 3; ++axis) {
        auto lo = Ops::load(node.min[axis]), hi = Ops::load(node.max[axis]);
        auto origin = Ops::set1(ray.origin[axis]);
        float inverse = ray.inverse[axis];
        if (inverse == 0.0f) {
          active &= mask(Ops::bitand_(Ops::le(lo, origin), Ops::le(origin, hi)));
        } else {
          auto scale = Ops::set1(inverse);
          auto a = Ops::mul(Ops::sub(lo, origin), scale);
          auto b = Ops::mul(Ops::sub(hi, origin), scale);
          near = Ops::max(near, inverse < 0.0f ? b : a);
          far = Ops::min(far, inverse < 0.0f ? a : b);
        }
      }
      Ops::store(distance, near);
      return active & mask(Ops::le(near, far));
    }

    // Moller-Trumbore, two sided.
    static bool
    intersect_triangle(Tracing::Geometry const &geometry, std::uint32_t primitive,
                       vec3 const &origin, vec3 const &direction,
                       float tmin, float tmax, float &t, float &u, float &v) {
      std::uint32_t i0 = geometry.indices[primitive * 3 + 0];
      std::uint32_t i1 = geometry.indices[primitive * 3 + 1];
      std::uint32_t i2 = geometry.indices[primitive * 3 + 2];
      vec3 v0 = detail::tracing::vertex(geometry, i0);
      vec3 e1 = detail::tracing::vertex(geometry, i1) - v0;
      vec3 e2 = detail::tracing::vertex(geometry, i2) - v0;
      vec3 p = cross(direction, e2);
      float det = dot(e1, p);
      if (det == 0.0f)
        return false;

      vec3 s = origin - v0;
      float orientation = det < 0.0f ? -1.0f : 1.0f;
      float denominator = det * orientation;
      float numerator_u = dot(s, p) * orientation;
      if (numerator_u < 0.0f || numerator_u > denominator)
        return false;

      vec3 q = cross(s, e1);
      float numerator_v = dot(direction, q) * orientation;
      if (numerator_v < 0.0f || numerator_u + numerator_v > denominator)
        return false;

      float numerator_t = dot(e2, q) * orientation;
      if (numerator_t <= tmin * denominator || numerator_t >= tmax * denominator)
        return false;
      float inverse = 1.0f / denominator;
      t = numerator_t * inverse;
      u = numerator_u * inverse;
      v = numerator_v * inverse;
      return true;
    }

    Tracing const *tracing_ = nullptr;
    vec3 origin_;
    vec3 direction_;
    SlabRay world_slabs_;
    vec3 object_origin_;
    vec3 object_direction_;
    SlabRay object_slabs_;
    float tmin_ = 0.0f;
    float best_t_ = 0.0f;
    std::uint32_t flags_ = 0;
    std::uint32_t mask_ = 0xFFu;
    std::int32_t instance_ = -1;
    unsigned leaf_next_ = 0, leaf_end_ = 0;
    detail::tracing::Traversal traversal_;
    Hit committed_;
    Hit candidate_;
    bool candidate_valid_ = false;
    bool done_ = true;
  };

  // World-space axis-aligned box query. Each proceed() exposes one distinct
  // intersecting triangle, including boundary contact. Stop after the first
  // hit for an occupancy test; continue to enumerate all overlapping triangles.
  class BoxQuery {
  public:
    // Candidate mode enumerates all triangles in overlapping BVH leaves.
    // Use it when a later stage already tests each triangle against the region.
    enum class Mode { Exact, Candidates };
    void initialize(Tracing const &tracing, std::uint32_t mask, vec3 lo, vec3 hi,
                    Mode mode = Mode::Exact) {
      tracing_ = &tracing;
      exact_ = mode == Mode::Exact;
      mask_ = mask;
      for (int i = 0; i < 3; ++i) {
        world_.min[i] = lo[i];
        world_.max[i] = hi[i];
      }
      next_ = end_ = 0;
      traversal_.start(tracing, lo.x <= hi.x && lo.y <= hi.y && lo.z <= hi.z);
    }

    bool proceed() {
      if (!tracing_)
        return false;
      using namespace detail::tracing;
      for (;;) {
        if (next_ == end_) {
          Traversal::Leaf leaf;
          if (!traversal_.next(*tracing_, mask_, *this, leaf))
            return false;
          next_ = leaf.first;
          end_ = leaf.first + leaf.count;
        }
        auto const &geometry = tracing_->geometries[object_->geometry];
        primitive_ = geometry.order[next_++];
        triangle_ = detail::tracing::triangle(geometry, primitive_);
        if (!object_->identity)
          for (auto &vertex : triangle_)
            vertex = point(object_->object_to_world, vertex);
        if (!exact_ || triangle_box(world_, triangle_[0], triangle_[1], triangle_[2]))
          return true;
      }
    }

    std::uint32_t instance() const { return std::uint32_t(current_instance_); }
    std::uint32_t primitive() const { return primitive_; }

    std::array<vec3, 3> const &triangle() const { return triangle_; }

  private:
    static constexpr bool ordered = false;
    friend struct detail::tracing::Traversal;

    bool accept(float) const { return true; }
    void enter(Tracing::Instance const &object, int instance) {
      object_ = &object;
      current_instance_ = instance;
    }

    unsigned children(Tracing::Node const &node, Tracing::Instance const *object,
                      int, float distance[4]) const {
      using namespace detail::tracing;
      using namespace detail::tracing::simd;
      std::fill_n(distance, 4, 0.0f);
      unsigned active = present(node);
      if (!object || object->identity) {
        for (int axis = 0; axis < 3; ++axis) {
          active &= mask(Ops::bitand_(
            Ops::le(Ops::load(node.min[axis]), Ops::set1(world_.max[axis])),
            Ops::le(Ops::set1(world_.min[axis]), Ops::load(node.max[axis]))));
        }
        return active;
      }
      unsigned hits = 0;
      while (active) {
        unsigned i = std::countr_zero(active);
        active &= active - 1;
        float lo[] = {node.min[0][i], node.min[1][i], node.min[2][i]};
        float hi[] = {node.max[0][i], node.max[1][i], node.max[2][i]};
        auto world = transform_bounds(object->object_to_world, lo, hi);
        if (world_.min[0] <= world.max[0] && world_.max[0] >= world.min[0] &&
            world_.min[1] <= world.max[1] && world_.max[1] >= world.min[1] &&
            world_.min[2] <= world.max[2] && world_.max[2] >= world.min[2])
          hits |= 1u << i;
      }
      return hits;
    }

    Tracing const *tracing_ = nullptr;
    Tracing::Instance const *object_ = nullptr;
    std::array<vec3, 3> triangle_;
    bool exact_ = true;
    detail::tracing::Bounds world_;
    detail::tracing::Traversal traversal_;
    std::uint32_t mask_ = 0, next_ = 0, end_ = 0, primitive_ = 0;
    std::int32_t current_instance_ = -1;
  };

  // One ray per fragment lane. proceed() returns the lanes that have a
  // candidate, confirm() commits them, and committed() reports the final hit.
  class RayQueryLanes {
  public:
    void
    initialize(Tracing const &tracing, std::uint32_t flags, std::uint32_t mask,
               lane::vec3 const &origin, lane::f tmin,
               lane::vec3 const &direction, lane::f tmax) {
      alignas(32) float ox[lane::width], oy[lane::width], oz[lane::width];
      alignas(32) float dx[lane::width], dy[lane::width], dz[lane::width];
      alignas(32) float tn[lane::width], tf[lane::width];
      origin.x.store(ox); origin.y.store(oy); origin.z.store(oz);
      direction.x.store(dx); direction.y.store(dy); direction.z.store(dz);
      tmin.store(tn); tmax.store(tf);

      for (int i=0; i<lane::width; ++i)
        query_[i].initialize(tracing, flags, mask,
                             vec3(ox[i], oy[i], oz[i]), tn[i],
                             vec3(dx[i], dy[i], dz[i]), tf[i]);
    }

    std::uint32_t
    proceed() {
      std::uint32_t mask = 0;
      for (int i=0; i<lane::width; ++i)
        if (query_[i].proceed())
          mask |= 1u << i;
      return mask;
    }

    void
    confirm() {
      for (auto &query : query_)
        query.confirm();
    }

    lane::f
    committed() const {
      alignas(32) float value[lane::width];
      for (int i=0; i<lane::width; ++i)
        value[i] = query_[i].committed() ? 1.0f : 0.0f;
      return lane::pack(value);
    }

    lane::f
    t() const {
      alignas(32) float value[lane::width];
      for (int i=0; i<lane::width; ++i)
        value[i] = query_[i].committed() ? query_[i].t() : 0.0f;
      return lane::pack(value);
    }

    lane::vec2
    barycentrics() const {
      alignas(32) float u[lane::width], v[lane::width];
      for (int i=0; i<lane::width; ++i) {
        vec2 b = query_[i].barycentrics();
        u[i] = b.x;
        v[i] = b.y;
      }
      return lane::vec2(lane::pack(u), lane::pack(v));
    }

    lane::vec3
    position() const {
      return gather(&RayQuery::position);
    }

    lane::vec3 normal() const { return gather(&RayQuery::normal); }

    RayQuery const &operator[](int lane) const { return query_[lane]; }

  private:
    template<class Getter>
    lane::vec3 gather(Getter get) const {
      alignas(32) float x[lane::width], y[lane::width], z[lane::width];
      for (int i = 0; i < lane::width; ++i) {
        vec3 value = (query_[i].*get)();
        x[i] = value.x;
        y[i] = value.y;
        z[i] = value.z;
      }
      return lane::vec3(lane::pack(x), lane::pack(y), lane::pack(z));
    }

    RayQuery query_[lane::width];
  };

  // Convenience for shadow rays. Returns one per lane, 0 when the ray
  // reaches tmax and 1 when something blocks it first.
  inline lane::f
  trace_occlusion(Tracing const &tracing, lane::vec3 const &origin, lane::f tmin,
                  lane::vec3 const &direction, lane::f tmax,
                  std::uint32_t mask = 0xFFu) {
    RayQueryLanes query;
    query.initialize(tracing, RayQuery::FlagTerminateOnFirstHit, mask,
                     origin, tmin, direction, tmax);
    while (query.proceed() != 0)
      query.confirm();
    return query.committed();
  }

} // namespace gl
