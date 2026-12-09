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
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "lane.hpp"
#include "math.hpp"

namespace gl {

  // A built scene: bottom-level BVHs for meshes, a top-level BVH for
  // instances. Every pointer refers to storage owned by the TracingBuilder.
  struct Tracing {
    // 32 bytes. right <= 0 marks a leaf whose primitives are
    // order[left .. left - right - 1]. right > 0 is the second child.
    struct Node {
      float min[3];
      std::int32_t left;
      float max[3];
      std::int32_t right;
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
    };

    Geometry const *geometries;
    Instance const *instances;
    std::uint32_t geometry_count;
    std::uint32_t instance_count;
    Node const *top_nodes;
    std::uint32_t const *instance_order;
    std::uint32_t top_count;
  };

  static_assert(sizeof(Tracing::Node) == 32, "a BVH node is 32 bytes");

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

      // Binned SAH over primitive bounds and centroids. The order array is
      // partitioned in place; leaves keep a contiguous range of it.
      struct BvhBuilder {
        std::vector<Bounds> const &bounds;
        std::vector<vec3> const &centers;
        std::uint32_t leaf_size;
        std::vector<Tracing::Node> nodes;
        std::vector<std::uint32_t> order;

        int32_t
        build(std::uint32_t first, std::uint32_t count, Bounds &out) {
          out = Bounds();
          for (std::uint32_t i=0; i<count; ++i)
            expand(out, bounds[order[first+i]]);

          int32_t index = int32_t(nodes.size());
          nodes.emplace_back();
          nodes[index].left = 0;
          nodes[index].right = 0;
          for (int i=0; i<3; ++i) {
            nodes[index].min[i] = out.min[i];
            nodes[index].max[i] = out.max[i];
          }

          if (count <= leaf_size) {
            nodes[index].left = int32_t(first);
            nodes[index].right = -int32_t(count);
            return index;
          }

          Bounds cb;
          for (std::uint32_t i=0; i<count; ++i)
            expand(cb, centers[order[first+i]]);

          constexpr int BINS = 16;
          float best_cost = 1e30f;
          int best_axis = -1;
          int best_split = -1;

          for (int axis=0; axis<3; ++axis) {
            float lo = cb.min[axis];
            float extent = cb.max[axis] - lo;
            if (!(extent > 0.0f))
              continue;

            float scale = float(BINS) / extent;
            struct Bin { Bounds bounds; std::uint32_t count; };
            Bin bins[BINS];
            for (auto &bin : bins)
              bin.count = 0;

            for (std::uint32_t i=0; i<count; ++i) {
              std::uint32_t id = order[first+i];
              int b = int((centers[id][axis] - lo) * scale);
              b = b < 0 ? 0 : (b >= BINS ? BINS - 1 : b);
              bins[b].count++;
              expand(bins[b].bounds, bounds[id]);
            }

            Bounds left_bounds[BINS];
            Bounds right_bounds[BINS];
            std::uint32_t left_counts[BINS];
            std::uint32_t right_counts[BINS];

            Bounds acc;
            std::uint32_t total = 0;
            for (int i=0; i<BINS; ++i) {
              expand(acc, bins[i].bounds);
              total += bins[i].count;
              left_bounds[i] = acc;
              left_counts[i] = total;
            }

            acc = Bounds();
            total = 0;
            for (int i=BINS-1; i>=0; --i) {
              expand(acc, bins[i].bounds);
              total += bins[i].count;
              right_bounds[i] = acc;
              right_counts[i] = total;
            }

            for (int i=0; i<BINS-1; ++i) {
              std::uint32_t lc = left_counts[i];
              std::uint32_t rc = right_counts[i+1];
              if (!lc || !rc)
                continue;

              float cost = area(left_bounds[i]) * float(lc) +
                           area(right_bounds[i+1]) * float(rc);
              if (cost < best_cost) {
                best_cost = cost;
                best_axis = axis;
                best_split = i + 1;
              }
            }
          }

          std::uint32_t mid = first + count / 2;
          std::uint32_t left_count = 0;

          if (best_axis >= 0) {
            float lo = cb.min[best_axis];
            float scale = float(BINS) / (cb.max[best_axis] - lo);
            auto begin = order.begin() + first;
            auto split = ::std::partition(begin, begin + count,
              [&](std::uint32_t id) {
                int b = int((centers[id][best_axis] - lo) * scale);
                b = b < 0 ? 0 : (b >= BINS ? BINS - 1 : b);
                return b < best_split;
              });
            left_count = std::uint32_t(split - begin);
          }

          // Degenerate centroids or a failed partition: split at the median.
          if (left_count == 0 || left_count == count) {
            int axis = best_axis;
            if (axis < 0) {
              axis = 0;
              for (int a=1; a<3; ++a)
                if (cb.max[a] - cb.min[a] > cb.max[axis] - cb.min[axis])
                  axis = a;
            }
            auto begin = order.begin() + first;
            ::std::nth_element(begin, order.begin() + mid, begin + count,
              [&](std::uint32_t a, std::uint32_t b) {
                return centers[a][axis] < centers[b][axis];
              });
            left_count = mid - first;
          }

          Bounds left_box;
          Bounds right_box;
          int32_t left = build(first, left_count, left_box);
          int32_t right = build(first + left_count, count - left_count, right_box);
          nodes[index].left = left;
          nodes[index].right = right;

          out = left_box;
          expand(out, right_box);
          for (int i=0; i<3; ++i) {
            nodes[index].min[i] = out.min[i];
            nodes[index].max[i] = out.max[i];
          }
          return index;
        }

        void
        run() {
          nodes.clear();
          order.resize(bounds.size());
          for (std::uint32_t i=0; i<order.size(); ++i)
            order[i] = i;
          if (order.empty())
            return;
          nodes.reserve(order.size() * 2);
          Bounds bounds_out;
          build(0, std::uint32_t(order.size()), bounds_out);
        }
      };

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
      return std::uint32_t(meshes_.size() - 1);
    }

    std::uint32_t
    add_instance(std::uint32_t mesh, mat4 const &transform,
                 std::uint32_t mask = 0xFFu) {
      if (mesh >= meshes_.size())
        throw ::std::runtime_error("tracing instance uses an unknown mesh");

      Source source;
      source.mesh = mesh;
      source.transform = transform;
      source.mask = mask;
      sources_.push_back(source);
      return std::uint32_t(sources_.size() - 1);
    }

    void
    build() {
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
      std::vector<detail::tracing::Bounds> mesh_bounds(count);

      for (std::size_t m=0; m<count; ++m) {
        Mesh const &mesh = meshes_[m];
        std::uint32_t primitives = std::uint32_t(mesh.indices.size() / 3);
        std::vector<detail::tracing::Bounds> bounds(primitives);
        std::vector<vec3> centers(primitives);

        for (std::uint32_t p=0; p<primitives; ++p) {
          float const *a = mesh.positions.data() + std::size_t(mesh.indices[p * 3 + 0]) * 3;
          float const *b = mesh.positions.data() + std::size_t(mesh.indices[p * 3 + 1]) * 3;
          float const *c = mesh.positions.data() + std::size_t(mesh.indices[p * 3 + 2]) * 3;
          detail::tracing::expand(bounds[p], a, a);
          detail::tracing::expand(bounds[p], b, b);
          detail::tracing::expand(bounds[p], c, c);
          centers[p] = detail::tracing::center(bounds[p]);
          detail::tracing::expand(mesh_bounds[m], bounds[p]);
        }

        detail::tracing::BvhBuilder builder = { bounds, centers, 4 };
        builder.run();
        geometry_nodes_.push_back(::std::move(builder.nodes));
        geometry_orders_.push_back(::std::move(builder.order));

        Tracing::Geometry &view = geometry_views_[m];
        view.positions = mesh.positions.data();
        view.normals = mesh.normals.empty() ? nullptr : mesh.normals.data();
        view.indices = mesh.indices.data();
        view.nodes = geometry_nodes_.back().data();
        view.order = geometry_orders_.back().data();
        view.primitive_count = primitives;
        for (int i=0; i<3; ++i) {
          view.bounds[i] = mesh_bounds[m].min[i];
          view.bounds[3+i] = mesh_bounds[m].max[i];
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
        for (int corner=0; corner<8; ++corner) {
          vec3 p(corner & 1 ? mesh_bounds[3] : mesh_bounds[0],
                 corner & 2 ? mesh_bounds[4] : mesh_bounds[1],
                 corner & 4 ? mesh_bounds[5] : mesh_bounds[2]);
          vec3 w = detail::tracing::point(view.object_to_world, p);
          detail::tracing::expand(bounds[i], &w.x, &w.x);
        }
        centers[i] = detail::tracing::center(bounds[i]);

        for (int k=0; k<3; ++k) {
          view.bounds[k] = bounds[i].min[k];
          view.bounds[3+k] = bounds[i].max[k];
        }
      }

      detail::tracing::BvhBuilder builder = { bounds, centers, 4 };
      builder.run();
      top_nodes_ = ::std::move(builder.nodes);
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
      stack_size_ = 0;
      instance_ = -1;
      committed_ = Hit();
      candidate_ = Hit();
      candidate_valid_ = false;
      done_ = true;

      if (tracing.top_nodes && tracing.top_count > 0) {
        done_ = false;
        push(0, -1, tmin);
      }
    }

    // Continues the traversal. Returns true when an uncommitted candidate
    // waits for confirm(). FlagOpaque commits hits internally and returns
    // after finding the nearest hit. FlagTerminateOnFirstHit stops at any hit.
    bool
    proceed() {
      candidate_valid_ = false;
      if (done_)
        return false;

      while (stack_size_ > 0) {
        Entry entry = stack_[--stack_size_];
        if (entry.t > best_t_)
          continue;

        if (entry.instance < 0) {
          Tracing::Node const &node = tracing_->top_nodes[entry.node];
          float t;
          if (entry.node == 0 &&
              !intersect(node.min, node.max, world_slabs_, t))
            continue;

          if (node.right <= 0) {
            for (std::int32_t k=0; k < -node.right; ++k) {
              std::uint32_t instance = tracing_->instance_order[node.left + k];
              Tracing::Instance const &object = tracing_->instances[instance];
              if ((object.mask & mask_) == 0)
                continue;
              float object_t;
              if (intersect(object.bounds, object.bounds + 3, world_slabs_, object_t))
                push(0, std::int32_t(instance), object_t);
            }
          } else {
            push_children(node, tracing_->top_nodes, entry.instance, world_slabs_);
          }
          continue;
        }

        if (entry.instance != instance_) {
          instance_ = entry.instance;
          Tracing::Instance const &object = tracing_->instances[instance_];
          object_origin_ = detail::tracing::point(object.world_to_object, origin_);
          object_direction_ = detail::tracing::direction(object.world_to_object, direction_);
          object_slabs_ = SlabRay(object_origin_, object_direction_);
        }

        Tracing::Geometry const &geometry = tracing_->geometries[
          tracing_->instances[instance_].geometry];
        Tracing::Node const &node = geometry.nodes[entry.node];
        float t;
        if (entry.node == 0 &&
            !intersect(node.min, node.max, object_slabs_, t))
          continue;

        if (node.right > 0) {
          push_children(node, geometry.nodes, entry.instance, object_slabs_);
          continue;
        }

        // A leaf can contain several triangles. Keep its nearest hit, so a
        // farther triangle in traversal order never hides a nearer one.
        Hit nearest {best_t_};

        for (std::int32_t k=0; k < -node.right; ++k) {
          std::uint32_t primitive = geometry.order[node.left + k];
          float hit_t;
          float u, v;
          if (!intersect_triangle(geometry, primitive, object_origin_,
                                  object_direction_, tmin_, nearest.t, hit_t, u, v))
            continue;
          nearest = { hit_t, u, v, std::uint32_t(instance_), primitive, true };
          if (flags_ & FlagTerminateOnFirstHit)
            break;
        }

        if (nearest.valid) {
          candidate_ = nearest;
          candidate_valid_ = true;

          if (flags_ & (FlagOpaque | FlagTerminateOnFirstHit)) {
            confirm();
            if (flags_ & FlagTerminateOnFirstHit) {
              done_ = true;
              return false;
            }
            continue;
          }
          return true;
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
      std::uint32_t primitive = committed_.primitive;
      std::uint32_t i0 = geometry.indices[primitive * 3 + 0];
      std::uint32_t i1 = geometry.indices[primitive * 3 + 1];
      std::uint32_t i2 = geometry.indices[primitive * 3 + 2];
      vec3 a = vertex(geometry, i0);
      vec3 b = vertex(geometry, i1);
      vec3 c = vertex(geometry, i2);
      vec3 n = cross(b - a, c - a);
      return normalize(detail::tracing::normal(object.normal_to_world, n));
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
      vec3 n0 = vertex_normal(geometry, i0);
      vec3 n1 = vertex_normal(geometry, i1);
      vec3 n2 = vertex_normal(geometry, i2);
      float w = 1.0f - committed_.u - committed_.v;
      vec3 n = n0 * w + n1 * committed_.u + n2 * committed_.v;
      return normalize(detail::tracing::normal(object.normal_to_world, n));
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

    struct Entry {
      std::uint32_t node;
      std::int32_t instance;   // -1 for a top-level node
      float t;                  // box entry distance
    };

    static constexpr int STACK_SIZE = 128;

    void
    push(std::uint32_t node, std::int32_t instance, float t) {
      if (stack_size_ < STACK_SIZE)
        stack_[stack_size_++] = { node, instance, t };
    }

    struct SlabRay {
      vec3 origin, inverse;
      bool parallel = false;

      SlabRay() = default;
      SlabRay(vec3 o, vec3 d) : origin(o) {
        for (int i=0; i<3; ++i) {
          bool zero = d[i] == 0.0f;
          parallel |= zero;
          inverse[i] = zero ? 0.0f : 1.0f / d[i];
        }
      }
    };

    // Visits the nearer child first. This keeps the current best t small
    // early, so farther subtrees fail the slab test sooner.
    void
    push_children(Tracing::Node const &node, Tracing::Node const *children,
                  std::int32_t instance, SlabRay const &ray) {
      Tracing::Node const &a = children[node.left];
      Tracing::Node const &b = children[node.right];

      float ta, tb;
      bool ha = intersect(a.min, a.max, ray, ta);
      bool hb = intersect(b.min, b.max, ray, tb);
      if (ha && (!hb || ta >= tb)) {
        push(node.left, instance, ta);
        ha = false;
      }
      if (hb)
        push(node.right, instance, tb);
      if (ha)
        push(node.left, instance, ta);
    }

    bool
    intersect(float const lo[3], float const hi[3], SlabRay const &ray,
              float &t_entry) const {
      float enter = tmin_, exit = best_t_;
      if (ray.parallel) {
        // Parallel to a face: an origin on or inside the slab puts no
        // constraint on t. An origin outside the slab rules out the hit.
        for (int i=0; i<3; ++i) {
          if (ray.inverse[i] == 0.0f) {
            if (ray.origin[i] < lo[i] || ray.origin[i] > hi[i])
              return false;
            continue;
          }
          float a = (lo[i] - ray.origin[i]) * ray.inverse[i];
          float b = (hi[i] - ray.origin[i]) * ray.inverse[i];
          enter = ::std::max(enter, ::std::min(a, b));
          exit = ::std::min(exit, ::std::max(a, b));
        }
      } else {
        float a0 = (lo[0] - ray.origin.x) * ray.inverse.x;
        float a1 = (hi[0] - ray.origin.x) * ray.inverse.x;
        float b0 = (lo[1] - ray.origin.y) * ray.inverse.y;
        float b1 = (hi[1] - ray.origin.y) * ray.inverse.y;
        float c0 = (lo[2] - ray.origin.z) * ray.inverse.z;
        float c1 = (hi[2] - ray.origin.z) * ray.inverse.z;

        enter = ::std::max(::std::max(::std::min(a0, a1), ::std::min(b0, b1)),
                                 ::std::min(c0, c1));
        exit = ::std::min(::std::min(::std::max(a0, a1), ::std::max(b0, b1)),
                                ::std::max(c0, c1));
        enter = ::std::max(enter, tmin_);
        exit = ::std::min(exit, best_t_);
      }
      t_entry = enter;
      return enter <= exit;
    }

    static vec3
    vertex(Tracing::Geometry const &geometry, std::uint32_t index) {
      float const *p = geometry.positions + ::std::size_t(index) * 3;
      return vec3(p[0], p[1], p[2]);
    }

    static vec3
    vertex_normal(Tracing::Geometry const &geometry, std::uint32_t index) {
      float const *n = geometry.normals + ::std::size_t(index) * 3;
      return vec3(n[0], n[1], n[2]);
    }

    // Moller-Trumbore, two sided.
    static bool
    intersect_triangle(Tracing::Geometry const &geometry, std::uint32_t primitive,
                       vec3 const &origin, vec3 const &direction,
                       float tmin, float tmax, float &t, float &u, float &v) {
      std::uint32_t i0 = geometry.indices[primitive * 3 + 0];
      std::uint32_t i1 = geometry.indices[primitive * 3 + 1];
      std::uint32_t i2 = geometry.indices[primitive * 3 + 2];
      vec3 v0 = vertex(geometry, i0);
      vec3 e1 = vertex(geometry, i1) - v0;
      vec3 e2 = vertex(geometry, i2) - v0;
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
    Entry stack_[STACK_SIZE];
    int stack_size_ = 0;
    Hit committed_;
    Hit candidate_;
    bool candidate_valid_ = false;
    bool done_ = true;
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
      alignas(32) float x[lane::width], y[lane::width], z[lane::width];
      for (int i=0; i<lane::width; ++i) {
        vec3 p = query_[i].position();
        x[i] = p.x;
        y[i] = p.y;
        z[i] = p.z;
      }
      return lane::vec3(lane::pack(x), lane::pack(y), lane::pack(z));
    }

    lane::vec3
    normal() const {
      alignas(32) float x[lane::width], y[lane::width], z[lane::width];
      for (int i=0; i<lane::width; ++i) {
        vec3 n = query_[i].normal();
        x[i] = n.x;
        y[i] = n.y;
        z[i] = n.z;
      }
      return lane::vec3(lane::pack(x), lane::pack(y), lane::pack(z));
    }

    RayQuery const &operator[](int lane) const { return query_[lane]; }

  private:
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
