#pragma once

// Rasterizer backend.
//
// detail::Rasterizer runs the draws and dispatches: task and mesh
// workgroups, tile bins, the triangle rasterizer and the compute
// dispatcher. The fixed raster state arrives per call as a gl::PipelineState
// from pipeline.hpp. The depth pixels belong to the caller: set_target
// takes a float* that it reads and writes but never owns.

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "../job_system.hpp"
#include "../pipeline.hpp"
#include "../shader.hpp"

namespace gl {
  // Twice the signed area of the triangle (x, y) of three clip positions.
  template<typename T>
  T
  area2(::gl::vec<2,T> const& v0, ::gl::vec<2,T> const& v1, ::gl::vec<2,T> const& v2) {
    return (v1.x - v0.x) * (v2.y - v0.y) - (v1.y - v0.y) * (v2.x - v0.x);
  }

  template<typename F>
  void
  parallel_for(::std::size_t n, F const& f, ::std::size_t chunk = 1) {
    job_system().parallel_for(n, f, chunk);
  }

  inline unsigned char
  unorm8(float v) {
    v = ::std::min(::std::max(v, 0.0f), 1.0f);
    return static_cast<unsigned char>(v * 255.0f + 0.5f);
  }

  namespace detail {
    template<typename Stage, ::std::size_t Count, ::std::size_t Shared>
    struct StageStorage {
      struct Registers {
        alignas(Stage) unsigned char stages[sizeof(Stage) * Count];
        alignas(::std::max_align_t) unsigned char shared[Shared == 0 ? 1 : Shared];
      };

      // Keep plain and smaller stages on the stack. Large workgroups use
      // separate storage so nested jobs do not grow the worker stack as fast.
      static constexpr bool on_stack = sizeof(Registers) <= 4096;
      ::std::conditional_t<on_stack, Registers, ::std::unique_ptr<Registers>> storage;
      Stage *stages;
      unsigned char *shared;

      StageStorage() {
        Registers *raw;
        if constexpr (on_stack) {
          raw = &storage;
        } else {
          storage = ::std::make_unique_for_overwrite<Registers>();
          raw = storage.get();
        }
        ::std::memset(raw->stages, 0, sizeof(raw->stages));
        stages = reinterpret_cast<Stage *>(raw->stages);
        shared = nullptr;
        if constexpr (Shared != 0) {
          ::std::memset(raw->shared, 0, Shared);
          shared = raw->shared;
        }
      }
    };

    // Every linked program exposes the shader numeric types and the uniform
    // binding block. Render and compute pipelines refine this base.
    template<typename P>
    concept ShaderProgram = requires (P &p) {
      typename P::Float;
      typename P::vec2;
      typename P::vec3;
      typename P::vec4;
      typename P::mat4;
      p.uniform;
    };

    template<typename P>
    concept GraphicsProgram = ShaderProgram<P> &&
      requires (P &p, P const &pc, ::std::size_t n,
                typename P::Mesh &v, typename P::Float const *w,
                typename P::vec3 const &q) {
      typename P::Task;
      typename P::Mesh;
      typename P::Fragment;
      { pc.mesh_groups } -> ::std::convertible_to<::std::size_t>;
      { pc.tasks } -> ::std::convertible_to<::std::size_t>;
      { pc.invocations } -> ::std::convertible_to<::std::size_t>;
      { pc.max_vertices } -> ::std::convertible_to<::std::size_t>;
      { pc.max_primitives } -> ::std::convertible_to<::std::size_t>;
      { P::dynamic } -> ::std::convertible_to<bool>;
      p.gl_Position;
      p.gl_VertexCount;
      p.gl_VertexBase;
      p.gl_PrimitiveBase;
      p.gl_TriangleCount;
      p.gl_Triangles;
      p.gl_TaskCount;
      { P::has_flat_varyings } -> ::std::convertible_to<bool>;
      p.gl_ProvokingVertex;
      p.mesh_group_count();
      p.active_group(n, n);
      p.emitted(n);
      p.task_attribute;
      p.mesh_attribute;
      p.varying;
      { P::fix_varying(&v, w, n) };
      p.interpolate(q, n, n, n);
      p.interpolate(q, n, n, n, n);
    };

    template<typename P>
    concept ComputeProgram = ShaderProgram<P> &&
      requires (P &p, typename P::Shader *s, void *base) {
      typename P::Shader;
      { P::local_size } -> ::std::convertible_to<::std::size_t>;
      { P::local_size_x } -> ::std::convertible_to<::std::size_t>;
      { P::local_size_y } -> ::std::convertible_to<::std::size_t>;
      { P::local_size_z } -> ::std::convertible_to<::std::size_t>;
      { P::shared_bytes } -> ::std::convertible_to<::std::size_t>;
      p.buffer;
      p.image;
      p.bind_shared(s, base);
    };

    inline float
    blend_factor(BlendFactor f, float s, float d, float sa, float da, bool alpha) {
      switch (f) {
        case BlendFactor::Zero: return 0.0f;
        case BlendFactor::One: return 1.0f;
        case BlendFactor::SrcColor: return s;
        case BlendFactor::OneMinusSrcColor: return 1.0f - s;
        case BlendFactor::DstColor: return d;
        case BlendFactor::OneMinusDstColor: return 1.0f - d;
        case BlendFactor::SrcAlpha: return sa;
        case BlendFactor::OneMinusSrcAlpha: return 1.0f - sa;
        case BlendFactor::DstAlpha: return da;
        case BlendFactor::OneMinusDstAlpha: return 1.0f - da;
        case BlendFactor::SrcAlphaSaturate:
          return alpha ? 1.0f : ::std::min(sa, 1.0f - da);
      }

      return 0.0f;
    }

    inline float
    blend_op(BlendOp op, float s, float d) {
      switch (op) {
        case BlendOp::Add: return s + d;
        case BlendOp::Subtract: return s - d;
        case BlendOp::ReverseSubtract: return d - s;
        case BlendOp::Min: return ::std::min(s, d);
        case BlendOp::Max: return ::std::max(s, d);
      }

      return s;
    }

    // The Vulkan depth comparison. ref is the fragment window z in [0, 1]
    // and stored is the depth attachment value. Never passes no fragment,
    // Always passes every fragment; the enable flags decide separately
    // whether the comparison runs and whether a pass writes.
    inline bool
    depth_pass(DepthCompare op, float ref, float stored) {
      switch (op) {
        case DepthCompare::Never: return false;
        case DepthCompare::Less: return ref < stored;
        case DepthCompare::Equal: return ref == stored;
        case DepthCompare::LessEqual: return ref <= stored;
        case DepthCompare::Greater: return ref > stored;
        case DepthCompare::GreaterEqual: return ref >= stored;
        case DepthCompare::NotEqual: return ref != stored;
        case DepthCompare::Always: return true;
      }

      return false;
    }

    // Combines one fragment with the value already in the target. src and dst
    // are RGBA in the target's stored color space.
    inline void
    blend_color(BlendState const& b, float const src[4], float const dst[4],
                float out[4]) {
      float sa = src[3], da = dst[3];

      auto combine = [](BlendOp op, BlendFactor sf, BlendFactor df,
                        float s, float d, float sa, float da, bool alpha) {
        if (op == BlendOp::Min)
          return ::std::min(s, d);
        if (op == BlendOp::Max)
          return ::std::max(s, d);

        float fs = blend_factor(sf, s, d, sa, da, alpha);
        float fd = blend_factor(df, s, d, sa, da, alpha);
        return blend_op(op, fs * s, fd * d);
      };

      for (int k=0; k<3; ++k)
        out[k] = combine(b.color_op, b.src_color, b.dst_color,
                         src[k], dst[k], sa, da, false);

      out[3] = combine(b.alpha_op, b.src_alpha, b.dst_alpha,
                       sa, da, sa, da, true);
    }

    template<typename T>
    bool
    accept_triangle(::gl::vec<4,T> const& v0, ::gl::vec<4,T> const& v1, ::gl::vec<4,T> const& v2,
                    PipelineState const& state) {
      if (v0.w <= 0 || v1.w <= 0 || v2.w <= 0)
        return false;

      T area = area2<T>(v0, v1, v2);
      if (area == 0)
        return false;

      if (state.cull == Cull::Back && !(area > 0))
        return false;
      if (state.cull == Cull::Front && (area > 0))
        return false;

      return true;
    }

    class Rasterizer;

    template<GraphicsProgram Prog>
    void
    draw_triangle(Rasterizer& rasterizer, Prog& prog, ::std::size_t i0, ::std::size_t i1, ::std::size_t i2, ::std::size_t provoking,
                  ::std::size_t col_begin, ::std::size_t col_end,
                  ::std::size_t row_begin, ::std::size_t row_end,
                  PipelineState const& state);

    class Rasterizer {
    public:
      static constexpr ::std::size_t bin_tile_size = 16;
      static constexpr ::std::size_t fullscreen_tile_size = 32;

      struct Bin {
        unsigned generation = 0;
        ::std::vector<::std::size_t> items;
      };

      ::std::size_t width = 0, height = 0;
      unsigned char (*buffer)[4] = nullptr;
      float (*hdr_buffer)[4] = nullptr;
      // One u32 per pixel, for an R32_UINT target. The three color pointers
      // are exclusive: at most one is set by set_target.
      unsigned *uint_buffer = nullptr;
      float *depth = nullptr;
      ::std::vector<Bin> local_bins;
      ::std::size_t tiles_x = 0, tiles_y = 0, slices = 1;
      unsigned bin_generation = 0;

      Rasterizer() = default;

      // Points the rasterizer at a w-by-h target. The color pixels are BGRA8,
      // or RGBA32F when an hdr pointer is supplied, or R32_UINT when a uint
      // pointer is supplied. depth_pixels is caller owned. The bin storage is
      // reused when the new target is not larger.
      void
      set_target(::std::size_t w, ::std::size_t h, unsigned char (*color)[4],
                 float (*hdr)[4], unsigned *uint_color, float *depth_pixels) {
        width = w;
        height = h;
        buffer = color;
        hdr_buffer = hdr;
        uint_buffer = uint_color;
        depth = depth_pixels;
        tiles_x = (w + bin_tile_size - 1) / bin_tile_size;
        tiles_y = (h + bin_tile_size - 1) / bin_tile_size;
        slices = job_system().threads() + 1;

        ::std::size_t bins = slices * tiles_x * tiles_y;
        if (local_bins.size() < bins)
          local_bins.resize(bins);
      }

      // Resets the depth pixels before a new frame. The default 1.0 is the
      // far plane of the [0, 1] window depth range. The tile bins are
      // cleared by draw() itself.
      void
      clear_depth(float value = 1.0f) {
        ::std::size_t const n = width * height;
        parallel_for(n, [this,value](::std::size_t i) {
          depth[i] = value;
        }, 4096);
      }

      // Validates one draw against the bound target before any work runs.
      // The output and the format must agree: gl_FragUint output needs
      // R32_UINT and vice versa. Blending has no integer definition, so an
      // enabled blend state is rejected on R32_UINT. The depth test and the
      // depth compare run on the window z in [0, 1] everywhere.
      template<GraphicsProgram P>
      void
      check_draw_target(PipelineState const& state) const {
        constexpr bool writes_uint =
          ::gl::shader::fragment_writes_uint<typename P::Fragment>::value;
        bool const uint_target = uint_buffer != nullptr;

        if (!buffer && !hdr_buffer && !uint_buffer && depth)
          return;

        if (uint_target && state.blend.enable)
          throw ::std::runtime_error(
            "blending is not defined for an R32_UINT target");
        if (uint_target != writes_uint) {
          if (uint_target)
            throw ::std::runtime_error(
              "an R32_UINT target requires a fragment shader that writes "
              "gl_FragUint");
          throw ::std::runtime_error(
            "a fragment shader that writes gl_FragUint requires an R32_UINT "
            "target");
        }
      }

      // Dynamic draw. The task shader emits mesh workgroups, and every emitted
      // workgroup runs. This is the modern task/mesh dataflow.
      template<GraphicsProgram P>
      void
      draw(P& p, PipelineState const& state = {}) {
        static_assert(P::dynamic,
                      "use draw(program, triangles_per_task) for a fixed task mask");
        p.reset_task_draws();
        draw_impl(p, 0, p.tasks, state);
      }

      // Mesh-task indirect draw. Each record supplies a 1D task count and a
      // base instance. The record index becomes gl_DrawID. Tasks beyond the
      // linked task capacity are dropped.
      template<GraphicsProgram P>
      void
      draw_indirect(P& p, MeshTasksIndirect const *records, ::std::size_t count,
                    PipelineState const& state = {}) {
        static_assert(P::dynamic,
                      "indirect dispatch needs an emitting task shader");

        p.reset_task_draws();

        ::std::size_t tasks = 0;

        if (records) {
          for (::std::size_t r=0; r<count && tasks<p.tasks; ++r) {
            unsigned n = records[r].task_count;

            for (unsigned k=0; k<n && tasks<p.tasks; ++k, ++tasks) {
              p.task_group_id[tasks] = k;
              p.task_draw_id[tasks] = unsigned(r);
              p.task_base_instance[tasks] = records[r].base_instance;
            }
          }
        }

        draw_impl(p, 0, tasks, state);
      }

      // Compute dispatch, the vkCmdDispatch workgroup counts x, y and z.
      // Independent workgroups run on the graphics job pool. The workgroup
      // size comes from the shader's gl_LocalSizeX/Y/Z. Local IDs
      // linearize x first; every global ID is workGroupID * workGroupSize
      // + localInvocationID. Zero counts are a no-op; an overflowing group
      // product throws instead of wrapping.
      template<ComputeProgram P>
      void
      dispatch(P& p, unsigned x, unsigned y = 1, unsigned z = 1) {
        using Shader = typename P::Shader;
        // static: the lambda reads these as constants, so no capture is needed.
        static constexpr ::std::size_t local_x = P::local_size_x;
        static constexpr ::std::size_t local_y = P::local_size_y;
        static constexpr ::std::size_t local_z = P::local_size_z;
        static constexpr ::std::size_t local = P::local_size;

        if (!x || !y || !z)
          return;

        if (x > ::std::size_t(-1) / y
            || ::std::size_t(x) * y > ::std::size_t(-1) / z)
          throw ::std::runtime_error("dispatch group counts overflow");

        ::std::size_t groups = ::std::size_t(x) * y * z;

        // Independent groups can fill the pool without queuing every invocation.
        bool serial = groups >= 4 * (job_system().threads() + 1);
        parallel_for(groups, [&p,x,y,z,serial](::std::size_t group) {
          StageStorage<Shader, local, P::shared_bytes> storage;
          auto stages = storage.stages;

          unsigned gx = unsigned(group % x);
          unsigned gy = unsigned((group / x) % y);
          unsigned gz = unsigned(group / (::std::size_t(x) * y));

          for (::std::size_t j=0; j<local; ++j) {
            Shader *s = stages + j;

            unsigned lx = unsigned(j % local_x);
            unsigned ly = unsigned((j / local_x) % local_y);
            unsigned lz = unsigned(j / (local_x * local_y));

            s->gl_WorkGroupID = ::gl::vec<3,unsigned>(gx, gy, gz);
            s->gl_LocalInvocationID = ::gl::vec<3,unsigned>(lx, ly, lz);
            s->gl_LocalInvocationIndex = unsigned(j);
            s->gl_GlobalInvocationID = ::gl::vec<3,unsigned>(
              gx * unsigned(local_x) + lx, gy * unsigned(local_y) + ly,
              gz * unsigned(local_z) + lz);
            s->gl_NumWorkGroups = ::gl::vec<3,unsigned>(x, y, z);
            s->gl_WorkGroupSize = ::gl::vec<3,unsigned>(
              unsigned(local_x), unsigned(local_y), unsigned(local_z));

            p.uniform.bind(s);
            p.buffer.bind(s);
            p.image.bind(s);

            if constexpr (P::shared_bytes > 0)
              p.bind_shared(s, storage.shared);
          }

          if constexpr (requires { p.run(stages, local, serial); })
            p.run(stages, local, serial);
          else
            p.run(stages, local);
        }, 1);
      }

      // Legacy draw. Each task sets gl_TaskCount, and a mesh invocation runs
      // when its task is visible.
      template<GraphicsProgram P>
      void
      draw(P& p, ::std::size_t triangles_per_task, PipelineState const& state = {}) {
        static_assert(!P::dynamic,
                      "an emitting task shader does not use triangles_per_task");
        draw_impl(p, triangles_per_task, p.tasks, state);
      }

      template<GraphicsProgram P>
      void
      draw_impl(P& p, ::std::size_t triangles_per_task, ::std::size_t task_count,
                PipelineState const& state) {
        check_draw_target<P>(state);
        run_tasks(p, task_count);

        if (++bin_generation == 0) {
          for (auto& bin : local_bins)
            bin.generation = 0;
          bin_generation = 1;
        }

        using T = typename P::Float;

        ::std::size_t const invocations = p.invocations;
        ::std::size_t const tiles = tiles_x * tiles_y;

        parallel_for(slices, [&p,this,invocations,tiles,triangles_per_task,&state](::std::size_t k) {
          ::std::size_t const begin = invocations * k / slices;
          ::std::size_t const end = invocations * (k + 1) / slices;
          Bin* out = local_bins.data() + k * tiles;

          for (::std::size_t i=begin; i<end; ++i) {
            if (!p.active_group(i, triangles_per_task))
              continue;

            // Consume each mesh group's output while its vertices are hot.
            run_mesh(p, i);

            ::std::size_t tri_base = p.gl_PrimitiveBase[i];
            ::std::size_t count = p.gl_TriangleCount[i];

            for (::std::size_t t=0; t<count; ++t) {
              unsigned const *idx = p.gl_Triangles + tri_base + 3*t;
              auto v0 = p.gl_Position[idx[0]];
              auto v1 = p.gl_Position[idx[1]];
              auto v2 = p.gl_Position[idx[2]];

              if (!accept_triangle<T>(v0, v1, v2, state))
                continue;

              int minx = ::std::max(0, int(::std::floor(::std::min({v0.x, v1.x, v2.x}))));
              int miny = ::std::max(0, int(::std::floor(::std::min({v0.y, v1.y, v2.y}))));
              int maxx = ::std::min(int(width) - 1, int(::std::ceil(::std::max({v0.x, v1.x, v2.x}))));
              int maxy = ::std::min(int(height) - 1, int(::std::ceil(::std::max({v0.y, v1.y, v2.y}))));

              if (minx > maxx || miny > maxy)
                continue;

              int tx0 = minx / int(bin_tile_size);
              int tx1 = ::std::min(int(tiles_x) - 1, maxx / int(bin_tile_size));
              int ty0 = miny / int(bin_tile_size);
              int ty1 = ::std::min(int(tiles_y) - 1, maxy / int(bin_tile_size));

              for (int ty=ty0; ty<=ty1; ++ty)
                for (int tx=tx0; tx<=tx1; ++tx) {
                  Bin& bin = out[ty * tiles_x + tx];
                  if (bin.generation != this->bin_generation) {
                    bin.items.clear();
                    bin.generation = this->bin_generation;
                  }
                  bin.items.push_back(tri_base + 3*t);
                }
            }
          }
        });
        // One bin tile is one raster job. Small bins balance the varying
        // triangle counts, and each job touches only its own tile.
        parallel_for(tiles, [&p,this,tiles,&state](::std::size_t tile_index) {
          int tx = int(tile_index % tiles_x), ty = int(tile_index / tiles_x);
          int x0 = tx * int(bin_tile_size);
          int x1 = int(::std::min(width, ::std::size_t(x0) + bin_tile_size));
          int y0 = ty * int(bin_tile_size);
          int y1 = int(::std::min(height, ::std::size_t(y0) + bin_tile_size));

          for (::std::size_t k=0; k<slices; ++k) {
            Bin const& bin = local_bins[k * tiles + tile_index];

            if (bin.generation != this->bin_generation)
              continue;

            for (auto offset : bin.items) {
              auto idx = p.gl_Triangles + offset;
              ::std::size_t provoking = idx[0];
              if constexpr (P::has_flat_varyings)
                provoking = p.gl_ProvokingVertex[offset / 3];
              draw_triangle(*this, p, idx[0], idx[1], idx[2], provoking,
                            x0, x1, y0, y1, state);
            }
          }
        });
      }

      // Rasterizes the emitted triangles over the whole target. Use this for
      // fullscreen passes: it skips binning and the depth buffer. The program
      // should emit one fullscreen triangle.
      template<GraphicsProgram P>
      void
      draw_fullscreen(P& p, PipelineState const& state = {}) {
        check_draw_target<P>(state);
        if constexpr (P::dynamic)
          p.reset_task_draws();
        run_tasks(p, p.tasks);
        if constexpr (!P::dynamic)
          if (!p.visible(0))
            return;

        parallel_for(p.invocations, [&p,this](::std::size_t i) {
          if (!P::dynamic || p.emitted(i))
            run_mesh(p, i);
        }, P::mesh_group ? 8 : 256);

        ::std::size_t const raster_x = (width + fullscreen_tile_size - 1) / fullscreen_tile_size;
        ::std::size_t const raster_y = (height + fullscreen_tile_size - 1) / fullscreen_tile_size;
        ::std::size_t const raster_tiles = raster_x * raster_y;

        parallel_for(raster_tiles, [&p,this,raster_x,&state](::std::size_t index) {
          int tx = int(index % raster_x), ty = int(index / raster_x);
          int x0 = tx * int(fullscreen_tile_size);
          int x1 = int(::std::min(width, ::std::size_t(x0) + fullscreen_tile_size));
          int y0 = ty * int(fullscreen_tile_size);
          int y1 = int(::std::min(height, ::std::size_t(y0) + fullscreen_tile_size));

          for (::std::size_t i=0; i<p.invocations; ++i) {
            if constexpr (P::dynamic)
              if (!p.emitted(i))
                continue;

            ::std::size_t tri_base = p.gl_PrimitiveBase[i];
            ::std::size_t count = p.gl_TriangleCount[i];

            for (::std::size_t t=0; t<count; ++t) {
              unsigned const *idx = p.gl_Triangles + tri_base + 3*t;
              ::std::size_t provoking = idx[0];
              if constexpr (P::has_flat_varyings)
                provoking = p.gl_ProvokingVertex[(tri_base + 3*t) / 3];
              draw_triangle(*this, p, idx[0], idx[1], idx[2], provoking,
                            x0, x1, y0, y1, state);
            }
          }
        }, 4);
      }

      template<GraphicsProgram P>
      void
      run_tasks(P& p, ::std::size_t task_count) {
        if constexpr (P::dynamic)
          p.reset_emissions();
        parallel_for(task_count, [&p,this](::std::size_t i) {
          run_task(p, i);
        }, P::task_group ? 1 : 64);
      }

      template<GraphicsProgram P>
      void
      run_task(P& p, ::std::size_t i) {
        using Task = typename P::Task;
        constexpr ::std::size_t local = P::task_local_size;
        constexpr ::std::size_t local_x = P::task_local_size_x;
        constexpr ::std::size_t local_y = P::task_local_size_y;

        StageStorage<Task, local, P::task_shared_bytes> storage;
        auto tasks = storage.stages;

        unsigned count = 0;

        for (::std::size_t j=0; j<local; ++j) {
          Task *t = tasks + j;

          t->_ptr_gl_TaskCount = &count;
          t->gl_WorkGroupID = ::gl::vec<3,unsigned>(p.task_group_id[i], 0u, 0u);
          t->gl_DrawID = 0;
          t->gl_BaseInstance = 0;

          if constexpr (P::dynamic) {
            t->gl_DrawID = p.task_draw_id[i];
            t->gl_BaseInstance = p.task_base_instance[i];
          }

          if constexpr (P::task_group) {
            t->gl_LocalInvocationIndex = unsigned(j);
            t->gl_LocalInvocationID = ::gl::vec<3,unsigned>(
              unsigned(j % local_x), unsigned((j / local_x) % local_y),
              unsigned(j / (local_x * local_y)));
          }

          if constexpr (P::dynamic)
            t->__emit_context = &p.emit_context[i];

          p.uniform.bind(t);
          p.task_attribute.bind(t, i);
          p.bind_task_shared(t, storage.shared);
        }

        p.run_task_stage(tasks);

        p.gl_TaskCount[i] = count;
      }

      template<GraphicsProgram P>
      void
      run_mesh(P& p, ::std::size_t i) {
        using T = typename P::Float;
        using Mesh = typename P::Mesh;
        constexpr ::std::size_t max_vertices = P::max_vertices;
        constexpr ::std::size_t max_primitives = P::max_primitives;
        constexpr ::std::size_t slab = P::slab_vertices;
        constexpr ::std::size_t slab_triangles = P::slab_triangles;
        constexpr ::std::size_t local = P::mesh_local_size;
        constexpr ::std::size_t local_x = P::mesh_local_size_x;
        constexpr ::std::size_t local_y = P::mesh_local_size_y;

        StageStorage<Mesh, local, P::mesh_shared_bytes> storage;
        auto meshes = storage.stages;

        ::std::size_t const in = i * slab;
        ::std::size_t const tri_base = i * slab_triangles * 3;

        unsigned vertex_count = 0;
        unsigned primitive_count = 0;

        for (::std::size_t j=0; j<local; ++j) {
          Mesh *m = meshes + j;

          m->_ptr_gl_VertexCount = &vertex_count;
          m->gl_Position = p.gl_Position + in;

          if constexpr (P::dynamic) {
            auto const& info = p.emit_info[i];
            m->gl_WorkGroupID = ::gl::vec<3,unsigned>(info.id[0], info.id[1], info.id[2]);
            m->gl_DrawID = info.draw_id;
            m->gl_BaseInstance = info.base_instance;

            if constexpr (P::payload_bytes > 0)
              ::std::memcpy(&m->taskPayloadSharedEXT,
                            p.emit_payload.data() + i * P::payload_bytes,
                            P::payload_bytes);
          } else {
            m->gl_WorkGroupID = ::gl::vec<3,unsigned>(unsigned(i), 0u, 0u);
            m->gl_DrawID = 0;
            m->gl_BaseInstance = 0;
          }

          if constexpr (P::indexed) {
            m->_ptr_gl_PrimitiveCount = &primitive_count;
            m->gl_PrimitiveTriangleIndicesEXT =
              reinterpret_cast<::gl::vec<3,unsigned> *>(p.gl_Triangles + tri_base);
          }

          if constexpr (P::mesh_group) {
            m->gl_LocalInvocationIndex = unsigned(j);
            m->gl_LocalInvocationID = ::gl::vec<3,unsigned>(
              unsigned(j % local_x), unsigned((j / local_x) % local_y),
              unsigned(j / (local_x * local_y)));
          }

          p.uniform.bind(m);
          p.mesh_attribute.bind(m, i * 3);
          p.varying.bind(m, in);
          p.bind_mesh_shared(m, storage.shared);
        }

        p.run_mesh_stage(meshes);

        Mesh *m = meshes;

        ::std::size_t vertices = vertex_count;
        if (vertices > max_vertices)
          vertices = max_vertices;

        ::std::size_t primitives;
        if constexpr (P::indexed) {
          primitives = primitive_count;
          if (primitives > max_primitives)
            primitives = max_primitives;
        } else {
          vertices -= vertices % 3;
          primitives = vertices / 3;
        }

        // Clip at w = 1e-3 instead of w = 0. A vertex almost on the plane
        // divides into huge pixel coordinates, and the edge values lose
        // precision there. The 1e-3 guard keeps them small enough.
        T const eps = T(1e-3);

        ::std::size_t out_vertices = vertices;
        ::std::size_t out_triangles = 0;
        constexpr ::std::size_t clip_capacity = 2 * max_primitives;
        unsigned *triangles = p.gl_Triangles + tri_base + max_primitives * 3;

        auto add_triangle = [&](::std::size_t a, ::std::size_t b, ::std::size_t c, ::std::size_t provoking) {
          if (out_triangles >= clip_capacity)
            return;

          if constexpr (P::has_flat_varyings)
            p.gl_ProvokingVertex[(tri_base + max_primitives * 3) / 3 + out_triangles]
              = unsigned(provoking);

          triangles[3 * out_triangles + 0] = unsigned(a);
          triangles[3 * out_triangles + 1] = unsigned(b);
          triangles[3 * out_triangles + 2] = unsigned(c);
          ++out_triangles;
        };

        for (::std::size_t t=0; t<primitives; ++t) {
          ::std::size_t ia, ib, ic;

          if constexpr (P::indexed) {
            auto idx = m->gl_PrimitiveTriangleIndicesEXT[t];
            if (idx.x >= vertices || idx.y >= vertices || idx.z >= vertices)
              continue;

            ia = in + idx.x;
            ib = in + idx.y;
            ic = in + idx.z;
          } else {
            ia = in + 3*t;
            ib = ia + 1;
            ic = ia + 2;
          }

          T wa = p.gl_Position[ia].w;
          T wb = p.gl_Position[ib].w;
          T wc = p.gl_Position[ic].w;
          bool ina = wa > eps, inb = wb > eps, inc = wc > eps;

          if (ina && inb && inc) {
            add_triangle(ia, ib, ic, ia);
            continue;
          }

          if (!ina && !inb && !inc)
            continue;

          // The plane crosses one or two edges. The polygon has three or four
          // points; the fan reuses those points across its triangles.
          ::std::size_t poly[4];
          int n = 0;

          ::std::size_t const v[3] = { ia, ib, ic };
          for (int e=0; e<3; ++e) {
            ::std::size_t a = v[e];
            ::std::size_t b = v[(e + 1) % 3];
            T w0 = p.gl_Position[a].w;
            T w1 = p.gl_Position[b].w;

            if (w0 > eps)
              poly[n++] = a;

            if ((w0 > eps) != (w1 > eps)) {
              T k = (eps - w0) / (w1 - w0);
              if (k < 0) k = 0;
              if (k > 1) k = 1;

              ::std::size_t dst = in + out_vertices;
              p.gl_Position[dst] = p.gl_Position[a] + (p.gl_Position[b] - p.gl_Position[a]) * k;
              p.varying.data.lerp(dst, a, b, float(k));
              poly[n++] = dst;
              ++out_vertices;
            }
          }

          for (int f=1; f+1<n; ++f)
            add_triangle(poly[0], poly[f], poly[f+1], ia);
        }

        // Divide by w and map to pixels. The varyings are premultiplied by 1/w
        // so the fragment stage interpolates them in screen space.
        T w[slab];

        for (::std::size_t k=0; k<out_vertices; ++k) {
          auto q = p.gl_Position[in + k];
          auto ndc = ::gl::vec<3,T>(q) / q.w;
          auto invw = T(1.0) / q.w;
          p.gl_Position[in + k] = ::gl::vec<4,T>(
            (ndc + T(1.0)) * T(0.5) * ::gl::vec<3,T>(T(width), T(height), T(1.0)), invw);
          w[k] = invw;
        }

        p.varying.bind(m, in);
        P::fix_varying(m, w, out_vertices);

        p.gl_VertexBase[i] = unsigned(in);
        p.gl_VertexCount[i] = unsigned(out_vertices);
        p.gl_PrimitiveBase[i] = unsigned(tri_base + max_primitives * 3);
        p.gl_TriangleCount[i] = unsigned(out_triangles);
      }
    };

    // Rasterizes one triangle over one rectangle of the target. The setup and
    // the hierarchical traversal share the same edge values, so both run here,
    // once per tile that the triangle touches.
    template<GraphicsProgram Prog>
    void
    draw_triangle(Rasterizer& rasterizer, Prog& prog, ::std::size_t i0, ::std::size_t i1, ::std::size_t i2, ::std::size_t provoking,
                  ::std::size_t col_begin, ::std::size_t col_end,
                  ::std::size_t row_begin, ::std::size_t row_end,
                  PipelineState const& state) {
      using T = typename Prog::Float;
      using Fragment = typename Prog::Fragment;

      auto v0 = prog.gl_Position[i0];
      auto v1 = prog.gl_Position[i1];
      auto v2 = prog.gl_Position[i2];

      if (v0.w <= 0 || v1.w <= 0 || v2.w <= 0)
        return;

      T area = area2<T>(v0, v1, v2);
      if (area == 0)
        return;

      bool front = area > 0;
      if (state.cull == Cull::Back && !front)
        return;
      if (state.cull == Cull::Front && front)
        return;

      // The winding is clockwise on screen when the cross product is negative.
      // Swap the last two vertices to keep the edge values positive inside.
      if (!front) {
        ::std::swap(v1, v2);
        ::std::swap(i1, i2);
        area = -area;
      }

      T inv_area = T(1) / area;

      T e0x = v1.y - v2.y, e0y = v2.x - v1.x;
      T e1x = v2.y - v0.y, e1y = v0.x - v2.x;
      T e2x = v0.y - v1.y, e2y = v1.x - v0.x;

      // Edge value at a pixel center: e.x*x + e.y*y + c.
      T c0 = T(0.5) * (e0x + e0y) - (e0x * v1.x + e0y * v1.y);
      T c1 = T(0.5) * (e1x + e1y) - (e1x * v2.x + e1y * v2.y);
      T c2 = T(0.5) * (e2x + e2y) - (e2x * v0.x + e2y * v0.y);

      T mx0x = ::std::max(e0x, T(0)), mx0y = ::std::max(e0y, T(0));
      T mx1x = ::std::max(e1x, T(0)), mx1y = ::std::max(e1y, T(0));
      T mx2x = ::std::max(e2x, T(0)), mx2y = ::std::max(e2y, T(0));

      // Top-left fill rule. Two triangles share an edge with opposite
      // directions, so exactly one of them includes the pixels on it.
      bool tl0 = e0x > 0 || (e0x == 0 && e0y > 0);
      bool tl1 = e1x > 0 || (e1x == 0 && e1y > 0);
      bool tl2 = e2x > 0 || (e2x == 0 && e2y > 0);

      T z0 = prog.gl_Position[i0].z;
      T z1 = prog.gl_Position[i1].z;
      T z2 = prog.gl_Position[i2].z;
      T iw0 = v0.w, iw1 = v1.w, iw2 = v2.w;

      T dax = e0x * iw0 + e1x * iw1 + e2x * iw2;
      T day = e0y * iw0 + e1y * iw1 + e2y * iw2;
      T zax = e0x * z0 + e1x * z1 + e2x * z2;
      T zay = e0y * z0 + e1y * z1 + e2y * z2;

      T bias = T(0);
      if (state.depth_bias) {
        T m = ::std::max(::std::abs(zax * inv_area), ::std::abs(zay * inv_area));
        float max_depth = ::std::max({::std::abs(float(z0)),
                                      ::std::abs(float(z1)),
                                      ::std::abs(float(z2))});
        int exponent = -126;
        if (max_depth >= ::std::numeric_limits<float>::min())
          exponent = ::std::ilogb(max_depth);
        float r = ::std::ldexp(1.0f, exponent - 23);
        bias = T(m * state.depth_bias_slope_factor
                 + T(r) * state.depth_bias_constant_factor);
        if (state.depth_bias_clamp > 0.0f)
          bias = ::std::min(bias, T(state.depth_bias_clamp));
        else if (state.depth_bias_clamp < 0.0f)
          bias = ::std::max(bias, T(state.depth_bias_clamp));
      }

      int minx = ::std::max(int(col_begin), ::std::max(0, int(::std::floor(::std::min({v0.x, v1.x, v2.x})))));
      int miny = ::std::max(int(row_begin), int(::std::floor(::std::min({v0.y, v1.y, v2.y}))));
      int maxx = ::std::min(int(col_end) - 1, ::std::min(int(rasterizer.width) - 1, int(::std::ceil(::std::max({v0.x, v1.x, v2.x})))));
      int maxy = ::std::min(int(row_end) - 1, ::std::min(int(rasterizer.height) - 1, int(::std::ceil(::std::max({v0.y, v1.y, v2.y})))));

      // Quads start on even coordinates, so align the minimum corner.
      minx = ::std::max(int(col_begin), minx & ~1);
      miny = ::std::max(int(row_begin), miny & ~1);

      if (minx > maxx || miny > maxy)
        return;

      // One fragment call covers a 2-wide by `rows`-tall block of pixels.
      constexpr int rows = lane::width / 2;

      constexpr bool writes_uint =
        ::gl::shader::fragment_writes_uint<Fragment>::value;
      ::gl::lane::vec<4> color;
      ::gl::lane::u32 frag_uint;
      ::gl::lane::f coverage;
      ::gl::lane::vec4 frag_coord;
      alignas(32) float covered[lane::width] = {};
      alignas(32) float zpix[lane::width] = {};
      alignas(32) float wpix[lane::width] = {};

      alignas(Fragment) char buf[sizeof(Fragment)];
      auto f = (Fragment *)buf;
      bool bound = false;

      struct Rect { int x0, y0, x1, y1; };

      // Evaluates one 2-wide, `rows`-tall block of pixels: one fragment call.
      auto quad = [&](Rect const& r, int x, int y, T r0, T r1, T r2) {
        if (r0 + mx0x + T(rows - 1) * mx0y < 0
                    || r1 + mx1x + T(rows - 1) * mx1y < 0
                    || r2 + mx2x + T(rows - 1) * mx2y < 0)
          return;

        T rd = r0 * iw0 + r1 * iw1 + r2 * iw2;
        T zd = r0 * z0 + r1 * z1 + r2 * z2;

        unsigned mask = 0;

        for (int l=0; l<lane::width; ++l) {
          int dx = l & 1, dy = l >> 1;

          T w0 = r0 + T(dx) * e0x + T(dy) * e0y;
          T w1 = r1 + T(dx) * e1x + T(dy) * e1y;
          T w2 = r2 + T(dx) * e2x + T(dy) * e2y;
          T wd = rd + T(dx) * dax + T(dy) * day;
          T zsum = zd + T(dx) * zax + T(dy) * zay;

          bool inside = (w0 > 0 || (w0 == 0 && tl0))
             && (w1 > 0 || (w1 == 0 && tl1))
             && (w2 > 0 || (w2 == 0 && tl2));

          int x1p = x + dx, y1p = y + dy;

          covered[l] = 0.0f;

          if (inside && x1p <= r.x1 && y1p <= r.y1) {
            T iw = wd * inv_area;
            T d = zsum * inv_area;
            if (state.depth_bias)
              d += bias;

            zpix[l] = float(d);
            wpix[l] = float(iw);

            bool pass = !state.depth_test
                     || depth_pass(state.depth_compare, float(d),
                                   rasterizer.depth[y1p*rasterizer.width + x1p]);

            if (pass) {
              if (state.depth_write)
                rasterizer.depth[y1p*rasterizer.width + x1p] = d;
              mask |= 1u << l;
              covered[l] = 1.0f;
            }
          }
        }

        if (!mask)
          return;

        coverage = ::gl::lane::pack(covered);

        // Bounding-box quads that cover no pixel stop here, so the
        // perspective divide runs only for quads that shade.
        ::gl::vec<3,T> P[lane::width];

        for (int l=0; l<lane::width; ++l) {
          int dx = l & 1, dy = l >> 1;

          T w0 = r0 + T(dx) * e0x + T(dy) * e0y;
          T w1 = r1 + T(dx) * e1x + T(dy) * e1y;
          T w2 = r2 + T(dx) * e2x + T(dy) * e2y;
          T inv = T(1) / (rd + T(dx) * dax + T(dy) * day);

          P[l] = ::gl::vec<3,T> {w0 * inv, w1 * inv, w2 * inv};
        }

        if (!bound) {
          f->_ptr_gl_FragColor = &color;
          f->_ptr_gl_CoverageMask = &coverage;
          f->_ptr_gl_FragCoord = &frag_coord;
          if constexpr (writes_uint)
            f->_ptr_gl_FragUint = &frag_uint;
          prog.uniform.bind(f);
          bound = true;
        }

        {
          alignas(32) float fx[lane::width], fy[lane::width];
          alignas(32) float fz[lane::width], fw[lane::width];

          for (int l=0; l<lane::width; ++l) {
            fx[l] = float(x + (l & 1)) + 0.5f;
            fy[l] = float(rasterizer.height - 1 - (y + (l >> 1))) + 0.5f;
            fz[l] = zpix[l];
            fw[l] = wpix[l];
          }

          frag_coord = ::gl::lane::vec4(::gl::lane::pack(fx),
                                        ::gl::lane::pack(fy),
                                        ::gl::lane::pack(fz),
                                        ::gl::lane::pack(fw));
        }

        auto input = prog.interpolate(P, i0, i1, i2, provoking);
        input.bind(f);
        f->main();

        if (!rasterizer.buffer && !rasterizer.hdr_buffer
            && !rasterizer.uint_buffer)
          return;

        if constexpr (writes_uint) {
          // check_draw_target rejected a blend state here, so every
          // covered lane stores its u32 unchanged.
          alignas(32) unsigned cu[lane::width] = {};
          frag_uint.store(cu);
          for (int l=0; l<lane::width; ++l) {
            if (!(mask >> l & 1))
              continue;

            int x1p = x + (l & 1), y1p = y + (l >> 1);
            ::std::size_t index = (rasterizer.height-1-y1p)*rasterizer.width+x1p;
            rasterizer.uint_buffer[index] = cu[l];
          }
        } else {
          alignas(32) float cr[lane::width], cg[lane::width], cb[lane::width], ca[lane::width];
          color.x.store(cr);
          color.y.store(cg);
          color.z.store(cb);
          color.w.store(ca);

          for (int l=0; l<lane::width; ++l) {
            if (!(mask >> l & 1))
              continue;

            int x1p = x + (l & 1), y1p = y + (l >> 1);
            ::std::size_t index = (rasterizer.height-1-y1p)*rasterizer.width+x1p;

            if (state.blend.enable) {
              float src[4] = {cr[l], cg[l], cb[l], ca[l]};
              float dst[4];
              float out[4];

              if (rasterizer.hdr_buffer) {
                float const (&rgba)[4] = rasterizer.hdr_buffer[index];
                for (int k=0; k<4; ++k)
                  dst[k] = rgba[k];
              } else {
                unsigned char const (&xrgb)[4] = rasterizer.buffer[index];
                dst[0] = float(xrgb[2]) / 255.0f;
                dst[1] = float(xrgb[1]) / 255.0f;
                dst[2] = float(xrgb[0]) / 255.0f;
                dst[3] = float(xrgb[3]) / 255.0f;
              }

              blend_color(state.blend, src, dst, out);

              if (rasterizer.hdr_buffer) {
                float (&rgba)[4] = rasterizer.hdr_buffer[index];
                for (int k=0; k<4; ++k)
                  rgba[k] = out[k];
              } else {
                unsigned char (&xrgb)[4] = rasterizer.buffer[index];
                xrgb[0] = unorm8(out[2]);
                xrgb[1] = unorm8(out[1]);
                xrgb[2] = unorm8(out[0]);
                xrgb[3] = unorm8(out[3]);
              }
            } else if (rasterizer.hdr_buffer) {
              float (&rgba)[4] = rasterizer.hdr_buffer[index];
              rgba[0] = cr[l];
              rgba[1] = cg[l];
              rgba[2] = cb[l];
              rgba[3] = ca[l];
            } else {
              unsigned char (&xrgb)[4] = rasterizer.buffer[index];
              xrgb[0] = unorm8(cb[l]);
              xrgb[1] = unorm8(cg[l]);
              xrgb[2] = unorm8(cr[l]);
              xrgb[3] = unorm8(ca[l]);
            }
          }
        }
      };

      // Binning already bounds this rectangle to a small tile. Walk fragment
      // blocks directly instead of constructing another subdivision tree.
      Rect r {minx, miny, maxx, maxy};
      for (int y = miny; y <= maxy; y += rows) {
        T q0 = e0x * T(minx) + e0y * T(y) + c0;
        T q1 = e1x * T(minx) + e1y * T(y) + c1;
        T q2 = e2x * T(minx) + e2y * T(y) + c2;
        for (int x = minx; x <= maxx; x += 2) {
          quad(r, x, y, q0, q1, q2);
          q0 += T(2) * e0x;
          q1 += T(2) * e1x;
          q2 += T(2) * e2x;
        }
      }
    }
  } // namespace detail
}