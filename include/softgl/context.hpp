#pragma once

// Software rasterizer.
//
// Context owns the depth buffer and the tile bins. Point it at a target, then
// draw the linked programs:
//
//   gl::Context context;
//   context.set_target(width, height, bgra_pixels, hdr_pixels);
//   context.draw(program, state);                      // task emits workgroups
//   context.draw(program, triangles_per_task, state);  // fixed task mask
//   context.dispatch(compute_link, x, y, z);           // compute workgroups
//
// set_target reuses the depth and bin storage, so a frame loop reconfigures
// per-pass targets without allocating. The color target is BGRA8, or RGBA32F
// when an hdr_buffer is supplied.

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstring>
#include <memory>
#include <vector>

#include "job_system.hpp"
#include "shader.hpp"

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

  namespace detail {
    // Per-thread storage for a plain stage. A workgroup stage owns its
    // storage, because its invocations can resume on any worker.
    inline void *
    workgroup_registers(::std::size_t bytes) {
      thread_local ::std::vector<unsigned char> buffer;
      if (buffer.size() < bytes)
        buffer.resize(bytes);
      return buffer.data();
    }

    inline void *
    workgroup_shared(::std::size_t bytes) {
      thread_local ::std::vector<unsigned char> buffer;
      if (buffer.size() < bytes)
        buffer.resize(bytes);
      return buffer.data();
    }
  }

  inline unsigned char
  unorm8(float v) {
    v = ::std::min(::std::max(v, 0.0f), 1.0f);
    return static_cast<unsigned char>(v * 255.0f + 0.5f);
  }

  // Every linked program exposes the shader numeric types and the uniform
  // binding block. Graphics and compute programs refine this base.
  template<typename P>
  concept program = requires (P &p) {
    typename P::Float;
    typename P::vec2;
    typename P::vec3;
    typename P::vec4;
    typename P::mat4;
    p.uniform;
  };

  template<typename P>
  concept graphics_program = program<P> &&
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
    p.mesh_group_count();
    p.active_group(n, n);
    p.emitted(n);
    p.task_attribute;
    p.mesh_attribute;
    p.varying;
    { P::fix_varying(&v, w, n) };
    p.interpolate(q, n, n, n);
  };

  template<typename P>
  concept compute_program = program<P> &&
    requires (P &p, typename P::Shader *s, void *base) {
    typename P::Shader;
    { P::local_size } -> ::std::convertible_to<::std::size_t>;
    { P::shared_bytes } -> ::std::convertible_to<::std::size_t>;
    { P::group } -> ::std::convertible_to<bool>;
    p.buffer;
    p.bind_shared(s, base);
  };

  enum class Cull {
    None,
    Back,
    Front
  };

  enum class BlendFactor {
    Zero,
    One,
    SrcColor,
    OneMinusSrcColor,
    DstColor,
    OneMinusDstColor,
    SrcAlpha,
    OneMinusSrcAlpha,
    DstAlpha,
    OneMinusDstAlpha,
    SrcAlphaSaturate
  };

  enum class BlendOp {
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max
  };

  struct BlendState {
    bool enable = false;
    BlendFactor src_color = BlendFactor::One;
    BlendFactor dst_color = BlendFactor::Zero;
    BlendOp color_op = BlendOp::Add;
    BlendFactor src_alpha = BlendFactor::One;
    BlendFactor dst_alpha = BlendFactor::Zero;
    BlendOp alpha_op = BlendOp::Add;
  };

  struct PipelineState {
    Cull cull = Cull::Back;
    bool depth_test = true;
    bool depth_write = true;
    BlendState blend;
  };

  // One mesh-task indirect record. task_count is the number of 1D task
  // workgroups. base_instance reaches the task and mesh shaders as
  // gl_BaseInstance, and the record index reaches them as gl_DrawID.
  struct MeshTasksIndirect {
    unsigned task_count = 0;
    unsigned base_instance = 0;
  };

  namespace detail {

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

  } // namespace detail

  struct Context;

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

  template<graphics_program Prog>
  void
  draw_triangle(Context& context, Prog& prog, ::std::size_t i0, ::std::size_t i1, ::std::size_t i2,
                ::std::size_t col_begin, ::std::size_t col_end,
                ::std::size_t row_begin, ::std::size_t row_end,
                PipelineState const& state);

  struct Context {
    static constexpr ::std::size_t bin_tile_size = 16;
    static constexpr ::std::size_t fullscreen_tile_size = 32;

    struct BinItem {
      unsigned invocation;
      unsigned triangle;
    };

    struct Bin {
      unsigned generation = 0;
      ::std::vector<BinItem> items;
    };

    ::std::size_t width = 0, height = 0;
    unsigned char (*buffer)[4] = nullptr;
    float (*hdr_buffer)[4] = nullptr;
    ::std::vector<float> depth;
    ::std::vector<Bin> local_bins;
    ::std::size_t tiles_x = 0, tiles_y = 0, slices = 1;
    unsigned bin_generation = 0;

    Context() = default;

    Context(::std::size_t width, ::std::size_t height, unsigned char (*buffer)[4],
            float (*hdr_buffer)[4] = nullptr) {
      set_target(width, height, buffer, hdr_buffer);
    }

    // Reuses the depth and bin storage when the new target is not larger.
    void
    set_target(::std::size_t w, ::std::size_t h, unsigned char (*color)[4],
               float (*hdr)[4] = nullptr) {
      width = w;
      height = h;
      buffer = color;
      hdr_buffer = hdr;
      tiles_x = (w + bin_tile_size - 1) / bin_tile_size;
      tiles_y = (h + bin_tile_size - 1) / bin_tile_size;
      slices = job_system().threads() + 1;

      ::std::size_t pixels = w * h;
      if (depth.size() < pixels)
        depth.resize(pixels, 0.0f);

      ::std::size_t bins = slices * tiles_x * tiles_y;
      if (local_bins.size() < bins)
        local_bins.resize(bins);
    }

    // Resets the depth buffer before a new frame. The tile bins are cleared
    // by draw() itself.
    void
    clear_depth(float value = 0.0f) {
      ::std::size_t const n = width * height;
      parallel_for(n, [this,value](::std::size_t i) {
        depth[i] = value;
      }, 4096);
    }

    // Dynamic draw. The task shader emits mesh workgroups, and every emitted
    // workgroup runs. This is the modern task/mesh dataflow.
    template<graphics_program P>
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
    template<graphics_program P>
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

    // Compute dispatch. A plain shader runs one invocation per job. A
    // workgroup shader submits one coroutine per local invocation to the same
    // work-stealing pool that runs the graphics stages.
    template<compute_program P>
    void
    dispatch(P& p, unsigned groups_x, unsigned groups_y = 1, unsigned groups_z = 1) {
      using Shader = typename P::Shader;
      constexpr ::std::size_t local = P::local_size;

      if (!groups_x || !groups_y || !groups_z)
        return;

      ::std::size_t groups = ::std::size_t(groups_x) * groups_y * groups_z;

      if constexpr (P::group) {
        parallel_for(groups, [&p,groups_x,groups_y,groups_z,local](::std::size_t group) {
          ::std::size_t const bytes = sizeof(Shader) * local;
          ::std::unique_ptr<unsigned char[]> storage(new unsigned char[bytes]);
          ::std::memset(storage.get(), 0, bytes);
          Shader *stages = reinterpret_cast<Shader *>(storage.get());

          ::std::unique_ptr<unsigned char[]> shared_storage;
          unsigned char *shared = nullptr;

          if constexpr (P::shared_bytes > 0) {
            shared_storage = ::std::make_unique<unsigned char[]>(P::shared_bytes);
            ::std::memset(shared_storage.get(), 0, P::shared_bytes);
            shared = shared_storage.get();
          }

          unsigned gx = unsigned(group % groups_x);
          unsigned gy = unsigned((group / groups_x) % groups_y);
          unsigned gz = unsigned(group / (::std::size_t(groups_x) * groups_y));

          for (::std::size_t j=0; j<local; ++j) {
            Shader *s = stages + j;

            s->gl_WorkGroupID = ::gl::vec<3,unsigned>(gx, gy, gz);
            s->gl_LocalInvocationID = ::gl::vec<3,unsigned>(unsigned(j), 0u, 0u);
            s->gl_LocalInvocationIndex = unsigned(j);
            s->gl_GlobalInvocationID = ::gl::vec<3,unsigned>(
              gx * unsigned(local) + unsigned(j), gy, gz);
            s->gl_NumWorkGroups = ::gl::vec<3,unsigned>(groups_x, groups_y, groups_z);
            s->gl_WorkGroupSize = ::gl::vec<3,unsigned>(unsigned(local), 1u, 1u);

            p.uniform.bind(s);
            p.buffer.bind(s);

            if constexpr (P::shared_bytes > 0)
              p.bind_shared(s, shared);
          }

          p.run(stages, local);
        }, 1);
      } else {
        ::std::size_t invocations = groups * local;

        parallel_for(invocations, [&p,groups_x,groups_y,groups_z](::std::size_t index) {
          unsigned local_index = unsigned(index % local);
          unsigned workgroup = unsigned(index / local);
          unsigned gx = workgroup % groups_x;
          unsigned gy = (workgroup / groups_x) % groups_y;
          unsigned gz = workgroup / (unsigned(groups_x) * groups_y);

          unsigned char *storage = static_cast<unsigned char *>(
            detail::workgroup_registers(sizeof(Shader)));
          ::std::memset(storage, 0, sizeof(Shader));
          Shader *s = reinterpret_cast<Shader *>(storage);

          s->gl_WorkGroupID = ::gl::vec<3,unsigned>(gx, gy, gz);
          s->gl_LocalInvocationID = ::gl::vec<3,unsigned>(local_index, 0u, 0u);
          s->gl_LocalInvocationIndex = local_index;
          s->gl_GlobalInvocationID = ::gl::vec<3,unsigned>(
            gx * unsigned(local) + local_index, gy, gz);
          s->gl_NumWorkGroups = ::gl::vec<3,unsigned>(groups_x, groups_y, groups_z);
          s->gl_WorkGroupSize = ::gl::vec<3,unsigned>(unsigned(local), 1u, 1u);

          p.uniform.bind(s);
          p.buffer.bind(s);
          s->main();
        }, 64);
      }
    }

    // Legacy draw. Each task sets gl_TaskCount, and a mesh invocation runs
    // when its task is visible.
    template<graphics_program P>
    void
    draw(P& p, ::std::size_t triangles_per_task, PipelineState const& state = {}) {
      static_assert(!P::dynamic,
                    "an emitting task shader does not use triangles_per_task");
      draw_impl(p, triangles_per_task, p.tasks, state);
    }

    template<graphics_program P>
    void
    draw_impl(P& p, ::std::size_t triangles_per_task, ::std::size_t task_count,
              PipelineState const& state) {
      if constexpr (P::dynamic)
        p.reset_emissions();

      constexpr ::std::size_t task_chunk = P::task_group ? 1 : 64;
      constexpr ::std::size_t mesh_chunk = P::mesh_group ? 1 : 64;

      parallel_for(task_count, [&p,this](::std::size_t i) {
        run_task(p, i);
      }, task_chunk);

      parallel_for(p.invocations, [&p,this,triangles_per_task](::std::size_t i) {
        if (p.active_group(i, triangles_per_task))
          run_mesh(p, i);
      }, mesh_chunk);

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

            BinItem const item { unsigned(i), unsigned(t) };

            for (int ty=ty0; ty<=ty1; ++ty)
              for (int tx=tx0; tx<=tx1; ++tx) {
                Bin& bin = out[ty * tiles_x + tx];
                if (bin.generation != this->bin_generation) {
                  bin.items.clear();
                  bin.generation = this->bin_generation;
                }
                bin.items.push_back(item);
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

          for (BinItem const& item : bin.items) {
            unsigned const *idx = p.gl_Triangles + p.gl_PrimitiveBase[item.invocation]
                                     + 3 * item.triangle;

            draw_triangle(*this, p, idx[0], idx[1], idx[2], x0, x1, y0, y1, state);
          }
        }
      });
    }

    // Rasterizes the emitted triangles over the whole target. Use this for
    // fullscreen passes: it skips binning and the depth buffer. The program
    // should emit one fullscreen triangle.
    template<graphics_program P>
    void
    draw_fullscreen(P& p, PipelineState const& state = {}) {
      if constexpr (P::dynamic) {
        p.reset_emissions();
        p.reset_task_draws();
      }

      constexpr ::std::size_t task_chunk = P::task_group ? 1 : 64;
      constexpr ::std::size_t mesh_chunk = P::mesh_group ? 1 : 64;

      parallel_for(p.tasks, [&p,this](::std::size_t i) {
        run_task(p, i);
      }, task_chunk);

      if constexpr (P::dynamic) {
        parallel_for(p.invocations, [&p,this](::std::size_t i) {
          if (p.emitted(i))
            run_mesh(p, i);
        }, mesh_chunk);
      } else {
        if (!p.visible(0))
          return;

        parallel_for(p.invocations, [&p,this](::std::size_t i) {
          run_mesh(p, i);
        }, mesh_chunk);
      }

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
            draw_triangle(*this, p, idx[0], idx[1], idx[2],
                          x0, x1, y0, y1, state);
          }
        }
      }, 4);
    }

    template<graphics_program P>
    void
    run_task(P& p, ::std::size_t i) {
      using Task = typename P::Task;
      constexpr ::std::size_t local = P::task_local_size;

      ::std::size_t const task_bytes = sizeof(Task) * local;

      ::std::unique_ptr<unsigned char[]> storage;
      unsigned char *raw = nullptr;

      if constexpr (P::task_group) {
        storage = ::std::make_unique<unsigned char[]>(task_bytes);
        raw = storage.get();
      } else {
        raw = static_cast<unsigned char *>(
          detail::workgroup_registers(task_bytes));
      }

      ::std::memset(raw, 0, task_bytes);
      auto tasks = reinterpret_cast<Task *>(raw);

      ::std::unique_ptr<unsigned char[]> shared_storage;
      unsigned char *shared = nullptr;
      if constexpr (P::task_shared_bytes > 0) {
        if constexpr (P::task_group) {
          shared_storage = ::std::make_unique<unsigned char[]>(P::task_shared_bytes);
          shared = shared_storage.get();
        } else {
          shared = static_cast<unsigned char *>(
            detail::workgroup_shared(P::task_shared_bytes));
        }
        ::std::memset(shared, 0, P::task_shared_bytes);
      }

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
          t->gl_LocalInvocationID = ::gl::vec<3,unsigned>(unsigned(j), 0u, 0u);
        }

        if constexpr (P::dynamic)
          t->__emit_context = &p.emit_context[i];

        p.uniform.bind(t);
        p.task_attribute.bind(t, i);
        p.bind_task_shared(t, shared);
      }

      p.run_task_stage(tasks);

      p.gl_TaskCount[i] = count;
    }

    template<graphics_program P>
    void
    run_mesh(P& p, ::std::size_t i) {
      using T = typename P::Float;
      using Mesh = typename P::Mesh;
      constexpr ::std::size_t max_vertices = P::max_vertices;
      constexpr ::std::size_t max_primitives = P::max_primitives;
      constexpr ::std::size_t slab = P::slab_vertices;
      constexpr ::std::size_t slab_triangles = P::slab_triangles;
      constexpr ::std::size_t local = P::mesh_local_size;

      ::std::size_t const mesh_bytes = sizeof(Mesh) * local;

      ::std::unique_ptr<unsigned char[]> storage;
      unsigned char *raw = nullptr;

      if constexpr (P::mesh_group) {
        storage = ::std::make_unique<unsigned char[]>(mesh_bytes);
        raw = storage.get();
      } else {
        raw = static_cast<unsigned char *>(
          detail::workgroup_registers(mesh_bytes));
      }

      ::std::memset(raw, 0, mesh_bytes);
      auto meshes = reinterpret_cast<Mesh *>(raw);

      ::std::unique_ptr<unsigned char[]> shared_storage;
      unsigned char *shared = nullptr;
      if constexpr (P::mesh_shared_bytes > 0) {
        if constexpr (P::mesh_group) {
          shared_storage = ::std::make_unique<unsigned char[]>(P::mesh_shared_bytes);
          shared = shared_storage.get();
        } else {
          shared = static_cast<unsigned char *>(
            detail::workgroup_shared(P::mesh_shared_bytes));
        }
        ::std::memset(shared, 0, P::mesh_shared_bytes);
      }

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
          m->gl_LocalInvocationID = ::gl::vec<3,unsigned>(unsigned(j), 0u, 0u);
        }

        p.uniform.bind(m);
        p.mesh_attribute.bind(m, i * 3);
        p.varying.bind(m, in);
        p.bind_mesh_shared(m, shared);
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

      auto add_triangle = [&](::std::size_t a, ::std::size_t b, ::std::size_t c) {
        if (out_triangles >= clip_capacity)
          return;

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
          add_triangle(ia, ib, ic);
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
          add_triangle(poly[0], poly[f], poly[f+1]);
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
  template<graphics_program Prog>
  void
  draw_triangle(Context& context, Prog& prog, ::std::size_t i0, ::std::size_t i1, ::std::size_t i2,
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

    T mn0x = ::std::min(e0x, T(0)), mn0y = ::std::min(e0y, T(0));
    T mn1x = ::std::min(e1x, T(0)), mn1y = ::std::min(e1y, T(0));
    T mn2x = ::std::min(e2x, T(0)), mn2y = ::std::min(e2y, T(0));
    T mx0x = ::std::max(e0x, T(0)), mx0y = ::std::max(e0y, T(0));
    T mx1x = ::std::max(e1x, T(0)), mx1y = ::std::max(e1y, T(0));
    T mx2x = ::std::max(e2x, T(0)), mx2y = ::std::max(e2y, T(0));

    // Top-left fill rule. Two triangles share an edge with opposite
    // directions, so exactly one of them includes the pixels on it.
    bool tl0 = e0x > 0 || (e0x == 0 && e0y > 0);
    bool tl1 = e1x > 0 || (e1x == 0 && e1y > 0);
    bool tl2 = e2x > 0 || (e2x == 0 && e2y > 0);

    // Depth is interpolated 1/w. Its plane steps with the pixels.
    T dax = e0x * v0.w + e1x * v1.w + e2x * v2.w;
    T day = e0y * v0.w + e1y * v1.w + e2y * v2.w;

    int minx = ::std::max(int(col_begin), ::std::max(0, int(::std::floor(::std::min({v0.x, v1.x, v2.x})))));
    int miny = ::std::max(int(row_begin), int(::std::floor(::std::min({v0.y, v1.y, v2.y}))));
    int maxx = ::std::min(int(col_end) - 1, ::std::min(int(context.width) - 1, int(::std::ceil(::std::max({v0.x, v1.x, v2.x})))));
    int maxy = ::std::min(int(row_end) - 1, ::std::min(int(context.height) - 1, int(::std::ceil(::std::max({v0.y, v1.y, v2.y})))));

    // Quads start on even coordinates, so align the minimum corner.
    minx = ::std::max(int(col_begin), minx & ~1);
    miny = ::std::max(int(row_begin), miny & ~1);

    if (minx > maxx || miny > maxy)
      return;

    // One fragment call covers a 2-wide by `rows`-tall block of pixels.
    constexpr int rows = lane::width / 2;

    ::gl::lane::vec<4> color;

    alignas(Fragment) char buf[sizeof(Fragment)];
    auto f = (Fragment *)buf;
    bool bound = false;

    struct Rect { int x0, y0, x1, y1; };

    // Evaluates one 2-wide, `rows`-tall block of pixels: one fragment call.
    // `whole` means the traversal already proved that every pixel is inside,
    // so no edge test is needed.
    auto quad = [&](Rect const& r, int x, int y, T r0, T r1, T r2, bool whole) {
      if (!whole && (r0 + mx0x + T(rows - 1) * mx0y < 0
                  || r1 + mx1x + T(rows - 1) * mx1y < 0
                  || r2 + mx2x + T(rows - 1) * mx2y < 0))
        return;

      T rd = r0 * v0.w + r1 * v1.w + r2 * v2.w;

      unsigned mask = 0;

      for (int l=0; l<lane::width; ++l) {
        int dx = l & 1, dy = l >> 1;

        T w0 = r0 + T(dx) * e0x + T(dy) * e0y;
        T w1 = r1 + T(dx) * e1x + T(dy) * e1y;
        T w2 = r2 + T(dx) * e2x + T(dy) * e2y;
        T wd = rd + T(dx) * dax + T(dy) * day;

        bool inside = whole
          || ((w0 > 0 || (w0 == 0 && tl0))
           && (w1 > 0 || (w1 == 0 && tl1))
           && (w2 > 0 || (w2 == 0 && tl2)));

        int x1p = x + dx, y1p = y + dy;

        if (inside && x1p <= r.x1 && y1p <= r.y1) {
          T d = wd * inv_area;

          if (state.depth_test) {
            float& depth = context.depth[y1p*context.width + x1p];

            if (d > depth) {
              if (state.depth_write)
                depth = d;
              mask |= 1u << l;
            }
          } else {
            if (state.depth_write)
              context.depth[y1p*context.width + x1p] = d;
            mask |= 1u << l;
          }
        }
      }

      if (!mask)
        return;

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
        prog.uniform.bind(f);
        bound = true;
      }

      auto input = prog.interpolate(P, i0, i1, i2);
      input.bind(f);
      f->main();

      alignas(32) float cr[lane::width], cg[lane::width], cb[lane::width], ca[lane::width];
      color.x.store(cr);
      color.y.store(cg);
      color.z.store(cb);
      color.w.store(ca);

      for (int l=0; l<lane::width; ++l) {
        if (!(mask >> l & 1))
          continue;

        int x1p = x + (l & 1), y1p = y + (l >> 1);
        ::std::size_t index = (context.height-1-y1p)*context.width+x1p;

        if (state.blend.enable) {
          float src[4] = {cr[l], cg[l], cb[l], ca[l]};
          float dst[4];
          float out[4];

          if (context.hdr_buffer) {
            float const (&rgba)[4] = context.hdr_buffer[index];
            for (int k=0; k<4; ++k)
              dst[k] = rgba[k];
          } else {
            unsigned char const (&xrgb)[4] = context.buffer[index];
            dst[0] = float(xrgb[2]) / 255.0f;
            dst[1] = float(xrgb[1]) / 255.0f;
            dst[2] = float(xrgb[0]) / 255.0f;
            dst[3] = float(xrgb[3]) / 255.0f;
          }

          detail::blend_color(state.blend, src, dst, out);

          if (context.hdr_buffer) {
            float (&rgba)[4] = context.hdr_buffer[index];
            for (int k=0; k<4; ++k)
              rgba[k] = out[k];
          } else {
            unsigned char (&xrgb)[4] = context.buffer[index];
            xrgb[0] = unorm8(out[2]);
            xrgb[1] = unorm8(out[1]);
            xrgb[2] = unorm8(out[0]);
            xrgb[3] = unorm8(out[3]);
          }
        } else if (context.hdr_buffer) {
          float (&rgba)[4] = context.hdr_buffer[index];
          rgba[0] = cr[l];
          rgba[1] = cg[l];
          rgba[2] = cb[l];
          rgba[3] = ca[l];
        } else {
          unsigned char (&xrgb)[4] = context.buffer[index];
          xrgb[0] = unorm8(cb[l]);
          xrgb[1] = unorm8(cg[l]);
          xrgb[2] = unorm8(cr[l]);
          xrgb[3] = unorm8(ca[l]);
        }
      }
    };

    // Hierarchical tile traversal. A tile is rejected when one edge is
    // outside at all four corners, and accepted when every edge is inside
    // at all four corners. Only partial tiles are subdivided.
    Rect stack[64];
    int sp = 0;
    stack[sp++] = { minx, miny, maxx, maxy };

    while (sp > 0) {
      Rect r = stack[--sp];

      int rw = r.x1 - r.x0, rh = r.y1 - r.y0;

      T a0 = e0x * T(r.x0) + e0y * T(r.y0) + c0;
      T a1 = e1x * T(r.x0) + e1y * T(r.y0) + c1;
      T a2 = e2x * T(r.x0) + e2y * T(r.y0) + c2;

      T lo0 = a0 + mn0x * T(rw) + mn0y * T(rh);
      T lo1 = a1 + mn1x * T(rw) + mn1y * T(rh);
      T lo2 = a2 + mn2x * T(rw) + mn2y * T(rh);
      T hi0 = a0 + mx0x * T(rw) + mx0y * T(rh);
      T hi1 = a1 + mx1x * T(rw) + mx1y * T(rh);
      T hi2 = a2 + mx2x * T(rw) + mx2y * T(rh);

      if (hi0 < 0 || hi1 < 0 || hi2 < 0)
        continue;

      if (lo0 > 0 && lo1 > 0 && lo2 > 0) {
        T b0 = a0, b1 = a1, b2 = a2;
        T sx0 = T(2) * e0x, sx1 = T(2) * e1x, sx2 = T(2) * e2x;
        T sy0 = T(2) * e0y, sy1 = T(2) * e1y, sy2 = T(2) * e2y;

        T vy0 = T(rows) * e0y, vy1 = T(rows) * e1y, vy2 = T(rows) * e2y;

        for (int y=r.y0; y<=r.y1; y+=rows) {
          T q0 = b0, q1 = b1, q2 = b2;

          for (int x=r.x0; x<=r.x1; x+=2) {
            quad(r, x, y, q0, q1, q2, true);
            q0 += sx0;
            q1 += sx1;
            q2 += sx2;
          }

          b0 += vy0;
          b1 += vy1;
          b2 += vy2;
        }
      } else if (rw <= 1 && rh <= rows - 1) {
        quad(r, r.x0, r.y0, a0, a1, a2, false);
      } else {
        int w = rw + 1, h = rh + 1;

        if (w >= h) {
          int mx = r.x0 + ((w / 2) & ~1);

          if (mx <= r.x0)
            mx = r.x0 + 2;

          stack[sp++] = { mx, r.y0, r.x1, r.y1 };
          stack[sp++] = { r.x0, r.y0, mx - 1, r.y1 };
        } else {
          int my = r.y0 + ((h / 2) & ~1);

          if (my <= r.y0)
            my = r.y0 + 2;

          stack[sp++] = { r.x0, my, r.x1, r.y1 };
          stack[sp++] = { r.x0, r.y0, r.x1, my - 1 };
        }
      }
    }
  }
}
