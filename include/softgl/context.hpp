#pragma once

// Software rasterizer.
//
// Context owns the depth buffer and the tile bins. Create one per target size
// and call draw() for each linked program:
//
//   gl::Context context(width, height, bgra_pixels);
//   context.draw(program, triangles_per_task);
//
// The color target is BGRA8, or RGBA32F when an hdr_buffer is supplied.

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstring>
#include <vector>

#include <glm/glm.hpp>

#include "job_system.hpp"
#include "shader.hpp"

namespace gl {
  template<typename T>
  T
  area2(::glm::vec<2,T> const& v0, ::glm::vec<2,T> const& v1, ::glm::vec<2,T> const& v2) {
    auto a = ::glm::vec<3,T>(v1.x - v0.x, v1.y - v0.y, T(0));
    auto b = ::glm::vec<3,T>(v2.x - v0.x, v2.y - v0.y, T(0));
    return ::glm::cross(a, b).z;
  }

  template<typename F>
  void
  parallel_for(::std::size_t n, F const& f, ::std::size_t chunk = 1) {
    job_system().parallel_for(n, f, chunk);
  }

  template<typename P>
  concept program = requires (P &p, P const &pc, ::std::size_t n,
                              typename P::Mesh &v, typename P::Float const *w,
                              typename P::vec3 const &q) {
    typename P::Task;
    typename P::Mesh;
    typename P::Fragment;
    typename P::Float;
    typename P::vec3;
    { pc.vertices } -> ::std::convertible_to<::std::size_t>;
    { pc.tasks } -> ::std::convertible_to<::std::size_t>;
    { pc.invocations } -> ::std::convertible_to<::std::size_t>;
    { pc.max_vertices } -> ::std::convertible_to<::std::size_t>;
    p.gl_Position;
    p.gl_VertexCount;
    p.gl_TaskCount;
    p.uniform;
    p.task_attribute;
    p.mesh_attribute;
    p.varying;
    { P::fix_varying(&v, w, n) };
    p.interpolate(q, n, n, n);
  };

  struct Context;

  template<program Prog>
  void
  draw_triangle(Context& context, Prog& prog, ::std::size_t i0, ::std::size_t i1, ::std::size_t i2,
                ::std::size_t col_begin, ::std::size_t col_end,
                ::std::size_t row_begin, ::std::size_t row_end);

  struct Context {
    static constexpr ::std::size_t tile_size = 16;

    const ::std::size_t width, height;
    unsigned char (*buffer)[4];
    float (*hdr_buffer)[4] = nullptr;
    ::std::vector<float> depth;
    ::std::vector<::std::vector<::std::size_t>> local_bins;
    ::std::size_t const tiles_x, tiles_y, slices;

    Context(::std::size_t width, ::std::size_t height, unsigned char (*buffer)[4], float (*hdr_buffer)[4] = nullptr)
      : width(width), height(height), buffer(buffer), hdr_buffer(hdr_buffer), depth(width*height, 0.0f),
        tiles_x((width + tile_size - 1) / tile_size), tiles_y((height + tile_size - 1) / tile_size),
        slices(job_system().threads() + 1) {
      local_bins.resize(slices * tiles_x * tiles_y);
    }

    // Resets the depth buffer before a new frame. The tile bins are cleared
    // by draw() itself.
    void
    clear_depth(float value = 0.0f) {
      ::std::fill(depth.begin(), depth.end(), value);
    }

    template<program P>
    void
    draw(P& p, ::std::size_t triangles_per_task) {
      parallel_for(p.tasks, [&p,this](::std::size_t i) {
        run_task(p, i);
      }, 8);

      parallel_for(p.invocations, [&p,this,triangles_per_task](::std::size_t i) {
        if (p.visible(i / triangles_per_task))
          run_mesh(p, i);
      }, 64);

      using T = typename P::Float;

      for (auto& bin : local_bins)
        bin.clear();

      ::std::size_t const invocations = p.invocations;
      ::std::size_t const tiles = tiles_x * tiles_y;

      parallel_for(slices, [&p,this,invocations,tiles,triangles_per_task](::std::size_t k) {
        ::std::size_t const begin = invocations * k / slices;
        ::std::size_t const end = invocations * (k + 1) / slices;
        ::std::vector<::std::size_t>* out = local_bins.data() + k * tiles;

        for (::std::size_t i=begin; i<end; ++i) {
          if (!p.visible(i / triangles_per_task))
            continue;

          ::std::size_t base = i * P::max_vertices;
          ::std::size_t count = p.gl_VertexCount[i];

          T lo_x = T(0), hi_x = T(0), lo_y = T(0), hi_y = T(0);
          bool any = false;

          for (::std::size_t v=0; v<count; ++v) {
            auto q = p.gl_Position[base + v];
            if (q.w <= 0)
              continue;
            if (!any) {
              lo_x = hi_x = q.x;
              lo_y = hi_y = q.y;
              any = true;
            }
            lo_x = ::std::min(lo_x, q.x);
            hi_x = ::std::max(hi_x, q.x);
            lo_y = ::std::min(lo_y, q.y);
            hi_y = ::std::max(hi_y, q.y);
          }

          if (!any || hi_x < T(0) || lo_x > T(width - 1) || hi_y < T(0) || lo_y > T(height - 1))
            continue;

          int tx0 = ::std::max(0, int(lo_x) / int(tile_size));
          int tx1 = ::std::min(int(tiles_x) - 1, int(hi_x) / int(tile_size));
          int ty0 = ::std::max(0, int(lo_y) / int(tile_size));
          int ty1 = ::std::min(int(tiles_y) - 1, int(hi_y) / int(tile_size));

          for (int ty=ty0; ty<=ty1; ++ty)
            for (int tx=tx0; tx<=tx1; ++tx)
              out[ty * tiles_x + tx].push_back(i);
        }
      });

      parallel_for(tiles, [&p,this,tiles](::std::size_t i) {
        bool empty = true;
        for (::std::size_t k=0; k<slices; ++k)
          if (!local_bins[k * tiles + i].empty()) {
            empty = false;
            break;
          }
        if (empty)
          return;

        int tx = int(i % tiles_x), ty = int(i / tiles_x);
        int x0 = tx * int(tile_size);
        int x1 = int(::std::min(width, (tx + 1) * tile_size));
        int y0 = ty * int(tile_size);
        int y1 = int(::std::min(height, (ty + 1) * tile_size));

        for (::std::size_t k=0; k<slices; ++k)
          for (::std::size_t index : local_bins[k * tiles + i]) {
            ::std::size_t base = index * P::max_vertices;
            ::std::size_t count = p.gl_VertexCount[index] / 3;

            for (::std::size_t t=0; t<count; ++t)
              draw_triangle(*this, p, base + 3 * t, base + 3 * t + 1, base + 3 * t + 2, x0, x1, y0, y1);
          }
      });
    }

    template<program P>
    void
    run_task(P& p, ::std::size_t i) {
      using Task = typename P::Task;

      alignas(Task) char buf[sizeof(Task)] = {0};
      auto t = (Task *)buf;

      unsigned count = 0;

      t->_ptr_gl_TaskCount = &count;
      p.uniform.bind(t);
      p.task_attribute.bind(t, i);
      t->main();

      p.gl_TaskCount[i] = count;
    }

    template<program P>
    void
    run_mesh(P& p, ::std::size_t i) {
      using T = typename P::Float;
      using Mesh = typename P::Mesh;
      constexpr ::std::size_t max_vertices = P::max_vertices;

      alignas(Mesh) char buf[sizeof(Mesh)] = {0};
      auto m = (Mesh *)buf;
      auto base = p.gl_Position + i * max_vertices;

      m->gl_Position = base;
      m->gl_VertexCount = 0;
      p.uniform.bind(m);
      p.mesh_attribute.bind(m, i * 3);
      p.varying.bind(m, i * max_vertices);
      m->main();

      ::std::size_t count = m->gl_VertexCount;
      if (count > max_vertices)
        count = max_vertices;
      count -= count % 3;

      T w[max_vertices];

      for (::std::size_t k=0; k<count; ++k) {
        auto q = base[k];
        auto ndc = ::glm::vec<3,T>(q) / q.w;
        auto invw = T(1.0) / q.w;
        base[k] = ::glm::vec<4,T>(
          (ndc + T(1.0)) * T(0.5) * ::glm::vec<3,T>(T(width), T(height), T(1.0)), invw);
        w[k] = invw;
      }

      P::fix_varying(m, w, count);
      p.gl_VertexCount[i] = unsigned(count);
    }
  };

  template<program Prog>
  void
  draw_triangle(Context& context, Prog& prog, ::std::size_t i0, ::std::size_t i1, ::std::size_t i2,
                ::std::size_t col_begin, ::std::size_t col_end,
                ::std::size_t row_begin, ::std::size_t row_end) {
      using T = typename Prog::Float;
      using Fragment = typename Prog::Fragment;

      auto v0 = prog.gl_Position[i0];
      auto v1 = prog.gl_Position[i1];
      auto v2 = prog.gl_Position[i2];

      if (v0.w <= 0 || v1.w <= 0 || v2.w <= 0)
        return;

      T area = area2<T>(v0, v1, v2);
      if (area <= 0)
        return;

      T inv_area = T(1) / area;

      T e0x = v1.y - v2.y, e0y = v2.x - v1.x;
      T e1x = v2.y - v0.y, e1y = v0.x - v2.x;
      T e2x = v0.y - v1.y, e2y = v1.x - v0.x;

      T mx0 = ::std::max(e0x, T(0)), my0 = ::std::max(e0y, T(0));
      T mx1 = ::std::max(e1x, T(0)), my1 = ::std::max(e1y, T(0));
      T mx2 = ::std::max(e2x, T(0)), my2 = ::std::max(e2y, T(0));

      T dax = e0x * v0.w + e1x * v1.w + e2x * v2.w;
      T day = e0y * v0.w + e1y * v1.w + e2y * v2.w;

      int minx = ::std::max(int(col_begin), ::std::max(0, int(::std::floor(::std::min({v0.x, v1.x, v2.x})))));
      int miny = ::std::max(int(row_begin), int(::std::floor(::std::min({v0.y, v1.y, v2.y}))));
      int maxx = ::std::min(int(col_end) - 1, ::std::min(int(context.width) - 1, int(::std::ceil(::std::max({v0.x, v1.x, v2.x})))));
      int maxy = ::std::min(int(row_end) - 1, int(::std::ceil(::std::max({v0.y, v1.y, v2.y}))));
      maxy = ::std::min(int(context.height) - 1, maxy);

      if (minx > maxx || miny > maxy)
        return;

      ::gl::lane::vec<4> color;

      alignas(Fragment) char buf[sizeof(Fragment)];
      auto f = (Fragment *)buf;
      bool bound = false;

      constexpr int tile = 16;

      for (int ty=miny/tile; ty<=maxy/tile; ++ty) {
        int y0 = ::std::max(miny, ty * tile);
        int y1 = ::std::min(maxy, ty * tile + tile - 1);

        for (int tx=minx/tile; tx<=maxx/tile; ++tx) {
          int x0 = ::std::max(minx, tx * tile);
          int x1 = ::std::min(maxx, tx * tile + tile - 1);

          T px = T(x0) + T(0.5);
          T py = T(y0) + T(0.5);
          T w = T(x1 - x0);
          T h = T(y1 - y0);

          T a0 = e0x * (px - v1.x) + e0y * (py - v1.y);
          T a1 = e1x * (px - v2.x) + e1y * (py - v2.y);
          T a2 = e2x * (px - v0.x) + e2y * (py - v0.y);
          T ad = a0 * v0.w + a1 * v1.w + a2 * v2.w;

          if ((x1 - x0 + 1) * (y1 - y0 + 1) > 8) {
            if (a0 + ::std::max(e0x, T(0)) * w + ::std::max(e0y, T(0)) * h < 0)
              continue;
            if (a1 + ::std::max(e1x, T(0)) * w + ::std::max(e1y, T(0)) * h < 0)
              continue;
            if (a2 + ::std::max(e2x, T(0)) * w + ::std::max(e2y, T(0)) * h < 0)
              continue;
          }

          bool full = a0 + ::std::min(e0x, T(0)) * w + ::std::min(e0y, T(0)) * h >= 0
                   && a1 + ::std::min(e1x, T(0)) * w + ::std::min(e1y, T(0)) * h >= 0
                   && a2 + ::std::min(e2x, T(0)) * w + ::std::min(e2y, T(0)) * h >= 0;

          int qx0 = x0 & ~1;
          int qy0 = y0 & ~1;

          T b0 = a0 + e0x * T(qx0 - x0) + e0y * T(qy0 - y0);
          T b1 = a1 + e1x * T(qx0 - x0) + e1y * T(qy0 - y0);
          T b2 = a2 + e2x * T(qx0 - x0) + e2y * T(qy0 - y0);
          T bd = ad + dax * T(qx0 - x0) + day * T(qy0 - y0);

          for (int y=qy0; y<=y1; y+=2) {
            T r0 = b0, r1 = b1, r2 = b2, rd = bd;

            for (int x=qx0; x<=x1; x+=2) {
              bool maybe = full || (r0 + mx0 + my0 >= 0
                                 && r1 + mx1 + my1 >= 0
                                 && r2 + mx2 + my2 >= 0);

              ::glm::vec<3,T> P[4];
              unsigned mask = 0;

              for (int l=0; l<4 && maybe; ++l) {
                int dx = l & 1, dy = l >> 1;

                T w0 = r0 + T(dx) * e0x + T(dy) * e0y;
                T w1 = r1 + T(dx) * e1x + T(dy) * e1y;
                T w2 = r2 + T(dx) * e2x + T(dy) * e2y;
                T wd = rd + T(dx) * dax + T(dy) * day;

                bool inside = full || (w0 >= 0 && w1 >= 0 && w2 >= 0);
                T inv = T(1) / wd;

                P[l] = ::glm::vec<3,T> {w0 * inv, w1 * inv, w2 * inv};

                int x1p = x + dx, y1p = y + dy;

                if (inside && x1p >= x0 && x1p <= x1 && y1p >= y0 && y1p <= y1) {
                  T d = wd * inv_area;
                  float& depth = context.depth[y1p*context.width + x1p];

                  if (d > depth) {
                    depth = d;
                    mask |= 1u << l;
                  }
                }
              }

              if (mask) {
                if (!bound) {
                  ::std::memset(buf, 0, sizeof(buf));
                  f->_ptr_gl_FragColor = &color;
                  prog.uniform.bind(f);
                  bound = true;
                }

                auto input = prog.interpolate(P, i0, i1, i2);
                input.bind(f);
                f->main();

                alignas(16) float cr[4], cg[4], cb[4], ca[4];
                color.x.store(cr);
                color.y.store(cg);
                color.z.store(cb);
                color.w.store(ca);

                for (int l=0; l<4; ++l) {
                  if (!(mask >> l & 1))
                    continue;

                  int x1p = x + (l & 1), y1p = y + (l >> 1);
                  if (context.hdr_buffer) {
                    float (&rgba)[4] = context.hdr_buffer[(context.height-1-y1p)*context.width+x1p];
                    rgba[0] = cr[l];
                    rgba[1] = cg[l];
                    rgba[2] = cb[l];
                    rgba[3] = ca[l];
                  } else {
                    unsigned char (&xrgb)[4] = context.buffer[(context.height-1-y1p)*context.width+x1p];
                    xrgb[0] = cb[l] * 255;
                    xrgb[1] = cg[l] * 255;
                    xrgb[2] = cr[l] * 255;
                    xrgb[3] = ca[l] * 255;
                  }
                }
              }

              r0 += T(2) * e0x;
              r1 += T(2) * e1x;
              r2 += T(2) * e2x;
              rd += T(2) * dax;
            }

            b0 += T(2) * e0y;
            b1 += T(2) * e1y;
            b2 += T(2) * e2y;
            bd += T(2) * day;
          }
        }
      }
  }
}
