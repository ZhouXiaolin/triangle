#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>
#include <glm/glm.hpp>

#include "lane.hpp"

namespace gl {
  using sampler2D = ::gl::lane::sampler2D;
  using sampler2DFloat = ::gl::lane::sampler2DFloat;

  inline
  void
  build_mipmaps(sampler2D& s, ::std::vector<unsigned char>& storage) {
    if (!s.data || s.width == 0 || s.height == 0)
      return;

    ::std::size_t levels = 1;

    while ((::std::max(s.width, s.height) >> levels) > 0 && levels < 16)
      ++levels;

    ::std::size_t total = 0;

    for (::std::size_t l=1; l<levels; ++l)
      total += ::std::max(::std::size_t(1), s.width >> l)
             * ::std::max(::std::size_t(1), s.height >> l) * 4;

    storage.assign(total, 0);

    unsigned char *p = storage.data();
    s.mip[0] = s.data;

    for (::std::size_t l=1; l<levels; ++l) {
      ::std::size_t w = ::std::max(::std::size_t(1), s.width >> l);
      ::std::size_t h = ::std::max(::std::size_t(1), s.height >> l);
      ::std::size_t pw = ::std::max(::std::size_t(1), s.width >> (l-1));
      ::std::size_t ph = ::std::max(::std::size_t(1), s.height >> (l-1));
      unsigned char const *src = s.mip[l-1];

      s.mip[l] = p;

      for (::std::size_t y=0; y<h; ++y) {
        for (::std::size_t x=0; x<w; ++x) {
          unsigned acc[4] = {};

          for (::std::size_t dy=0; dy<2; ++dy) {
            for (::std::size_t dx=0; dx<2; ++dx) {
              ::std::size_t sx = ::std::min(x*2 + dx, pw - 1);
              ::std::size_t sy = ::std::min(y*2 + dy, ph - 1);
              unsigned char const *q = src + (sy*pw + sx) * 4;

              for (int k=0; k<4; ++k)
                acc[k] += q[k];
            }
          }

          for (int k=0; k<4; ++k)
            p[k] = (acc[k] + 2) / 4;

          p += 4;
        }
      }
    }

    s.levels = int(levels);
  }

  inline
  ::glm::vec<4,float>
  texture(sampler2D const& s, ::glm::vec<2,float> const& uv) {
    if (!s.data)
      return {1.0f, 1.0f, 1.0f, 1.0f};

    float x = ::std::clamp(uv.x, 0.0f, 1.0f) * float(s.width - 1);
    float y = ::std::clamp(uv.y, 0.0f, 1.0f) * float(s.height - 1);
    ::std::size_t x0 = ::std::size_t(x), y0 = ::std::size_t(y);
    ::std::size_t x1 = ::std::min(x0 + 1, s.width - 1);
    ::std::size_t y1 = ::std::min(y0 + 1, s.height - 1);
    float fx = x - float(x0), fy = y - float(y0);

    auto texel = [&](::std::size_t i, ::std::size_t j) {
      unsigned char const *p = s.data + (j * s.width + i) * 4;
      return ::glm::vec<4,float>(p[0], p[1], p[2], p[3]) / 255.0f;
    };

    return texel(x0, y0) * (1.0f - fx) * (1.0f - fy)
         + texel(x1, y0) * fx * (1.0f - fy)
         + texel(x0, y1) * (1.0f - fx) * fy
         + texel(x1, y1) * fx * fy;
  }

  inline
  ::gl::lane::vec<4>
  texture(sampler2D const& s, ::gl::lane::vec<2> const& uv) {
    if (!s.data)
      return ::gl::lane::vec<4>(1.0f, 1.0f, 1.0f, 1.0f);

    return ::gl::lane::texture(s, uv);
  }

  inline
  ::gl::lane::vec<4>
  texture(sampler2DFloat const& s, ::gl::lane::vec<2> const& uv) {
    return ::gl::lane::texture(s, uv);
  }
}
