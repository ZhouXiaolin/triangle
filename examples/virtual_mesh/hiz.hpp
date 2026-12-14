#pragma once

#include <softgl/softgl.hpp>

#include <algorithm>

namespace virtual_mesh {

template<typename T>
struct HiZBase {
  COMPUTE_SHADER(HiZBase, T, 8, 8, 1);
  IMAGE(depth, gl::Image2D);
  IMAGE(pyramid, gl::Image2D);

  void main() {
    unsigned x = gl_GlobalInvocationID.x;
    unsigned y = gl_GlobalInvocationID.y;
    if (x >= pyramid.width || y >= pyramid.height)
      return;

    unsigned sx0 = x * depth.width / pyramid.width;
    unsigned sy0 = y * depth.height / pyramid.height;
    unsigned sx1 = ::std::min(depth.width - 1,
        ((x + 1) * depth.width + pyramid.width - 1) / pyramid.width - 1);
    unsigned sy1 = ::std::min(depth.height - 1,
        ((y + 1) * depth.height + pyramid.height - 1) / pyramid.height - 1);

    float d = 0;
    for (unsigned sy = sy0; sy <= sy1; ++sy)
      for (unsigned sx = sx0; sx <= sx1; ++sx)
        d = ::std::max(d, imageLoad<float>(depth, 0, sx, sy));
    imageStore(pyramid, 0, x, y, d);
  }
};

template<typename T>
struct HiZReduce {
  COMPUTE_SHADER(HiZReduce, T, 8, 8, 1);
  IMAGE(pyramid, gl::Image2D);
  UNIFORM(source_level, unsigned);

  void main() {
    unsigned x = gl_GlobalInvocationID.x;
    unsigned y = gl_GlobalInvocationID.y;
    unsigned dest_level = source_level + 1;
    if (x >= ::gl::image_level_width(pyramid.width, dest_level)
        || y >= ::gl::image_level_height(pyramid.height, dest_level))
      return;

    unsigned srcw = ::gl::image_level_width(pyramid.width, source_level);
    unsigned srch = ::gl::image_level_height(pyramid.height, source_level);
    unsigned sx0 = ::std::min(2u * x, srcw - 1);
    unsigned sy0 = ::std::min(2u * y, srch - 1);
    unsigned sx1 = ::std::min(sx0 + 1, srcw - 1);
    unsigned sy1 = ::std::min(sy0 + 1, srch - 1);

    float d = imageLoad<float>(pyramid, source_level, sx0, sy0);
    d = ::std::max(d, imageLoad<float>(pyramid, source_level, sx1, sy0));
    d = ::std::max(d, imageLoad<float>(pyramid, source_level, sx0, sy1));
    d = ::std::max(d, imageLoad<float>(pyramid, source_level, sx1, sy1));
    imageStore(pyramid, dest_level, x, y, d);
  }
};

using HiZBaseProgram = gl::ComputeProgram<float, HiZBase>;
using HiZReduceProgram = gl::ComputeProgram<float, HiZReduce>;

}
