#pragma once

// Storage for the voxel volume.
//
// The volume owns two arrays. `keys` is the voxelization scratch: one packed
// key per voxel, written with atomicMax. It is dead after injection.
// `radiance` holds the premultiplied radiance and opacity, followed by the mip
// chain. It uses RGBA8, the format of the reference volume. Injection clamps
// every channel to [0, 1], so the light is calibrated to that range. The
// Texture3D view points into `radiance`, so it stays valid until the next
// reset.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <softgl/texture3d.hpp>
#include <softgl/math.hpp>

namespace vct {

struct Volume {
  unsigned dim = 0;
  ::gl::vec3 lo = ::gl::vec3(0.0f);
  ::gl::vec3 hi = ::gl::vec3(0.0f);
  ::gl::vec3 voxel_scale = ::gl::vec3(0.0f); // dim / (hi - lo)
  ::gl::vec3 inv_size = ::gl::vec3(0.0f);    // 1 / (hi - lo)
  float cell = 0.0f;                         // world size of the largest voxel
  int levels = 0;

  ::std::vector<std::uint32_t> keys;
  ::std::vector<unsigned char> radiance; // premultiplied RGBA8
  ::std::vector<std::size_t> offset;     // first byte of each level
  ::gl::Texture3D texture;

  ::std::size_t voxel_count() const { return ::std::size_t(dim) * dim * dim; }

  void reset(unsigned resolution, ::gl::vec3 bounds_lo, ::gl::vec3 bounds_hi) {
    dim = resolution;
    lo = bounds_lo;
    hi = bounds_hi;

    ::gl::vec3 size = hi - lo;
    voxel_scale = ::gl::vec3(float(dim) / size.x,
                             float(dim) / size.y,
                             float(dim) / size.z);
    inv_size = ::gl::vec3(1.0f / size.x, 1.0f / size.y, 1.0f / size.z);
    cell = ::std::max(size.x, ::std::max(size.y, size.z)) / float(dim);

    levels = ::gl::mip_level_count3d(dim, dim, dim);
    keys.assign(voxel_count(), 0u);
    offset.assign(::std::size_t(levels), 0u);

    ::std::size_t total = 0;
    for (int l=0; l<levels; ++l) {
      unsigned n = ::std::max(1u, dim >> l);
      offset[::std::size_t(l)] = total;
      total += ::std::size_t(n) * n * n * 4;
    }

    radiance.assign(total, 0u);

    texture = ::gl::Texture3D(radiance.data(), dim, dim, dim,
                              ::gl::TextureFormat::RGBA8);
    texture.levels = levels;
    for (int l=0; l<levels; ++l)
      texture.mip[l] = radiance.data() + offset[::std::size_t(l)];
  }

  void clear() {
    ::std::fill(keys.begin(), keys.end(), 0u);
    ::std::fill(radiance.begin(), radiance.end(), 0u);
  }

  unsigned char *level(int l) { return radiance.data() + offset[::std::size_t(l)]; }
};

} // namespace vct
