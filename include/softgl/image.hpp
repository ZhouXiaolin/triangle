#pragma once

// Compute image resources.
//
// gl::Image2D is a caller-owned, non-owning 2D image for compute shaders:
// the image never allocates, copies or generates pixels. Every mip level is
// a separate caller-owned array; one array must not back two levels. The
// formats are the compute image formats: R32_SFLOAT and D32_SFLOAT store one
// float per texel, R32_UINT stores one u32 and RGBA8_UNORM stores four
// unsigned chars per texel in R, G, B, A order. D32_SFLOAT is read-only: the
// rasterizer writes it as the depth attachment and compute only loads it.
//
// imageLoad and imageStore take integer coordinates and an explicit level.
// A format mismatch, an out-of-bounds coordinate, an invalid level or a null
// descriptor throws std::runtime_error; nothing wraps or clips silently.

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <type_traits>

#include "math.hpp"

namespace gl {
  // Pixel formats shared by attachments and compute images. BGRA8_UNORM and
  // RGBA32_SFLOAT exist for the render attachments only; a compute image is
  // R32_SFLOAT, R32_UINT, D32_SFLOAT or RGBA8_UNORM.
  enum class ImageFormat {
    BGRA8_UNORM,
    RGBA32_SFLOAT,
    R32_SFLOAT,
    R32_UINT,
    D32_SFLOAT,
    RGBA8_UNORM
  };

  // True for the formats a compute image may use.
  inline constexpr bool
  is_compute_image_format(ImageFormat format) {
    return format == ImageFormat::R32_SFLOAT
        || format == ImageFormat::R32_UINT
        || format == ImageFormat::D32_SFLOAT
        || format == ImageFormat::RGBA8_UNORM;
  }

  // The complete mip chain count of one base size: the levels down to 1x1,
  // floor(log2(max(width, height))) + 1. A chain longer than this has no
  // dimensions left and is invalid.
  inline ::std::size_t
  image_mip_level_count(::std::size_t width, ::std::size_t height) {
    ::std::size_t levels = 1;
    ::std::size_t base = ::std::max(width, height);

    while (base > 1) {
      base >>= 1;
      ++levels;
    }

    return levels;
  }

  // The dimensions of one mip level: the base shifted down by the level,
  // clamped to at least 1 texel per side.
  inline ::std::size_t
  image_level_width(::std::size_t width, ::std::size_t level) {
    return ::std::max(::std::size_t(1), width >> level);
  }

  inline ::std::size_t
  image_level_height(::std::size_t height, ::std::size_t level) {
    return ::std::max(::std::size_t(1), height >> level);
  }

  // One caller-owned 2D image with an explicit mip chain. Every level is a
  // separate pixel array of image_level_width/height(size, level) texels,
  // one texel per pixel according to the format. levels is the number of
  // levels and must stay within image_mip_level_count(width, height); each
  // levels[i] pointer must differ from every other, so one array can never
  // fake a multi-level chain. The image owns nothing and never generates a
  // level.
  struct Image2D {
    static constexpr ::std::size_t max_levels = 16;

    ImageFormat format = ImageFormat::R32_SFLOAT;
    ::std::size_t width = 0;
    ::std::size_t height = 0;
    ::std::size_t levels = 0;
    void *pixel[max_levels] = {};

    // Wraps caller-owned per-level arrays. The arrays must stay alive and
    // unmodified through Queue::submit.
    static Image2D create(ImageFormat format, ::std::size_t width,
                          ::std::size_t height, ::std::size_t levels,
                          void *const *pixels) {
      Image2D image;
      image.format = format;
      image.width = width;
      image.height = height;
      image.levels = levels;

      for (::std::size_t i = 0; i < levels && i < max_levels; ++i)
        image.pixel[i] = pixels[i];

      return image;
    }

    // Full validation: the format is a compute image format, the base size
    // is positive, the chain is complete and no level pointer is null,
    // duplicated or missing. A repeated submit replays the same view.
    bool valid() const {
      if (!::gl::is_compute_image_format(format))
        return false;
      if (width == 0 || height == 0)
        return false;
      if (levels == 0 || levels > max_levels)
        return false;
      if (levels > ::gl::image_mip_level_count(width, height))
        return false;

      for (::std::size_t i = 0; i < levels; ++i) {
        if (pixel[i] == nullptr)
          return false;

        for (::std::size_t j = i + 1; j < levels; ++j)
          if (pixel[i] == pixel[j])
            return false;
      }

      return true;
    }
  };

  namespace detail {
    // Resolves one texel address of one level. The image must be valid and
    // the level in range; the coordinate must stay inside the level
    // dimensions. Every violation throws instead of wrapping or clipping.
    template<typename P>
    inline P *
    image_texel(Image2D const& image, ::std::size_t level,
                ::std::size_t x, ::std::size_t y) {
      if (!image.valid())
        throw ::std::runtime_error("the image descriptor is invalid");
      if (level >= image.levels)
        throw ::std::runtime_error("the image level is out of range");
      if (x >= ::gl::image_level_width(image.width, level)
          || y >= ::gl::image_level_height(image.height, level))
        throw ::std::runtime_error("the image coordinate is out of bounds");

      ::std::size_t const stride =
        ::gl::image_level_width(image.width, level);
      auto *base = static_cast<P *>(image.pixel[level]);
      return base + y * stride + x;
    }

    inline unsigned char *
    image_rgba8_texel(Image2D const& image, ::std::size_t level,
                      ::std::size_t x, ::std::size_t y) {
      if (!image.valid())
        throw ::std::runtime_error("the image descriptor is invalid");
      if (level >= image.levels)
        throw ::std::runtime_error("the image level is out of range");
      if (x >= ::gl::image_level_width(image.width, level)
          || y >= ::gl::image_level_height(image.height, level))
        throw ::std::runtime_error("the image coordinate is out of bounds");

      ::std::size_t const stride =
        ::gl::image_level_width(image.width, level);
      auto *base = static_cast<unsigned char *>(image.pixel[level]);
      return base + (y * stride + x) * 4;
    }
  }

  // Reads one texel with an integer coordinate and an explicit level. The
  // template argument is the texel type the caller expects: float for
  // R32_SFLOAT and D32_SFLOAT, unsigned for R32_UINT and vec<4,float> for
  // RGBA8_UNORM, whose load divides each stored byte by 255. The types
  // never convert; a format that does not match the type throws.
  template<typename T>
  inline T
  imageLoad(Image2D const& image, ::std::size_t level,
            ::std::size_t x, ::std::size_t y) {
    static_assert(::std::is_same_v<T, float>
                    || ::std::is_same_v<T, unsigned>
                    || ::std::is_same_v<T, ::gl::vec<4,float>>,
                  "imageLoad needs float, unsigned or vec<4,float>");

    if (image.format == ImageFormat::RGBA8_UNORM) {
      if constexpr (::std::is_same_v<T, ::gl::vec<4,float>>) {
        unsigned char const *texel =
          ::gl::detail::image_rgba8_texel(image, level, x, y);
        return ::gl::vec<4,float>(texel[0] / 255.0f, texel[1] / 255.0f,
                                  texel[2] / 255.0f, texel[3] / 255.0f);
      } else {
        throw ::std::runtime_error(
          "the image format does not match the imageLoad type");
      }
    }

    if constexpr (::std::is_same_v<T, ::gl::vec<4,float>>)
      throw ::std::runtime_error(
        "the image format does not match the imageLoad type");

    bool const float_format =
      image.format == ImageFormat::R32_SFLOAT
      || image.format == ImageFormat::D32_SFLOAT;

    if (::std::is_same_v<T, float> != float_format)
      throw ::std::runtime_error(
        "the image format does not match the imageLoad type");

    return *::gl::detail::image_texel<T>(image, level, x, y);
  }

  // Writes one texel with an integer coordinate and an explicit level.
  // Storage access covers R32_SFLOAT, R32_UINT and RGBA8_UNORM:
  // D32_SFLOAT is read-only and every store to it throws. The texel type
  // must match the format like imageLoad does; an RGBA8_UNORM store
  // clamps each channel to [0, 1] and quantizes it to a byte with
  // round-half-up.
  template<typename T>
  inline void
  imageStore(Image2D const& image, ::std::size_t level,
             ::std::size_t x, ::std::size_t y, T value) {
    static_assert(::std::is_same_v<T, float>
                    || ::std::is_same_v<T, unsigned>
                    || ::std::is_same_v<T, ::gl::vec<4,float>>,
                  "imageStore needs float, unsigned or vec<4,float>");

    if (image.format == ImageFormat::RGBA8_UNORM) {
      if constexpr (::std::is_same_v<T, ::gl::vec<4,float>>) {
        unsigned char *texel =
          ::gl::detail::image_rgba8_texel(image, level, x, y);
        float channels[4] = {value.x, value.y, value.z, value.w};
        for (int c = 0; c < 4; ++c) {
          float v = ::std::clamp(channels[c], 0.0f, 1.0f) * 255.0f;
          texel[c] = static_cast<unsigned char>(
            ::std::floor(v + 0.5f));
        }
      } else {
        throw ::std::runtime_error(
          "the image format does not match the imageStore type");
      }
      return;
    }

    if constexpr (::std::is_same_v<T, ::gl::vec<4,float>>)
      throw ::std::runtime_error(
        "the image format does not match the imageStore type");

    bool const float_format =
      image.format == ImageFormat::R32_SFLOAT
      || image.format == ImageFormat::D32_SFLOAT;

    if (::std::is_same_v<T, float> != float_format)
      throw ::std::runtime_error(
        "the image format does not match the imageStore type");
    if (image.format == ImageFormat::D32_SFLOAT)
      throw ::std::runtime_error(
        "a D32_SFLOAT image is read-only and cannot be stored");

    *::gl::detail::image_texel<T>(image, level, x, y) = value;
  }
}