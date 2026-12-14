#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <type_traits>

#include "math.hpp"

namespace gl {
  enum class ImageFormat {
    BGRA8_UNORM,
    RGBA32_SFLOAT,
    R32_SFLOAT,
    R32_UINT,
    D32_SFLOAT,
    RGBA8_UNORM
  };

  inline constexpr bool
  is_compute_image_format(ImageFormat format) {
    return format == ImageFormat::R32_SFLOAT
        || format == ImageFormat::R32_UINT
        || format == ImageFormat::D32_SFLOAT
        || format == ImageFormat::RGBA8_UNORM;
  }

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

  inline ::std::size_t
  image_level_width(::std::size_t width, ::std::size_t level) {
    return ::std::max(::std::size_t(1), width >> level);
  }

  inline ::std::size_t
  image_level_height(::std::size_t height, ::std::size_t level) {
    return ::std::max(::std::size_t(1), height >> level);
  }

  struct Image2D {
    static constexpr ::std::size_t max_levels = 16;

    ImageFormat format = ImageFormat::R32_SFLOAT;
    ::std::size_t width = 0;
    ::std::size_t height = 0;
    ::std::size_t levels = 0;
    void *pixel[max_levels] = {};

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
