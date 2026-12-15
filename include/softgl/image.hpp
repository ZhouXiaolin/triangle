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
    template<typename P, typename Img>
    inline unsigned char *
    image_texel_address(Img const& image, ::std::size_t level,
                        ::std::size_t x, ::std::size_t y) {
      if constexpr (::std::is_same_v<Img, ::gl::Image2D>) {
        if (!image.valid())
          throw ::std::runtime_error("the image descriptor is invalid");
      }

      if (level >= image.levels)
        throw ::std::runtime_error("the image level is out of range");

      ::std::size_t const stride = ::gl::image_level_width(image.width, level);
      if (x >= stride
          || y >= ::gl::image_level_height(image.height, level))
        throw ::std::runtime_error("the image coordinate is out of bounds");

      ::std::size_t const offset = y * stride + x;
      return static_cast<unsigned char *>(image.pixel[level])
           + offset * sizeof(P);
    }

    template<typename T>
    inline bool
    image_format_matches(ImageFormat format) {
      if constexpr (::std::is_same_v<T, ::gl::vec<4,float>>)
        return format == ImageFormat::RGBA8_UNORM;

      if constexpr (::std::is_same_v<T, float>)
        return format == ImageFormat::R32_SFLOAT
            || format == ImageFormat::D32_SFLOAT;

      return format == ImageFormat::R32_UINT;
    }

    template<typename T, typename Img>
    inline T
    image_load(Img const& image, ::std::size_t level,
               ::std::size_t x, ::std::size_t y) {
      static_assert(::std::is_same_v<T, float>
                      || ::std::is_same_v<T, unsigned>
                      || ::std::is_same_v<T, ::gl::vec<4,float>>,
                    "imageLoad needs float, unsigned or vec<4,float>");

      if (!image_format_matches<T>(image.format))
        throw ::std::runtime_error(
          "the image format does not match the imageLoad type");

      if constexpr (::std::is_same_v<T, ::gl::vec<4,float>>) {
        unsigned char const *texel =
          image_texel_address<unsigned>(image, level, x, y);
        return ::gl::vec<4,float>(texel[0] / 255.0f, texel[1] / 255.0f,
                                  texel[2] / 255.0f, texel[3] / 255.0f);
      } else {
        return *reinterpret_cast<T *>(
          image_texel_address<T>(image, level, x, y));
      }
    }

    template<typename T, typename Img>
    inline void
    image_store(Img const& image, ::std::size_t level,
                ::std::size_t x, ::std::size_t y, T value) {
      static_assert(::std::is_same_v<T, float>
                      || ::std::is_same_v<T, unsigned>
                      || ::std::is_same_v<T, ::gl::vec<4,float>>,
                    "imageStore needs float, unsigned or vec<4,float>");

      if (!image_format_matches<T>(image.format))
        throw ::std::runtime_error(
          "the image format does not match the imageStore type");
      if (image.format == ImageFormat::D32_SFLOAT)
        throw ::std::runtime_error(
          "a D32_SFLOAT image is read-only and cannot be stored");

      if constexpr (::std::is_same_v<T, ::gl::vec<4,float>>) {
        unsigned char *texel =
          image_texel_address<unsigned>(image, level, x, y);
        float channels[4] = {value.x, value.y, value.z, value.w};
        for (int c = 0; c < 4; ++c) {
          float v = ::std::clamp(channels[c], 0.0f, 1.0f) * 255.0f;
          texel[c] = static_cast<unsigned char>(
            ::std::floor(v + 0.5f));
        }
      } else {
        *reinterpret_cast<T *>(
          image_texel_address<T>(image, level, x, y)) = value;
      }
    }
  }

  struct CheckedImage2D {
    const ImageFormat format;
    const ::std::size_t width;
    const ::std::size_t height;
    const ::std::size_t levels;

    explicit CheckedImage2D(Image2D const& image)
      : format(image.format), width(image.width), height(image.height),
        levels(image.levels) {
      if (!image.valid())
        throw ::std::runtime_error("the image descriptor is invalid");

      for (::std::size_t i = 0; i < Image2D::max_levels; ++i)
        pixel[i] = image.pixel[i];
    }

   private:
    void *pixel[Image2D::max_levels];

    template<typename P, typename Img>
    friend unsigned char *detail::image_texel_address(
      Img const&, ::std::size_t, ::std::size_t, ::std::size_t);
  };

  template<typename T, typename = void>
  struct checked_image_of;

  template<>
  struct checked_image_of<Image2D> {
    using type = CheckedImage2D;
  };

  template<typename T>
  using checked_image_t = typename checked_image_of<T>::type;

  template<typename T>
  inline T
  imageLoad(Image2D const& image, ::std::size_t level,
            ::std::size_t x, ::std::size_t y) {
    return ::gl::detail::image_load<T>(image, level, x, y);
  }

  template<typename T>
  inline T
  imageLoad(CheckedImage2D const& image, ::std::size_t level,
            ::std::size_t x, ::std::size_t y) {
    return ::gl::detail::image_load<T>(image, level, x, y);
  }

  template<typename T>
  inline void
  imageStore(Image2D const& image, ::std::size_t level,
             ::std::size_t x, ::std::size_t y, T value) {
    ::gl::detail::image_store<T>(image, level, x, y, value);
  }

  template<typename T>
  inline void
  imageStore(CheckedImage2D const& image, ::std::size_t level,
             ::std::size_t x, ::std::size_t y, T value) {
    ::gl::detail::image_store<T>(image, level, x, y, value);
  }
}