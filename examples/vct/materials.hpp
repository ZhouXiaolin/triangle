#pragma once

#include <cstdint>

namespace vct {

enum Material : std::uint32_t {
  WALL = 0,
  RED_WALL,
  BLUE_WALL,
  DRAGON,
  BUNNY,
  GLASS_BUNNY,
  LIGHT,
  MATERIAL_COUNT
};

constexpr float ALBEDO[MATERIAL_COUNT][3] = {
  { 0.970f, 0.970f, 0.970f },
  { 1.000f, 0.260f, 0.270f },
  { 0.350f, 0.380f, 1.000f },
  { 1.000f, 0.800f, 0.600f },
  { 0.700f, 0.800f, 0.700f },
  { 0.200f, 0.800f, 1.000f },
  { 1.000f, 1.000f, 1.000f }
};

constexpr float OPACITY[MATERIAL_COUNT] = {
  1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.1296f, 1.0f
};

constexpr float SPECULAR_DIFFUSION[MATERIAL_COUNT] = {
  2.0f, 2.0f, 2.0f, 2.2f, 9.4f, 3.2f, 2.0f
};

constexpr float DIFFUSE_REFLECTIVITY[MATERIAL_COUNT] = {
  1.0f, 1.0f, 1.0f, 0.0f, 0.4f, 0.0f, 1.0f
};

constexpr float TRANSPARENCY[MATERIAL_COUNT] = {
  0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.4f, 0.0f
};

constexpr float REFLECTIVITY[MATERIAL_COUNT] = {
  0.0f, 0.0f, 0.0f, 1.0f, 0.6f, 1.0f, 0.0f
};

}
