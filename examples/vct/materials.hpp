#pragma once

// Materials of the reference Cornell box scene. The material id of a mesh and
// of a voxel key name the same table.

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
  { 0.970f, 0.970f, 0.970f }, // wall, floor and roof
  { 1.000f, 0.260f, 0.270f }, // red wall
  { 0.350f, 0.380f, 1.000f }, // blue wall
  { 1.000f, 0.800f, 0.600f }, // dragon, specular colour
  { 0.700f, 0.800f, 0.700f }, // bunny
  { 0.200f, 0.800f, 1.000f }, // glass bunny, specular colour
  { 1.000f, 1.000f, 1.000f }  // light
};

// Shared surface-layer weight for DDGI and VCT.
// The VCT injector derives the same value from TRANSPARENCY.
constexpr float OPACITY[MATERIAL_COUNT] = {
  1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.1296f, 1.0f
};

// Blur of the voxel specular reflection. A larger value reads a coarser mip.
constexpr float SPECULAR_DIFFUSION[MATERIAL_COUNT] = {
  2.0f, 2.0f, 2.0f, 2.2f, 9.4f, 3.2f, 2.0f
};

// How much direct and indirect diffuse light the surface reflects.
constexpr float DIFFUSE_REFLECTIVITY[MATERIAL_COUNT] = {
  1.0f, 1.0f, 1.0f, 0.0f, 0.4f, 0.0f, 1.0f
};

// How much of the light passes through instead of reflecting. The source scene
// exposes this as a tweakable value. The screenshot needs a nonzero glass
// voxel, so the example keeps 0.4 and applies the reference alpha conversion.
constexpr float TRANSPARENCY[MATERIAL_COUNT] = {
  0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.4f, 0.0f
};

// How much of the specular cone replaces the diffuse shading. The dragon is a
// pure reflection, the bunny mixes a reflection with its diffuse colour.
constexpr float REFLECTIVITY[MATERIAL_COUNT] = {
  0.0f, 0.0f, 0.0f, 1.0f, 0.6f, 1.0f, 0.0f
};

} // namespace vct
