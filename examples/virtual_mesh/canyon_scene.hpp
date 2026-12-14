#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <array>
#include <stdexcept>
#include <string>
#include <vector>

namespace virtual_mesh {
namespace canyon {

using V3 = std::array<float, 3>;

constexpr float kPi = 3.14159265358979323846f;

inline V3 kSunDir = [] {
  float const x = 0.34f, y = 0.78f, z = -0.525f;
  float const l = std::sqrt(x * x + y * y + z * z);
  return V3{x / l, y / l, z / l};
}();

constexpr float kFloorY = -0.28f;

struct AssetSpec {
  char const* id;
  char const* file;
  char const* diff;
  char const* nor;
  char const* arm;
  bool has_uvs;
  unsigned pool_budget_mb;
  V3 albedo_tint;
  float roughness_scale;
  float tri_scale;
};

inline const std::vector<AssetSpec> kAssets = {
    {"cs_cliff_02", "cs_cliff_02", "cs_cliff_02_diff.jpg", "cs_cliff_02_nor.jpg",
     "cs_cliff_02_arm.jpg", true, 6, {1.06f, 0.58f, 0.38f}, 1.04f, 0.1f},
    {"cs_cliff_01", "cs_cliff_01", "cs_cliff_01_diff.jpg", "cs_cliff_01_nor.jpg",
     "cs_cliff_01_arm.jpg", true, 4, {1.04f, 0.56f, 0.36f}, 1.04f, 0.1f},
    {"cs_boulder_02", "cs_boulder_02", "cs_boulder_02_diff.jpg", "cs_boulder_02_nor.jpg",
     "cs_boulder_02_arm.jpg", true, 4, {1.02f, 0.58f, 0.38f}, 1.02f, 0.1f},
    {"cs_boulder_03", "cs_boulder_03", "cs_boulder_03_diff.jpg", "cs_boulder_03_nor.jpg",
     "cs_boulder_03_arm.jpg", true, 4, {1.00f, 0.55f, 0.36f}, 1.05f, 0.1f},
    {"cs_boulder_05", "cs_boulder_05", "cs_boulder_05_diff.jpg", "cs_boulder_05_nor.jpg",
     "cs_boulder_05_arm.jpg", true, 4, {1.04f, 0.58f, 0.38f}, 1.04f, 0.1f},
    {"cs_boulder_06", "cs_boulder_06", "cs_boulder_06_diff.jpg", "cs_boulder_06_nor.jpg",
     "cs_boulder_06_arm.jpg", true, 4, {1.02f, 0.56f, 0.36f}, 1.04f, 0.1f},
    {"cs_rocks_01", "cs_rocks_01", "cs_rocks_01_diff.jpg", "cs_rocks_01_nor.jpg",
     "cs_rocks_01_arm.jpg", true, 3, {1.02f, 0.56f, 0.36f}, 1.02f, 0.1f},
    {"cs_rockface_01", "cs_rockface_01", "cs_rockface_01_diff.jpg", "cs_rockface_01_nor.jpg",
     "cs_rockface_01_arm.jpg", true, 2, {1.08f, 0.54f, 0.34f}, 1.06f, 0.1f},
    {"cs_ruin_gate", "cs_ruin_arch", "cs_ruin_arch_diff.jpg", "cs_ruin_arch_nor.jpg",
     "cs_ruin_arch_arm.jpg", true, 2, {0.92f, 0.62f, 0.42f}, 1.0f, 0.1f},
    {"cs_statue_zenobia", "cs_statue_zenobia", "cs_sandstone_diff.jpg", "cs_sandstone_nor.jpg",
     "cs_boulder_02_arm.jpg", false, 9, {1.14f, 0.94f, 0.74f}, 0.66f, 0.42f},
    {"cs_statue_theodoric", "cs_statue_theodoric", "cs_sandstone_diff.jpg", "cs_sandstone_nor.jpg",
     "cs_boulder_02_arm.jpg", false, 9, {0.98f, 0.72f, 0.52f}, 0.72f, 0.32f},
    {"cs_statue_lion", "cs_statue_lion", "cs_sandstone_diff.jpg", "cs_sandstone_nor.jpg",
     "cs_boulder_02_arm.jpg", false, 8, {1.02f, 0.76f, 0.54f}, 0.74f, 0.36f},
};

struct Instance {
  unsigned asset_index;
  V3 pos;
  V3 rot;
  V3 scale;
};

inline std::uint32_t rng_next(std::uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s & 0xFFFFu;
}

inline float rng_unit(std::uint32_t& s) {
  return float(rng_next(s)) / 65535.0f;
}

struct Builder {
  std::vector<Instance> instances;
  std::uint32_t rng_state = 0x50115C42u;

  void add(char const* asset_id, V3 pos, V3 rot, V3 scale) {
    for (std::size_t i = 0; i < kAssets.size(); ++i) {
      if (std::strcmp(kAssets[i].id, asset_id) == 0) {
        instances.push_back(Instance{unsigned(i), pos, rot, scale});
        return;
      }
    }
    throw std::runtime_error(std::string("canyon: unknown asset id '") + asset_id + "'");
  }

  float rnd() {
    return rng_unit(rng_state);
  }

  void add_zenobia(float x, float ground_y, float z, float yaw, float sc) {
    add("cs_statue_zenobia", {x, ground_y, z}, {0.0f, kPi + yaw, 0.0f}, {sc, sc, sc});
  }

  void add_lion(float x, float ground_y, float z, float yaw, float sc) {
    add("cs_statue_lion", {x, ground_y + 5.40f * sc, z}, {kPi, yaw, 0.0f}, {sc, sc, sc});
  }

  void add_theodoric(float x, float ground_y, float z, float yaw, float sc) {
    add("cs_statue_theodoric", {x, ground_y + 10.50f * sc, z}, {kPi, yaw, 0.0f},
        {sc, sc, sc});
  }

  void build() {
    add_zenobia(0.0f, 1.02f, -4.5f, 0.14f, 1.05f);
    add("cs_boulder_02", {0.0f, -0.42f, -4.5f}, {0.0f, 0.35f, 0.0f}, {3.6f, 1.82f, 3.8f});
    add("cs_boulder_05", {-2.5f, -0.35f, -2.6f}, {0.04f, 1.2f, -0.04f}, {2.4f, 1.45f, 2.2f});
    add("cs_boulder_05", {2.5f, -0.35f, -2.5f}, {-0.04f, -0.9f, 0.04f}, {2.4f, 1.40f, 2.3f});
    add("cs_boulder_03", {-3.4f, -0.75f, -5.8f}, {0.06f, 2.1f, -0.05f}, {1.7f, 1.15f, 1.7f});
    add("cs_boulder_03", {3.5f, -0.75f, -5.6f}, {-0.06f, -1.7f, 0.05f}, {1.8f, 1.15f, 1.7f});

    add_lion(-5.8f, 0.08f, 4.2f, 0.42f, 0.88f);
    add_lion(5.8f, 0.08f, 4.2f, -0.42f, 0.88f);
    add("cs_boulder_02", {-5.8f, -0.58f, 4.2f}, {0.0f, 0.45f, 0.0f}, {2.0f, 0.86f, 2.2f});
    add("cs_boulder_02", {5.8f, -0.58f, 4.2f}, {0.0f, -0.45f, 0.0f}, {2.0f, 0.86f, 2.2f});
    add_lion(-6.8f, 0.15f, -13.6f, 0.24f, 1.12f);
    add_lion(6.8f, 0.15f, -13.6f, -0.24f, 1.12f);
    add("cs_boulder_02", {-6.8f, -0.55f, -13.6f}, {0.0f, 0.2f, 0.0f}, {2.4f, 0.95f, 2.6f});
    add("cs_boulder_02", {6.8f, -0.55f, -13.6f}, {0.0f, -0.2f, 0.0f}, {2.4f, 0.95f, 2.6f});

    add("cs_ruin_gate", {0.0f, -0.45f, -20.5f}, {0.0f, kPi * 0.5f, 0.0f},
        {1.82f, 1.72f, 1.92f});
    add("cs_boulder_03", {-10.8f, 2.5f, -20.8f}, {0.10f, 0.42f, -0.14f}, {5.4f, 7.6f, 4.4f});
    add("cs_boulder_03", {10.8f, 2.5f, -20.8f}, {-0.10f, -0.42f, 0.14f}, {5.4f, 7.6f, 4.4f});
    add("cs_boulder_05", {0.0f, 12.6f, -21.0f}, {0.05f, 0.10f, 0.03f}, {15.0f, 6.6f, 9.5f});
    add("cs_boulder_03", {0.0f, 11.4f, -22.6f}, {0.04f, 0.05f, 0.02f}, {7.8f, 3.8f, 4.2f});
    add("cs_boulder_06", {-7.4f, 13.0f, -21.4f}, {0.16f, 0.65f, -0.20f}, {10.8f, 7.2f, 8.2f});
    add("cs_boulder_06", {7.6f, 13.0f, -21.4f}, {-0.14f, -0.62f, 0.18f}, {10.8f, 7.2f, 8.2f});

    add("cs_cliff_02", {-14.2f, -1.6f, 11.5f}, {0.04f, kPi * 0.52f, -0.10f},
        {1.45f, 2.55f, 1.55f});
    add("cs_cliff_02", {-14.8f, -1.6f, -7.5f}, {-0.04f, kPi * 0.46f, -0.08f},
        {1.55f, 2.75f, 1.60f});
    add("cs_cliff_01", {-11.5f, -1.2f, 18.8f}, {0.03f, kPi * 0.62f, -0.08f},
        {1.65f, 2.60f, 1.65f});
    add("cs_boulder_03", {-12.0f, 7.0f, -1.5f}, {0.15f, kPi * 0.35f, -0.28f},
        {5.5f, 6.2f, 6.5f});
    add("cs_rockface_01", {-10.0f, -0.8f, 6.0f}, {0.03f, kPi * 0.55f, -0.06f},
        {1.75f, 2.25f, 1.65f});
    add("cs_rockface_01", {-10.6f, -0.8f, -11.2f}, {-0.03f, kPi * 0.44f, -0.05f},
        {1.80f, 2.45f, 1.70f});

    add("cs_cliff_02", {14.5f, -1.6f, 11.0f}, {-0.04f, -kPi * 0.52f, 0.10f},
        {1.45f, 2.60f, 1.55f});
    add("cs_cliff_02", {15.2f, -1.6f, -8.0f}, {0.04f, -kPi * 0.45f, 0.08f},
        {1.55f, 2.80f, 1.65f});
    add("cs_cliff_01", {11.8f, -1.2f, 19.0f}, {-0.03f, -kPi * 0.62f, 0.08f},
        {1.65f, 2.60f, 1.65f});
    add("cs_boulder_03", {12.2f, 7.2f, -1.0f}, {-0.14f, -kPi * 0.35f, 0.26f},
        {5.5f, 6.2f, 6.5f});
    add("cs_rockface_01", {10.2f, -0.8f, 5.6f}, {-0.03f, -kPi * 0.56f, 0.06f},
        {1.75f, 2.25f, 1.65f});
    add("cs_rockface_01", {10.8f, -0.8f, -11.0f}, {0.03f, -kPi * 0.44f, 0.05f},
        {1.80f, 2.45f, 1.70f});

    add("cs_cliff_02", {0.0f, -2.0f, 25.5f}, {0.05f, 0.04f, 0.0f}, {1.95f, 3.10f, 1.85f});

    add("cs_boulder_05", {-6.0f, 13.5f, 15.0f}, {0.12f, 0.40f, 0.14f}, {14.0f, 8.5f, 16.0f});
    add("cs_boulder_05", {6.5f, 13.8f, 14.5f}, {-0.10f, -0.35f, -0.12f}, {14.0f, 8.5f, 16.0f});
    add("cs_boulder_03", {0.0f, 14.2f, 7.5f}, {0.08f, 0.20f, -0.06f}, {11.5f, 6.2f, 8.0f});
    add("cs_boulder_06", {-11.5f, 12.2f, 2.0f}, {0.18f, 0.65f, -0.25f}, {16.5f, 9.5f, 14.0f});
    add("cs_boulder_06", {-11.0f, 12.8f, -8.5f}, {0.14f, 1.10f, -0.22f}, {15.0f, 9.2f, 13.0f});
    add("cs_boulder_03", {-7.2f, 14.0f, -14.8f}, {0.12f, 0.82f, -0.18f}, {6.5f, 5.5f, 5.8f});
    add("cs_boulder_06", {12.2f, 12.5f, 2.5f}, {-0.15f, -0.55f, 0.24f}, {15.5f, 9.2f, 13.5f});
    add("cs_boulder_03", {13.5f, 13.2f, -9.5f}, {-0.12f, -0.95f, 0.22f}, {5.5f, 5.8f, 7.5f});
    add("cs_boulder_05", {0.0f, 14.8f, -18.5f}, {0.06f, -0.15f, 0.05f}, {16.5f, 6.5f, 8.0f});

    const float floor_slabs[][5] = {
        {0.0f, -0.60f, 11.5f, 0.2f, 4.8f},   {-4.8f, -0.48f, 8.2f, 1.4f, 3.6f},
        {5.2f, -0.50f, 8.5f, 2.3f, 3.8f},    {0.5f, -0.58f, 3.5f, 0.8f, 4.4f},
        {-5.5f, -0.45f, -1.5f, 1.9f, 3.5f},  {5.6f, -0.48f, -1.8f, 2.7f, 3.5f},
        {0.0f, -0.55f, -11.5f, 0.4f, 5.2f},  {-6.2f, -0.44f, -16.5f, 1.1f, 3.8f},
        {6.4f, -0.46f, -16.2f, 2.5f, 3.8f},
    };
    for (auto const& f : floor_slabs)
      add("cs_boulder_02", {f[0], f[1], f[2]}, {0.02f, f[3], -0.02f}, {f[4], 0.92f, f[4] * 1.15f});

    const float rubble[][4] = {
        {-3.6f, 0.0f, 10.2f, 2.2f}, {3.8f, 0.0f, 9.6f, 2.0f},   {-4.4f, 0.0f, 6.2f, 2.5f},
        {4.6f, 0.0f, 5.8f, 2.3f},   {-2.4f, 0.0f, 1.2f, 1.7f},  {2.8f, 0.0f, 0.8f, 1.8f},
        {-4.8f, 0.0f, -7.2f, 2.4f}, {5.1f, 0.0f, -7.8f, 2.6f},  {-3.5f, 0.0f, -12.5f, 2.1f},
        {3.7f, 0.0f, -13.0f, 2.2f}, {-4.2f, 0.0f, -18.0f, 2.5f}, {4.5f, 0.0f, -18.2f, 2.4f},
    };
    for (auto const& r : rubble) {
      add("cs_rocks_01", {r[0], r[1] - 0.06f, r[2]}, {0.0f, rnd() * kPi * 2.0f, 0.0f},
          {r[3], r[3] * 1.35f, r[3]});
      add("cs_boulder_05",
          {r[0] + (rnd() - 0.5f) * 2.2f, r[1] - 0.18f, r[2] + (rnd() - 0.5f) * 2.0f},
          {(rnd() - 0.5f) * 0.25f, rnd() * kPi * 2.0f, (rnd() - 0.5f) * 0.25f},
          {1.0f + rnd() * 0.9f, 0.8f + rnd() * 0.8f, 1.0f + rnd() * 0.9f});
    }

    add_theodoric(-10.2f, 0.65f, -31.0f, 0.34f, 1.32f);
    add_theodoric(10.2f, 0.65f, -31.0f, -0.34f, 1.32f);
    add("cs_boulder_03", {-10.2f, -1.8f, -31.0f}, {0.0f, 0.4f, 0.0f}, {2.6f, 2.0f, 2.6f});
    add("cs_boulder_03", {10.2f, -1.8f, -31.0f}, {0.0f, -0.4f, 0.0f}, {2.6f, 2.0f, 2.6f});

    const float sentinels[][5] = {
        {-16.5f, 1.6f, -54.0f, 0.40f, 1.42f},   {16.0f, 1.6f, -56.0f, -0.40f, 1.42f},
        {-21.5f, 3.2f, -80.0f, 0.44f, 1.60f},   {21.0f, 3.0f, -82.0f, -0.44f, 1.60f},
        {-27.0f, 5.5f, -110.0f, 0.36f, 1.82f},  {26.0f, 5.2f, -112.0f, -0.36f, 1.82f},
        {-33.0f, 9.5f, -142.0f, 0.28f, 2.05f},  {33.0f, 9.5f, -144.0f, -0.28f, 2.05f},
        {-31.0f, 14.5f, -66.0f, 0.50f, 1.55f},  {32.0f, 14.0f, -70.0f, -0.50f, 1.55f},
        {-37.0f, 17.0f, -95.0f, 0.44f, 1.72f},  {37.0f, 16.5f, -98.0f, -0.44f, 1.72f},
        {-41.0f, 19.0f, -124.0f, 0.40f, 1.85f}, {41.0f, 18.5f, -128.0f, -0.40f, 1.85f},
        {-44.0f, 21.0f, -155.0f, 0.34f, 2.00f}, {44.0f, 20.5f, -158.0f, -0.34f, 2.00f},
        {-16.5f, 12.2f, -162.0f, 0.20f, 2.25f}, {16.5f, 12.2f, -162.0f, -0.20f, 2.25f},
        {-46.0f, 22.0f, -182.0f, 0.32f, 2.35f}, {46.0f, 22.0f, -182.0f, -0.32f, 2.35f},
        {-28.0f, 22.0f, -196.0f, 0.22f, 2.40f}, {28.0f, 22.0f, -196.0f, -0.22f, 2.40f},
    };
    for (auto const& s : sentinels) {
      add_theodoric(s[0], s[1], s[2], s[3], s[4]);
      float const col_h = std::max(3.5f, s[1] + 2.8f);
      float const b3_scale_y = col_h / 1.42f;
      add("cs_boulder_03", {s[0], -2.5f, s[2]}, {0.0f, s[3] + 0.5f, 0.0f},
          {3.0f * s[4], b3_scale_y, 3.0f * s[4]});
    }

    const float outer_lions[][5] = {
        {-12.0f, 0.25f, -42.0f, 0.34f, 1.25f},  {12.0f, 0.25f, -42.0f, -0.34f, 1.25f},
        {-17.5f, 0.85f, -68.0f, 0.38f, 1.42f},  {17.5f, 0.85f, -68.0f, -0.38f, 1.42f},
        {-21.5f, 2.40f, -96.0f, 0.34f, 1.55f},  {21.5f, 2.40f, -96.0f, -0.34f, 1.55f},
        {-25.0f, 5.20f, -126.0f, 0.30f, 1.60f}, {25.0f, 5.20f, -126.0f, -0.30f, 1.60f},
        {-10.5f, 11.2f, -152.0f, 0.22f, 1.65f}, {10.5f, 11.2f, -152.0f, -0.22f, 1.65f},
        {-18.0f, 11.5f, -174.0f, 0.18f, 1.75f}, {18.0f, 11.5f, -174.0f, -0.18f, 1.75f},
    };
    for (auto const& l : outer_lions) {
      add_lion(l[0], l[1], l[2], l[3], l[4]);
      add("cs_boulder_02", {l[0], l[1] - 0.85f * l[4], l[2]}, {0.0f, l[3], 0.0f},
          {2.2f * l[4], 1.2f * l[4], 2.4f * l[4]});
    }

    add_zenobia(0.0f, 12.2f, -168.0f, 0.0f, 2.75f);
    add("cs_boulder_03", {0.0f, -1.5f, -166.0f}, {0.0f, 0.15f, 0.0f}, {11.5f, 10.2f, 10.5f});
    add("cs_boulder_05", {-11.5f, -1.0f, -162.0f}, {0.05f, 0.6f, -0.06f}, {14.0f, 16.5f, 12.0f});
    add("cs_boulder_05", {11.5f, -1.0f, -162.0f}, {-0.05f, -0.6f, 0.06f}, {14.0f, 16.5f, 12.0f});
    add("cs_boulder_02", {0.0f, 4.2f, -152.0f}, {0.04f, 0.0f, 0.0f}, {9.5f, 8.5f, 9.0f});

    constexpr unsigned cliff_wall_slots = 11;
    for (unsigned i = 0; i < cliff_wall_slots; ++i) {
      float const t = float(i) / float(cliff_wall_slots - 1u);
      float const z_pos = -30.0f - float(i) * 20.5f;
      float const half_span = 21.5f + std::sin(t * kPi * 0.85f) * 34.0f + t * 14.0f;
      float const wall_scale_h = 2.8f + t * 2.9f + float(i % 3u) * 0.45f;
      float const wall_scale_w = 1.9f + t * 1.4f;

      add("cs_cliff_02", {-half_span, -3.5f, z_pos},
          {(rnd() - 0.5f) * 0.10f, kPi * 0.5f + (rnd() - 0.5f) * 0.32f, -0.06f},
          {wall_scale_w, wall_scale_h, 1.85f + rnd() * 0.5f});
      add("cs_cliff_02", {-half_span - 18.0f, 14.0f + t * 14.0f, z_pos - 5.0f},
          {0.04f, kPi * 0.48f + (rnd() - 0.5f) * 0.35f, -0.04f},
          {wall_scale_w * 1.35f, wall_scale_h * 1.35f, 2.2f});
      add("cs_cliff_01", {-half_span + 4.5f, -1.5f, z_pos + 7.5f},
          {(rnd() - 0.5f) * 0.10f, kPi * 0.42f + rnd() * 0.35f, 0.0f},
          {2.2f + rnd() * 0.8f, 2.6f + rnd() * 1.1f, 2.0f + rnd() * 0.6f});

      add("cs_cliff_02", {half_span, -3.5f, z_pos - 3.0f},
          {(rnd() - 0.5f) * 0.10f, -kPi * 0.5f + (rnd() - 0.5f) * 0.32f, 0.06f},
          {wall_scale_w, wall_scale_h, 1.85f + rnd() * 0.5f});
      add("cs_cliff_02", {half_span + 18.0f, 14.0f + t * 15.0f, z_pos - 8.0f},
          {-0.04f, -kPi * 0.48f + (rnd() - 0.5f) * 0.35f, 0.04f},
          {wall_scale_w * 1.35f, wall_scale_h * 1.35f, 2.2f});
      add("cs_cliff_01", {half_span - 4.5f, -1.5f, z_pos + 5.5f},
          {(rnd() - 0.5f) * 0.10f, -kPi * 0.42f - rnd() * 0.35f, 0.0f},
          {2.2f + rnd() * 0.8f, 2.6f + rnd() * 1.1f, 2.0f + rnd() * 0.6f});

      add("cs_boulder_03", {-half_span + 9.5f, -1.2f, z_pos + 3.0f},
          {0.04f, rnd() * kPi * 2.0f, -0.05f},
          {2.8f + rnd() * 1.8f, 2.4f + rnd() * 1.6f, 2.6f + rnd() * 1.6f});
      add("cs_boulder_03", {half_span - 9.5f, -1.2f, z_pos - 4.0f},
          {-0.04f, rnd() * kPi * 2.0f, 0.05f},
          {2.8f + rnd() * 1.8f, 2.4f + rnd() * 1.6f, 2.6f + rnd() * 1.6f});
      add("cs_boulder_06", {-half_span + 12.5f, -0.6f, z_pos - 6.0f},
          {0.06f, rnd() * kPi * 2.0f, 0.04f},
          {4.5f + rnd() * 2.8f, 4.2f + rnd() * 2.8f, 4.5f + rnd() * 2.4f});
      add("cs_boulder_06", {half_span - 12.5f, -0.6f, z_pos + 6.0f},
          {-0.06f, rnd() * kPi * 2.0f, -0.04f},
          {4.5f + rnd() * 2.8f, 4.2f + rnd() * 2.8f, 4.5f + rnd() * 2.4f});
    }

    add("cs_cliff_01", {-42.0f, -2.5f, -88.0f}, {0.02f, kPi * 0.44f, -0.04f},
        {4.2f, 10.5f, 3.6f});
    add("cs_cliff_01", {43.0f, -2.5f, -90.0f}, {-0.02f, -kPi * 0.44f, 0.04f},
        {4.2f, 10.8f, 3.6f});

    const float far_mesas[][6] = {
        {-95.0f, -4.0f, -235.0f, 0.42f, 4.6f, 7.5f},  {-42.0f, -4.0f, -248.0f, 0.18f, 4.8f, 8.8f},
        {10.0f, -4.0f, -258.0f, -0.08f, 5.2f, 9.6f},  {64.0f, -4.0f, -245.0f, -0.25f, 4.8f, 8.2f},
        {112.0f, -4.0f, -230.0f, -0.45f, 4.4f, 7.2f},
    };
    for (auto const& m : far_mesas)
      add("cs_cliff_02", {m[0], m[1], m[2]}, {0.03f, m[3], 0.0f}, {m[4], m[5], 3.6f});

    for (int i = 0; i < 26; ++i) {
      float const zf = -24.0f - float(i) * 5.2f;
      float const x_off = (rnd() - 0.5f) * 14.0f;
      add("cs_boulder_02", {x_off, -0.72f, zf}, {0.02f, rnd() * kPi * 2.0f, -0.02f},
          {4.5f + rnd() * 3.5f, 1.12f, 4.5f + rnd() * 3.0f});
      if (i % 2 == 0) {
        add("cs_rocks_01", {-8.5f + (rnd() - 0.5f) * 6.0f, -0.08f, zf},
            {0.0f, rnd() * kPi * 2.0f, 0.0f}, {3.2f + rnd() * 2.0f, 3.6f, 3.2f + rnd() * 2.0f});
        add("cs_rocks_01", {8.5f + (rnd() - 0.5f) * 6.0f, -0.08f, zf - 2.0f},
            {0.0f, rnd() * kPi * 2.0f, 0.0f}, {3.2f + rnd() * 2.0f, 3.6f, 3.2f + rnd() * 2.0f});
        add("cs_boulder_05", {(rnd() - 0.5f) * 26.0f, -0.25f, zf},
            {0.08f, rnd() * kPi * 2.0f, -0.08f},
            {2.2f + rnd() * 1.8f, 1.8f + rnd() * 1.4f, 2.2f + rnd() * 1.8f});
      }
    }
  }
};

}
}
