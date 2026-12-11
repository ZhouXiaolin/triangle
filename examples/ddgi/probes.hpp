#pragma once

// Directional irradiance and distance moments, following Ray-Traced
// Irradiance Fields (JCGT 2019): https://jcgt.org/published/0008/02/01/
// Each octahedral map wraps its bilinear taps across the folded edges.

#include <softgl/math.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace ddgi {

constexpr float PI = 3.14159265359f;
constexpr unsigned IRRADIANCE_RES = 6;
constexpr unsigned DISTANCE_RES = 12;
constexpr float MAX_DISTANCE = 4.0f;
using ::gl::vec2;
using ::gl::vec3;

inline float sign(float x) { return x < 0.0f ? -1.0f : 1.0f; }

inline vec2 oct_encode(vec3 n) {
  n = n / (std::fabs(n.x) + std::fabs(n.y) + std::fabs(n.z));
  if (n.z < 0.0f)
    return vec2((1.0f - std::fabs(n.y)) * sign(n.x),
                (1.0f - std::fabs(n.x)) * sign(n.y));
  return vec2(n.x, n.y);
}

inline vec3 oct_decode(vec2 uv) {
  vec3 n(uv.x, uv.y, 1.0f - std::fabs(uv.x) - std::fabs(uv.y));
  float t = std::max(-n.z, 0.0f);
  n.x -= sign(n.x) * t;
  n.y -= sign(n.y) * t;
  return ::gl::normalize(n);
}

template<unsigned N, typename V>
struct OctMap {
  std::array<V, N * N> texels{};

  struct Filter {
    int x, y;
    float fx, fy;
  };

  static Filter filter(vec3 direction) {
    vec2 uv = (oct_encode(direction) * 0.5f + 0.5f) * float(N) - 0.5f;
    int x = int(std::floor(uv.x)), y = int(std::floor(uv.y));
    return {x, y, uv.x - float(x), uv.y - float(y)};
  }

  static vec3 direction(unsigned i) {
    return oct_decode(vec2(2.0f * (float(i % N) + 0.5f) / N - 1.0f,
                            2.0f * (float(i / N) + 0.5f) / N - 1.0f));
  }

  V tap(int x, int y) const {
    if (x < 0 || x >= int(N)) {
      x = std::clamp(x, 0, int(N) - 1);
      y = int(N) - 1 - y;
    }
    if (y < 0 || y >= int(N)) {
      y = std::clamp(y, 0, int(N) - 1);
      x = int(N) - 1 - x;
    }
    return texels[unsigned(y) * N + unsigned(x)];
  }

  V sample(vec3 direction) const {
    return sample(filter(direction));
  }

  V sample(Filter f) const {
    auto [x, y, fx, fy] = f;
    return (tap(x, y) * (1.0f - fx) + tap(x + 1, y) * fx) * (1.0f - fy)
         + (tap(x, y + 1) * (1.0f - fx) + tap(x + 1, y + 1) * fx) * fy;
  }
};

struct Probe {
  OctMap<IRRADIANCE_RES, vec3> irradiance;
  OctMap<DISTANCE_RES, vec2> distance;
  bool active = false;
};

inline float visibility(vec2 moments, float distance) {
  if (distance <= moments.x)
    return 1.0f;
  float variance = std::max(moments.y - moments.x * moments.x, 0.00002f);
  float delta = distance - moments.x;
  float p = variance / (variance + delta * delta);
  return p * p * p;
}

struct ProbeGrid {
  unsigned dim = 8;
  float spacing = 1.84f / 7.0f;
  vec3 lo = vec3(-0.92f);

  unsigned count() const { return dim * dim * dim; }
  vec3 position(unsigned i) const {
    return lo + vec3(float(i % dim), float((i / dim) % dim),
                      float(i / (dim * dim))) * spacing;
  }

  vec3 sample(Probe const* probes, vec3 p, vec3 n, vec3 view) const {
    // Bias only the visibility query. The normal selects the irradiance lobe.
    vec3 biased = p + (n * 0.18f + view * 0.06f) * spacing;
    vec3 grid = (biased - lo) / spacing;
    int base[3];
    float alpha[3];
    for (int a = 0; a < 3; ++a) {
      float g = std::clamp(grid.comp(a), 0.0f, float(dim - 1));
      base[a] = std::min(int(g), int(dim) - 2);
      alpha[a] = g - float(base[a]);
    }
    vec3 sum(0.0f);
    float total = 0.0f;
    auto irradiance_filter = OctMap<IRRADIANCE_RES, vec3>::filter(n);
    for (unsigned corner = 0; corner < 8; ++corner) {
      unsigned x = corner & 1, y = (corner >> 1) & 1, z = corner >> 2;
      unsigned i = ((unsigned(base[2]) + z) * dim + unsigned(base[1]) + y)
                 * dim + unsigned(base[0]) + x;
      if (!probes[i].active)
        continue;
      // The same position as position(i), without the modulo and division
      // chain. base[a] plus the corner bit is the voxel index component.
      vec3 probe_position =
        lo + vec3(float(base[0] + x), float(base[1] + y),
                  float(base[2] + z)) * spacing;
      vec3 to_probe = probe_position - p;
      float d = ::gl::length(to_probe);
      float facing = d > 1e-6f ? ::gl::dot(to_probe / d, n) : 1.0f;
      float wrap = (facing + 1.0f) * 0.5f;
      float weight = wrap * wrap + 0.05f;
      vec3 from_probe = biased - probe_position;
      float distance = ::gl::length(from_probe);
      if (distance > 1e-6f)
        weight *= visibility(probes[i].distance.sample(from_probe), distance);
      // Crush small visibility weights before normalization to reject leaks.
      if (weight < 0.2f)
        weight *= weight * weight / 0.04f;
      weight *= (x ? alpha[0] : 1.0f - alpha[0])
              * (y ? alpha[1] : 1.0f - alpha[1])
              * (z ? alpha[2] : 1.0f - alpha[2]);
      sum += probes[i].irradiance.sample(irradiance_filter) * weight;
      total += weight;
    }
    return total > 1e-5f ? sum / total : vec3(0.0f);
  }
};

inline vec3 fibonacci_direction(unsigned i, unsigned count) {
  float z = 1.0f - 2.0f * (float(i) + 0.5f) / float(count);
  float radius = std::sqrt(std::max(1.0f - z * z, 0.0f));
  float phi = 2.39996322973f * float(i);
  return vec3(radius * std::cos(phi), radius * std::sin(phi), z);
}

} // namespace ddgi
