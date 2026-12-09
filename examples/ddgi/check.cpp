// Numeric checks need no assets. Pass assets/vct for the render checks.
#include "ddgi_renderer.hpp"
#include "probes.hpp"
#include <cstdio>
#include <exception>
#include <stdexcept>

namespace {
void require(bool condition, char const* message) {
  if (!condition) throw std::runtime_error(message);
}

double luminance(std::vector<unsigned char> const& image) {
  double sum = 0;
  for (std::size_t i = 0; i < image.size(); i += 4)
    sum += 0.2126 * image[i + 2] + 0.7152 * image[i + 1] + 0.0722 * image[i];
  return sum / double(image.size() / 4);
}
}

int main(int argc, char** argv) {
  try {
    using namespace ddgi;
    OctMap<6, vec3> constant;
    constant.texels.fill(vec3(2.0f, 3.0f, 4.0f));
    for (unsigned i = 0; i < 1024; ++i) {
      vec3 n = fibonacci_direction(i, 1024);
      require(::gl::length(oct_decode(oct_encode(n)) - n) < 1e-5f, "octahedral direction round trip");
      require(::gl::length(constant.sample(n) - vec3(2.0f, 3.0f, 4.0f)) < 1e-5f, "constant irradiance at folded edges");
    }
    // Constant incident radiance integrates to pi irradiance, not 2*pi.
    float integral = 0.0f;
    for (unsigned i = 0; i < 4096; ++i)
      integral += std::max(fibonacci_direction(i, 4096).y, 0.0f);
    require(std::fabs(integral * (4.0f * PI / 4096.0f) - PI) < 0.002f,
            "cosine integration has incorrect energy");
    require(visibility(vec2(0.5f, 0.25f), 0.2f) == 1.0f, "unoccluded point rejected");
    require(visibility(vec2(0.5f, 0.25f), 1.0f) < 1e-6f, "distance moments leak through wall");
    ProbeGrid grid;
    grid.dim = 2; grid.spacing = 1.84f;
    std::vector<Probe> probes(grid.count());
    for (auto& p : probes) {
      p.active = true;
      p.irradiance.texels.fill(vec3(PI));
      p.distance.texels.fill(vec2(4.0f, 16.0f));
    }
    vec3 normal(0.0f, 1.0f, 0.0f);
    require(::gl::length(grid.sample(probes.data(), vec3(0.0f), normal, normal) - vec3(PI)) < 1e-5f,
            "constant irradiance interpolation loses energy");
    for (auto& p : probes) p.distance.texels.fill(vec2(0.1f, 0.01f));
    require(::gl::length(grid.sample(probes.data(), vec3(0.0f), normal, normal)) < 1e-5f,
            "occluded probes contribute irradiance");
    for (auto& p : probes) p.active = false;
    require(::gl::length(grid.sample(probes.data(), vec3(0.0f), normal, normal)) == 0.0f,
            "inactive probes contribute irradiance");
    bool rejected = false;
    try { Renderer invalid("unused", 0, 64); } catch (std::invalid_argument const&) { rejected = true; }
    require(rejected, "invalid dimensions accepted");
    std::puts("PASS: octahedral sampling, constant field, visibility, inactive probes, input bounds");

    if (argc > 1) {
      Renderer renderer(argv[1], 96, 96, 6, 64);
      renderer.set_temporal(false);
      renderer.set_specular(false);
      std::vector<unsigned char> image(96 * 96 * 4);
      auto pixels = reinterpret_cast<unsigned char (*)[4]>(image.data());
      for (int i = 0; i < 20; ++i) renderer.update_probes();
      renderer.set_gi(false);
      renderer.render(pixels, 0.0f);
      double direct = luminance(image);
      renderer.set_gi(true);
      renderer.render(pixels, 0.0f);
      double indirect = luminance(image);
      require(indirect > direct + 2.0, "GI adds no visible diffuse light");
      // The reference glass head is cyan and continuous. A recursive ideal
      // mirror implementation passed the GI checks but left black speckles.
      renderer.set_specular(true);
      renderer.render(pixels, 0.0f);
      unsigned dark_pixels = 0, glass_pixels = 0;
      double red = 0.0, blue = 0.0;
      for (unsigned y = 60; y < 69; ++y) {
        for (unsigned x = 41; x < 57; ++x) {
          auto p = image.data() + (y * 96 + x) * 4;
          dark_pixels += std::max({p[0], p[1], p[2]}) < 32 ? 1u : 0u;
          red += p[2]; blue += p[0]; ++glass_pixels;
        }
      }
      require(dark_pixels < glass_pixels / 12, "reference glass contains black specular speckles");
      require(blue > red + glass_pixels * 10.0, "reference glass lost its cyan body colour");
      std::printf("PASS: reference glass %.1f%% dark pixels, blue-red %.1f\n",
                  100.0 * dark_pixels / glass_pixels, (blue - red) / glass_pixels);
      renderer.set_specular(false);
      renderer.set_light(0.0f);
      renderer.render(pixels, 0.0f);
      double residual = luminance(image);
      for (int i = 0; i < 100; ++i) renderer.update_probes();
      renderer.render(pixels, 0.0f);
      double dark = luminance(image);
      require(dark < residual * 0.7, "probe history does not respond to light changes");
      renderer.set_light(1.0f);
      renderer.reset_probes();
      renderer.render(pixels, 0.0f);
      auto first = image;
      require(renderer.info().updates == 1, "reset did not clear probe age");
      renderer.reset_probes();
      renderer.render(pixels, 0.0f);
      require(first == image, "reset and replay is not deterministic");
      renderer.set_gi(false);
      renderer.render(pixels, 0.0f);
      double shadowed = luminance(image);
      renderer.set_shadows(false);
      renderer.render(pixels, 0.0f);
      require(luminance(image) > shadowed + 1.0, "ray queried shadows have no effect");
      auto unshadowed = image;
      renderer.set_shadows(true);
      renderer.render(pixels, 0.0f);
      // These pixels see the ceiling above the lamp, the floor below the
      // translucent head, and the floor in the opaque rabbit shadow.
      unsigned ceiling = (19 * 96 + 48) * 4;
      unsigned floor = (84 * 96 + 52) * 4;
      unsigned rabbit = (77 * 96 + 70) * 4;
      require(unshadowed[ceiling] <= 1 && image[ceiling] <= 1,
              "one-sided lamp lights the ceiling above it");
      require(unshadowed[rabbit] > 64 && image[rabbit] < 16,
              "opaque rabbit fails to block the lamp");
      float transmission = float(image[floor]) / float(unshadowed[floor]);
      require(transmission > 0.84f && transmission < 0.92f,
              "glass entry and exit do not cast a translucent floor shadow");
      require(image[floor] > image[floor + 2] + 8,
              "glass floor shadow is missing its transmission tint");
      std::printf("PASS: one-sided lamp, opaque shadow, tinted glass shadow (blue ratio %.3f)\n", transmission);
      renderer.set_gi(false);
      renderer.set_specular(true);
      renderer.render(pixels, 0.0f);
      auto reference = image;
      renderer.set_temporal(true);
      for (unsigned i = 0; i < 8; ++i) renderer.render(pixels, 0.0f);
      unsigned max_error = 0;
      for (std::size_t i = 0; i < image.size(); ++i)
        max_error = std::max(max_error, unsigned(std::abs(int(image[i]) - int(reference[i]))));
      require(max_error <= 1, "temporal samples differ from full-sample reference");
      renderer.set_shadows(false);
      renderer.render(pixels, 0.0f);
      auto restarted = image;
      renderer.set_temporal(true);
      renderer.render(pixels, 0.0f);
      require(image == restarted, "shadow toggle retained stale pixel history");
      renderer.orbit(12.0f, -5.0f);
      renderer.zoom(0.2f);
      renderer.render(pixels, 0.0f);
      auto moved = image;
      renderer.set_temporal(false);
      renderer.render(pixels, 0.0f);
      require(image == moved, "camera motion retained stale pixel history");
      renderer.set_gi(true);
      renderer.set_specular(true);
      renderer.set_show_probes(true);
      renderer.orbit(15.0f, 10.0f);
      renderer.zoom(0.5f);
      renderer.render(pixels, 0.0f);
      for (std::size_t i = 3; i < image.size(); i += 4)
        require(image[i] == 255, "render left unwritten pixels");
      std::printf("PASS: GI %.2f -> %.2f; light-off history %.2f -> %.2f; deterministic reset\n",
                  direct, indirect, residual, dark);
      std::puts("PASS: ray queried shadows, specular paths, probe overlay, camera controls");
      std::puts("PASS: temporal strata match reference, history resets on setting changes");
    }
  } catch (std::exception const& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
  return 0;
}
