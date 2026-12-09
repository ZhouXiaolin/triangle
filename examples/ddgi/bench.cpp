// ddgi_bench [asset-dir] [frames] [output.ppm] [probe-dim] [rays]
//            [warmup] [gi] [specular] [shadows] [light] [show-probes] [temporal]
#include "ddgi_renderer.hpp"
#include <algorithm>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) {
  try {
    auto integer = [&](int i, int fallback) { return argc > i ? std::stoi(argv[i]) : fallback; };
    int frames = std::max(integer(2, 3), 1);
    char const* output = argc > 3 ? argv[3] : "frame_ddgi.ppm";
    ddgi::Renderer renderer(argc > 1 ? argv[1] : "assets/vct", 660, 660,
                            unsigned(integer(4, 8)), unsigned(integer(5, 128)));
    int warmup = std::max(integer(6, 16), 0);
    renderer.set_gi(integer(7, 1) != 0);
    renderer.set_specular(integer(8, 1) != 0);
    renderer.set_shadows(integer(9, 1) != 0);
    renderer.set_light(argc > 10 ? std::stof(argv[10]) : 1.0f);
    renderer.set_show_probes(integer(11, 0) != 0);
    renderer.set_temporal(integer(12, 1) != 0);
    std::printf("show probes: %s\n", renderer.show_probes() ? "on" : "off");
    auto info = renderer.info();
    auto init = renderer.stats();
    std::printf("triangles: %zu, probes: %u^3 (%u/%u active), rays/probe: %u\n",
                info.triangles, info.probe_dim, info.active_probes, info.probes, info.rays_per_probe);
    std::printf("load: %.1f ms, BVH and probe setup: %.1f ms\n", init.load_ms, init.build_ms);
    std::printf("box queries: %u empty probe domains, %u/%u glass-free shadow cells\n",
                info.empty_probes, info.glass_free_cells, info.shadow_cells);
    std::fflush(stdout);
    for (int i = 0; i < warmup; ++i)
      renderer.update_probes();
    std::vector<unsigned char> buffer(std::size_t(renderer.width()) * renderer.height() * 4);
    double average = 0.0;
    for (int i = 0; i < frames; ++i) {
      renderer.render(reinterpret_cast<unsigned char (*)[4]>(buffer.data()), 0.0f);
      average += renderer.stats().frame_ms;
    }
    FILE* file = std::fopen(output, "wb");
    if (!file)
      throw std::runtime_error(std::string("cannot write ") + output);
    std::vector<unsigned char> rgb(buffer.size() / 4 * 3);
    for (std::size_t i = 0; i < buffer.size() / 4; ++i) {
      rgb[i * 3] = buffer[i * 4 + 2];
      rgb[i * 3 + 1] = buffer[i * 4 + 1];
      rgb[i * 3 + 2] = buffer[i * 4];
    }
    bool ok = std::fprintf(file, "P6\n%d %d\n255\n", renderer.width(), renderer.height()) > 0;
    ok = std::fwrite(rgb.data(), 1, rgb.size(), file) == rgb.size() && ok;
    ok = std::fclose(file) == 0 && ok;
    if (!ok) throw std::runtime_error("failed to write image");
    auto s = renderer.stats();
    std::printf("render: %.2f ms/frame; last: probes %.1f, trace and shade %.1f ms\n"
                "updates: %u, wrote %s\n", average / frames, s.probe_ms,
                s.shade_ms, renderer.info().updates, output);
  } catch (std::exception const& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return 0;
}
