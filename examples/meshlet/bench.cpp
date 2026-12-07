#include "meshlet_renderer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

int
main(int argc, char **argv) {
  int frames = argc > 1 ? ::std::atoi(argv[1]) : 60;
  if (frames <= 0)
    frames = 1;

  meshlet::Renderer renderer(960, 720, 5);
  if (argc > 3)
    renderer.set_culling(static_cast<unsigned>(::std::atoi(argv[3])));
  if (argc > 4)
    renderer.set_mode(::std::atoi(argv[4]));
  int width = renderer.width();
  int height = renderer.height();

  meshlet::Renderer::Info info = renderer.info();
  ::std::printf("clusters: %zu per instance, %zu total\n", info.clusters_per_instance, info.clusters);
  ::std::printf("instances: %zu\n", info.instances);
  ::std::printf("triangles: %zu\n", info.triangles);
  ::std::printf("cluster vertices: %zu\n", info.vertices);

  ::std::vector<unsigned char> buffer(std::size_t(width) * height * 4);
  auto pixels = (unsigned char (*)[4])buffer.data();

  ::std::vector<double> times;
  times.reserve(std::size_t(frames));
  double visible_clusters = 0.0;
  double visible_triangles = 0.0;

  for (int i = 0; i < frames; ++i) {
    auto const t0 = ::std::chrono::high_resolution_clock::now();
    renderer.render(pixels, 1.0f / 60.0f);
    auto const t1 = ::std::chrono::high_resolution_clock::now();
    times.push_back(::std::chrono::duration<double, ::std::milli>(t1 - t0).count());

    meshlet::Renderer::Stats stats = renderer.stats();
    visible_clusters += double(stats.visible_clusters);
    visible_triangles += double(stats.visible_triangles);
  }

  char const *out = argc > 2 ? argv[2] : "frame_meshlet.ppm";
  if (FILE *f = ::std::fopen(out, "wb")) {
    ::std::fprintf(f, "P6\n%d %d\n255\n", width, height);
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x) {
        unsigned char const *p = &buffer[(::std::size_t(y) * width + x) * 4];
        // BGRA in memory: byte 0 is blue.
        unsigned char rgb[3] = { p[2], p[1], p[0] };
        ::std::fwrite(rgb, 1, 3, f);
      }
    ::std::fclose(f);
  }

  ::std::sort(times.begin(), times.end());
  double sum = 0.0;
  for (double t : times)
    sum += t;

  ::std::printf("visible: %.0f clusters, %.0f triangles\n",
                visible_clusters / frames, visible_triangles / frames);
  ::std::printf("render: avg %.2f ms, median %.2f ms, p10 %.2f ms, min %.2f ms, max %.2f ms (%d frames)\n",
                sum / times.size(), times[times.size() / 2], times[times.size() / 10],
                times.front(), times.back(), frames);
  return 0;
}
