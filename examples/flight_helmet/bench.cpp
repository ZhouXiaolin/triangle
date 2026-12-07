#include "helmet_renderer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int
main(int argc, char **argv) {
  std::string assets = argc > 1 && argv[1][0] ? argv[1] : "assets/flight_helmet";
  int frames = argc > 2 ? std::atoi(argv[2]) : 60;
  if (frames <= 0)
    frames = 1;

  helmet::Renderer renderer(assets);
  int width = renderer.width();
  int height = renderer.height();

  std::vector<unsigned char> buffer(std::size_t(width) * height * 4);
  auto pixels = (unsigned char (*)[4])buffer.data();

  std::vector<double> times;
  times.reserve(std::size_t(frames));

  for (int i=0; i<frames; ++i) {
    auto t0 = std::chrono::high_resolution_clock::now();
    renderer.render(pixels);
    auto t1 = std::chrono::high_resolution_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }

  char const *out = argc > 3 ? argv[3] : "frame.ppm";
  if (FILE *f = std::fopen(out, "wb")) {
    std::fprintf(f, "P6\n%d %d\n255\n", width, height);
    for (int y=0; y<height; ++y)
      for (int x=0; x<width; ++x) {
        unsigned char const *p = &buffer[(std::size_t(y) * width + x) * 4];
        // BGRA in memory: byte 0 is blue.
        unsigned char rgb[3] = {p[2], p[1], p[0]};
        std::fwrite(rgb, 1, 3, f);
      }
    std::fclose(f);
  }

  std::sort(times.begin(), times.end());
  double sum = 0;
  for (double t : times)
    sum += t;

  std::printf("render: avg %.2f ms, median %.2f ms, p10 %.2f ms, min %.2f ms, max %.2f ms (%d frames)\n",
              sum / times.size(), times[times.size()/2], times[times.size()/10],
              times.front(), times.back(), frames);
  return 0;
}
