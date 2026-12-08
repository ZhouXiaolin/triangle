// Offline frame of the Cornell box.
//
//   cornell_bench [asset dir] [frames] [output.ppm]

#include "cornell_renderer.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

void
write_ppm(char const *path, std::vector<unsigned char> const &buffer,
          int width, int height) {
  FILE *file = std::fopen(path, "wb");
  if (!file)
    return;

  std::fprintf(file, "P6\n%d %d\n255\n", width, height);
  for (int y=0; y<height; ++y) {
    for (int x=0; x<width; ++x) {
      unsigned char const *p = &buffer[(std::size_t(y) * width + x) * 4];
      unsigned char rgb[3] = { p[2], p[1], p[0] };
      std::fwrite(rgb, 1, 3, file);
    }
  }
  std::fclose(file);
}

} // namespace

int
main(int argc, char **argv) {
  std::string assets = argc > 1 && argv[1][0] ? argv[1] : "assets/cbox";
  int frames = argc > 2 ? std::atoi(argv[2]) : 4;
  char const *out = argc > 3 ? argv[3] : "frame_cornell.ppm";

  if (frames <= 0)
    frames = 1;

  cbox::Renderer renderer(assets);
  cbox::Renderer::Info info = renderer.info();
  std::printf("instances: %zu, triangles: %zu\n", info.instances, info.triangles);

  std::vector<unsigned char> buffer(
    std::size_t(renderer.width()) * renderer.height() * 4);
  auto pixels = (unsigned char (*)[4])buffer.data();

  double average = 0.0;
  for (int frame=0; frame<frames; ++frame) {
    renderer.render(pixels, 0.0f);
    average += renderer.stats().frame_ms;
  }

  write_ppm(out, buffer, renderer.width(), renderer.height());
  std::printf("render: %.2f ms per frame, wrote %s\n", average / frames, out);
  return 0;
}
