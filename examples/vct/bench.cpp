// Offline frame of the reference scene: a Cornell box with a dragon, a bunny
// and a glass monkey.
//
//   vct_bench [asset dir] [frames] [output.ppm] [voxel dim] [gi] [glossy]
//             [bounce] [shadows] [cache] [indirect scale] [glossy scale]

#include "vct_renderer.hpp"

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
  std::string assets = argc > 1 && argv[1][0] ? argv[1] : "assets/vct";
  int frames = argc > 2 ? std::atoi(argv[2]) : 4;
  char const *out = argc > 3 ? argv[3] : "frame_vct.ppm";
  unsigned voxel_dim = argc > 4 ? unsigned(std::atoi(argv[4])) : 64u;

  if (frames <= 0)
    frames = 1;

  vct::Renderer renderer(assets, 660, 660, voxel_dim);

  if (argc > 5)
    renderer.set_gi(std::atoi(argv[5]) != 0);
  if (argc > 6)
    renderer.set_glossy(std::atoi(argv[6]) != 0);
  if (argc > 7)
    renderer.set_bounce(std::atoi(argv[7]) != 0);
  if (argc > 8)
    renderer.set_shadows(std::atoi(argv[8]) != 0);
  if (argc > 9)
    renderer.set_cache(std::atoi(argv[9]) != 0);
  if (argc > 10)
    renderer.set_scale(std::atoi(argv[10]), argc > 11 ? std::atoi(argv[11]) : 1);

  vct::Renderer::Info info = renderer.info();
  vct::Renderer::Stats build = renderer.stats();
  std::printf("instances: %zu, triangles: %zu, volume: %u^3 (%zu voxels)\n",
              info.instances, info.triangles, info.voxel_dim, info.voxels);
  std::printf("load: %.0f ms\n", build.load_ms);
  std::printf("volume build: %.1f ms (voxelize %.1f, inject %.1f, mip %.1f)\n",
              build.build_ms, build.voxelize_ms, build.inject_ms, build.mip_ms);

  std::vector<unsigned char> buffer(
    std::size_t(renderer.width()) * renderer.height() * 4);
  auto pixels = (unsigned char (*)[4])buffer.data();

  double average = 0.0;

  for (int frame=0; frame<frames; ++frame) {
    renderer.render(pixels, 0.0f);
    average += renderer.stats().frame_ms;
  }

  write_ppm(out, buffer, renderer.width(), renderer.height());
  vct::Renderer::Stats s = renderer.stats();
  std::printf("render: %.2f ms per frame (raster %.1f, indirect %.1f, "
              "glossy %.1f, shade %.1f), wrote %s\n",
              average / frames, s.raster_ms, s.indirect_ms, s.glossy_ms,
              s.shade_ms, out);
  return 0;
}
