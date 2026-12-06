#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <windows.h>
extern "C" {
extern const size_t width;
extern const size_t height;
}
extern "C" void draw(unsigned char buffer[][4], const char *model);

int main(int argc, char** argv) {
  SetCurrentDirectoryA("F:\\triangle");
  const char* model = argc > 1 ? argv[1] : "";
  int frames = argc > 2 ? atoi(argv[2]) : 60;
  std::vector<unsigned char> buffer(width*height*4);
  std::vector<double> times;
  for (int i=0;i<frames;++i) {
    auto t0 = std::chrono::high_resolution_clock::now();
    draw((unsigned char(*)[4])buffer.data(), model);
    auto t1 = std::chrono::high_resolution_clock::now();
    times.push_back(std::chrono::duration<double,std::milli>(t1-t0).count());
  }
  // Save last frame as PNG via PPM
  FILE* f = fopen("F:/triangle/build_win/frame.ppm", "wb");
  fprintf(f, "P6\n%zu %zu\n255\n", width, height);
  for (size_t y=0; y<height; ++y)
    for (size_t x=0;x<width;++x) {
      unsigned char* p = &buffer[(y*width+x)*4];
      // buffer is 0x00RRGGBB little-endian: byte 0 is blue.
      unsigned char rgb[3] = {p[2], p[1], p[0]};
      fwrite(rgb, 1, 3, f);
    }
  fclose(f);
  ::std::sort(times.begin(), times.end());
  double sum=0; for(double t:times) sum+=t;
  printf("draw: avg %.2f ms, median %.2f ms, p10 %.2f ms, min %.2f ms, max %.2f ms (%d frames)\n",
    sum/times.size(), times[times.size()/2], times[times.size()/10],
    times.front(), times.back(), frames);
  return 0;
}
