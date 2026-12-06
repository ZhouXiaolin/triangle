#include <MiniFB.h>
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

int main() {
  SetCurrentDirectoryA("F:\\triangle");
  mfb_window* window = mfb_open("Flight Helmet PBR  (esc: quit)", (unsigned)width, (unsigned)height);
  if (!window) return 1;
  std::vector<unsigned char> buffer(width * height * 4);
  auto start = ::std::chrono::steady_clock::now();
  unsigned frame = 0;
  for (;;) {
    const ::std::uint8_t* keys = mfb_get_key_buffer(window);
    if (keys[MFB_KB_KEY_ESCAPE]) break;
    auto t0 = ::std::chrono::high_resolution_clock::now();
    draw((unsigned char(*)[4])buffer.data(), "");
    auto t1 = ::std::chrono::high_resolution_clock::now();
    if (frame % 10 == 0) {
      char title[128];
      ::std::snprintf(title, sizeof(title), "Flight Helmet PBR | %.1f ms | frame %u",
        ::std::chrono::duration<double, ::std::milli>(t1 - t0).count(), frame);
      mfb_set_title(window, title);
    }
    if (mfb_update(window, buffer.data()) != MFB_STATE_OK) break;
    if (!mfb_wait_sync(window)) break;
    ++frame;
  }
  mfb_close(window);
  (void)start;
  return 0;
}
