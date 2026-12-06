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
extern "C" void start_drag(float x);
extern "C" void drag(float x);

int main() {
  SetCurrentDirectoryA("F:\\triangle");
  mfb_window* window = mfb_open("Flight Helmet PBR  (drag: rotate, esc: quit)", (unsigned)width, (unsigned)height);
  if (!window) return 1;
  std::vector<unsigned char> buffer(width * height * 4);
  unsigned frame = 0;
  bool dirty = true;
  draw((unsigned char(*)[4])buffer.data(), "");
  if (mfb_update(window, buffer.data()) != MFB_STATE_OK) { mfb_close(window); return 1; }
  dirty = false;
  ++frame;
  for (;;) {
    if (mfb_update_events(window) != MFB_STATE_OK) break;
    const ::std::uint8_t* keys = mfb_get_key_buffer(window);
    if (keys[MFB_KB_KEY_ESCAPE]) break;
    const ::std::uint8_t* buttons = mfb_get_mouse_button_buffer(window);
    float mx = float(mfb_get_mouse_x(window));
    if (buttons[MFB_MOUSE_LEFT]) {
      drag(mx);
      dirty = true;
    } else {
      start_drag(mx);
    }
    if (dirty) {
      auto t0 = ::std::chrono::high_resolution_clock::now();
      draw((unsigned char(*)[4])buffer.data(), "");
      auto t1 = ::std::chrono::high_resolution_clock::now();
      char title[128];
      ::std::snprintf(title, sizeof(title), "Flight Helmet PBR | %.1f ms | frame %u | drag to rotate",
        ::std::chrono::duration<double, ::std::milli>(t1 - t0).count(), frame);
      mfb_set_title(window, title);
      if (mfb_update(window, buffer.data()) != MFB_STATE_OK) break;
      dirty = false;
      ++frame;
    }
    if (!mfb_wait_sync(window)) break;
  }
  mfb_close(window);
  return 0;
}
