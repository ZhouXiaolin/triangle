#include "helmet_renderer.hpp"

#include <MiniFB.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

int
main(int argc, char **argv) {
  std::string assets = argc > 1 ? argv[1] : "assets/flight_helmet";

  helmet::Renderer renderer(assets);
  int width = renderer.width();
  int height = renderer.height();

  mfb_window *window = mfb_open("Flight Helmet PBR  (drag: rotate, esc: quit)",
                                (unsigned)width, (unsigned)height);
  if (!window)
    return 1;

  std::vector<unsigned char> buffer(std::size_t(width) * height * 4);
  auto pixels = (unsigned char (*)[4])buffer.data();

  unsigned frame = 0;

  renderer.render(pixels);
  if (mfb_update(window, buffer.data()) != MFB_STATE_OK) {
    mfb_close(window);
    return 1;
  }
  ++frame;

  for (;;) {
    if (mfb_update_events(window) != MFB_STATE_OK)
      break;

    const unsigned char *keys = mfb_get_key_buffer(window);
    if (keys[MFB_KB_KEY_ESCAPE])
      break;

    const unsigned char *buttons = mfb_get_mouse_button_buffer(window);
    float mx = float(mfb_get_mouse_x(window));
    bool dirty = false;

    if (buttons[MFB_MOUSE_LEFT]) {
      renderer.drag(mx);
      dirty = true;
    } else {
      renderer.start_drag(mx);
    }

    if (dirty) {
      auto t0 = std::chrono::high_resolution_clock::now();
      renderer.render(pixels);
      auto t1 = std::chrono::high_resolution_clock::now();

      char title[128];
      std::snprintf(title, sizeof(title),
                    "Flight Helmet PBR | %.1f ms | frame %u | drag to rotate",
                    std::chrono::duration<double, std::milli>(t1 - t0).count(),
                    frame);
      mfb_set_title(window, title);

      if (mfb_update(window, buffer.data()) != MFB_STATE_OK)
        break;
      ++frame;
    }

    if (!mfb_wait_sync(window))
      break;
  }

  mfb_close(window);
  return 0;
}
