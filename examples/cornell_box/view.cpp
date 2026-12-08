// Real-time view of the Cornell box.
//
// Drag orbits the camera, the wheel zooms, S toggles the shadows, B toggles
// the reflection and refraction rays, space toggles auto rotation, escape
// quits. The BVH and the geometry stay valid while the camera moves.

#include "cornell_renderer.hpp"

#include <MiniFB.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

int
main(int argc, char **argv) {
  std::string assets = argc > 1 && argv[1][0] ? argv[1] : "assets/cbox";

  cbox::Renderer renderer(assets);

  int width = renderer.width();
  int height = renderer.height();

  mfb_window *window = mfb_open("Cornell box  (drag: orbit, wheel: zoom, "
                                "s: shadows, b: bounce, space: auto rotate, esc: quit)",
                                (unsigned)width, (unsigned)height);
  if (!window)
    return 1;

  std::vector<unsigned char> buffer(std::size_t(width) * height * 4);
  auto pixels = (unsigned char (*)[4])buffer.data();

  auto const start = std::chrono::steady_clock::now();
  auto previous = start;
  int last_x = 0;
  int last_y = 0;
  bool dragging = false;
  bool space_was_down = false;
  bool s_was_down = false;
  bool b_was_down = false;
  unsigned frame = 0;

  for (;;) {
    const unsigned char *keys = mfb_get_key_buffer(window);
    if (keys[MFB_KB_KEY_ESCAPE])
      break;

    bool space_down = keys[MFB_KB_KEY_SPACE] != 0;
    if (space_down && !space_was_down)
      renderer.set_auto_rotate(!renderer.auto_rotate());
    space_was_down = space_down;

    bool s_down = keys[MFB_KB_KEY_S] != 0;
    if (s_down && !s_was_down)
      renderer.set_shadows(!renderer.shadows());
    s_was_down = s_down;

    bool b_down = keys[MFB_KB_KEY_B] != 0;
    if (b_down && !b_was_down)
      renderer.set_bounce(!renderer.bounce());
    b_was_down = b_down;

    int mouse_x = mfb_get_mouse_x(window);
    int mouse_y = mfb_get_mouse_y(window);
    if (mfb_get_mouse_button_buffer(window)[MFB_MOUSE_LEFT]) {
      if (dragging)
        renderer.orbit(float(mouse_x - last_x), float(mouse_y - last_y));
      last_x = mouse_x;
      last_y = mouse_y;
      dragging = true;
    } else {
      dragging = false;
    }

    float scroll = mfb_get_mouse_scroll_y(window);
    if (scroll != 0.0f)
      renderer.zoom(scroll);

    auto const now = std::chrono::steady_clock::now();
    float dt = std::chrono::duration<float>(now - previous).count();
    if (dt > 0.1f)
      dt = 0.1f;
    previous = now;

    renderer.render(pixels, dt);

    if (frame % 10 == 0) {
      cbox::Renderer::Info info = renderer.info();
      double seconds = std::chrono::duration<double>(now - start).count();
      double fps = seconds > 0.0 ? double(frame + 1) / seconds : 0.0;

      char title[256];
      std::snprintf(title, sizeof(title),
                    "Cornell box | %zu tris | %.1f ms | %.0f fps | "
                    "shadows %s | bounce %s",
                    info.triangles, renderer.stats().frame_ms, fps,
                    renderer.shadows() ? "on" : "off",
                    renderer.bounce() ? "on" : "off");
      mfb_set_title(window, title);
    }

    ++frame;

    if (mfb_update(window, buffer.data()) != MFB_STATE_OK)
      break;
    if (!mfb_wait_sync(window))
      break;
  }

  mfb_close(window);
  return 0;
}
