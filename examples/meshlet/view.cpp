#include "meshlet_renderer.hpp"

#include <MiniFB.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

int
main(int argc, char **argv) {
  int grid = argc > 1 ? ::std::atoi(argv[1]) : 5;
  if (grid < 1)
    grid = 1;

  meshlet::Renderer renderer(960, 720, grid);
  int width = renderer.width();
  int height = renderer.height();

  mfb_window *window = mfb_open("Meshlet task/mesh pipeline  (drag: orbit, wheel: zoom, "
                                "m: cluster/triangle, 1-4: culling, space: auto rotate, esc: quit)",
                                (unsigned)width, (unsigned)height);
  if (!window)
    return 1;

  ::std::vector<unsigned char> buffer(std::size_t(width) * height * 4);
  auto pixels = (unsigned char (*)[4])buffer.data();

  auto const start = ::std::chrono::steady_clock::now();
  auto previous = start;
  int last_x = 0, last_y = 0;
  bool dragging = false;
  bool space_was_down = false;
  bool m_was_down = false;
  unsigned frame = 0;

  for (;;) {
    const unsigned char *keys = mfb_get_key_buffer(window);
    if (keys[MFB_KB_KEY_ESCAPE])
      break;

    bool space_down = keys[MFB_KB_KEY_SPACE] != 0;
    if (space_down && !space_was_down)
      renderer.set_auto_rotate(!renderer.auto_rotate());
    space_was_down = space_down;

    bool m_down = keys[MFB_KB_KEY_M] != 0;
    if (m_down && !m_was_down)
      renderer.set_mode(1 - renderer.mode());
    m_was_down = m_down;

    if (keys[MFB_KB_KEY_1]) renderer.set_culling(0);
    if (keys[MFB_KB_KEY_2]) renderer.set_culling(1);
    if (keys[MFB_KB_KEY_3]) renderer.set_culling(2);
    if (keys[MFB_KB_KEY_4]) renderer.set_culling(3);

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

    auto const now = ::std::chrono::steady_clock::now();
    float dt = ::std::chrono::duration<float>(now - previous).count();
    previous = now;

    renderer.render(pixels, dt);

    if (frame % 10 == 0) {
      meshlet::Renderer::Stats stats = renderer.stats();
      meshlet::Renderer::Info info = renderer.info();
      double seconds = ::std::chrono::duration<double>(now - start).count();
      double fps = seconds > 0.0 ? double(frame + 1) / seconds : 0.0;

      char title[256];
      ::std::snprintf(title, sizeof(title),
                      "Meshlet | %s | %zu/%zu clusters | %zu tris | %.1f ms | %.0f fps | culling %u",
                      renderer.mode() == 0 ? "cluster/1 workgroup" : "primitive/1 workgroup",
                      stats.visible_clusters, info.clusters,
                      stats.visible_triangles, stats.frame_ms, fps,
                      renderer.culling());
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
