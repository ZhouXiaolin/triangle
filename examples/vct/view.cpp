// Interactive view of the reference voxel cone tracing scene.
//
// Drag orbits the camera, the wheel zooms. S toggles the ray traced shadows,
// B toggles the glass refraction cone, G toggles the voxel indirect light, R
// toggles the voxel glossy reflection. Space toggles auto rotation. Escape
// quits. The volume is built once; only the shading changes per frame.

#include "vct_renderer.hpp"

#include <MiniFB.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int
main(int argc, char **argv) {
  std::string assets = argc > 1 && argv[1][0] ? argv[1] : "assets/vct";
  unsigned voxel_dim = argc > 2 ? unsigned(std::atoi(argv[2])) : 64u;

  vct::Renderer renderer(assets, 660, 660, voxel_dim);

  // A still view repeats the last frame, so the window stays responsive while
  // the camera rests.
  renderer.set_cache(true);

  int width = renderer.width();
  int height = renderer.height();

  mfb_window *window = mfb_open("Voxel cone tracing  (drag: orbit, wheel: zoom, "
                                "s: shadows, b: bounce, g: gi, r: glossy, "
                                "space: auto rotate, esc: quit)",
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
  bool g_was_down = false;
  bool r_was_down = false;
  unsigned frame = 0;
  int scale = 1;
  auto last_move = start;

  {
    vct::Renderer::Stats stats = renderer.stats();
    vct::Renderer::Info info = renderer.info();
    std::printf("load %.0f ms, volume %u^3, %zu voxels, build %.1f ms "
                "(voxelize %.1f, inject %.1f, mip %.1f)\n",
                stats.load_ms, info.voxel_dim, info.voxels, stats.build_ms,
                stats.voxelize_ms, stats.inject_ms, stats.mip_ms);
  }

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

    bool g_down = keys[MFB_KB_KEY_G] != 0;
    if (g_down && !g_was_down)
      renderer.set_gi(!renderer.gi());
    g_was_down = g_down;

    bool r_down = keys[MFB_KB_KEY_R] != 0;
    if (r_down && !r_was_down)
      renderer.set_glossy(!renderer.glossy());
    r_was_down = r_down;

    int mouse_x = mfb_get_mouse_x(window);
    int mouse_y = mfb_get_mouse_y(window);
    if (mfb_get_mouse_button_buffer(window)[MFB_MOUSE_LEFT]) {
      if (dragging)
        renderer.orbit(float(mouse_x - last_x), float(mouse_y - last_y));
      last_x = mouse_x;
      last_y = mouse_y;
      dragging = true;
      last_move = std::chrono::steady_clock::now();
    } else {
      dragging = false;
    }

    float scroll = mfb_get_mouse_scroll_y(window);
    if (scroll != 0.0f) {
      renderer.zoom(scroll);
      last_move = std::chrono::steady_clock::now();
    }

    auto const now = std::chrono::steady_clock::now();
    float dt = std::chrono::duration<float>(now - previous).count();
    if (dt > 0.1f)
      dt = 0.1f;
    previous = now;

    // A drag renders the cones on a smaller grid, so the camera follows the
    // mouse. The full frame returns a moment after the camera rests. The delay
    // keeps a short drag from paying the full trace.
    bool moving = dragging || renderer.auto_rotate();
    float idle = std::chrono::duration<float>(
      std::chrono::steady_clock::now() - last_move).count();
    int wanted = (moving || idle < 0.25f) ? 6 : 1;
    if (wanted != scale) {
      renderer.set_scale(wanted, 2);
      scale = wanted;
    }

    renderer.render(pixels, dt);

    if (frame % 10 == 0) {
      vct::Renderer::Info info = renderer.info();
      double seconds = std::chrono::duration<double>(now - start).count();
      double fps = seconds > 0.0 ? double(frame + 1) / seconds : 0.0;

      vct::Renderer::Stats st = renderer.stats();

      char title[256];
      std::snprintf(title, sizeof(title),
                    "VCT | %zu tris | %u^3 | %s %.1f ms | %.0f fps | "
                    "gi %s | glossy %s | bounce %s | ind 1/%d glo 1/2",
                    info.triangles, info.voxel_dim,
                    st.cached ? "cached" : "trace", st.frame_ms, fps,
                    renderer.gi() ? "on" : "off",
                    renderer.glossy() ? "on" : "off",
                    renderer.bounce() ? "on" : "off", scale);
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
