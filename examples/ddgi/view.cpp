#include "ddgi_renderer.hpp"
#include <MiniFB.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <vector>

int main(int argc, char** argv) {
  try {
    ddgi::Renderer renderer(argc > 1 ? argv[1] : "assets/vct", 660, 660,
                            argc > 2 ? unsigned(std::stoi(argv[2])) : 8,
                            argc > 3 ? unsigned(std::stoi(argv[3])) : 128);
    auto info = renderer.info();
    std::printf("DDGI: %zu triangles, %u/%u active probes, %u rays/probe\n",
                info.triangles, info.active_probes, info.probes, info.rays_per_probe);
    std::puts("Drag: orbit | Wheel: zoom | G: GI | S: shadows | B: reflection/refraction\n"
              "P: probes | T: temporal | L: bright/dim light | R: reset history | Space: rotate | Esc: quit");
    mfb_window* window = mfb_open("DDGI", unsigned(renderer.width()), unsigned(renderer.height()));
    if (!window)
      return 1;
    std::vector<unsigned char> buffer(std::size_t(renderer.width()) * renderer.height() * 4);
    bool previous_keys[512]{};
    int last_x = 0, last_y = 0;
    bool dragging = false;
    auto previous = std::chrono::steady_clock::now();
    for (;;) {
      auto keys = mfb_get_key_buffer(window);
      auto pressed = [&](int key) { return keys[key] && !previous_keys[key]; };
      if (keys[MFB_KB_KEY_ESCAPE])
        break;
      if (pressed(MFB_KB_KEY_G)) renderer.set_gi(!renderer.gi());
      if (pressed(MFB_KB_KEY_S)) renderer.set_shadows(!renderer.shadows());
      if (pressed(MFB_KB_KEY_B)) renderer.set_specular(!renderer.specular());
      if (pressed(MFB_KB_KEY_P)) renderer.set_show_probes(!renderer.show_probes());
      if (pressed(MFB_KB_KEY_T)) renderer.set_temporal(!renderer.temporal());
      if (pressed(MFB_KB_KEY_L)) renderer.set_light(renderer.light() > 0.5f ? 0.1f : 1.0f);
      if (pressed(MFB_KB_KEY_R)) renderer.reset_probes();
      if (pressed(MFB_KB_KEY_SPACE)) renderer.set_auto_rotate(!renderer.auto_rotate());
      for (int key : {MFB_KB_KEY_G, MFB_KB_KEY_S, MFB_KB_KEY_B, MFB_KB_KEY_P,
                     MFB_KB_KEY_T, MFB_KB_KEY_L, MFB_KB_KEY_R, MFB_KB_KEY_SPACE})
        previous_keys[key] = keys[key] != 0;
      int x = mfb_get_mouse_x(window), y = mfb_get_mouse_y(window);
      if (mfb_get_mouse_button_buffer(window)[MFB_MOUSE_LEFT]) {
        if (dragging) renderer.orbit(float(x - last_x), float(y - last_y));
        dragging = true;
      } else {
        dragging = false;
      }
      last_x = x; last_y = y;
      float scroll = mfb_get_mouse_scroll_y(window);
      if (scroll != 0.0f) renderer.zoom(scroll);
      auto now = std::chrono::steady_clock::now();
      float dt = std::min(std::chrono::duration<float>(now - previous).count(), 0.1f);
      previous = now;
      renderer.render(reinterpret_cast<unsigned char (*)[4]>(buffer.data()), dt);
      auto s = renderer.stats();
      char title[256];
      std::snprintf(title, sizeof(title),
        "DDGI | %u^3 probes x %u rays | frame %.0f ms (probes %.0f) | GI %s | temporal %s | light %.1f | update %u",
        info.probe_dim, info.rays_per_probe, s.frame_ms, s.probe_ms,
        renderer.gi() ? "on" : "off", renderer.temporal() ? "on" : "off",
        renderer.light(), renderer.info().updates);
      mfb_set_title(window, title);
      if (mfb_update(window, buffer.data()) != MFB_STATE_OK || !mfb_wait_sync(window))
        break;
    }
    mfb_close(window);
  } catch (std::exception const& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return 0;
}
