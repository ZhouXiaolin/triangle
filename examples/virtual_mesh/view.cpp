#include "virtual_mesh_renderer.hpp"

#include <MiniFB.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

namespace {

char const* kDefaultAsset = "build/vm-baseline/basalt-small.vgm";

char const* mode_name(int mode) {
  switch (mode) {
    case 1: return "cluster-id";
    case 2: return "lod";
    case 3: return "normal";
    case 4: return "page-age";
    default: return "shaded";
  }
}

}

int
main(int argc, char **argv) {
  std::vector<std::string> assets;
  std::vector<std::string> textures;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--textures") {
      if (i + 3 >= argc) {
        ::std::fprintf(stderr, "error: --textures needs 3 paths\n");
        return 1;
      }
      textures = {argv[i + 1], argv[i + 2], argv[i + 3]};
      i += 3;
    } else {
      assets.emplace_back(arg);
    }
  }
  if (assets.empty())
    assets.emplace_back(kDefaultAsset);

  virtual_mesh::Renderer renderer(960, 720);
  int const width = renderer.width();
  int const height = renderer.height();

  try {
    for (std::string const& path : assets)
      renderer.asset(path);
  } catch (std::exception const& e) {
    ::std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }

  if (!textures.empty()) {
    try {
      for (std::size_t i = 0; i < assets.size(); ++i)
        renderer.set_material_textures(unsigned(i), textures[0], textures[1], textures[2]);
    } catch (std::exception const& e) {
      ::std::fprintf(stderr, "error: %s\n", e.what());
      return 1;
    }
  }

  float const identity[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  try {
    for (std::size_t i = 0; i < assets.size(); ++i)
      renderer.instance(unsigned(i), identity, virtual_mesh::Renderer::Material{});
  } catch (std::exception const& e) {
    ::std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }

  mfb_window *window = mfb_open("Virtual mesh  (drag: orbit, wheel: zoom, 1-5: diagnostics,"
                                " x: culling, h: hiz, r: reference, [: lod down, ]: lod up,"
                                " esc: quit)",
                                static_cast<unsigned>(width), static_cast<unsigned>(height));
  if (!window)
    return 1;

  ::std::vector<unsigned char> buffer(std::size_t(width) * height * 4);
  auto pixels = (unsigned char (*)[4])buffer.data();

  auto const start = ::std::chrono::steady_clock::now();
  auto previous = start;
  int last_x = 0, last_y = 0;
  bool dragging = false;
  bool x_was_down = false, h_was_down = false, r_was_down = false;
  bool lb_was_down = false, rb_was_down = false;
  unsigned frame = 0;

  for (;;) {
    unsigned char const* keys = mfb_get_key_buffer(window);
    if (keys[MFB_KB_KEY_ESCAPE])
      break;

    if (keys[MFB_KB_KEY_1]) renderer.set_mode(0);
    if (keys[MFB_KB_KEY_2]) renderer.set_mode(1);
    if (keys[MFB_KB_KEY_3]) renderer.set_mode(2);
    if (keys[MFB_KB_KEY_4]) renderer.set_mode(3);
    if (keys[MFB_KB_KEY_5]) renderer.set_mode(4);

    bool x_down = keys[MFB_KB_KEY_X] != 0;
    if (x_down && !x_was_down)
      renderer.set_culling(renderer.culling() == 0u ? 3u : 0u);
    x_was_down = x_down;

    bool h_down = keys[MFB_KB_KEY_H] != 0;
    if (h_down && !h_was_down)
      renderer.set_use_hiz(!renderer.use_hiz());
    h_was_down = h_down;

    bool r_down = keys[MFB_KB_KEY_R] != 0;
    if (r_down && !r_was_down) {
      try {
        renderer.set_reference(!renderer.reference());
      } catch (std::exception const& e) {
        ::std::fprintf(stderr, "error: %s\n", e.what());
      }
    }
    r_was_down = r_down;

    bool lb_down = keys[MFB_KB_KEY_LEFT_BRACKET] != 0;
    if (lb_down && !lb_was_down)
      renderer.set_lod_threshold(renderer.lod_threshold() - 2.0f);
    lb_was_down = lb_down;

    bool rb_down = keys[MFB_KB_KEY_RIGHT_BRACKET] != 0;
    if (rb_down && !rb_was_down)
      renderer.set_lod_threshold(renderer.lod_threshold() + 2.0f);
    rb_was_down = rb_down;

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

    try {
      renderer.render(pixels, dt);
    } catch (std::exception const& e) {
      ::std::fprintf(stderr, "error: %s\n", e.what());
      mfb_close(window);
      return 1;
    }

    if (frame % 10 == 0) {
      virtual_mesh::Renderer::Stats stats = renderer.stats();
      double seconds = ::std::chrono::duration<double>(now - start).count();
      double fps = seconds > 0.0 ? double(frame + 1) / seconds : 0.0;

      char title[320];
      ::std::snprintf(title, sizeof(title),
                      "Virtual mesh | %s | pages %zu/%zu | vis %zu fb %zu req %zu p2 %zu"
                      " | tris %zu | %.1f ms | lod %.0f | %.0f fps | cul %u hiz %d ref %d",
                      mode_name(renderer.mode()), stats.resident_pages, stats.max_slots,
                      stats.visible_clusters, stats.fallback_clusters,
                      stats.requested_groups, stats.phase2_visible,
                      stats.surviving_triangles, stats.total_ms, renderer.lod_threshold(),
                      fps,
                      renderer.culling(), renderer.use_hiz() ? 1 : 0,
                      renderer.reference() ? 1 : 0);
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