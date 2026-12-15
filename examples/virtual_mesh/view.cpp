#include "virtual_mesh_renderer.hpp"

#include "canyon_scene.hpp"

#include <MiniFB.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <string>
#include <vector>

namespace {

char const* kDefaultAsset = "build/vm-baseline/basalt-small.vgm";

namespace canyon = virtual_mesh::canyon;

struct CanyonBookmark {
  char const* id;
  float eye[3];
  float target[3];
  float fov;
};

constexpr CanyonBookmark kCanyonBookmarks[] = {
    {"sanctum", {1.4f, 3.6f, 14.0f}, {0.0f, 5.0f, -5.0f}, 47.0f},
    {"statue_closeup", {2.5f, 7.6f, 1.7f}, {-0.15f, 7.0f, -4.5f}, 38.0f},
    {"canyon_gate", {-0.5f, 4.7f, -15.6f}, {0.0f, 10.5f, -88.0f}, 52.0f},
    {"sentinel_colonnade", {5.5f, 6.2f, -52.0f}, {-8.0f, 10.5f, -138.0f}, 50.0f},
    {"cliff_sanctuary", {11.5f, 19.5f, -130.0f}, {0.0f, 21.0f, -168.0f}, 44.0f},
    {"valley_aerial", {13.5f, 22.0f, -32.0f}, {-1.0f, 12.0f, -156.0f}, 48.0f},
};

float canyon_trs[16];

void build_canyon_trs(float const pos[3], float const rot[3], float const scale[3]) {
  float const cx = ::std::cos(rot[0]), sx = ::std::sin(rot[0]);
  float const cy = ::std::cos(rot[1]), sy = ::std::sin(rot[1]);
  float const cz = ::std::cos(rot[2]), sz = ::std::sin(rot[2]);
  float const m00 = (cy * cz + sy * sx * sz) * scale[0];
  float const m10 = cx * sz * scale[0];
  float const m20 = (-sy * cz + cy * sx * sz) * scale[0];
  float const m01 = (-cy * sz + sy * sx * cz) * scale[1];
  float const m11 = cx * cz * scale[1];
  float const m21 = (sy * sz + cy * sx * cz) * scale[1];
  float const m02 = sy * cx * scale[2];
  float const m12 = -sx * scale[2];
  float const m22 = cy * cx * scale[2];
  canyon_trs[0] = m00; canyon_trs[1] = m10; canyon_trs[2] = m20; canyon_trs[3] = 0.0f;
  canyon_trs[4] = m01; canyon_trs[5] = m11; canyon_trs[6] = m21; canyon_trs[7] = 0.0f;
  canyon_trs[8] = m02; canyon_trs[9] = m12; canyon_trs[10] = m22; canyon_trs[11] = 0.0f;
  canyon_trs[12] = pos[0]; canyon_trs[13] = pos[1]; canyon_trs[14] = pos[2];
  canyon_trs[15] = 1.0f;
}

char const* mode_name(int mode) {
  switch (mode) {
    case 1: return "cluster-id";
    default: return "shaded";
  }
}

}

int
main(int argc, char **argv) {
  bool scene_canyon = false;
  std::string asset_dir;
  float lod_px = -1.0f;
  int canyon_bookmark = 0;
  bool no_hiz = false;
  bool no_shadow = false;
  bool no_stream = false;
  int shot_mode = -1;
  int shot_frames = 0;
  std::string shot_path;
  bool headless = false;
  std::vector<std::string> assets;
  std::vector<std::string> textures;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--scene") {
      if (i + 1 >= argc) {
        ::std::fprintf(stderr, "error: --scene needs a name\n");
        return 1;
      }
      std::string name = argv[++i];
      if (name == "canyon")
        scene_canyon = true;
      else {
        ::std::fprintf(stderr, "error: unknown scene '%s'\n", name.c_str());
        return 1;
      }
    } else if (arg == "--asset-dir") {
      if (i + 1 >= argc) {
        ::std::fprintf(stderr, "error: --asset-dir needs a path\n");
        return 1;
      }
      asset_dir = argv[++i];
    } else if (arg == "--lod-px") {
      if (i + 1 >= argc) {
        ::std::fprintf(stderr, "error: --lod-px needs a number\n");
        return 1;
      }
      lod_px = ::std::atof(argv[++i]);
    } else if (arg == "--no-hiz") {
      no_hiz = true;
    } else if (arg == "--no-shadow") {
      no_shadow = true;
    } else if (arg == "--no-stream") {
      no_stream = true;
    } else if (arg == "--shot") {
      if (i + 1 >= argc) {
        ::std::fprintf(stderr, "error: --shot needs a path or frame count\n");
        return 1;
      }
      std::string const value = argv[++i];
      char* end = nullptr;
      long const mode = ::std::strtol(value.c_str(), &end, 10);
      if (!value.empty() && *end == '\0' && mode >= 0)
        shot_mode = int(mode);
      else
        shot_path = value;
    } else if (arg == "--shot-frames") {
      if (i + 1 >= argc) {
        ::std::fprintf(stderr, "error: --shot-frames needs a number\n");
        return 1;
      }
      std::string const text = argv[++i];
      char* end = nullptr;
      long const value = ::std::strtol(text.c_str(), &end, 10);
      if (text.empty() || *end != '\0' || value < 0 || value > 1000000) {
        ::std::fprintf(stderr, "error: --shot-frames needs a valid number\n");
        return 1;
      }
      shot_frames = int(value);
    } else if (arg == "--headless") {
      headless = true;
    } else if (arg == "--bookmark") {
      if (i + 1 >= argc) {
        ::std::fprintf(stderr, "error: --bookmark needs an index\n");
        return 1;
      }
      canyon_bookmark = ::std::atoi(argv[++i]);
      if (canyon_bookmark < 0 || canyon_bookmark >= 6) {
        ::std::fprintf(stderr, "error: bookmark index out of range 0-5\n");
        return 1;
      }
    } else if (arg == "--textures") {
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
  if (!scene_canyon && assets.empty())
    assets.emplace_back(kDefaultAsset);

  virtual_mesh::Renderer renderer(960, 720);
  int const width = renderer.width();
  int const height = renderer.height();
  auto apply_bookmark = [&](int b) {
    auto const& bm = kCanyonBookmarks[b];
    renderer.set_camera_eye_target(bm.eye, bm.target, bm.fov);
    float const atten =
        1.0f - ::std::max(0.0f, ::std::min(1.0f, (-bm.eye[2] - 18.0f) / 36.0f)) * 0.65f;
    renderer.set_vol_attenuation(atten);
    float const shadow_z =
        ::std::max(-140.0f, ::std::min(-68.0f, bm.target[2] * 0.55f + bm.eye[2] * 0.45f));
    float const shadow_x =
        ::std::max(-40.0f, ::std::min(40.0f, (bm.target[0] * 0.45f + bm.eye[0] * 0.55f) * 0.5f));
    float const center[3] = {shadow_x, 10.0f, shadow_z};
    renderer.set_shadow_focus(center, 120.0f, 420.0f);
  };

  if (scene_canyon) {
    if (asset_dir.empty()) {
      ::std::fprintf(stderr, "error: --scene canyon needs --asset-dir PATH\n");
      return 1;
    }
    try {
      canyon::Builder builder;
      builder.build();
      std::vector<unsigned> asset_indices;
      asset_indices.reserve(canyon::kAssets.size());
      std::size_t total_budget_bytes = 0;
      for (auto const& spec : canyon::kAssets)
        total_budget_bytes += std::size_t(spec.pool_budget_mb) * 1024u * 1024u;
      renderer.set_pool_budget_bytes(total_budget_bytes);
      for (auto const& spec : canyon::kAssets) {
        std::string vgm_path = asset_dir + "/" + spec.file + ".vgm";
        if (!::std::filesystem::exists(vgm_path)) {
#ifdef VGM_DERIVED_ASSET_DIR
          std::string const derived =
              std::string(VGM_DERIVED_ASSET_DIR) + "/" + spec.file + ".vgm";
          if (::std::filesystem::exists(derived))
            vgm_path = derived;
#endif
        }
        unsigned index = renderer.asset(vgm_path);
        asset_indices.push_back(index);
        std::string diff = asset_dir + "/" + spec.diff;
        std::string nor = asset_dir + "/" + spec.nor;
        std::string arm = asset_dir + "/" + spec.arm;
        renderer.set_material_textures(index, diff, nor, arm, spec.tri_scale);
      }
      renderer.set_floor_textures(asset_dir + "/cs_sandstone_diff.jpg",
                                  asset_dir + "/cs_sandstone_nor.jpg");
      for (auto const& inst : builder.instances) {
        build_canyon_trs(inst.pos.data(), inst.rot.data(), inst.scale.data());
        virtual_mesh::Renderer::Material mat;
        mat.tint[0] = canyon::kAssets[inst.asset_index].albedo_tint[0];
        mat.tint[1] = canyon::kAssets[inst.asset_index].albedo_tint[1];
        mat.tint[2] = canyon::kAssets[inst.asset_index].albedo_tint[2];
        mat.roughness_scale = canyon::kAssets[inst.asset_index].roughness_scale;
        mat.max_scale = 0.0f;
        mat.uniform_scale = 0.0f;
        renderer.instance(asset_indices[inst.asset_index], canyon_trs, mat);
      }
      int bookmark_idx = canyon_bookmark;
      apply_bookmark(bookmark_idx);
      renderer.set_sun_dir(canyon::kSunDir.data());
      renderer.set_floor_y(canyon::kFloorY);
      renderer.set_fog_start(44.0f);
      renderer.set_vol_strength(0.015f);
      renderer.set_vol_max_ray_dist(62.0f);
      float const beam[3] = {1.55f, 0.86f, 0.36f};
      renderer.set_beam_color(beam);
    } catch (std::exception const& e) {
      ::std::fprintf(stderr, "error: %s\n", e.what());
      return 1;
    }
  } else {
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
  }

  if (lod_px >= 0.0f)
    renderer.set_lod_threshold(lod_px);
  if (no_hiz)
    renderer.set_use_hiz(false);
  if (no_shadow)
    renderer.set_shadow_enabled(false);
  if (no_stream)
    renderer.set_page_budget(0);

  ::std::vector<unsigned char> buffer(std::size_t(width) * height * 4);
  auto pixels = (unsigned char (*)[4])buffer.data();
  ::std::fill(buffer.begin(), buffer.end(), 0x10);

  auto write_ppm = [](char const* path, unsigned char const* data, int w, int h) -> bool {
    FILE* const f = ::std::fopen(path, "wb");
    if (!f)
      return false;
    ::std::fprintf(f, "P6\n%d %d\n255\n", w, h);
    for (std::size_t i = 0; i < std::size_t(w) * h; ++i) {
      unsigned char rgb[3] = {data[i * 4 + 2], data[i * 4 + 1], data[i * 4 + 0]};
      ::std::fwrite(rgb, 1, 3, f);
    }
    ::std::fclose(f);
    return true;
  };
  if (shot_mode >= 0 || shot_frames > 0 || !shot_path.empty() || headless) {
    int const frames = shot_mode >= 0 ? shot_mode + 1 : (shot_frames > 0 ? shot_frames : 1);
    try {
      for (int s = 0; s < frames; ++s) {
        renderer.render(pixels, 0.0f);
        auto const current = renderer.stats();
        if (current.visibility_retries || current.overflow_triangles || current.shadow_overflow_triangles)
          ::std::fprintf(stderr, "frame %d retries %u ovf %zu sovf %zu\n", s,
                         current.visibility_retries, current.overflow_triangles,
                         current.shadow_overflow_triangles);
      }
    } catch (std::exception const& e) {
      ::std::fprintf(stderr, "error: %s\n", e.what());
      return 1;
    }
    virtual_mesh::Renderer::Stats stats = renderer.stats();
    ::std::fprintf(stderr,
                   "final resident %zu req %zu vis %zu fb %zu tris %zu p2 %zu ovf %zu sovf %zu ms %.0f\n",
                   stats.resident_pages, stats.requested_pages, stats.visible_clusters,
                   stats.fallback_clusters, stats.surviving_triangles,
                   stats.phase2_visible, stats.overflow_triangles,
                   stats.shadow_overflow_triangles, stats.total_ms);
    if (shot_mode >= 0) {
      char path[128];
      ::std::snprintf(path, sizeof(path), "/tmp/triangle-shot-%d.ppm", shot_mode);
      if (!write_ppm(path, buffer.data(), width, height)) {
        ::std::fprintf(stderr, "error: cannot write %s\n", path);
        return 1;
      }
      ::std::fprintf(stderr, "shot %d written\n", shot_mode);
    }
    if (!shot_path.empty() &&
        !write_ppm(shot_path.c_str(), buffer.data(), width, height)) {
      ::std::fprintf(stderr, "error: cannot write %s\n", shot_path.c_str());
      return 1;
    }
    return 0;
  }

  mfb_window* const window = mfb_open("Virtual mesh  (drag: orbit, wheel: zoom, 1-2: diagnostics,"
                                      " x: culling, h: hiz, [: lod down, ]: lod up,"
                                      " F1-F6: bookmarks, esc: quit)",
                                      static_cast<unsigned>(width), static_cast<unsigned>(height));
  if (!window)
    return 1;

  auto const start = ::std::chrono::steady_clock::now();
  auto previous = start;
  int last_x = 0, last_y = 0;
  bool dragging = false;
  bool x_was_down = false, h_was_down = false;
  bool lb_was_down = false, rb_was_down = false;
  unsigned frame = 0;

  for (;;) {
    unsigned char const* keys = mfb_get_key_buffer(window);
    if (keys[MFB_KB_KEY_ESCAPE])
      break;

    if (keys[MFB_KB_KEY_1]) renderer.set_mode(0);
    if (keys[MFB_KB_KEY_2]) renderer.set_mode(1);

    bool x_down = keys[MFB_KB_KEY_X] != 0;
    if (x_down && !x_was_down)
      renderer.set_culling(renderer.culling() == 0u ? 3u : 0u);
    x_was_down = x_down;

    bool h_down = keys[MFB_KB_KEY_H] != 0;
    if (h_down && !h_was_down)
      renderer.set_use_hiz(!renderer.use_hiz());
    h_was_down = h_down;


    bool lb_down = keys[MFB_KB_KEY_LEFT_BRACKET] != 0;
    if (lb_down && !lb_was_down)
      renderer.set_lod_threshold(renderer.lod_threshold() - 2.0f);
    lb_was_down = lb_down;

    bool rb_down = keys[MFB_KB_KEY_RIGHT_BRACKET] != 0;
    if (rb_down && !rb_was_down)
      renderer.set_lod_threshold(renderer.lod_threshold() + 2.0f);
    rb_was_down = rb_down;

    if (scene_canyon) {
      for (int b = 0; b < 6; ++b) {
        bool f_down = keys[b == 0 ? MFB_KB_KEY_F1
                                 : b == 1 ? MFB_KB_KEY_F2
                                 : b == 2 ? MFB_KB_KEY_F3
                                 : b == 3 ? MFB_KB_KEY_F4
                                 : b == 4 ? MFB_KB_KEY_F5
                                          : MFB_KB_KEY_F6] != 0;
        static bool f_was[6] = {};
        if (f_down && !f_was[b])
          apply_bookmark(b);
        f_was[b] = f_down;
      }
    }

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
                      " | tris %zu | %.1f ms | lod %.0f | %.0f fps | cul %u hiz %d",
                      mode_name(renderer.mode()), stats.resident_pages, stats.max_slots,
                      stats.visible_clusters, stats.fallback_clusters,
                      stats.requested_groups, stats.phase2_visible,
                      stats.surviving_triangles, stats.total_ms, renderer.lod_threshold(),
                      fps,
                      renderer.culling(), renderer.use_hiz() ? 1 : 0);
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
