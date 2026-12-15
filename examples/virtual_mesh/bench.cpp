#include "virtual_mesh_renderer.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <string>
#include <vector>

namespace {

char const* kDefaultAsset = "build/vm-baseline/basalt-small.vgm";

char const* kUsage =
    "usage: virtual_mesh_bench [--asset PATH]... [--frames N] [--width W] [--height H]\n"
    "                          [--output PATH] [--pool-pages N] [--page-budget N]\n"
    "                          [--lod X] [--mode N] [--instances N] [--orbit X]\n"
    "                          [--textures DIFF NORMAL ARM] [--no-hiz]\n"
    "                          [--pool-mb N] [--dump-dir DIR] [--force-redraw] [--help]\n"
    "  default asset: build/vm-baseline/basalt-small.vgm; mode 0-1 = shaded,\n"
    "  orbit = azimuth degrees per frame.\n";

bool
parse_long(char const* text, long* out) {
  char* end = nullptr;
  errno = 0;
  long value = ::std::strtol(text, &end, 10);
  if (end == text || *end != '\0')
    return false;
  if (errno == ERANGE)
    return false;
  if (value < ::std::numeric_limits<int>::min() ||
      value > ::std::numeric_limits<int>::max())
    return false;
  *out = value;
  return true;
}

bool
parse_float(char const* text, float* out) {
  char* end = nullptr;
  float value = ::std::strtof(text, &end);
  if (end == text || *end != '\0')
    return false;
  unsigned const bits = ::std::bit_cast<unsigned>(value);
  if ((bits & 0x7F800000u) == 0x7F800000u)
    return false;
  *out = value;
  return true;
}

struct Options {
  std::vector<std::string> assets;
  std::vector<std::string> textures;
  long frames = 60;
  long width = 640;
  long height = 480;
  std::string output = "frame_virtual_mesh.ppm";
  bool pool_pages_set = false;
  long pool_pages = 0;
  long page_budget = 64;
  bool lod_set = false;
  float lod = 0.0f;
  long mode = 0;
  long instances = 1;
  float orbit = 0.0f;
  bool no_hiz = false;
  long pool_mb = 0;
  bool pool_mb_set = false;
  std::string dump_dir;
  bool force_redraw = false;
};

bool
parse_args(int argc, char** argv, Options* opt) {
  auto need_value = [&](int i, char const* name) -> char const* {
    if (i + 1 >= argc) {
      ::std::fprintf(stderr, "error: %s requires a value\n", name);
      ::std::fprintf(stderr, "%s", kUsage);
      return nullptr;
    }
    return argv[i + 1];
  };

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      ::std::printf("%s", kUsage);
      ::std::exit(0);
    }
    if (arg == "--asset") {
      char const* v = need_value(i, "--asset");
      if (!v) return false;
      opt->assets.emplace_back(v);
      ++i;
    } else if (arg == "--frames") {
      char const* v = need_value(i, "--frames");
      if (!v || !parse_long(v, &opt->frames)) {
        ::std::fprintf(stderr, "error: --frames needs an integer\n");
        return false;
      }
      ++i;
    } else if (arg == "--width") {
      char const* v = need_value(i, "--width");
      if (!v || !parse_long(v, &opt->width)) {
        ::std::fprintf(stderr, "error: --width needs an integer\n");
        return false;
      }
      ++i;
    } else if (arg == "--height") {
      char const* v = need_value(i, "--height");
      if (!v || !parse_long(v, &opt->height)) {
        ::std::fprintf(stderr, "error: --height needs an integer\n");
        return false;
      }
      ++i;
    } else if (arg == "--output") {
      char const* v = need_value(i, "--output");
      if (!v) return false;
      opt->output = v;
      ++i;
    } else if (arg == "--pool-pages") {
      char const* v = need_value(i, "--pool-pages");
      if (!v || !parse_long(v, &opt->pool_pages)) {
        ::std::fprintf(stderr, "error: --pool-pages needs an integer\n");
        return false;
      }
      opt->pool_pages_set = true;
      ++i;
    } else if (arg == "--page-budget") {
      char const* v = need_value(i, "--page-budget");
      if (!v || !parse_long(v, &opt->page_budget)) {
        ::std::fprintf(stderr, "error: --page-budget needs an integer\n");
        return false;
      }
      ++i;
    } else if (arg == "--lod") {
      char const* v = need_value(i, "--lod");
      if (!v || !parse_float(v, &opt->lod)) {
        ::std::fprintf(stderr, "error: --lod needs a number\n");
        return false;
      }
      opt->lod_set = true;
      ++i;
    } else if (arg == "--mode") {
      char const* v = need_value(i, "--mode");
      if (!v || !parse_long(v, &opt->mode)) {
        ::std::fprintf(stderr, "error: --mode needs an integer\n");
        return false;
      }
      ++i;
    } else if (arg == "--instances") {
      char const* v = need_value(i, "--instances");
      if (!v || !parse_long(v, &opt->instances)) {
        ::std::fprintf(stderr, "error: --instances needs an integer\n");
        return false;
      }
      ++i;
    } else if (arg == "--orbit") {
      char const* v = need_value(i, "--orbit");
      if (!v || !parse_float(v, &opt->orbit)) {
        ::std::fprintf(stderr, "error: --orbit needs a number\n");
        return false;
      }
      ++i;
    } else if (arg == "--textures") {
      if (i + 3 >= argc) {
        ::std::fprintf(stderr, "error: --textures needs 3 paths\n");
        ::std::fprintf(stderr, "%s", kUsage);
        return false;
      }
      opt->textures = {argv[i + 1], argv[i + 2], argv[i + 3]};
      i += 3;
    } else if (arg == "--no-hiz") {
      opt->no_hiz = true;
    } else if (arg == "--pool-mb") {
      char const* v = need_value(i, "--pool-mb");
      if (!v || !parse_long(v, &opt->pool_mb)) {
        ::std::fprintf(stderr, "error: --pool-mb needs an integer\n");
        return false;
      }
      opt->pool_mb_set = true;
      ++i;
    } else if (arg == "--dump-dir") {
      char const* v = need_value(i, "--dump-dir");
      if (!v) return false;
      opt->dump_dir = v;
      ++i;
    } else if (arg == "--force-redraw") {
      opt->force_redraw = true;
    } else {
      ::std::fprintf(stderr, "error: unknown argument '%s'\n", arg.c_str());
      ::std::fprintf(stderr, "%s", kUsage);
      return false;
    }
  }

  if (opt->frames < 1) {
    ::std::fprintf(stderr, "error: --frames must be >= 1\n");
    return false;
  }
  if (opt->width < 1 || opt->height < 1) {
    ::std::fprintf(stderr, "error: --width and --height must be >= 1\n");
    return false;
  }
  if (opt->pool_pages_set && opt->pool_pages < 0) {
    ::std::fprintf(stderr, "error: --pool-pages must be >= 0\n");
    return false;
  }
  if (opt->page_budget < 1) {
    ::std::fprintf(stderr, "error: --page-budget must be >= 1\n");
    return false;
  }
  if (opt->lod_set && opt->lod < 0.0f) {
    ::std::fprintf(stderr, "error: --lod must be >= 0\n");
    return false;
  }
  if (opt->mode < 0 || opt->mode > 1) {
    ::std::fprintf(stderr, "error: --mode must be in 0..1\n");
    return false;
  }
  if (opt->pool_mb_set && opt->pool_mb < 1) {
    ::std::fprintf(stderr, "error: --pool-mb must be >= 1\n");
    return false;
  }
  if (opt->instances < 1) {
    ::std::fprintf(stderr, "error: --instances must be >= 1\n");
    return false;
  }
  return true;
}

}

int
main(int argc, char** argv) {
  Options opt;
  if (!parse_args(argc, argv, &opt))
    return 1;
  if (opt.assets.empty())
    opt.assets.emplace_back(kDefaultAsset);

  virtual_mesh::Renderer renderer(int(opt.width), int(opt.height));
  int const width = renderer.width();
  int const height = renderer.height();

  if (opt.pool_pages_set)
    renderer.set_pool_pages(unsigned(opt.pool_pages));
  renderer.set_page_budget(unsigned(opt.page_budget));
  if (opt.lod_set)
    renderer.set_lod_threshold(opt.lod);
  renderer.set_mode(int(opt.mode));
  renderer.set_use_hiz(!opt.no_hiz);
  if (opt.pool_mb_set)
    renderer.set_pool_budget_bytes(std::size_t(opt.pool_mb) * 1024u * 1024u);

  try {
    for (std::string const& path : opt.assets)
      renderer.asset(path);
  } catch (std::exception const& e) {
    ::std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }

  if (!opt.textures.empty()) {
    try {
      for (unsigned a = 0; a < unsigned(opt.assets.size()); ++a)
        renderer.set_material_textures(a, opt.textures[0], opt.textures[1], opt.textures[2]);
    } catch (std::exception const& e) {
      ::std::fprintf(stderr, "error: %s\n", e.what());
      return 1;
    }
  }

  try {
    for (unsigned a = 0; a < opt.assets.size(); ++a) {
      virtual_mesh::Renderer::AssetInfo ai = renderer.asset_info(a);
      float const spacing = 2.5f * ai.bound_radius + 0.25f;
      unsigned const side =
          unsigned(::std::ceil(::std::sqrt(float(opt.instances))));
      for (long i = 0; i < opt.instances; ++i) {
        float tx = (float(i % unsigned(side)) - float(side - 1) * 0.5f) * spacing;
        float tz = (float(i / unsigned(side)) - float(side - 1) * 0.5f) * spacing;
        float model[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, tx, 0, tz, 1};
        renderer.instance(a, model, virtual_mesh::Renderer::Material{});
      }
    }
  } catch (std::exception const& e) {
    ::std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }

  virtual_mesh::Renderer::Info info = renderer.info();
  ::std::printf("assets: %zu, instances: %zu, clusters: %zu, pages: %zu, groups: %zu\n",
                info.asset_count, info.instance_count, info.total_clusters,
                info.total_pages, info.total_groups);
  for (unsigned a = 0; a < info.asset_count; ++a) {
    virtual_mesh::Renderer::AssetInfo ai = renderer.asset_info(a);
    ::std::printf("asset %u: pages %zu/%zu resident/max, groups %zu, root pages %zu,"
                  " instances %zu\n",
                  ai.asset_index, ai.resident_pages, ai.max_slots, ai.total_groups,
                  ai.root_page_count, ai.instances);
  }

  std::vector<unsigned char> buffer(std::size_t(width) * height * 4);
  auto pixels = (unsigned char (*)[4])buffer.data();

  double const orbit_dx = opt.orbit != 0.0f
                             ? -(opt.orbit * 3.14159265358979f / 180.0f) / 0.005f
                             : 0.0;

  std::vector<double> times;
  times.reserve(size_t(opt.frames));
  double avg_visible = 0.0, avg_fallback = 0.0, avg_requested = 0.0;
  double avg_phase2 = 0.0, avg_surv = 0.0, avg_installed = 0.0;
  std::size_t peak_installed = 0;
  double sum_evicted = 0.0;

  for (long i = 0; i < opt.frames; ++i) {
    if (orbit_dx != 0.0f)
      renderer.orbit(float(orbit_dx), 0.0f);
    if (opt.force_redraw)
      renderer.orbit(0.0f, 0.0f);
    auto const t0 = ::std::chrono::high_resolution_clock::now();
    try {
      renderer.render(pixels, 1.0f / 60.0f);
    } catch (std::exception const& e) {
      ::std::fprintf(stderr, "error: render frame %ld failed: %s\n", i, e.what());
      return 1;
    }
    auto const t1 = ::std::chrono::high_resolution_clock::now();
    double const frame_ms = ::std::chrono::duration<double, ::std::milli>(t1 - t0).count();
    times.push_back(frame_ms);

    virtual_mesh::Renderer::Stats stats = renderer.stats();
    if (stats.installed_pages > peak_installed)
      peak_installed = stats.installed_pages;
    sum_evicted += double(stats.evicted_pages);
    avg_visible += double(stats.visible_clusters);
    avg_fallback += double(stats.fallback_clusters);
    avg_requested += double(stats.requested_groups);
    avg_phase2 += double(stats.phase2_visible);
    avg_surv += double(stats.surviving_triangles);
    avg_installed += double(stats.installed_pages);

    if (!opt.dump_dir.empty()) {
      char name[600];
      ::std::snprintf(name, sizeof(name), "%s/f%03ld.ppm", opt.dump_dir.c_str(), i);
      FILE* df = ::std::fopen(name, "wb");
      if (!df) {
        ::std::fprintf(stderr, "error: cannot open '%s'\n", name);
        return 1;
      }
      ::std::fprintf(df, "P6\n%d %d\n255\n", width, height);
      for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
          unsigned char const* p = &buffer[(std::size_t(y) * width + x) * 4];
          unsigned char rgb[3] = {p[2], p[1], p[0]};
          ::std::fwrite(rgb, 1, 3, df);
        }
      ::std::fclose(df);
      ::std::printf("frame %ld: %.2f ms vis %zu surv %zu p2 %zu occ %zu inst %zu ev %zu\n",
                    i, frame_ms, stats.visible_clusters, stats.surviving_triangles,
                    stats.phase2_visible, stats.occluded_culled,
                    stats.installed_pages, stats.evicted_pages);
    }
  }

  virtual_mesh::Renderer::Stats last = renderer.stats();
  ::std::printf("pages: req %zu, installed %zu, evicted %zu, rejected %zu, resident %zu/%zu\n",
                last.requested_pages, last.installed_pages, last.evicted_pages,
                last.rejected_pages, last.resident_pages, last.max_slots);
  ::std::printf("visible: avg %.0f clusters, %.0f fallback, %.0f phase2, %.0f surv tris,"
                " %.1f req groups, %.1f installed pages/frame\n",
                avg_visible / opt.frames, avg_fallback / opt.frames,
                avg_phase2 / opt.frames, avg_surv / opt.frames,
                avg_requested / opt.frames, avg_installed / opt.frames);
  ::std::printf("cull: frustum %zu, backface %zu, occluded %zu, overflow %zu, requested groups %zu\n",
                last.frustum_culled, last.backface_culled, last.occluded_culled,
                last.overflow_triangles, last.requested_groups);
  ::std::printf("stream: peak installs/frame %zu, evicted cumulative %.0f\n",
                peak_installed, sum_evicted);
  if (last.pool_capacity_bytes > 0)
    ::std::printf("shared pool: used %zu / capacity %zu bytes\n",
                  last.pool_used_bytes, last.pool_capacity_bytes);

  FILE* f = ::std::fopen(opt.output.c_str(), "wb");
  if (!f) {
    ::std::fprintf(stderr, "error: cannot open output '%s'\n", opt.output.c_str());
    return 1;
  }
  ::std::fprintf(f, "P6\n%d %d\n255\n", width, height);
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x) {
      unsigned char const* p = &buffer[(std::size_t(y) * width + x) * 4];
      unsigned char rgb[3] = {p[2], p[1], p[0]};
      ::std::fwrite(rgb, 1, 3, f);
    }
  ::std::fclose(f);
  ::std::printf("wrote %s\n", opt.output.c_str());

  ::std::sort(times.begin(), times.end());
  double sum = 0.0;
  for (double t : times)
    sum += t;
  ::std::printf("render: avg %.2f ms, median %.2f ms, p10 %.2f ms, min %.2f ms, max %.2f ms"
                " (%ld frames)\n",
                sum / double(times.size()), times[times.size() / 2],
                times[times.size() / 10], times.front(), times.back(), opt.frames);
  return 0;
}
