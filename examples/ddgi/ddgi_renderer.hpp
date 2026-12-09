#pragma once

#include <cstddef>
#include <memory>
#include <string>

namespace ddgi {

class Renderer {
public:
  explicit Renderer(std::string asset_dir = "assets/vct", int width = 660,
                    int height = 660, unsigned probe_dim = 8,
                    unsigned rays_per_probe = 128);
  ~Renderer();
  Renderer(Renderer const&) = delete;
  Renderer& operator=(Renderer const&) = delete;

  void render(unsigned char (*bgra)[4], float dt);
  // Update only the irradiance field. Useful for offscreen warmup.
  void update_probes();
  void reset_probes();
  void orbit(float dx, float dy);
  void zoom(float amount);
  void set_auto_rotate(bool on);
  bool auto_rotate() const;
  void set_gi(bool on);
  bool gi() const;
  void set_shadows(bool on);
  bool shadows() const;
  void set_specular(bool on);
  bool specular() const;
  void set_show_probes(bool on);
  bool show_probes() const;
  void set_temporal(bool on);
  bool temporal() const;
  void set_light(float intensity);
  float light() const;
  int width() const;
  int height() const;

  struct Info {
    std::size_t triangles = 0;
    unsigned probe_dim = 0;
    unsigned probes = 0;
    unsigned active_probes = 0;
    unsigned rays_per_probe = 0;
    unsigned updates = 0;
    unsigned empty_probes = 0;
    unsigned glass_free_cells = 0;
    unsigned shadow_cells = 0;
  };
  struct Stats {
    double load_ms = 0;
    double build_ms = 0;
    double probe_ms = 0;
    double shade_ms = 0;
    double frame_ms = 0;
  };
  Info info() const;
  Stats stats() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace ddgi
