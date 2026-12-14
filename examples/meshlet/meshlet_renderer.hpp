#pragma once

#include <cstddef>
#include <memory>

namespace meshlet {

class Renderer {
public:
  explicit Renderer(int width = 960, int height = 720, int grid = 5);
  ~Renderer();

  Renderer(Renderer const&) = delete;
  Renderer& operator=(Renderer const&) = delete;

  void render(unsigned char (*bgra)[4], float dt);

  void orbit(float dx, float dy);

  void zoom(float amount);

  void set_culling(unsigned flags);
  unsigned culling() const;

  void set_mode(int mode);
  int mode() const;

  void set_auto_rotate(bool on);
  bool auto_rotate() const;

  int width() const;
  int height() const;

  struct Info {
    std::size_t clusters_per_instance = 0;
    std::size_t instances = 0;
    std::size_t clusters = 0;
    std::size_t triangles = 0;
    std::size_t vertices = 0;
  };

  Info info() const;

  struct Stats {
    std::size_t visible_clusters = 0;
    std::size_t visible_triangles = 0;
    double frame_ms = 0.0;
  };

  Stats stats() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}
