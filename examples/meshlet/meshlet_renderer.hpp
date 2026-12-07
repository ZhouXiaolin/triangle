#pragma once

// Meshlet scene: clusters, task and mesh stages, and the software pipeline.
//
// Renderer builds a bumpy torus, splits it into 64x126 clusters, and draws a
// grid of instances. The task stage rejects clusters with a normal cone and
// the camera frustum. The mesh stage expands each surviving cluster into a
// triangle list and writes one varying set per vertex.

#include <cstddef>
#include <memory>

namespace meshlet {

class Renderer {
public:
  explicit Renderer(int width = 960, int height = 720, int grid = 5);
  ~Renderer();

  Renderer(Renderer const&) = delete;
  Renderer& operator=(Renderer const&) = delete;

  // Draws one frame into BGRA8 pixels. dt advances the animation.
  void render(unsigned char (*bgra)[4], float dt);

  // Orbits the camera. dx and dy are mouse deltas in pixels.
  void orbit(float dx, float dy);

  // Moves the camera toward (positive) or away from the scene.
  void zoom(float amount);

  // flags: bit 0 cone culling, bit 1 frustum culling.
  void set_culling(unsigned flags);
  unsigned culling() const;

  // 0 expands one cluster per mesh invocation, 1 one triangle per
  // invocation. Both paths draw the same clusters.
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

} // namespace meshlet
