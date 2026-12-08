#pragma once

// Rasterized scene with ray queried shadows.
//
// The mesh and fragment stages are the normal softgl pipeline. The fragment
// stage traces one shadow ray per lane through a two-level BVH, so a pixel is
// lit only when nothing blocks the light. The BVH is built once, so orbiting
// the camera recomputes only the raster and the shadow queries.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <softgl/softgl.hpp>

namespace rayquery {

  // One triangle in world space, for comparing the BVH with a linear scan.
  struct WorldTriangle {
    ::gl::vec<3,float> a;
    ::gl::vec<3,float> b;
    ::gl::vec<3,float> c;
    std::uint32_t instance = 0;
  };

  class Renderer {
  public:
    explicit Renderer(int width = 960, int height = 540, int grid = 5);
    ~Renderer();

    Renderer(Renderer const&) = delete;
    Renderer& operator=(Renderer const&) = delete;

    // Draws one frame into BGRA8 pixels. dt advances the auto rotation and
    // the shadow fade.
    void render(unsigned char (*bgra)[4], float dt);

    // Orbits the camera. dx and dy are mouse deltas in pixels.
    void orbit(float dx, float dy);

    // Moves the camera toward (positive) or away from the scene.
    void zoom(float amount);

    void set_auto_rotate(bool on);
    bool auto_rotate() const;

    // Off skips the ray query, so the scene shows no shadows.
    void set_shadows(bool on);
    bool shadows() const;

    int width() const;
    int height() const;

    struct Info {
      std::size_t instances = 0;
      std::size_t triangles = 0;
    };

    Info info() const;

    struct Stats {
      double frame_ms = 0.0;
    };

    Stats stats() const;

    ::gl::Tracing const &tracing() const;
    std::vector<WorldTriangle> const &triangles() const;

  private:
    struct Impl;
    ::std::unique_ptr<Impl> impl_;
  };

} // namespace rayquery
