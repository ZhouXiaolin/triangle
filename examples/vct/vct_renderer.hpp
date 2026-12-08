#pragma once

// Voxel cone tracing over the softgl pipeline.
//
// The volume is built by compute passes: a triangle splat writes one packed
// key per surface voxel, a second pass injects direct light, and a third pass
// builds the mip chain. A frame then draws the scene once. That draw writes a
// g-buffer of world normals and material ids, and its depth holds the surface
// point of every pixel. Compute passes read that g-buffer and trace the cones
// that the reference traces: the shadow and the nine diffuse cones on a coarse
// grid, the reflection and the refraction cone on a finer one. The last pass
// runs at full size, adds the direct light and both grids, and writes the
// picture. The geometry, the direct light and their edges therefore stay
// sharp, and only the soft terms read a coarser grid.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <softgl/softgl.hpp>

namespace vct {

  class Renderer {
  public:
    explicit Renderer(std::string asset_dir, int width = 660, int height = 660,
                      unsigned voxel_dim = 64);
    ~Renderer();

    Renderer(Renderer const&) = delete;
    Renderer& operator=(Renderer const&) = delete;

    // Draws one frame into BGRA8 pixels. dt advances the auto rotation.
    void render(unsigned char (*bgra)[4], float dt);

    // Repeats the last frame while the camera and the passes stay the same.
    // A still view then costs one copy. Timing runs keep this off.
    void set_cache(bool on);

    // Renders the shadow, the diffuse cones, the reflection and the
    // refraction on smaller grids. A larger scale costs less and blurs more.
    // The geometry and the direct light always stay at full size.
    void set_scale(int indirect, int glossy);

    void orbit(float dx, float dy);
    void zoom(float amount);

    void set_auto_rotate(bool on);
    bool auto_rotate() const;

    void set_shadows(bool on);
    bool shadows() const;

    // The glass refraction cone.
    void set_bounce(bool on);
    bool bounce() const;

    // Voxel traced diffuse indirect light.
    void set_gi(bool on);
    bool gi() const;

    // Voxel traced glossy reflection on the dragon and the bunny.
    void set_glossy(bool on);
    bool glossy() const;

    int width() const;
    int height() const;

    struct Info {
      std::size_t instances = 0;
      std::size_t triangles = 0;
      unsigned voxel_dim = 0;
      std::size_t voxels = 0;
    };

    Info info() const;

    struct Stats {
      double frame_ms = 0.0;
      bool cached = false; // The last render repeated the cached frame.
      double raster_ms = 0.0;   // The g-buffer draw.
      double indirect_ms = 0.0; // The shadow and the diffuse cones.
      double glossy_ms = 0.0;   // The reflection and the refraction.
      double shade_ms = 0.0;    // The direct light and the two grids.
      double load_ms = 0.0; // Object files and world space meshes.
      double build_ms = 0.0;
      double voxelize_ms = 0.0;
      double inject_ms = 0.0;
      double mip_ms = 0.0;
    };

    Stats stats() const;

  private:
    struct Impl;
    ::std::unique_ptr<Impl> impl_;
  };

} // namespace vct
