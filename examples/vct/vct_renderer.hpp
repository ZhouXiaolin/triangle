#pragma once

// Voxel cone tracing over the softgl pipeline.
//
// The volume is built by compute passes: a triangle splat writes one packed
// key per surface voxel, a second pass injects direct light, and a third pass
// builds the mip chain. The frame is then rasterized as usual. The fragment
// stage traces every cone that the reference traces: a shadow cone, nine
// diffuse cones, one reflection ray, one specular cone and one refraction
// cone. Every cone runs for every lane, so a flat wall shows no grid.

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
    // refraction on smaller targets. The geometry and the direct light stay
    // at full size. A larger scale costs less and blurs more.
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
