#pragma once

// A Cornell box rendered with the softgl pipeline.
//
// The frame is rasterized once per frame: one merged triangle soup, one mesh
// shader, one fragment shader. The fragment stage traces the shadows, the
// mirror reflection of the metal sphere and the two refraction steps of the
// glass sphere against a two-level BVH. The scene comes from the cbox assets
// of the nori renderer: six OBJ meshes with their original colours.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <softgl/softgl.hpp>

namespace cbox {

  class Renderer {
  public:
    explicit Renderer(std::string asset_dir, int width = 800, int height = 600);
    ~Renderer();

    Renderer(Renderer const&) = delete;
    Renderer& operator=(Renderer const&) = delete;

    // Draws one frame into BGRA8 pixels. dt advances the auto rotation.
    void render(unsigned char (*bgra)[4], float dt);

    // Orbits the camera around the box. dx and dy are mouse deltas in pixels.
    void orbit(float dx, float dy);

    // Moves the camera toward (positive) or away from the box.
    void zoom(float amount);

    void set_auto_rotate(bool on);
    bool auto_rotate() const;

    void set_shadows(bool on);
    bool shadows() const;

    // Reflection and refraction rays. Off shows only the direct light.
    void set_bounce(bool on);
    bool bounce() const;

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

    ::gl::Tracing const& tracing() const;

  private:
    struct Impl;
    ::std::unique_ptr<Impl> impl_;
  };

} // namespace cbox
