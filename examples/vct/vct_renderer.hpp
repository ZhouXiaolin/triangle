#pragma once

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
                      unsigned voxel_dim = 64, bool box_voxelization = false);
    ~Renderer();

    Renderer(Renderer const&) = delete;
    Renderer& operator=(Renderer const&) = delete;

    void render(unsigned char (*bgra)[4], float dt);

    void set_cache(bool on);

    void orbit(float dx, float dy);
    void zoom(float amount);

    void set_auto_rotate(bool on);
    bool auto_rotate() const;

    void set_shadows(bool on);
    bool shadows() const;

    void set_bounce(bool on);
    bool bounce() const;

    void set_gi(bool on);
    bool gi() const;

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
      bool cached = false;
      double shade_ms = 0.0;
      double load_ms = 0.0;
      double bvh_ms = 0.0;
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

}
