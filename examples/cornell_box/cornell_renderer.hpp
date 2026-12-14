#pragma once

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

    void render(unsigned char (*bgra)[4], float dt);

    void orbit(float dx, float dy);

    void zoom(float amount);

    void set_auto_rotate(bool on);
    bool auto_rotate() const;

    void set_shadows(bool on);
    bool shadows() const;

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

}
