#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <softgl/softgl.hpp>

namespace rayquery {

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

    void render(unsigned char (*bgra)[4], float dt);

    void orbit(float dx, float dy);

    void zoom(float amount);

    void set_auto_rotate(bool on);
    bool auto_rotate() const;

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

}
