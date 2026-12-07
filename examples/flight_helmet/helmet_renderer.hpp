#pragma once

#include <memory>
#include <string>

namespace helmet {

// Renders the Flight Helmet sample with a Filament-style PBR model.
//
// The renderer owns all textures, environment maps, shadow maps and programs.
// render() writes BGRA8 pixels; call drag() to change the azimuth.
class Renderer {
public:
  explicit Renderer(std::string asset_dir = "assets/flight_helmet",
                    int width = 512, int height = 512);
  ~Renderer();

  Renderer(Renderer const&) = delete;
  Renderer& operator=(Renderer const&) = delete;

  void render(unsigned char (*bgra)[4]);

  void start_drag(float x);
  void drag(float x);

  int width() const;
  int height() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace helmet
