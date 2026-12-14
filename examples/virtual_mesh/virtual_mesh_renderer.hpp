#pragma once

#include <cstddef>
#include <memory>
#include <string>

namespace virtual_mesh {

class Renderer {
public:
  struct Material {
    float tint[3] = {1.0f, 1.0f, 1.0f};
    float roughness_scale = 1.0f;
    float max_scale = 1.0f;
    float uniform_scale = 1.0f;
  };

  explicit Renderer(int width = 640, int height = 480);
  ~Renderer();

  Renderer(Renderer const&) = delete;
  Renderer& operator=(Renderer const&) = delete;

  unsigned asset(std::string const& path);
  unsigned instance(unsigned asset_index, float const* model,
                    Material const& material);
  void set_material_textures(unsigned asset_index, std::string const& diffuse,
                             std::string const& normal, std::string const& arm,
                             float tri_scale = 1.0f);
  void set_floor_textures(std::string const& diffuse, std::string const& normal);

  void render(unsigned char (*bgra)[4], float dt);
  void orbit(float dx, float dy);
  void zoom(float amount);

  void set_lod_threshold(float pixels);
  float lod_threshold() const;

  void set_camera_eye_target(float const eye[3], float const target[3], float fov_y_deg);
  void clear_camera_override();
  void set_sun_dir(float const dir[3]);
  void set_floor_y(float y);
  void set_fog_start(float distance);
  void set_vol_strength(float strength);
  void set_vol_max_ray_dist(float distance);
  void set_beam_color(float const rgb[3]);
  void set_shadow_focus(float const center[3], float half_extent, float depth_range);
  void set_vol_attenuation(float atten);

  void set_culling(unsigned flags);
  unsigned culling() const;

  void set_mode(int mode);
  int mode() const;

  void set_pool_pages(unsigned pages);
  unsigned pool_pages() const;
  void set_pool_budget_bytes(std::size_t bytes);
  std::size_t pool_budget_bytes() const;
  void set_page_budget(unsigned per_frame);
  unsigned page_budget() const;
  void set_use_hiz(bool enabled);
  bool use_hiz() const;
  void set_reference(bool enabled);
  bool reference() const;
  void set_shadow_enabled(bool enabled);
  bool shadow_enabled() const;

  int width() const;
  int height() const;

  struct AssetInfo {
    unsigned asset_index = 0;
    std::size_t total_clusters = 0;
    std::size_t total_pages = 0;
    std::size_t total_groups = 0;
    std::size_t root_page_count = 0;
    std::size_t max_slots = 0;
    std::size_t resident_pages = 0;
    std::size_t instances = 0;
    float bound_radius = 0.0f;
  };

  struct Info {
    std::size_t width = 0;
    std::size_t height = 0;
    std::size_t asset_count = 0;
    std::size_t instance_count = 0;
    std::size_t total_clusters = 0;
    std::size_t total_pages = 0;
    std::size_t total_groups = 0;
  };

  struct Stats {
    std::size_t visible_clusters = 0;
    std::size_t visible_triangles = 0;
    std::size_t frustum_culled = 0;
    std::size_t backface_culled = 0;
    std::size_t fallback_clusters = 0;
    std::size_t requested_groups = 0;
    std::size_t occluded_culled = 0;
    std::size_t phase2_visible = 0;
    std::size_t surviving_triangles = 0;
    std::size_t overflow_triangles = 0;
    std::size_t requested_pages = 0;
    std::size_t installed_pages = 0;
    std::size_t evicted_pages = 0;
    std::size_t rejected_pages = 0;
    std::size_t reference_missing_pages = 0;
    std::size_t resident_pages = 0;
    std::size_t max_slots = 0;
    std::size_t pool_used_bytes = 0;
    std::size_t pool_capacity_bytes = 0;
    int active_bypass_groups = 0;
    double total_ms = 0.0;
    double record_ms = 0.0;
    double submit_ms = 0.0;
  };

  Info info() const;
  Stats stats() const;
  AssetInfo asset_info(unsigned asset_index) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}
