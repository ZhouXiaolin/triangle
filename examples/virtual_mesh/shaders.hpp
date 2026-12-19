#pragma once

#include <softgl/softgl.hpp>

#include "mesh_decode.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>

namespace virtual_mesh {

using vm_vec3 = ::gl::vec3;
using vm_vec4 = ::gl::vec4;
using vm_mat4 = ::gl::mat4;

inline constexpr unsigned vm_page_not_resident_u = 0xFFFFFFFFu;
inline constexpr unsigned vm_invalid_group_u = 0xFFFFFFFFu;

inline float
mix(float a, float b, float t) {
  return a + (b - a) * t;
}

inline float
smoothstep(float e0, float e1, float x) {
  float t = x < e0 ? 0.0f : (x > e1 ? 1.0f : (x - e0) / (e1 - e0));
  return t * t * (3.0f - 2.0f * t);
}

inline vm_vec3
mix3(vm_vec3 const& a, vm_vec3 const& b, float t) {
  t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
  return vm_vec3(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t);
}

inline vm_vec3
hsv_to_rgb(float h, float s, float v) {
  h = h - ::std::floor(h);
  int i = static_cast<int>(h * 6.0f);
  float f = h * 6.0f - static_cast<float>(i);
  float p = v * (1.0f - s);
  float q = v * (1.0f - f * s);
  float t = v * (1.0f - (1.0f - f) * s);
  switch (i % 6) {
    case 0: return vm_vec3(v, t, p);
    case 1: return vm_vec3(q, v, p);
    case 2: return vm_vec3(p, v, t);
    case 3: return vm_vec3(p, q, v);
    case 4: return vm_vec3(t, p, v);
    default: return vm_vec3(v, p, q);
  }
}

inline vm_vec3
aces(vm_vec3 c) {
  auto one = [](float x) {
    const float a = 2.51f, b = 0.03f, cc = 2.43f, d = 0.59f, e = 0.14f;
    float v = (x * (a * x + b)) / (x * (cc * x + d) + e);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
  };
  return vm_vec3(one(c.x), one(c.y), one(c.z));
}

inline unsigned
hash_u32(unsigned x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

struct vm_mesh_instance {
  vm_mat4 model;
  vm_mat4 normal_mat;
  vm_vec4 inst_info;
  vm_vec4 world_sphere;
  vm_vec4 tint;
  vm_vec4 mat_params;
};

struct vm_visible_cluster {
  unsigned cluster_id;
  unsigned global_inst_and_vert;
  unsigned inst_and_tri;
  unsigned data_base_word;
  unsigned h0;
  unsigned h1;
  unsigned h2_packed;
  unsigned uv_min;
};

struct vm_surv_triangle {
  unsigned packed_vis;
  unsigned packed_idx;
};

inline constexpr unsigned kVmVisBatch = 8u;

inline constexpr unsigned vm_vis_batch_count(unsigned tris) {
  return (tris + kVmVisBatch - 1u) / kVmVisBatch;
}

struct vm_occ_candidate {
  unsigned cluster_id;
  unsigned global_inst;
  unsigned group_id;
  unsigned priority;
  unsigned is_fallback;
};

struct vm_scene_control {
  unsigned total_vis_clusters;
  unsigned total_surv_tris;
  unsigned p1_vis_count;
  unsigned vis_start_idx;
  unsigned clamped_vis_clusters;
  unsigned occluded_count;
  unsigned visible_clusters;
  unsigned visible_triangles;
  unsigned frustum_culled;
  unsigned backface_culled;
  unsigned fallback_clusters;
  unsigned requested_groups;
  unsigned occluded_culled;
  unsigned phase2_rescued;
  unsigned overflow_tris;
  unsigned surv_total;
};

struct vm_scene_uniforms {
  vm_mat4 view_proj;
  vm_mat4 prev_view;
  vm_mat4 prev_proj;
  vm_mat4 cur_view;
  vm_mat4 cur_proj;
  vm_vec4 frustum[6];
  vm_vec3 cam_pos;
  float proj_scale;
  vm_vec3 cull_cam_pos;
  float error_threshold;
  vm_vec3 aabb_min;
  vm_vec3 aabb_extent;
  unsigned page_stride_words;
  unsigned total_clusters;
  unsigned group_bits_word_offset;
  unsigned frame_index;
  unsigned vis_mode;
  unsigned flags;
  unsigned max_visible;
  unsigned instance_count;
  unsigned has_uvs;
  float near_plane;
  float viewport_w;
  float viewport_h;
  float triplanar_scale;
  unsigned group_index;
  vm_vec3 sun_dir;
  unsigned global_inst_offset;
  unsigned max_surv_tris;
  unsigned tile_stride;
  float inv_pos_max;
  vm_vec3 beam_color;
  vm_mat4 shadow_view_proj;
  vm_mat4 inv_proj;
  vm_mat4 inv_view_proj;
  vm_vec4 light_info;
  vm_vec4 scene_info;
  float fog_start;
  unsigned shadow_map_w;
  unsigned shadow_map_h;
  unsigned ao_half_w;
  unsigned ao_half_h;
};

inline float
vm_project_error(float world_err, vm_vec4 sphere, vm_vec3 cam_pos, float proj_scale) {
  if (world_err < 0.0f)
    return 0.0f;
  if (world_err > 1e20f)
    return 1e20f;
  vm_vec3 d(sphere.x - cam_pos.x, sphere.y - cam_pos.y, sphere.z - cam_pos.z);
  float dist = ::std::max(::gl::length(d) - sphere.w, 0.02f);
  return (world_err * proj_scale) / dist;
}

inline bool
vm_sphere_in_frustum(vm_vec4 sphere, vm_vec4 const* planes, float radius_scale) {
  float r = sphere.w * radius_scale;
  for (int i = 0; i < 6; ++i) {
    vm_vec4 p = planes[i];
    if (p.x * sphere.x + p.y * sphere.y + p.z * sphere.z + p.w < -r)
      return false;
  }
  return true;
}

inline float
vm_unpack_snorm8(unsigned b) {
  std::int32_t s = static_cast<std::int32_t>(b << 24) >> 24;
  return static_cast<float>(s) / 127.0f;
}

inline bool
vm_is_backface_culled(vm_vec4 local_sphere, unsigned cone_packed, vm_mat4 const& normal_mat,
                      vm_vec3 inst_pos, vm_vec3 cam_pos) {
  float cutoff = vm_unpack_snorm8((cone_packed >> 24) & 0xFFu);
  if (cutoff >= 0.99f)
    return false;
  vm_vec3 cam_delta = cam_pos - inst_pos;
  vm_vec3 local_cam(normal_mat[0].x * cam_delta.x + normal_mat[0].y * cam_delta.y +
                        normal_mat[0].z * cam_delta.z,
                    normal_mat[1].x * cam_delta.x + normal_mat[1].y * cam_delta.y +
                        normal_mat[1].z * cam_delta.z,
                    normal_mat[2].x * cam_delta.x + normal_mat[2].y * cam_delta.y +
                        normal_mat[2].z * cam_delta.z);
  vm_vec3 raw_axis(vm_unpack_snorm8(cone_packed & 0xFFu),
                   vm_unpack_snorm8((cone_packed >> 8) & 0xFFu),
                   vm_unpack_snorm8((cone_packed >> 16) & 0xFFu));
  vm_vec3 to_center(local_sphere.x - local_cam.x, local_sphere.y - local_cam.y,
                    local_sphere.z - local_cam.z);
  float c_raw = raw_axis.x * to_center.x + raw_axis.y * to_center.y + raw_axis.z * to_center.z;
  if (c_raw <= 0.0f)
    return false;
  float inv_len = 1.0f / ::std::sqrt(raw_axis.x * raw_axis.x + raw_axis.y * raw_axis.y +
                                     raw_axis.z * raw_axis.z);
  float c = c_raw * inv_len;
  float s = ::std::sqrt(::std::max(0.0f,
      to_center.x * to_center.x + to_center.y * to_center.y + to_center.z * to_center.z - c * c));
  float cos_t = ::std::sqrt(::std::max(0.0f, 1.0f - cutoff * cutoff));
  return (c * cos_t - s * cutoff) > local_sphere.w;
}

inline float
vm_hiz_radius_scale(unsigned flags) {
  return (flags & 64u) != 0u ? 1.14f : 1.03f;
}

inline bool
vm_hiz_rect(::gl::CheckedImage2D const& hiz, float x0, float y0, float x1, float y1,
            float nearest, bool triangle) {
  float extent = ::std::max((x1 - x0) * float(hiz.width), (y1 - y0) * float(hiz.height));
  float scale = triangle ? 1.0f : 3.0f;
  unsigned mip = extent > scale ? unsigned(::std::ceil(::std::log2(extent / scale))) : 0u;
  mip = ::std::min(mip, unsigned(hiz.levels - 1));
  unsigned w = unsigned(::gl::image_level_width(hiz.width, mip));
  unsigned h = unsigned(::gl::image_level_height(hiz.height, mip));
  unsigned left = ::std::min(unsigned(x0 * w), w - 1u);
  unsigned right = ::std::min(unsigned(x1 * w), w - 1u);
  unsigned bottom = ::std::min(unsigned(y0 * h), h - 1u);
  unsigned top = ::std::min(unsigned(y1 * h), h - 1u);
  for (unsigned y = bottom; y <= top; ++y)
    for (unsigned x = left; x <= right; ++x) {
      float d = ::gl::imageLoad<float>(hiz, mip, x, y);
      float limit = triangle ? d + (1.0f - d) * 0.001f + 0.00001f : d + 0.00003f;
      if (nearest <= limit)
        return false;
    }
  return true;
}

inline bool
vm_is_occluded_by_hiz(vm_vec4 sphere, ::gl::CheckedImage2D const& hiz, vm_mat4 const& view_mat,
                      vm_mat4 const& proj_mat, float near_plane, unsigned flags,
                      float radius_scale) {
  if ((flags & 16u) == 0u)
    return false;

  vm_vec4 vc = view_mat * vm_vec4(sphere.x, sphere.y, sphere.z, 1.0f);
  float r = sphere.w * radius_scale;
  float z = -vc.z;
  if (z - r <= near_plane + 0.01f)
    return false;

  float p00 = proj_mat[0][0];
  float p11 = proj_mat[1][1];
  if (::std::abs(p00) < 1e-9f || ::std::abs(p11) < 1e-9f)
    return false;

  auto tangent_span = [&](float c, float p, float& lo, float& hi) {
    lo = -1.0f;
    hi = 1.0f;
    float l2 = c * c + z * z;
    if (l2 <= r * r)
      return;
    float inv_l = 1.0f / ::std::sqrt(l2);
    float u = c * inv_l, uz = z * inv_l;
    float sin_a = r * inv_l;
    float cos_a = ::std::sqrt(::std::max(0.0f, 1.0f - sin_a * sin_a));
    float lo_a = u * cos_a - uz * sin_a;
    float lo_z = uz * cos_a + u * sin_a;
    float hi_a = u * cos_a + uz * sin_a;
    float hi_z = uz * cos_a - u * sin_a;
    if (lo_z > 1e-4f)
      lo = p * (lo_a / lo_z);
    if (hi_z > 1e-4f)
      hi = p * (hi_a / hi_z);
  };
  float min_ndc_x = 0.0f, max_ndc_x = 0.0f;
  tangent_span(vc.x, p00, min_ndc_x, max_ndc_x);
  float min_ndc_y = 0.0f, max_ndc_y = 0.0f;
  tangent_span(vc.y, p11, min_ndc_y, max_ndc_y);

  float uv_min_x = ::std::clamp(min_ndc_x * 0.5f + 0.5f, 0.0f, 1.0f);
  float uv_max_x = ::std::clamp(max_ndc_x * 0.5f + 0.5f, 0.0f, 1.0f);
  float uv_min_y = ::std::clamp(min_ndc_y * 0.5f + 0.5f, 0.0f, 1.0f);
  float uv_max_y = ::std::clamp(max_ndc_y * 0.5f + 0.5f, 0.0f, 1.0f);
  if (uv_max_x <= uv_min_x || uv_max_y <= uv_min_y)
    return false;

  float z_near_sphere = z - r;
  float clip_z = proj_mat[2][2] * (-z_near_sphere) + proj_mat[3][2];
  float ndc_z_min = clip_z / z_near_sphere;
  float win_z_min = 0.5f * ndc_z_min + 0.5f;

  return vm_hiz_rect(hiz, uv_min_x, uv_min_y, uv_max_x, uv_max_y, win_z_min, false);
}

inline unsigned
vm_pack_stream_priority(float err_px) {
  return static_cast<unsigned>(::std::clamp(err_px * 1024.0f, 1.0f, 268435455.0f));
}

inline unsigned
vm_group_state(unsigned gid, unsigned const* page_table, unsigned group_bits_word_offset) {
  unsigned w = page_table[group_bits_word_offset + (gid >> 4)];
  return (w >> ((gid & 15u) * 2u)) & 3u;
}

inline vm_vec4
vm_transform_sphere(vm_vec4 sp, vm_mat4 const& model, float max_scale) {
  vm_vec4 wp = model * vm_vec4(sp.x, sp.y, sp.z, 1.0f);
  return vm_vec4(wp.x, wp.y, wp.z, sp.w * max_scale);
}

inline vm_vec3
vm_srgb_to_linear(vm_vec3 c) {
  auto one = [](float x) {
    return x <= 0.04045f ? x * 0.07739938f
                         : ::std::pow((x + 0.055f) * 0.9478673f, 2.4f);
  };
  return vm_vec3(one(c.x), one(c.y), one(c.z));
}

#define VM_SKY_POW_LUT(fn, exp)                                                \
  inline float const* fn##_tab() {                                             \
    constexpr unsigned n = 513u;                                               \
    static std::array<float, n> const lut = [] {                               \
      std::array<float, n> t{};                                                \
      for (unsigned i = 0; i < n; ++i)                                         \
        t[i] = ::std::pow(float(i) / float(n - 1u), exp);                      \
      return t;                                                                \
    }();                                                                       \
    return lut.data();                                                         \
  }                                                                             \
  inline float fn(float x) { return ::gl::lane::sample_lut(x, fn##_tab(), 513u); }

VM_SKY_POW_LUT(vm_pow_14, 1.4f)
VM_SKY_POW_LUT(vm_pow_145, 1.45f)
VM_SKY_POW_LUT(vm_pow_42, 4.2f)
#undef VM_SKY_POW_LUT

struct vm_trig64 {
  float c[64];
  float s[64];
};

inline vm_trig64 const&
vm_trig64_tab() {
  static vm_trig64 const t = [] {
    vm_trig64 r{};
    for (unsigned i = 0; i < 64u; ++i) {
      float const a = (float(i) + 0.5f) * 0.09817477f;
      r.c[i] = ::std::cos(a);
      r.s[i] = ::std::sin(a);
    }
    return r;
  }();
  return t;
}

inline float
vm_lin_depth(float d, vm_mat4 const& inv_proj) {
  float ndc_z = 2.0f * d - 1.0f;
  float den = inv_proj[2][3] * ndc_z + inv_proj[3][3];
  return den > 1e-6f ? 1.0f / den : 65500.0f;
}

inline vm_vec3
vm_eval_sky_base(vm_vec3 const& dir, vm_vec3 const& sun_dir) {
  float sun_dot = ::std::max(::gl::dot(dir, sun_dir), 0.0f);
  float const t = 1.0f - ::std::clamp(dir.y, 0.0f, 1.0f);
  vm_vec3 zenith(0.032f, 0.135f, 0.44f);
  vm_vec3 mid(0.15f, 0.34f, 0.64f);
  vm_vec3 dust_horiz(1.15f, 0.66f, 0.36f);
  vm_vec3 cool_horiz(0.52f, 0.56f, 0.68f);
  vm_vec3 sky = mix3(zenith, mid, vm_pow_145(t));
  vm_vec3 h_tint = mix3(cool_horiz, dust_horiz, vm_pow_14(sun_dot) * 0.78f + 0.22f);
  sky = mix3(sky, h_tint, vm_pow_42(t) * 0.88f);
  float sd2 = sun_dot * sun_dot;
  float glow6 = sd2 * sd2 * sd2 * 0.48f;
  return vm_vec3(sky.x + 1.65f * glow6, sky.y + 0.92f * glow6, sky.z + 0.40f * glow6);
}

inline vm_vec3
vm_eval_scene_sky(vm_vec3 const& dir, vm_vec3 const& sun_dir) {
  vm_vec3 sky = vm_eval_sky_base(dir, sun_dir);
  float sun_dot = ::std::max(::gl::dot(dir, sun_dir), 0.0f);
  float sd2 = sun_dot * sun_dot;
  float sd4 = sd2 * sd2;
  float sd8 = sd4 * sd4;
  float sd16 = sd8 * sd8;
  float sd32 = sd16 * sd16;
  float glow44 = sd32 * sd8 * sd4 * 1.10f;
  sky = vm_vec3(sky.x + 2.80f * glow44, sky.y + 1.72f * glow44, sky.z + 0.82f * glow44);
  float disk = smoothstep(0.9990f, 0.9998f, sun_dot);
  return vm_vec3(sky.x + 16.0f * disk, sky.y + 11.0f * disk, sky.z + 6.0f * disk);
}

inline vm_vec3
vm_eval_horizon_haze(vm_vec3 const& dir, vm_vec3 const& sun_dir) {
  return vm_eval_sky_base(dir, sun_dir);
}

inline float
vm_shadow_tap(float const* shadow_map, unsigned w, unsigned h, float su, float sv,
              float z_ref) {
  if (w == 0u || h == 0u)
    return 1.0f;
  auto at = [&](int x, int y) {
    unsigned cx = x < 0 ? 0u : (unsigned(x) >= w ? w - 1u : unsigned(x));
    unsigned cy = y < 0 ? 0u : (unsigned(y) >= h ? h - 1u : unsigned(y));
    return shadow_map[(h - 1u - cy) * w + cx] >= z_ref ? 1.0f : 0.0f;
  };
  return ::gl::lane::bilinear_clamped(at, w, h, su, sv, 1.0f);
}

inline float
vm_shadow_pcf(vm_vec3 const& world_pos, vm_vec3 const& n, vm_vec3 const& sun_dir,
              float const* shadow_map, unsigned shadow_w, unsigned shadow_h,
              vm_mat4 const& shadow_vp, float inv_shadow_size, float px, float py) {
  if (::gl::dot(n, sun_dir) <= -0.02f)
    return 0.0f;
  vm_vec3 bp(world_pos.x + n.x * 0.14f + sun_dir.x * 0.10f,
             world_pos.y + n.y * 0.14f + sun_dir.y * 0.10f,
             world_pos.z + n.z * 0.14f + sun_dir.z * 0.10f);
  vm_vec4 ndc4 = shadow_vp * vm_vec4(bp, 1.0f);
  float su = ndc4.x * 0.5f + 0.5f;
  float sv = 0.5f - ndc4.y * 0.5f;
  float dw = ndc4.z;
  float in_box = smoothstep(0.0f, 0.06f, su) * smoothstep(0.0f, 0.06f, 1.0f - su) *
                 smoothstep(0.0f, 0.06f, sv) * smoothstep(0.0f, 0.06f, 1.0f - sv) *
                 (dw >= 0.0f && dw <= 1.0f ? 1.0f : 0.0f);
  if (in_box <= 0.001f)
    return 1.0f;
  float z_ref = 0.5f * dw + 0.5f - 0.000275f;
  float rad = inv_shadow_size * 1.65f;
  unsigned ti = unsigned(::gl::lane::ign(px, py) * 64.0f) & 63u;
  vm_trig64 const& tr = vm_trig64_tab();
  float ca = tr.c[ti] * rad;
  float sa = tr.s[ti] * rad;
  float cu = ::std::clamp(su, 0.002f, 0.998f);
  float cv = ::std::clamp(sv, 0.002f, 0.998f);
  float sum = vm_shadow_tap(shadow_map, shadow_w, shadow_h, cu, cv, z_ref);
  sum += vm_shadow_tap(shadow_map, shadow_w, shadow_h, cu + ca, cv + sa, z_ref);
  sum += vm_shadow_tap(shadow_map, shadow_w, shadow_h, cu - ca, cv - sa, z_ref);
  sum += vm_shadow_tap(shadow_map, shadow_w, shadow_h, cu - sa, cv + ca, z_ref);
  sum += vm_shadow_tap(shadow_map, shadow_w, shadow_h, cu + sa, cv - ca, z_ref);
  return mix(1.0f, sum * 0.2f, in_box);
}

inline vm_vec3
vm_eval_sun_cook_torrance(vm_vec3 const& n, vm_vec3 const& v, vm_vec3 const& sun_dir,
                          vm_vec3 const& albedo, float roughness_in, float norm_var,
                          vm_vec3 const& f0, vm_vec3 const& sun_col, float sun_vis) {
  float ndotl = ::std::max(::gl::dot(n, sun_dir), 0.0f);
  if (ndotl <= 0.0f || sun_vis <= 0.001f)
    return vm_vec3(0.0f);
  float variance = ::std::clamp(norm_var, 0.0f, 0.30f);
  float roughness = ::std::sqrt(::std::clamp(roughness_in * roughness_in + variance, 0.06f, 0.96f));
  float ndotv = ::std::max(::gl::dot(n, v), 0.001f);
  vm_vec3 h = ::gl::normalize(v + sun_dir);
  float ndoth = ::std::max(::gl::dot(n, h), 0.0f);
  float vdoth = ::std::max(::gl::dot(v, h), 0.0f);
  float a = roughness * roughness;
  float a2 = a * a;
  float k = (roughness + 1.0f) * (roughness + 1.0f) * 0.125f;
  float denom_d = ndoth * ndoth * (a2 - 1.0f) + 1.0f;
  float d = a2 / (3.14159265f * denom_d * denom_d + 1e-5f);
  float inv_k = 1.0f - k;
  float vis_smith = 0.25f / ::std::max((ndotv * inv_k + k) * (ndotl * inv_k + k), 1e-5f);
  float f1 = 1.0f - vdoth;
  float f2 = f1 * f1;
  vm_vec3 fres = f0 + (vm_vec3(1.0f) - f0) * (f2 * f2 * f1);
  vm_vec3 spec = (d * vis_smith) * fres;
  vm_vec3 kd = vm_vec3(1.0f) - fres;
  return (kd * albedo * 0.318309886f + spec) * sun_col * (ndotl * sun_vis);
}

inline vm_vec3
vm_shade_surface_core(vm_vec3 const& world_pos, vm_vec3 const& n, vm_vec3 const& albedo,
                      vm_vec3 const& f0, float roughness, float norm_var,
                      float ao_combined, float sun_vis, vm_vec3 const& cam_pos,
                      vm_vec3 const& sun_dir, float fog_start) {
  vm_vec3 to_cam = cam_pos - world_pos;
  float dist = ::gl::length(to_cam);
  vm_vec3 v = to_cam / ::std::max(dist, 0.001f);
  vm_vec3 sun_col(5.40f, 3.65f, 2.02f);
  vm_vec3 lo =
      vm_eval_sun_cook_torrance(n, v, sun_dir, albedo, roughness, norm_var, f0, sun_col, sun_vis);
  float outside_factor = 1.0f - smoothstep(-28.0f, -10.0f, world_pos.z);
  vm_vec3 sky_col = mix3(vm_vec3(0.018f, 0.036f, 0.082f), vm_vec3(0.11f, 0.21f, 0.42f),
                         outside_factor);
  vm_vec3 sky_fill = sky_col * ::std::clamp(n.y * 0.5f + 0.5f, 0.06f, 1.0f);
  vm_vec3 floor_bounce = vm_vec3(0.34f, 0.14f, 0.062f) *
                         ::std::clamp(-n.y * 0.6f + 0.45f, 0.0f, 1.0f) *
                         (0.35f + 0.65f * outside_factor);
  static vm_vec3 const portal_dir = ::gl::normalize(vm_vec3(0.08f, -0.15f, -0.98f));
  vm_vec3 portal_bounce = vm_vec3(0.42f, 0.17f, 0.075f) *
                          ::std::max(::gl::dot(n, portal_dir) * 0.55f + 0.45f, 0.0f);
  vm_vec3 bounce_spot(0.4f, 0.8f, -4.5f);
  vm_vec3 to_bounce = bounce_spot - world_pos;
  float b_dist = ::gl::length(to_bounce);
  vm_vec3 b_dir = to_bounce / ::std::max(b_dist, 0.25f);
  float b_atten = 1.0f / (1.0f + b_dist * b_dist * 0.018f);
  float b_ndot = ::std::max(::gl::dot(n, b_dir) * 0.65f + 0.35f, 0.0f);
  vm_vec3 cavern_sun_bounce = vm_vec3(1.28f, 0.68f, 0.32f) * b_atten * b_ndot * 1.15f;
  vm_vec3 indirect = (sky_fill + floor_bounce + portal_bounce * 0.42f + cavern_sun_bounce) *
                     albedo * ao_combined;
  float ndotv = ::std::max(::gl::dot(n, v), 0.001f);
  float r1 = 1.0f - ndotv;
  float r2 = r1 * r1;
  float rim = (r2 * r2) * ::std::max(::gl::dot(n, sun_dir) * 0.5f + 0.5f, 0.0f) *
              (0.08f + 0.42f * sun_vis);
  vm_vec3 color = lo + indirect + vm_vec3(1.05f, 0.52f, 0.18f) * rim * ao_combined * 0.28f;
  if (dist > fog_start) {
    vm_vec3 view_dir = -v;
    vm_vec3 haze = vm_eval_horizon_haze(
        ::gl::normalize(vm_vec3(view_dir.x, ::std::max(view_dir.y, 0.03f), view_dir.z)),
        sun_dir);
    vm_vec3 dust_col = mix3(vm_vec3(0.72f, 0.38f, 0.20f), haze * 0.58f, 0.42f);
    float fog_amt = ::std::clamp(
        (1.0f - ::std::exp(-(dist - fog_start) * 0.0022f)) * 0.48f, 0.0f, 0.48f);
    color = mix3(color, dust_col, fog_amt);
  }
  return color;
}

inline float
vm_sample_gtao(float const* ao_buf, unsigned half_w, unsigned half_h, float u, float v) {
  auto at = [&](int x, int y) {
    unsigned cx = x < 0 ? 0u : (unsigned(x) >= half_w ? half_w - 1u : unsigned(x));
    unsigned cy = y < 0 ? 0u : (unsigned(y) >= half_h ? half_h - 1u : unsigned(y));
    return ao_buf[cy * half_w + cx];
  };
  return ::gl::lane::bilinear_clamped(at, half_w, half_h, u, v, 1.0f);
}

inline vm_vec3
vm_bilinear_rgb(float const* buf, unsigned w, unsigned h, float u, float v) {
  auto at = [&](int x, int y) {
    unsigned cx = x < 0 ? 0u : (unsigned(x) >= w ? w - 1u : unsigned(x));
    unsigned cy = y < 0 ? 0u : (unsigned(y) >= h ? h - 1u : unsigned(y));
    unsigned o = (cy * w + cx) * 4u;
    return vm_vec3(buf[o], buf[o + 1], buf[o + 2]);
  };
  return ::gl::lane::bilinear_clamped(at, w, h, u, v, vm_vec3(0.0f));
}

inline vm_vec4
vm_sample_tex_grad(::gl::Texture2D const& tex, float u, float v, float du_dx, float dv_dx,
                   float du_dy, float dv_dy) {
  if (!tex.data || tex.width == 0u || tex.height == 0u)
    return vm_vec4(0.0f, 0.0f, 0.0f, 0.0f);
  float bw = float(tex.width), bh = float(tex.height);
  float rx = du_dx * bw, ry = dv_dx * bh;
  float ux = du_dy * bw, uy = dv_dy * bh;
  float rho2 = ::std::max(rx * rx + ry * ry, ux * ux + uy * uy);
  int level = 0;
  if (rho2 > 1.0f) {
    unsigned bits = ::std::bit_cast<unsigned>(rho2);
    int e = int(bits >> 23) - 127;
    level = e > 0 ? e >> 1 : 0;
  }
  int levels = tex.levels > 0 ? tex.levels : 1;
  if (level >= levels)
    level = levels - 1;
  if (level < 0)
    level = 0;
  void const* data = level > 0 ? tex.mip[level] : tex.data;
  unsigned lw = ::std::max(1u, unsigned(tex.width) >> level);
  unsigned lh = ::std::max(1u, unsigned(tex.height) >> level);
  float uu = u - ::std::floor(u);
  float vv = v - ::std::floor(v);
  float x = uu * float(lw) - 0.5f;
  float y = vv * float(lh) - 0.5f;
  int x0 = int(::std::floor(x)), y0 = int(::std::floor(y));
  float fx = x - float(x0), fy = y - float(y0);
  unsigned wx0 = x0 < 0 ? lw - 1u : unsigned(x0);
  unsigned wy0 = y0 < 0 ? lh - 1u : unsigned(y0);
  unsigned wx1 = wx0 + 1u;
  if (wx1 >= lw)
    wx1 = 0u;
  unsigned wy1 = wy0 + 1u;
  if (wy1 >= lh)
    wy1 = 0u;
  auto fetch = [&](unsigned xi, unsigned yi) -> vm_vec4 {
    std::size_t o = (std::size_t(yi) * lw + xi) * 4u;
    if (tex.format == ::gl::TextureFormat::RGBA32F) {
      float const* p = static_cast<float const*>(data) + o;
      return vm_vec4(p[0], p[1], p[2], p[3]);
    }
    unsigned char const* p = static_cast<unsigned char const*>(data) + o;
    return vm_vec4(float(p[0]), float(p[1]), float(p[2]), float(p[3])) / 255.0f;
  };
  vm_vec4 a = fetch(wx0, wy0), b = fetch(wx1, wy0);
  vm_vec4 c = fetch(wx0, wy1), d = fetch(wx1, wy1);
  vm_vec4 top = a + (b - a) * fx;
  vm_vec4 bot = c + (d - c) * fx;
  return top + (bot - top) * fy;
}

inline vm_vec3
vm_perturb_normal_cotangent(vm_vec3 const& n, vm_vec3 const& dp1, vm_vec3 const& dp2,
                            float duv1_x, float duv1_y, float duv2_x, float duv2_y,
                            vm_vec3 const& map_n) {
  vm_vec3 dp2perp = ::gl::cross(dp2, n);
  vm_vec3 dp1perp = ::gl::cross(n, dp1);
  vm_vec3 t(dp2perp.x * duv1_x + dp1perp.x * duv2_x,
            dp2perp.y * duv1_x + dp1perp.y * duv2_x,
            dp2perp.z * duv1_x + dp1perp.z * duv2_x);
  vm_vec3 b(dp2perp.x * duv1_y + dp1perp.x * duv2_y,
            dp2perp.y * duv1_y + dp1perp.y * duv2_y,
            dp2perp.z * duv1_y + dp1perp.z * duv2_y);
  float invmax = 1.0f / ::std::sqrt(::std::max(::gl::dot(t, t), ::gl::dot(b, b)) + 1e-8f);
  return ::gl::normalize(t * (invmax * map_n.x) + b * (invmax * map_n.y) + n * map_n.z);
}

template<typename T>
struct VmReset {
  COMPUTE_SHADER(VmReset, T, 64, 1, 1);
  UNIFORM(u, vm_scene_uniforms);
  BUFFER(ctrl, vm_scene_control*);
  BUFFER(tile_args, ::gl::MeshTasksIndirect*);
  void main() {
    if (gl_LocalInvocationIndex == 0)
      *ctrl = {};
    if (gl_LocalInvocationIndex < 31u) {
      tile_args[gl_LocalInvocationIndex].task_count = 0;
      tile_args[gl_LocalInvocationIndex].base_instance = 0;
    }
  }
};
using VmResetProgram = ::gl::ComputeProgram<float, VmReset>;

inline bool
vm_pack_visible_cluster(unsigned cid, unsigned vis_slot, unsigned slot,
                        unsigned cluster_data_off, unsigned tri_cnt,
                        vm_scene_uniforms const& u, unsigned const* clusters_raw,
                        unsigned const* page_pool, vm_visible_cluster* visible_list,
                        vm_scene_control* ctrl) {
  unsigned max_vis = u.max_visible;
  unsigned vis_idx = ::gl::atomicAdd(&ctrl->total_vis_clusters, 1u);
  if (vis_idx >= max_vis)
    return false;

  unsigned page_stride_words = u.page_stride_words;
  unsigned cluster_base_word = slot * page_stride_words + cluster_data_off;
  bool has_uvs = u.has_uvs != 0u;
  unsigned h0 = page_pool[cluster_base_word + 0u];
  unsigned h1 = page_pool[cluster_base_word + 1u];
  unsigned h2 = page_pool[cluster_base_word + 2u];
  unsigned uv_min = 0, bu = 0, bv = 0;
  if (has_uvs) {
    uv_min = page_pool[cluster_base_word + 3u];
    unsigned h4 = page_pool[cluster_base_word + 4u];
    bu = h4 & 31u;
    bv = (h4 >> 5) & 31u;
  }
  unsigned bx = (h1 >> 16) & 31u;
  unsigned by = (h1 >> 21) & 31u;
  unsigned bz = (h1 >> 26) & 31u;
  unsigned vert_bits = bx + by + bz + (has_uvs ? 16u : 22u) + bu + bv;
  unsigned h2_packed = (h2 & 0xFFFF00FFu) | ((vert_bits & 0xFFu) << 8);
  unsigned data_base_word = cluster_base_word + (has_uvs ? 5u : 3u);
  unsigned global_inst_idx = u.global_inst_offset + vis_slot;
  unsigned group_id_plus_1 = (u.group_index + 1u) & 31u;
  unsigned vert_count =
      clusters_raw[u.total_clusters * 6u + cid * 14u + 13u] & 0xFFFFu;

  visible_list[vis_idx].cluster_id = cid;
  visible_list[vis_idx].global_inst_and_vert =
      ((bu & 31u) << 23) | ((vert_count & 511u) << 14) | (global_inst_idx & 0x3FFFu);
  visible_list[vis_idx].inst_and_tri =
      ((bv & 31u) << 25) | (group_id_plus_1 << 20) | ((tri_cnt & 0xFFu) << 12) |
      (vis_slot & 0xFFFu);
  visible_list[vis_idx].data_base_word = data_base_word;
  visible_list[vis_idx].h0 = h0;
  visible_list[vis_idx].h1 = h1;
  visible_list[vis_idx].h2_packed = h2_packed;
  visible_list[vis_idx].uv_min = uv_min;
  return true;
}

inline void
vm_request_group(vm_scene_control* ctrl, unsigned* group_requests, unsigned grp,
                 unsigned prio) {
  if (::gl::atomicMax(&group_requests[grp], prio) == 0u)
    ::gl::atomicAdd(&ctrl->requested_groups, 1u);
}

inline void
vm_record_visible_stats(vm_scene_control* ctrl, unsigned tri_cnt, bool is_fallback) {
  ::gl::atomicAdd(&ctrl->visible_clusters, 1u);
  ::gl::atomicAdd(&ctrl->visible_triangles, tri_cnt);
  if (is_fallback)
    ::gl::atomicAdd(&ctrl->fallback_clusters, 1u);
}

template<typename T>
struct VmCullScene {
  COMPUTE_SHADER(VmCullScene, T, 1, 1, 1);
  UNIFORM(u, vm_scene_uniforms);
  BUFFER(clusters_raw, unsigned*);
  BUFFER(page_table, unsigned*);
  BUFFER(instances, vm_mesh_instance*);
  BUFFER(visible_list, vm_visible_cluster*);
  BUFFER(ctrl, vm_scene_control*);
  BUFFER(group_requests, unsigned*);
  BUFFER(page_last_used, unsigned*);
  BUFFER(page_pool, unsigned*);
  BUFFER(occ_candidates, vm_occ_candidate*);
  IMAGE(hiz_prev, ::gl::Image2D);

  UNIFORM(warmup, unsigned);

  void main() {
    unsigned start = gl_WorkGroupID.x * 64u;
    for (unsigned i = start; i < start + 64u; ++i)
      select_cluster(i);
  }

  void select_cluster(unsigned cid) {
    unsigned vis_slot = gl_GlobalInvocationID.y;
    unsigned total_clusters = u.total_clusters;
    unsigned instance_count = static_cast<unsigned>(u.instance_count);
    if (cid >= total_clusters || vis_slot >= instance_count)
      return;
    unsigned flags = u.flags;
    unsigned frame_index = u.frame_index;
    bool enable_hiz = (flags & 16u) != 0u;
    bool prev_hiz_ready = (flags & 32u) != 0u;
    bool has_bypass = (flags & 256u) != 0u;
    bool no_feedback = (flags & 1024u) != 0u;
    bool waiting_hiz_warmup = enable_hiz && !prev_hiz_ready;

    unsigned hot_base = cid * 6u;
    unsigned lod_and_group = clusters_raw[hot_base + 5u];
    unsigned own_lod = lod_and_group & 0xFFu;
    unsigned own_group_id = (lod_and_group >> 8) & 0xFFFFFFu;

    vm_mesh_instance const& inst = instances[vis_slot];
    vm_mat4 model = inst.model;
    float sc = inst.inst_info.x;
    vm_vec3 inst_pos(model[3].x, model[3].y, model[3].z);
    vm_vec3 cull_cam_pos = u.cull_cam_pos;
    float error_threshold = u.error_threshold;
    float proj_scale = u.proj_scale;

    bool is_fallback = false;
    unsigned page_id = 0, slot = 0, cluster_data_off = 0, tri_cnt = 0;
    float own_err_px = 0.0f, parent_err_px = 0.0f;

    vm_vec4 parent_sphere(
        ::std::bit_cast<float>(clusters_raw[hot_base + 0u]),
        ::std::bit_cast<float>(clusters_raw[hot_base + 1u]),
        ::std::bit_cast<float>(clusters_raw[hot_base + 2u]),
        ::std::bit_cast<float>(clusters_raw[hot_base + 3u]));
    float parent_error = ::std::bit_cast<float>(clusters_raw[hot_base + 4u]);
    vm_vec4 w_parent = vm_transform_sphere(parent_sphere, model, sc);
    parent_err_px = vm_project_error(parent_error * sc, w_parent, cull_cam_pos, proj_scale);
    if (parent_err_px <= error_threshold) {
      if (!has_bypass ||
          (vm_group_state(own_group_id, page_table, u.group_bits_word_offset) & 2u) == 0u)
        return;
    }

    unsigned cold_base = total_clusters * 6u + cid * 14u;
    page_id = clusters_raw[cold_base + 10u] & 0xFFFFu;
    slot = page_table[page_id];
    unsigned own_state = vm_group_state(own_group_id, page_table, u.group_bits_word_offset);
    bool own_grp_ready = (own_state & 1u) != 0u;
    if (slot == vm_page_not_resident_u && own_grp_ready)
      return;
    bool is_ready = (slot != vm_page_not_resident_u) && own_grp_ready;

    vm_vec4 cull_sphere(
        ::std::bit_cast<float>(clusters_raw[cold_base + 0u]),
        ::std::bit_cast<float>(clusters_raw[cold_base + 1u]),
        ::std::bit_cast<float>(clusters_raw[cold_base + 2u]),
        ::std::bit_cast<float>(clusters_raw[cold_base + 3u]));
    vm_vec4 own_sphere(
        ::std::bit_cast<float>(clusters_raw[cold_base + 4u]),
        ::std::bit_cast<float>(clusters_raw[cold_base + 5u]),
        ::std::bit_cast<float>(clusters_raw[cold_base + 6u]),
        ::std::bit_cast<float>(clusters_raw[cold_base + 7u]));
    float own_error = ::std::bit_cast<float>(clusters_raw[cold_base + 8u]);
    unsigned normal_cone = clusters_raw[cold_base + 9u];
    unsigned child_group_id = clusters_raw[cold_base + 11u];
    cluster_data_off = clusters_raw[cold_base + 12u];
    tri_cnt = (clusters_raw[cold_base + 13u] >> 16) & 0x7FFFu;

    vm_vec4 w_own = vm_transform_sphere(own_sphere, model, sc);
    own_err_px = vm_project_error(own_error * sc, w_own, cull_cam_pos, proj_scale);
    bool wants_finer = child_group_id != vm_invalid_group_u &&
        (own_err_px > error_threshold ||
         (has_bypass &&
       (vm_group_state(child_group_id, page_table, u.group_bits_word_offset) & 2u) != 0u));

    vm_vec4 w_cull = vm_transform_sphere(cull_sphere, model, sc);

    if (warmup) {
      bool child_ready = child_group_id != vm_invalid_group_u &&
          (vm_group_state(child_group_id, page_table, u.group_bits_word_offset) & 1u) != 0u;
      bool needs_req = (!is_ready && !wants_finer) || (is_ready && wants_finer && !child_ready);
      bool renderable_leaf = is_ready && (!wants_finer || !child_ready);
      if (!needs_req && !renderable_leaf)
        return;
      if ((flags & 1u) != 0u && !vm_sphere_in_frustum(w_cull, u.frustum, 1.0f))
        return;
      if ((flags & 2u) != 0u &&
          vm_is_backface_culled(cull_sphere, normal_cone, inst.normal_mat, inst_pos,
                                cull_cam_pos))
        return;
      if (enable_hiz &&
          vm_is_occluded_by_hiz(w_cull, hiz_prev, u.cur_view, u.cur_proj, u.near_plane, flags,
                                1.0f))
        return;
      if (no_feedback)
        return;
      if (renderable_leaf)
        ::gl::atomicMax(&page_last_used[page_id], frame_index);
      if (!is_ready)
        vm_request_group(ctrl, group_requests, own_group_id,
                         vm_pack_stream_priority(parent_err_px) | 0x80000000u);
      else if (wants_finer)
        vm_request_group(ctrl, group_requests, child_group_id,
                         vm_pack_stream_priority(own_err_px));
      return;
    }

    if (!is_ready) {
      if (waiting_hiz_warmup || no_feedback)
        return;
      if (wants_finer)
        return;
      if ((flags & 1u) != 0u && !vm_sphere_in_frustum(w_cull, u.frustum, 1.0f))
        return;
      if ((flags & 2u) != 0u &&
          vm_is_backface_culled(cull_sphere, normal_cone, inst.normal_mat, inst_pos,
                                cull_cam_pos))
        return;
      if (enable_hiz && prev_hiz_ready &&
          vm_is_occluded_by_hiz(w_cull, hiz_prev, u.prev_view, u.prev_proj, u.near_plane,
                                flags, vm_hiz_radius_scale(flags)))
        return;
      vm_request_group(ctrl, group_requests, own_group_id,
                       vm_pack_stream_priority(parent_err_px) | 0x80000000u);
      return;
    }

    if (wants_finer) {
      if ((vm_group_state(child_group_id, page_table, u.group_bits_word_offset) & 1u) != 0u)
        return;
      is_fallback = true;
    }
    if ((flags & 1u) != 0u && !vm_sphere_in_frustum(w_cull, u.frustum, 1.0f)) {
      ::gl::atomicAdd(&ctrl->frustum_culled, 1u);
      return;
    }
    if ((flags & 2u) != 0u &&
        vm_is_backface_culled(cull_sphere, normal_cone, inst.normal_mat, inst_pos,
                              cull_cam_pos)) {
      ::gl::atomicAdd(&ctrl->backface_culled, 1u);
      return;
    }
    if (enable_hiz && prev_hiz_ready &&
        vm_is_occluded_by_hiz(w_cull, hiz_prev, u.prev_view, u.prev_proj, u.near_plane,
                              flags, vm_hiz_radius_scale(flags))) {
      if ((flags & 128u) != 0u) {
        ::gl::atomicAdd(&ctrl->occluded_culled, 1u);
      } else {
        unsigned occ_idx = ::gl::atomicAdd(&ctrl->occluded_count, 1u);
        if (occ_idx < u.max_visible)
          occ_candidates[occ_idx] = vm_occ_candidate{cid, vis_slot,
              is_fallback ? child_group_id : own_group_id,
              is_fallback ? vm_pack_stream_priority(own_err_px) : 0u,
              is_fallback ? 1u : 0u};
      }
      return;
    }

    if (!waiting_hiz_warmup && !no_feedback)
      ::gl::atomicMax(&page_last_used[page_id], frame_index);
    if (is_fallback && !waiting_hiz_warmup && !no_feedback)
      vm_request_group(ctrl, group_requests, child_group_id,
                       vm_pack_stream_priority(own_err_px));
    if (vm_pack_visible_cluster(cid, vis_slot, slot, cluster_data_off, tri_cnt, u,
                                clusters_raw, page_pool, visible_list, ctrl))
      vm_record_visible_stats(ctrl, tri_cnt, is_fallback);
  }

};
using VmCullSceneProgram = ::gl::ComputeProgram<float, VmCullScene>;

template<typename T>
struct VmTriCullPrepare {
  COMPUTE_SHADER(VmTriCullPrepare, T, 1, 1, 1);
  UNIFORM(u, vm_scene_uniforms);
  BUFFER(ctrl, vm_scene_control*);
  BUFFER(tri_cull_args, ::gl::DispatchIndirect*);
  BUFFER(vis_args, ::gl::MeshTasksIndirect*);
  UNIFORM(tri_phase, unsigned);
  void main() {
    unsigned total = ctrl->total_vis_clusters;
    unsigned max_vis = u.max_visible;
    unsigned end = ::std::min(total, max_vis);
    unsigned start = tri_phase ? ctrl->p1_vis_count : 0u;
    ctrl->vis_start_idx = start;
    ctrl->clamped_vis_clusters = end;
    if (!tri_phase) {
      ctrl->p1_vis_count = end;
      ctrl->total_surv_tris = 0u;
      vis_args->base_instance = 0u;
    } else {
      vis_args->base_instance = ::std::min(ctrl->total_surv_tris, u.max_surv_tris);
    }
    unsigned cnt = (end > start) ? (end - start) : 0u;
    tri_cull_args->x = ::std::min(cnt, 65535u);
    tri_cull_args->y = 1u;
    tri_cull_args->z = 1u;
  }
};
using VmTriCullPrepareProgram = ::gl::ComputeProgram<float, VmTriCullPrepare>;

template<typename T>
struct VmTriCull {
  COMPUTE_SHADER(VmTriCull, T, 1, 1, 1);
  UNIFORM(u, vm_scene_uniforms);
  BUFFER(visible_list, vm_visible_cluster*);
  BUFFER(page_pool, unsigned*);
  BUFFER(inst_mvp_norm, vm_mat4*);
  BUFFER(ctrl, vm_scene_control*);
  BUFFER(surv_tris, vm_surv_triangle*);
  IMAGE(hiz_cur, ::gl::Image2D);

  void main() {
    unsigned start_cl = ctrl->vis_start_idx;
    unsigned end_cl = ctrl->clamped_vis_clusters;
    float vp_w = u.viewport_w;
    float vp_h = u.viewport_h;
    bool do_tri_hiz = start_cl == 0u && (u.flags & 48u) == 48u &&
                      (u.flags & 2048u) != 0u;
    unsigned max_surv = u.max_surv_tris;

    for (unsigned vis_idx = start_cl + gl_WorkGroupID.x; vis_idx < end_cl;
         vis_idx += 65535u) {
      vm_visible_cluster const vis = visible_list[vis_idx];
      unsigned global_inst_idx = vis.global_inst_and_vert & 0x3FFFu;
      unsigned vert_count = ::std::min(256u, (vis.global_inst_and_vert >> 14) & 511u);
      unsigned tri_count = ::std::min(128u, (vis.inst_and_tri >> 12) & 0xFFu);
      unsigned group_id_plus_1 = (vis.inst_and_tri >> 20) & 31u;
      unsigned data_base_word = vis.data_base_word;
      unsigned h0 = vis.h0, h1 = vis.h1, h2p = vis.h2_packed;

      vm_cluster_words cw = vm_parse_cluster_words(h0, h1, h2p);
      unsigned idx_bits = cw.idx_bits, tri_delta_bits = cw.tri_delta_bits;
      unsigned vert_bits = cw.vert_bits, tri_bit_off = cw.tri_bit_off;

      vm_mat4 mvp = inst_mvp_norm[global_inst_idx];

      vm_vec4 pos[256];
      for (unsigned vi = 0; vi < vert_count; ++vi) {
        vm_grid_pos gp = vm_decode_grid_pos(page_pool, data_base_word, vi, vert_bits, cw);
        vm_vec4 cp = mvp * vm_vec4(static_cast<float>(gp.x), static_cast<float>(gp.y),
                                   static_cast<float>(gp.z), 1.0f);
        if (cp.w > 1e-4f) {
          float inv_w = 1.0f / cp.w;
          pos[vi] = vm_vec4(cp.x * inv_w, cp.y * inv_w, 0.5f * (cp.z * inv_w) + 0.5f,
                            cp.w);
        } else {
          pos[vi] = cp;
        }
      }

      unsigned keep_vis[128], keep_idx[128];
      unsigned cnt = 0u;
      for (unsigned t = 0; t < tri_count; ++t) {
        unsigned tri_bits = idx_bits + 2u * tri_delta_bits;
        unsigned t_bit_pos = tri_bit_off + t * tri_bits;
        unsigned t_raw = vm_read_pool_u32(page_pool, data_base_word, t_bit_pos);
        unsigned i0, i1, i2;
        vm_decode_tri_indices(t_raw, idx_bits, tri_delta_bits, i0, i1, i2);

        if (i0 >= vert_count || i1 >= vert_count || i2 >= vert_count)
          continue;
        vm_vec4 p0 = pos[i0], p1 = pos[i1], p2 = pos[i2];
        if (p0.w > 1e-4f && p1.w > 1e-4f && p2.w > 1e-4f) {
          float det = (p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x);
          if (det <= 0.0f)
            continue;
          float x0 = ::std::min({p0.x, p1.x, p2.x}) * 0.5f + 0.5f;
          float x1 = ::std::max({p0.x, p1.x, p2.x}) * 0.5f + 0.5f;
          float y0 = ::std::min({p0.y, p1.y, p2.y}) * 0.5f + 0.5f;
          float y1 = ::std::max({p0.y, p1.y, p2.y}) * 0.5f + 0.5f;
          float z0 = ::std::min({p0.z, p1.z, p2.z});
          if (x1 < 0.0f || x0 > 1.0f || y1 < 0.0f || y0 > 1.0f || z0 > 1.0f ||
              ::std::max({p0.z, p1.z, p2.z}) < 0.0f)
            continue;
          if (::std::ceil(x0 * vp_w - 0.504f) > ::std::floor(x1 * vp_w - 0.496f) ||
              ::std::ceil(y0 * vp_h - 0.504f) > ::std::floor(y1 * vp_h - 0.496f))
            continue;
          if (do_tri_hiz && vm_hiz_rect(hiz_cur, ::std::max(x0, 0.0f), ::std::max(y0, 0.0f),
                                         ::std::min(x1, 1.0f), ::std::min(y1, 1.0f), z0, true))
            continue;
        }
        keep_vis[cnt] = (group_id_plus_1 << 27) | (vis_idx << 7) | t;
        keep_idx[cnt] = i0 | (i1 << 10) | (i2 << 20);
        ++cnt;
      }
      if (cnt == 0u)
        continue;
      unsigned base = ::gl::atomicAdd(&ctrl->total_surv_tris, cnt);
      unsigned dropped = 0u;
      for (unsigned k = 0; k < cnt; ++k) {
        unsigned dst = base + k;
        if (dst < max_surv)
          surv_tris[dst] = vm_surv_triangle{keep_vis[k], keep_idx[k]};
        else
          ++dropped;
      }
      if (dropped != 0u)
        ::gl::atomicAdd(&ctrl->overflow_tris, dropped);
    }
  }
};
using VmTriCullProgram = ::gl::ComputeProgram<float, VmTriCull>;

template<typename T>
struct VmVisFinalize {
  COMPUTE_SHADER(VmVisFinalize, T, 1, 1, 1);
  UNIFORM(u, vm_scene_uniforms);
  BUFFER(ctrl, vm_scene_control*);
  BUFFER(vis_args, ::gl::MeshTasksIndirect*);
  void main() {
    unsigned surv = ::std::min(ctrl->total_surv_tris, u.max_surv_tris);
    unsigned base = ::std::min(vis_args->base_instance, surv);
    ctrl->surv_total += surv - base;
    vis_args->task_count = vm_vis_batch_count(surv - base);
  }
};
using VmVisFinalizeProgram = ::gl::ComputeProgram<float, VmVisFinalize>;

template<typename T>
struct VmCullPhase2 {
  COMPUTE_SHADER(VmCullPhase2, T, 1, 1, 1);
  UNIFORM(u, vm_scene_uniforms);
  BUFFER(clusters_raw, unsigned*);
  BUFFER(page_table, unsigned*);
  BUFFER(instances, vm_mesh_instance*);
  BUFFER(visible_list, vm_visible_cluster*);
  BUFFER(ctrl, vm_scene_control*);
  BUFFER(group_requests, unsigned*);
  BUFFER(page_last_used, unsigned*);
  BUFFER(page_pool, unsigned*);
  BUFFER(occ_candidates, vm_occ_candidate*);
  IMAGE(hiz_cur, ::gl::Image2D);

  void main() {
    unsigned start = gl_WorkGroupID.x * 64u;
    for (unsigned i = start; i < start + 64u; ++i)
      select_cluster(i);
  }

  void select_cluster(unsigned cand) {
    unsigned count = ::std::min(ctrl->occluded_count, u.max_visible);
    if (cand >= count)
      return;
    vm_occ_candidate c = occ_candidates[cand];
    unsigned cid = c.cluster_id;
    unsigned vis_slot = c.global_inst;
    unsigned total_clusters = u.total_clusters;
    unsigned cold_base = total_clusters * 6u + cid * 14u;
    vm_vec4 cull_sphere(
        ::std::bit_cast<float>(clusters_raw[cold_base + 0u]),
        ::std::bit_cast<float>(clusters_raw[cold_base + 1u]),
        ::std::bit_cast<float>(clusters_raw[cold_base + 2u]),
        ::std::bit_cast<float>(clusters_raw[cold_base + 3u]));
    vm_mesh_instance const& inst = instances[vis_slot];
    vm_vec4 w_cull = vm_transform_sphere(cull_sphere, inst.model, inst.inst_info.x);
    if (vm_is_occluded_by_hiz(w_cull, hiz_cur, u.cur_view, u.cur_proj, u.near_plane, u.flags,
                              1.0f)) {
      ::gl::atomicAdd(&ctrl->occluded_culled, 1u);
      return;
    }
    bool no_feedback = (u.flags & 1024u) != 0u;
    unsigned page_id = clusters_raw[cold_base + 10u] & 0xFFFFu;
    unsigned cluster_data_off = clusters_raw[cold_base + 12u];
    unsigned tri_cnt = (clusters_raw[cold_base + 13u] >> 16) & 0x7FFFu;
    if (!no_feedback)
      ::gl::atomicMax(&page_last_used[page_id], u.frame_index);
    if (c.is_fallback != 0u && !no_feedback)
      vm_request_group(ctrl, group_requests, c.group_id, c.priority);
    unsigned slot = page_table[page_id];
    if (!vm_pack_visible_cluster(cid, vis_slot, slot, cluster_data_off, tri_cnt, u,
                                 clusters_raw, page_pool, visible_list, ctrl))
      return;
    ::gl::atomicAdd(&ctrl->phase2_rescued, 1u);
    vm_record_visible_stats(ctrl, tri_cnt, c.is_fallback != 0u);
  }
};
using VmCullPhase2Program = ::gl::ComputeProgram<float, VmCullPhase2>;


template<typename T>
struct VmTileClassify {
  COMPUTE_SHADER(VmTileClassify, T, 1, 1, 1);
  UNIFORM(u, vm_scene_uniforms);
  BUFFER(vis_buf, unsigned*);
  BUFFER(tile_list, unsigned*);
  BUFFER(tile_args, ::gl::MeshTasksIndirect*);

  void main() {
    unsigned width = static_cast<unsigned>(u.viewport_w);
    unsigned height = static_cast<unsigned>(u.viewport_h);
    unsigned base_x = gl_WorkGroupID.x * 8u;
    unsigned base_y = gl_WorkGroupID.y * 8u;
    unsigned mask = 0u;
    for (unsigned ly = 0; ly < 8u && base_y + ly < height; ++ly)
      for (unsigned lx = 0; lx < 8u && base_x + lx < width; ++lx) {
        unsigned v = vis_buf[(base_y + ly) * width + base_x + lx];
        if (v != 0u) {
          unsigned g_idx = (v >> 27);
          if (g_idx != 0u && g_idx <= 32u)
            mask |= 1u << (g_idx - 1u);
        }
      }
    unsigned tile_stride = ((width + 7u) >> 3u) * ((height + 7u) >> 3u);
    for (unsigned lid = 0; lid < 32u; ++lid) {
      if (((mask >> lid) & 1u) != 0u) {
        unsigned slot = ::gl::atomicAdd(&tile_args[lid].task_count, 1u);
        if (slot < tile_stride)
          tile_list[lid * tile_stride + slot] = (gl_WorkGroupID.x << 16) | gl_WorkGroupID.y;
      }
    }
  }
};
using VmTileClassifyProgram = ::gl::ComputeProgram<float, VmTileClassify>;

template<typename Shader>
void vm_screen_tile(Shader& shader) {
  unsigned x0 = shader.gl_WorkGroupID.x * 8u;
  unsigned y0 = shader.gl_WorkGroupID.y * 8u;
  for (unsigned y = y0; y < y0 + 8u; ++y)
    for (unsigned x = x0; x < x0 + 8u; ++x)
      shader.pixel(x, y);
}

template<typename T>
struct VmGtaoDepthPrep {
  COMPUTE_SHADER(VmGtaoDepthPrep, T, 1, 1, 1);
  UNIFORM(u, vm_scene_uniforms);
  BUFFER(depth_buf, float const*);
  BUFFER(z_out, float*);

  void main() {
    vm_screen_tile(*this);
  }

  void pixel(unsigned gx, unsigned gy) {
    unsigned half_w = u.ao_half_w;
    unsigned half_h = u.ao_half_h;
    if (gx >= half_w || gy >= half_h)
      return;
    unsigned w = static_cast<unsigned>(u.viewport_w);
    unsigned h = static_cast<unsigned>(u.viewport_h);
    unsigned sx = ::std::min(2u * gx, w - 1u);
    unsigned py = ::std::min(2u * gy, h - 1u);
    float d = depth_buf[(h - 1u - py) * w + sx];
    if (d >= 0.99999f) {
      z_out[gy * half_w + gx] = 65500.0f;
      return;
    }
    float z0 = vm_lin_depth(d, u.inv_proj);
    z_out[gy * half_w + gx] = z0 >= 60000.0f ? 65500.0f : ::std::max(z0, 0.1f);
  }
};
using VmGtaoDepthPrepProgram = ::gl::ComputeProgram<float, VmGtaoDepthPrep>;

inline void vm_gtao_lane(vm_scene_uniforms const& u, float const* z_in, float* ao_out,
                         unsigned gx0, unsigned gy, unsigned half_w, unsigned half_h) {
  using namespace ::gl::lane;
  alignas(32) float gxf[width];
  for (int i = 0; i < width; ++i)
    gxf[i] = float(gx0 + i);
  f gx_f = pack(gxf);
  f gy_f = f(float(gy));
  unsigned idx0 = gy * half_w + gx0;
  f z0 = load(z_in + idx0);
  alignas(32) float z0v[width];
  z0.store(z0v);
  f one = f(1.0f);
  f all1 = ltf(f(0.0f), f(1.0f));
  bool any = false;
  for (int k = 0; k < width; ++k)
    if (z0v[k] < 60000.0f) {
      any = true;
      break;
    }
  if (!any) {
    one.store(ao_out + idx0);
    return;
  }
  float inv_hw_s = 1.0f / float(half_w);
  float inv_hh_s = 1.0f / float(half_h);
  f uv_x = (gx_f + f(0.5f)) * f(inv_hw_s);
  f uv_y = (gy_f + f(0.5f)) * f(inv_hh_s);
  float ip00 = u.inv_proj[0][0];
  float ip11 = u.inv_proj[1][1];
  f ndc_scale_x = f(2.0f * ip00);
  f ndc_scale_y = f(-2.0f * ip11);
  f base_ndc_x = uv_x * ndc_scale_x - f(ip00);
  f base_ndc_y = uv_y * ndc_scale_y + f(ip11);
  f hwf_m1 = f(float(half_w - 1u)), hhf_m1 = f(float(half_h - 1u));
  f nxm_f = max(gx_f - f(1.0f), f(0.0f));
  f nxp_f = min(gx_f + f(1.0f), hwf_m1);
  f nym_f = max(gy_f - f(1.0f), f(0.0f));
  f nyp_f = min(gy_f + f(1.0f), hhf_m1);
  alignas(32) unsigned ixm[width], ixp[width], iym[width], iyp[width];
  f2i(nxm_f).store(ixm);
  f2i(nxp_f).store(ixp);
  f2i(nym_f).store(iym);
  f2i(nyp_f).store(iyp);
  alignas(32) float zl[width], zr[width], zu[width], zd[width];
  for (int k = 0; k < width; ++k) {
    zl[k] = z_in[gy * half_w + ixm[k]];
    zr[k] = z_in[gy * half_w + ixp[k]];
    zu[k] = z_in[iym[k] * half_w + gx0 + k];
    zd[k] = z_in[iyp[k] * half_w + gx0 + k];
  }
  f z_l = pack(zl), z_r = pack(zr), z_u = pack(zu), z_d = pack(zd);
  f use_l = ltf(absf(z_l - z0), absf(z_r - z0));
  f use_u = ltf(absf(z_u - z0), absf(z_d - z0));
  f z_x = select(use_l, z_l, z_r);
  f z_y = select(use_u, z_u, z_d);
  f dstep_x = f((2.0f * ip00) * inv_hw_s);
  f dstep_y = f((-2.0f * ip11) * inv_hh_s);
  vec<3> p(base_ndc_x * z0, base_ndc_y * z0, -z0);
  vec<3> p_x((base_ndc_x + select(use_l, -dstep_x, dstep_x)) * z_x, base_ndc_y * z_x, -z_x);
  vec<3> p_y(base_ndc_x * z_y, (base_ndc_y + select(use_u, -dstep_y, dstep_y)) * z_y, -z_y);
  vec<3> d_px = select(use_l, p - p_x, p_x - p);
  vec<3> d_py = select(use_u, p - p_y, p_y - p);
  vec<3> cr(d_py.y * d_px.z - d_py.z * d_px.y, d_py.z * d_px.x - d_py.x * d_px.z,
            d_py.x * d_px.y - d_py.y * d_px.x);
  vec<3> n = cr / sqrt(dot(cr, cr));
  float radius_m = u.light_info.z;
  f max_r2 = f((radius_m * 1.8f) * (radius_m * 1.8f));
  f inv_falloff_r2 = f(1.0f / ((radius_m * 1.65f) * (radius_m * 1.65f)));
  float proj_scale = ::std::abs(ip00);
  f view_dist = max(z0, f(0.1f));
  f rad_den = max(view_dist * f(proj_scale) * f(2.0f), f(0.15f));
  f rad_raw = f(radius_m) / rad_den;
  f max_uv_rad = select(ltf(rad_raw, f(0.008f)), f(0.008f),
                        select(gtf(rad_raw, f(0.095f)), f(0.095f), rad_raw));
  f jitter = ign(gx_f, gy_f);
  float aspect = float(u.viewport_w) / ::std::max(float(u.viewport_h), 1.0f);
  alignas(32) unsigned tir[width];
  f2i(floorf(jitter * f(32.0f))).store(tir);
  vm_trig64 const& tr = vm_trig64_tab();
  alignas(32) float rx[width], ry[width];
  for (int k = 0; k < width; ++k) {
    unsigned t = tir[k] & 63u;
    rx[k] = tr.c[t];
    ry[k] = tr.s[t];
  }
  f rot_x = pack(rx), rot_y = pack(ry);
  f half_w_f = f(float(half_w)), half_h_f = f(float(half_h));
  f base_px = uv_x * half_w_f;
  f base_py = uv_y * half_h_f;
  f occ_sum = f(0.0f);
  for (int slice = 0; slice < 3; ++slice) {
    f dir_rad_x = rot_x * max_uv_rad;
    f dir_rad_y = rot_y * f(aspect) * max_uv_rad;
    f dir_ndc_x = dir_rad_x * ndc_scale_x;
    f dir_ndc_y = dir_rad_y * ndc_scale_y;
    f dir_px_x = dir_rad_x * half_w_f;
    f dir_px_y = dir_rad_y * half_h_f;
    f max_sin_p = f(0.0f), max_sin_n = f(0.0f);
    for (int si = 1; si <= 4; ++si) {
      f step_frac = (f(float(si)) - f(0.35f) + jitter * f(0.45f)) * f(0.25f);
      f s2 = step_frac * step_frac;
      for (int sign = 0; sign < 2; ++sign) {
        f sgn = f(sign == 0 ? 1.0f : -1.0f);
        f tx = base_px + sgn * dir_px_x * s2;
        f ty = base_py + sgn * dir_px_y * s2;
        f valid = select(ltf(tx, f(0.0f)), f(0.0f),
                         select(gtf(tx, half_w_f), f(0.0f),
                                select(ltf(ty, f(0.0f)), f(0.0f),
                                       select(gtf(ty, half_h_f), f(0.0f), all1))));
        f tcx = clamp(tx, f(0.0f), hwf_m1), tcy = clamp(ty, f(0.0f), hhf_m1);
        alignas(32) unsigned tix[width], tiy[width];
        f2i(floorf(tcx)).store(tix);
        f2i(floorf(tcy)).store(tiy);
        alignas(32) float szl[width];
        for (int k = 0; k < width; ++k)
          szl[k] = z_in[tiy[k] * half_w + tix[k]];
        f sz = select(valid, pack(szl), f(65500.0f));
        f ndc_tx = base_ndc_x + sgn * dir_ndc_x * s2;
        f ndc_ty = base_ndc_y + sgn * dir_ndc_y * s2;
        vec<3> diff(ndc_tx * sz - p.x, ndc_ty * sz - p.y, -sz - p.z);
        f d2 = diff.x * diff.x + diff.y * diff.y + diff.z * diff.z;
        f gate = select(gtf(d2, f(0.0004f)), ltf(d2, max_r2), f(0.0f));
        f nd = diff.x * n.x + diff.y * n.y + diff.z * n.z;
        f sin_h = nd / sqrt(d2);
        f fall_t = f(1.0f) - d2 * inv_falloff_r2;
        f fall = select(ltf(fall_t, f(0.0f)), f(0.0f),
                        select(gtf(fall_t, f(1.0f)), f(1.0f), fall_t));
        f contrib = max(sin_h - f(0.14f), f(0.0f)) * fall;
        f contrib_m = select(gtf(nd, f(0.0f)), select(gate, contrib, f(0.0f)), f(0.0f));
        if (sign == 0)
          max_sin_p = max(max_sin_p, contrib_m);
        else
          max_sin_n = max(max_sin_n, contrib_m);
      }
    }
    occ_sum = occ_sum + (max_sin_p + max_sin_n);
    f next_x = rot_x * f(0.5f) - rot_y * f(0.866025404f);
    f next_y = rot_x * f(0.866025404f) + rot_y * f(0.5f);
    rot_x = next_x;
    rot_y = next_y;
  }
  f raw_val = f(1.0f) - (occ_sum * f(1.0f / 6.0f)) * f(u.light_info.w);
  f raw_ao = select(ltf(raw_val, f(0.08f)), f(0.08f),
                    select(gtf(raw_val, f(1.0f)), f(1.0f), raw_val));
  f ao = raw_ao * mix(sqrt(raw_ao), raw_ao, f(0.30f));
  ao = select(ltf(z0, f(60000.0f)), ao, one);
  ao.store(ao_out + idx0);
}

template<typename T>
struct VmGtaoCompute {
  COMPUTE_SHADER(VmGtaoCompute, T, 1, 1, 1);
  UNIFORM(u, vm_scene_uniforms);
  BUFFER(z_in, float const*);
  BUFFER(ao_out, float*);

  void main() {
    unsigned half_w = u.ao_half_w;
    unsigned half_h = u.ao_half_h;
    unsigned x0 = gl_WorkGroupID.x * 8u;
    unsigned y0 = gl_WorkGroupID.y * 8u;
    for (unsigned y = y0; y < y0 + 8u && y < half_h; ++y) {
      for (unsigned x = x0; x < x0 + 8u; x += ::gl::lane::width) {
        if (x + ::gl::lane::width <= half_w) {
          vm_gtao_lane(u, z_in, ao_out, x, y, half_w, half_h);
          continue;
        }
        for (unsigned xx = x; xx < x0 + 8u && xx < half_w; ++xx)
          pixel(xx, y);
        break;
      }
    }
  }

  void pixel(unsigned gx, unsigned gy) {
    unsigned half_w = u.ao_half_w;
    unsigned half_h = u.ao_half_h;
    if (gx >= half_w || gy >= half_h)
      return;
    unsigned idx = gy * half_w + gx;
    float z0 = z_in[idx];
    if (z0 >= 60000.0f) {
      ao_out[idx] = 1.0f;
      return;
    }

    float inv_half_w = 1.0f / float(half_w);
    float inv_half_h = 1.0f / float(half_h);
    float uv_x = (float(gx) + 0.5f) * inv_half_w;
    float uv_y = (float(gy) + 0.5f) * inv_half_h;
    float ip00 = u.inv_proj[0][0];
    float ip11 = u.inv_proj[1][1];
    float ndc_scale_x = 2.0f * ip00;
    float ndc_scale_y = -2.0f * ip11;
    float base_ndc_x = uv_x * ndc_scale_x - ip00;
    float base_ndc_y = uv_y * ndc_scale_y + ip11;

    int gx_i = int(gx), gy_i = int(gy);
    int hw_i = int(half_w), hh_i = int(half_h);
    unsigned nxm = gx_i - 1 < 0 ? 0u : unsigned(gx_i - 1);
    unsigned nxp = gx_i + 1 >= hw_i ? unsigned(hw_i - 1) : unsigned(gx_i + 1);
    unsigned nym = gy_i - 1 < 0 ? 0u : unsigned(gy_i - 1);
    unsigned nyp = gy_i + 1 >= hh_i ? unsigned(hh_i - 1) : unsigned(gy_i + 1);
    float z_l = z_in[gy * half_w + nxm];
    float z_r = z_in[gy * half_w + nxp];
    float z_u = z_in[nym * half_w + gx];
    float z_d = z_in[nyp * half_w + gx];
    bool use_l = ::std::abs(z_l - z0) < ::std::abs(z_r - z0);
    bool use_u = ::std::abs(z_u - z0) < ::std::abs(z_d - z0);
    float z_x = use_l ? z_l : z_r;
    float z_y = use_u ? z_u : z_d;
    float dstep_x = ndc_scale_x * inv_half_w;
    float dstep_y = ndc_scale_y * inv_half_h;
    vm_vec3 p(base_ndc_x * z0, base_ndc_y * z0, -z0);
    vm_vec3 p_x((base_ndc_x + (use_l ? -dstep_x : dstep_x)) * z_x, base_ndc_y * z_x, -z_x);
    vm_vec3 p_y(base_ndc_x * z_y, (base_ndc_y + (use_u ? -dstep_y : dstep_y)) * z_y, -z_y);
    vm_vec3 d_px = use_l ? (p - p_x) : (p_x - p);
    vm_vec3 d_py = use_u ? (p - p_y) : (p_y - p);
    vm_vec3 n = ::gl::normalize(::gl::cross(d_py, d_px));

    float radius_m = u.light_info.z;
    float max_r2 = (radius_m * 1.8f) * (radius_m * 1.8f);
    float inv_falloff_r2 = 1.0f / ((radius_m * 1.65f) * (radius_m * 1.65f));
    float proj_scale = ::std::abs(ip00);
    float view_dist = ::std::max(z0, 0.1f);
    float max_uv_rad =
        ::std::clamp(radius_m / ::std::max(view_dist * proj_scale * 2.0f, 0.15f), 0.008f,
                     0.095f);

    float jitter = ::gl::lane::ign(float(gx), float(gy));
    float aspect = float(u.viewport_w) / ::std::max(float(u.viewport_h), 1.0f);
    unsigned ti = unsigned(jitter * 32.0f) & 63u;
    vm_trig64 const& tr = vm_trig64_tab();
    float rot_x = tr.c[ti];
    float rot_y = tr.s[ti];
    float occ_sum = 0.0f;
    float base_px = uv_x * float(half_w);
    float base_py = uv_y * float(half_h);
    float half_w_f = float(half_w);
    float half_h_f = float(half_h);
    for (int slice = 0; slice < 3; ++slice) {
      float dir_rad_x = rot_x * max_uv_rad;
      float dir_rad_y = rot_y * aspect * max_uv_rad;
      float dir_ndc_x = dir_rad_x * ndc_scale_x;
      float dir_ndc_y = dir_rad_y * ndc_scale_y;
      float dir_px_x = dir_rad_x * half_w_f;
      float dir_px_y = dir_rad_y * half_h_f;
      float max_sin_p = 0.0f;
      float max_sin_n = 0.0f;
      for (int si = 1; si <= 4; ++si) {
        float step_frac = (float(si) - 0.35f + jitter * 0.45f) * 0.25f;
        float s2 = step_frac * step_frac;
        for (int sign = 0; sign < 2; ++sign) {
          float sgn = sign == 0 ? 1.0f : -1.0f;
          float tx = base_px + sgn * dir_px_x * s2;
          float ty = base_py + sgn * dir_px_y * s2;
          if (tx < 0.0f || tx >= half_w_f || ty < 0.0f || ty >= half_h_f)
            continue;
          unsigned tpx = static_cast<unsigned>(tx);
          unsigned tpy = static_cast<unsigned>(ty);
          float sz = z_in[tpy * half_w + tpx];
          if (sz >= 60000.0f)
            continue;
          float ndc_tx = base_ndc_x + sgn * dir_ndc_x * s2;
          float ndc_ty = base_ndc_y + sgn * dir_ndc_y * s2;
          vm_vec3 diff(ndc_tx * sz - p.x, ndc_ty * sz - p.y, -sz - p.z);
          float d2 = diff.x * diff.x + diff.y * diff.y + diff.z * diff.z;
          if (d2 > 0.0004f && d2 < max_r2) {
            float nd = diff.x * n.x + diff.y * n.y + diff.z * n.z;
            if (nd > 0.0f) {
              float sin_h = nd / ::std::sqrt(d2);
              float contrib =
                  ::std::max(sin_h - 0.14f, 0.0f) *
                  ::std::clamp(1.0f - d2 * inv_falloff_r2, 0.0f, 1.0f);
              if (sign == 0)
                max_sin_p = ::std::max(max_sin_p, contrib);
              else
                max_sin_n = ::std::max(max_sin_n, contrib);
            }
          }
        }
      }
      occ_sum += max_sin_p + max_sin_n;
      float next_x = rot_x * 0.5f - rot_y * 0.866025404f;
      float next_y = rot_x * 0.866025404f + rot_y * 0.5f;
      rot_x = next_x;
      rot_y = next_y;
    }

    float raw_ao = ::std::clamp(1.0f - (occ_sum * (1.0f / 6.0f)) * u.light_info.w, 0.08f,
                                1.0f);
    float ao = raw_ao * mix(::std::sqrt(raw_ao), raw_ao, 0.30f);
    ao_out[idx] = ao;
  }
};
using VmGtaoComputeProgram = ::gl::ComputeProgram<float, VmGtaoCompute>;

template<typename T>
struct VmGtaoBlur {
  COMPUTE_SHADER(VmGtaoBlur, T, 1, 1, 1);
  UNIFORM(u, vm_scene_uniforms);
  BUFFER(ao_in, float const*);
  BUFFER(z_in, float const*);
  BUFFER(ao_out, float*);
  UNIFORM(dir, unsigned);

  void main() {
    vm_screen_tile(*this);
  }

  void pixel(unsigned gx, unsigned gy) {
    unsigned half_w = u.ao_half_w;
    unsigned half_h = u.ao_half_h;
    if (gx >= half_w || gy >= half_h)
      return;
    int dx = dir == 0u ? 1 : 0;
    int dy = dir == 0u ? 0 : 1;
    unsigned idx = gy * half_w + gx;
    float z0 = z_in[idx];
    if (z0 >= 60000.0f) {
      ao_out[idx] = 1.0f;
      return;
    }
    float ao0 = ao_in[idx];
    float inv_scale_z = 1.0f / ::std::max(z0 * 0.08f, 0.25f);
    float weights[4] = {0.34f, 0.25f, 0.14f, 0.06f};
    float acc = ao0 * weights[0];
    float w_sum = weights[0];
    for (unsigned k = 1; k <= 3; ++k) {
      int cx = int(gx) + dx * int(k);
      int cy = int(gy) + dy * int(k);
      cx = cx < 0 ? 0 : (cx >= int(half_w) ? int(half_w) - 1 : cx);
      cy = cy < 0 ? 0 : (cy >= int(half_h) ? int(half_h) - 1 : cy);
      unsigned i_hi = unsigned(cy) * half_w + unsigned(cx);
      int cx2 = int(gx) - dx * int(k);
      int cy2 = int(gy) - dy * int(k);
      cx2 = cx2 < 0 ? 0 : (cx2 >= int(half_w) ? int(half_w) - 1 : cx2);
      cy2 = cy2 < 0 ? 0 : (cy2 >= int(half_h) ? int(half_h) - 1 : cy2);
      unsigned i_lo = unsigned(cy2) * half_w + unsigned(cx2);
      float dz_hi = (z_in[i_hi] - z0) * inv_scale_z;
      float dw_hi = ::std::exp2(-(dz_hi * dz_hi) * 3.6067376f) * weights[k];
      acc += ao_in[i_hi] * dw_hi;
      w_sum += dw_hi;
      float dz_lo = (z_in[i_lo] - z0) * inv_scale_z;
      float dw_lo = ::std::exp2(-(dz_lo * dz_lo) * 3.6067376f) * weights[k];
      acc += ao_in[i_lo] * dw_lo;
      w_sum += dw_lo;
    }
    ao_out[idx] = acc / ::std::max(w_sum, 1e-4f);
  }
};
using VmGtaoBlurProgram = ::gl::ComputeProgram<float, VmGtaoBlur>;

template<typename T>
struct VmVolMarch {
  COMPUTE_SHADER(VmVolMarch, T, 1, 1, 1);
  UNIFORM(u, vm_scene_uniforms);
  BUFFER(depth_buf, float const*);
  BUFFER(shadow_map, float const*);
  BUFFER(vol_out, float*);

  void main() {
    vm_screen_tile(*this);
  }

  void pixel(unsigned gx, unsigned gy) {
    unsigned full_w = static_cast<unsigned>(u.viewport_w);
    unsigned full_h = static_cast<unsigned>(u.viewport_h);
    unsigned half_w = (full_w + 1u) >> 1u;
    unsigned half_h = (full_h + 1u) >> 1u;
    if (gx >= half_w || gy >= half_h)
      return;
    float uc = (float(gx) + 0.5f) / float(half_w);
    float vc = (float(gy) + 0.5f) / float(half_h);
    float fpx = uc * float(full_w);
    float fpy = vc * float(full_h);
    unsigned sx = ::std::min(full_w - 1u, static_cast<unsigned>(fpx));
    unsigned sy = ::std::min(full_h - 1u, static_cast<unsigned>(fpy));
    float d = depth_buf[(full_h - 1u - sy) * full_w + sx];
    unsigned o = (gy * half_w + gx) * 4u;

    float ndc_x = uc * 2.0f - 1.0f;
    float ndc_y = 1.0f - vc * 2.0f;
    float dc = ::std::min(d, 0.99995f);
    vm_vec4 p_hit = u.inv_view_proj * vm_vec4(ndc_x, ndc_y, 2.0f * dc - 1.0f, 1.0f);
    vm_vec3 world_hit(p_hit.x / p_hit.w, p_hit.y / p_hit.w, p_hit.z / p_hit.w);
    vm_vec3 ray_vec = world_hit - u.cam_pos;
    float hit_dist = ::gl::length(ray_vec);
    vm_vec3 ray_dir = ray_vec / ::std::max(hit_dist, 1e-4f);
    float march_dist = ::std::min(hit_dist, u.scene_info.w);

    float cos_theta = ::gl::dot(ray_dir, u.sun_dir);
    float g = 0.68f;
    float g2 = g * g;
    float denom = ::std::max(1.0f + g2 - 2.0f * g * cos_theta, 0.05f);
    float phase =
        (1.0f - g2) / (4.0f * 3.14159265f * denom * ::std::sqrt(denom)) * 1.55f + 0.07f;

    float jitter = ::gl::lane::ign(fpx, fpy);
    int num_steps = 20;
    float dt = march_dist / float(num_steps);
    float strength = u.scene_info.z;

    vm_vec4 s_cam = u.shadow_view_proj * vm_vec4(u.cam_pos, 1.0f);
    vm_vec4 s_dir = u.shadow_view_proj * vm_vec4(ray_dir * dt, 0.0f);
    float suv_x = s_cam.x * 0.5f + 0.5f + s_dir.x * 0.5f * jitter;
    float suv_y = 0.5f - s_cam.y * 0.5f - s_dir.y * 0.5f * jitter;
    float ref_z = 0.5f * s_cam.z + 0.5f - 0.0004f + 0.5f * s_dir.z * jitter;
    float uv_dir_x = s_dir.x * 0.5f;
    float uv_dir_y = -s_dir.y * 0.5f;
    float d_dir = 0.5f * s_dir.z;
    vm_vec3 w_step = ray_dir * dt;

    float clip_o[3] = {suv_x, suv_y, ref_z};
    float clip_d[3] = {uv_dir_x, uv_dir_y, d_dir};
    float clip_lo[3] = {0.005f, 0.005f, 0.5f};
    float clip_hi[3] = {0.995f, 0.995f, 1.0f};
    float t_lo = 0.0f;
    float t_hi = float(num_steps - 1);
    bool dead = false;
    for (int ax = 0; ax < 3; ++ax) {
      float cd = clip_d[ax];
      float co = clip_o[ax];
      if (::std::abs(cd) < 1e-7f) {
        if (co < clip_lo[ax] || co > clip_hi[ax]) {
          dead = true;
          break;
        }
      } else {
        float inv = 1.0f / cd;
        float t0 = (clip_lo[ax] - co) * inv;
        float t1 = (clip_hi[ax] - co) * inv;
        t_lo = ::std::max(t_lo, ::std::min(t0, t1));
        t_hi = ::std::min(t_hi, ::std::max(t0, t1));
      }
    }
    int i_start = ::std::max(0, static_cast<int>(::std::ceil(t_lo)));
    int i_end = ::std::min(num_steps - 1, static_cast<int>(::std::floor(t_hi)));
    if (dead || i_start > i_end) {
      vol_out[o + 0] = 0.0f;
      vol_out[o + 1] = 0.0f;
      vol_out[o + 2] = 0.0f;
      vol_out[o + 3] = 1.0f;
      return;
    }

    float fi = float(i_start);
    suv_x += uv_dir_x * fi;
    suv_y += uv_dir_y * fi;
    ref_z += d_dir * fi;
    vm_vec3 wp(u.cam_pos.x + w_step.x * (jitter + fi),
               u.cam_pos.y + w_step.y * (jitter + fi),
               u.cam_pos.z + w_step.z * (jitter + fi));

    unsigned sw = u.shadow_map_w;
    unsigned sh = u.shadow_map_h;
    float accum = 0.0f;
    float dens_ratio = ::std::exp(-w_step.y * 0.048f);
    float dens = ::std::exp(-::std::max(wp.y - 0.5f, 0.0f) * 0.048f);
    for (int i = i_start; i <= i_end; ++i) {
      float weight = vm_shadow_tap(shadow_map, sw, sh, suv_x, suv_y, ref_z);
      if (weight > 0.001f) {
        float zone = smoothstep(-28.0f, -10.0f, wp.z) * (1.0f - smoothstep(4.0f, 20.0f, wp.z));
        accum += weight * dens * (0.28f + 1.45f * zone);
      }
      suv_x += uv_dir_x;
      suv_y += uv_dir_y;
      ref_z += d_dir;
      wp.x += w_step.x;
      wp.z += w_step.z;
      float prev_y = wp.y;
      wp.y += w_step.y;
      if (wp.y > 0.5f)
        dens = prev_y > 0.5f ? dens * dens_ratio : ::std::exp(-(wp.y - 0.5f) * 0.048f);
      else
        dens = 1.0f;
    }

    float beam_strength = accum * dt * phase * strength;
    float m = ::std::min(beam_strength, 1.15f);
    vm_vec3 beam_col(u.beam_color.x, u.beam_color.y, u.beam_color.z);
    vol_out[o + 0] = beam_col.x * m;
    vol_out[o + 1] = beam_col.y * m;
    vol_out[o + 2] = beam_col.z * m;
    vol_out[o + 3] = 1.0f;
  }
};
using VmVolMarchProgram = ::gl::ComputeProgram<float, VmVolMarch>;

struct VmVisPayload {
  unsigned batch_start;
  unsigned batch_valid;
};

template<typename T>
struct VmVisTask {
  TASK_SHADER_EMIT(VmVisTask, T);
  TASK_PAYLOAD(VmVisPayload);
  UNIFORM(u, vm_scene_uniforms);
  UNIFORM(ctrl, vm_scene_control*);
  void main() {
    unsigned offset = gl_WorkGroupID.x * kVmVisBatch;
    unsigned remain = ::std::min(ctrl->total_surv_tris, u.max_surv_tris) - gl_BaseInstance;
    taskPayloadSharedEXT.batch_start = gl_BaseInstance + offset;
    unsigned valid = remain - offset;
    taskPayloadSharedEXT.batch_valid = valid < kVmVisBatch ? valid : kVmVisBatch;
    EmitMeshTasks(1, 1, 1);
  }
};

template<typename T>
struct VmVisMesh {
  MESH_SHADER(VmVisMesh, T);
  MESH_PAYLOAD(VmVisPayload);
  static constexpr std::size_t gl_MaxVertices = 3 * kVmVisBatch;
  UNIFORM(u, vm_scene_uniforms);
  UNIFORM(surv_tris, vm_surv_triangle*);
  UNIFORM(visible_list, vm_visible_cluster const*);
  UNIFORM(page_pool, unsigned const*);
  UNIFORM(inst_mvp_norm, vm_mat4 const*);
  FLAT_VARYING_OUT(vis_id, unsigned);

  void
  main() {
    unsigned start = taskPayloadSharedEXT.batch_start;
    unsigned valid = taskPayloadSharedEXT.batch_valid;
    unsigned out = 0;
    for (unsigned k = 0; k < valid; ++k) {
      vm_surv_triangle s = surv_tris[start + k];
      unsigned packed_vis = s.packed_vis;
      unsigned packed_idx = s.packed_idx;
      unsigned vis_idx = (packed_vis >> 7) & 0xFFFFFu;
      vm_visible_cluster const vis = visible_list[vis_idx];
      unsigned mvp_idx = vis.global_inst_and_vert & 0x3FFFu;
      unsigned data_base_word = vis.data_base_word;
      unsigned vert_count = ::std::min(256u, (vis.global_inst_and_vert >> 14) & 511u);
      unsigned l0 = packed_idx & 0x3FFu, l1 = (packed_idx >> 10u) & 0x3FFu,
               l2 = (packed_idx >> 20u) & 0x3FFu;
      if (l0 >= vert_count || l1 >= vert_count || l2 >= vert_count)
        continue;
      vm_cluster_words cw = vm_parse_cluster_words(vis.h0, vis.h1, vis.h2_packed);
      vm_mat4 mvp = inst_mvp_norm[mvp_idx];
      unsigned locals[3] = {l0, l1, l2};
      for (unsigned corner = 0; corner < 3; ++corner) {
        vm_grid_pos gp = vm_decode_grid_pos(page_pool, data_base_word, locals[corner],
                                            cw.vert_bits, cw);
        gl_Position[out + corner] =
            mvp * vm_vec4(static_cast<float>(gp.x), static_cast<float>(gp.y),
                          static_cast<float>(gp.z), 1.0f);
        vis_id[out + corner] = packed_vis;
      }
      out += 3u;
    }
    gl_VertexCount = out;
  }
};

template<typename T>
struct VmVisFragment {
  FRAGMENT_SHADER_UINT(VmVisFragment, T);
  FLAT_VARYING(vis_id, unsigned);
  void
  main() {
    unsigned values[::gl::lane::width];
    for (int l = 0; l < ::gl::lane::width; ++l)
      values[l] = vis_id;
    gl_FragUint = ::gl::lane::pack_u32(values);
  }
};

using VmVisProgram = ::gl::RenderProgram<float, VmVisTask, VmVisMesh, VmVisFragment>;

template<typename T>
struct VmShadowDepthFragment {
  FRAGMENT_SHADER(VmShadowDepthFragment, T);
  void
  main() {
    gl_FragColor = ::gl::lane::vec<4>(0.0f, 0.0f, 0.0f, 0.0f);
  }
};

using VmShadowVisProgram =
    ::gl::RenderProgram<float, VmVisTask, VmVisMesh, VmShadowDepthFragment>;

struct VmResolvePayload {
  unsigned packed_tile;
};

template<typename T>
struct VmResolveTask {
  TASK_SHADER_EMIT(VmResolveTask, T);
  TASK_PAYLOAD(VmResolvePayload);
  UNIFORM(u, vm_scene_uniforms);
  UNIFORM(tile_list, unsigned const*);
  void main() {
    unsigned slot = gl_BaseInstance + gl_WorkGroupID.x;
    unsigned base = u.group_index * u.tile_stride;
    taskPayloadSharedEXT.packed_tile = tile_list[base + slot];
    EmitMeshTasks(1, 1, 1);
  }
};

template<typename T>
struct VmResolveMesh {
  MESH_SHADER_INDEXED(VmResolveMesh, T);
  MESH_PAYLOAD(VmResolvePayload);
  static constexpr std::size_t gl_MaxVertices = 6;
  static constexpr std::size_t gl_MaxPrimitives = 2;
  UNIFORM(u, vm_scene_uniforms);
  void
  main() {
    unsigned packed = taskPayloadSharedEXT.packed_tile;
    unsigned tx = packed >> 16;
    unsigned ty = packed & 0xFFFFu;
    float w = u.viewport_w;
    float h = u.viewport_h;
    float px0 = static_cast<float>(tx * 8u);
    float py0 = static_cast<float>(ty * 8u);
    float px1 = px0 + 8.25f;
    float py1 = py0 + 8.0f;
    float xl = (px0 / w) * 2.0f - 1.0f;
    float xr = (px1 / w) * 2.0f - 1.0f;
    float yt = 1.0f - (py0 / h) * 2.0f;
    float yb = 1.0f - (py1 / h) * 2.0f;
    vm_vec4 corners[6] = {
        vm_vec4(xl, yt, 0.0f, 1.0f), vm_vec4(xl, yb, 0.0f, 1.0f),
        vm_vec4(xr, yb, 0.0f, 1.0f), vm_vec4(xl, yt, 0.0f, 1.0f),
        vm_vec4(xr, yb, 0.0f, 1.0f), vm_vec4(xr, yt, 0.0f, 1.0f)};
    for (unsigned i = 0; i < 6; ++i)
      gl_Position[i] = corners[i];
    gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);
    gl_PrimitiveTriangleIndicesEXT[1] = uvec3(3, 4, 5);
    SetMeshOutputsEXT(6, 2);
  }
};

template<typename T>
struct VmResolveFragment {
  FRAGMENT_SHADER(VmResolveFragment, T);
  UNIFORM(u, vm_scene_uniforms);
  UNIFORM(vis_buf, unsigned const*);
  UNIFORM(visible_list, vm_visible_cluster const*);
  UNIFORM(instances, vm_mesh_instance const*);
  UNIFORM(inst_mvp_norm, vm_mat4 const*);
  UNIFORM(page_pool, unsigned const*);
  UNIFORM(clusters_raw, unsigned const*);
  UNIFORM(page_load_frames, unsigned const*);
  UNIFORM(shadow_map, float const*);
  UNIFORM(gtao_buf, float const*);
  UNIFORM(diff_tex, ::gl::Texture2D);
  UNIFORM(norarm_tex, ::gl::Texture2D);

  static vm_vec3
  lod_heatmap(unsigned lod) {
    switch (::std::min(lod, 7u)) {
      case 0u: return vm_vec3(0.24f, 0.94f, 0.98f);
      case 1u: return vm_vec3(0.22f, 0.88f, 0.56f);
      case 2u: return vm_vec3(0.68f, 0.90f, 0.24f);
      case 3u: return vm_vec3(0.98f, 0.78f, 0.18f);
      case 4u: return vm_vec3(0.98f, 0.45f, 0.18f);
      case 5u: return vm_vec3(0.92f, 0.20f, 0.38f);
      case 6u: return vm_vec3(0.68f, 0.16f, 0.72f);
      default: return vm_vec3(0.36f, 0.18f, 0.78f);
    }
  }

  void
  main() {
    unsigned width = static_cast<unsigned>(u.viewport_w);
    unsigned height = static_cast<unsigned>(u.viewport_h);
    bool has_uvs = u.has_uvs != 0u;
    unsigned vis_mode = u.vis_mode;
    float inv_pos_max = u.inv_pos_max;
    vm_vec3 a_ext_q = u.aabb_extent * inv_pos_max;

    float out_r[::gl::lane::width];
    float out_g[::gl::lane::width];
    float out_b[::gl::lane::width];
    float out_a[::gl::lane::width];

    for (int l = 0; l < ::gl::lane::width; ++l) {
      out_r[l] = 0.0f;
      out_g[l] = 0.0f;
      out_b[l] = 0.0f;
      out_a[l] = 0.0f;

      if (!gl_CoverageMask[l])
        continue;
      float fx = gl_FragCoord.x[l];
      float fy = gl_FragCoord.y[l];
      int px = static_cast<int>(fx);
      int py = static_cast<int>(fy);
      unsigned vis_raw = vis_buf[static_cast<unsigned>(py) * width + px];
      if (vis_raw == 0u)
        continue;
      unsigned asset = vis_raw >> 27;
      if (asset != u.group_index + 1u)
        continue;

      unsigned vis_idx = (vis_raw >> 7) & 0xFFFFFu;
      unsigned tri_idx = vis_raw & 0x7Fu;
      vm_visible_cluster const vis = visible_list[vis_idx];
      unsigned inst_idx = vis.inst_and_tri & 0xFFFu;
      vm_mesh_instance const& inst = instances[inst_idx];

      vm_decoded_vertex d0, d1, d2;
      vm_vec4 c0, c1, c2;
      {
        unsigned mvp_idx = vis.global_inst_and_vert & 0x3FFFu;
        vm_mat4 mvp_q = inst_mvp_norm[mvp_idx];

        unsigned data_base_word = vis.data_base_word;
        unsigned h0 = vis.h0, h1 = vis.h1, h2p = vis.h2_packed;
        unsigned min_u = vis.uv_min & 0xFFFFu, min_v = vis.uv_min >> 16;
        unsigned bu = (vis.global_inst_and_vert >> 23) & 31u;
        unsigned bv = (vis.inst_and_tri >> 25) & 31u;
        unsigned min_x = h0 & 0xFFFFu, min_y = h0 >> 16, min_z = h1 & 0xFFFFu;
        unsigned bx = (h1 >> 16) & 31u, by = (h1 >> 21) & 31u, bz = (h1 >> 26) & 31u;
        unsigned idx_bits = h2p & 15u, tri_delta_bits = (h2p >> 4) & 15u;
        unsigned vert_bits = (h2p >> 8) & 255u, tri_bit_off = h2p >> 16;

        unsigned tri_bits = idx_bits + 2u * tri_delta_bits;
        unsigned t_bit_pos = tri_bit_off + tri_idx * tri_bits;
        unsigned t_raw = vm_read_pool_u32(page_pool, data_base_word, t_bit_pos);
        unsigned i0, i1, i2;
        vm_decode_tri_indices(t_raw, idx_bits, tri_delta_bits, i0, i1, i2);
        unsigned vert_count = ::std::min(256u, (vis.global_inst_and_vert >> 14) & 511u);
        if (i0 >= vert_count || i1 >= vert_count || i2 >= vert_count)
          continue;

        vm_cluster_words cw;
        cw.min_x = min_x; cw.min_y = min_y; cw.min_z = min_z;
        cw.bx = bx; cw.by = by; cw.bz = bz;
        cw.idx_bits = idx_bits; cw.tri_delta_bits = tri_delta_bits;
        cw.tri_bit_off = tri_bit_off; cw.vert_bits = vert_bits;

        d0 = vm_decode_vertex(page_pool, data_base_word, i0, vert_bits, cw,
                              has_uvs, min_u, min_v, bu, bv);
        d1 = vm_decode_vertex(page_pool, data_base_word, i1, vert_bits, cw,
                              has_uvs, min_u, min_v, bu, bv);
        d2 = vm_decode_vertex(page_pool, data_base_word, i2, vert_bits, cw,
                              has_uvs, min_u, min_v, bu, bv);

        c0 = mvp_q * vm_vec4(static_cast<float>(d0.gx), static_cast<float>(d0.gy),
                             static_cast<float>(d0.gz), 1.0f);
        c1 = mvp_q * vm_vec4(static_cast<float>(d1.gx), static_cast<float>(d1.gy),
                             static_cast<float>(d1.gz), 1.0f);
        c2 = mvp_q * vm_vec4(static_cast<float>(d2.gx), static_cast<float>(d2.gy),
                             static_cast<float>(d2.gz), 1.0f);
      }

      float inv_wh_x = 1.0f / ::std::max(width, 1u);
      float inv_wh_y = 1.0f / ::std::max(height, 1u);
      float screen_u = ::std::clamp(fx * inv_wh_x, 0.001f, 0.999f);
      float screen_v = ::std::clamp(fy * inv_wh_y, 0.001f, 0.999f);
      float ndc_x = screen_u * 2.0f - 1.0f;
      float ndc_y = 1.0f - screen_v * 2.0f;

      vm_vec4 q0(c0.x - ndc_x * c0.w, c0.y - ndc_y * c0.w, 0.0f, c0.w);
      vm_vec4 q1(c1.x - ndc_x * c1.w, c1.y - ndc_y * c1.w, 0.0f, c1.w);
      vm_vec4 q2(c2.x - ndc_x * c2.w, c2.y - ndc_y * c2.w, 0.0f, c2.w);
      float a0 = q1.x * q2.y - q1.y * q2.x;
      float a1 = q2.x * q0.y - q2.y * q0.x;
      float a2 = q0.x * q1.y - q0.y * q1.x;
      float s = a0 + a1 + a2;
      if (::std::abs(s) <= 1e-12f)
        continue;
      float inv_s = 1.0f / s;
      float b0 = a0 * inv_s, b1 = a1 * inv_s, b2 = a2 * inv_s;
      float bsum = b0 + b1 + b2;
      if (::std::abs(bsum) < 1e-6f)
        continue;
      b0 /= bsum; b1 /= bsum; b2 /= bsum;
      b0 = ::std::clamp(b0, 0.0f, 1.0f);
      b1 = ::std::clamp(b1, 0.0f, 1.0f);
      b2 = ::std::clamp(b2, 0.0f, 1.0f);
      bsum = b0 + b1 + b2;
      if (bsum < 1e-6f)
        continue;
      b0 /= bsum; b1 /= bsum; b2 /= bsum;

      vm_vec3 q_pos(d0.gx * b0 + d1.gx * b1 + d2.gx * b2,
                    d0.gy * b0 + d1.gy * b1 + d2.gy * b2,
                    d0.gz * b0 + d1.gz * b1 + d2.gz * b2);
      vm_vec3 local_pos = u.aabb_min + q_pos * a_ext_q;
      vm_vec4 world_h = inst.model * vm_vec4(local_pos.x, local_pos.y, local_pos.z, 1.0f);
      vm_vec3 world_pos(world_h.x, world_h.y, world_h.z);
      vm_vec3 local_n(d0.normal.x * b0 + d1.normal.x * b1 + d2.normal.x * b2,
                      d0.normal.y * b0 + d1.normal.y * b1 + d2.normal.y * b2,
                      d0.normal.z * b0 + d1.normal.z * b1 + d2.normal.z * b2);
      vm_vec4 base_n_h = inst.normal_mat *
          vm_vec4(local_n.x, local_n.y, local_n.z, 0.0f);
      vm_vec3 base_n = ::gl::normalize(vm_vec3(base_n_h.x, base_n_h.y, base_n_h.z));
      float cavity = d0.cavity * b0 + d1.cavity * b1 + d2.cavity * b2;
      float uv_u = d0.u * b0 + d1.u * b1 + d2.u * b2;
      float uv_v = d0.v * b0 + d1.v * b1 + d2.v * b2;

      vm_vec3 tint(inst.tint.x, inst.tint.y, inst.tint.z);
      vm_vec3 rgb;
      if (vis_mode == 0u) {
        vm_vec3 surf_n = base_n;
        vm_vec3 surf_albedo(0.0f);
        vm_vec3 surf_f0(0.04f);
        float surf_rough = 0.5f;
        float surf_ao = 1.0f;
        float norm_var = 0.0f;
        if (diff_tex.data != nullptr && norarm_tex.data != nullptr) {
          float dX = 2.0f * inv_wh_x;
          float dY = -2.0f * inv_wh_y;
          float bry = a1 * inv_s, brz = a2 * inv_s;
          float dax0 = (c1.y * c2.w - c1.w * c2.y) * dX;
          float dax1 = (c2.y * c0.w - c2.w * c0.y) * dX;
          float dax2 = (c0.y * c1.w - c0.w * c1.y) * dX;
          float day0 = (c1.w * c2.x - c1.x * c2.w) * dY;
          float day1 = (c2.w * c0.x - c2.x * c0.w) * dY;
          float day2 = (c0.w * c1.x - c0.x * c1.w) * dY;
          float sdx = dax0 + dax1 + dax2;
          float sdy = day0 + day1 + day2;
          float dbdx1 = (dax1 - bry * sdx) * inv_s;
          float dbdx2 = (dax2 - brz * sdx) * inv_s;
          float dbdy1 = (day1 - bry * sdy) * inv_s;
          float dbdy2 = (day2 - brz * sdy) * inv_s;
          vm_vec3 dq1(static_cast<float>(d1.gx) - static_cast<float>(d0.gx),
                      static_cast<float>(d1.gy) - static_cast<float>(d0.gy),
                      static_cast<float>(d1.gz) - static_cast<float>(d0.gz));
          vm_vec3 dq2(static_cast<float>(d2.gx) - static_cast<float>(d0.gx),
                      static_cast<float>(d2.gy) - static_cast<float>(d0.gy),
                      static_cast<float>(d2.gz) - static_cast<float>(d0.gz));
          vm_vec3 dn1(d1.normal.x - d0.normal.x, d1.normal.y - d0.normal.y,
                      d1.normal.z - d0.normal.z);
          vm_vec3 dn2(d2.normal.x - d0.normal.x, d2.normal.y - d0.normal.y,
                      d2.normal.z - d0.normal.z);
          vm_vec3 dnd_dx(dn1.x * dbdx1 + dn2.x * dbdx2, dn1.y * dbdx1 + dn2.y * dbdx2,
                         dn1.z * dbdx1 + dn2.z * dbdx2);
          vm_vec3 dnd_dy(dn1.x * dbdy1 + dn2.x * dbdy2, dn1.y * dbdy1 + dn2.y * dbdy2,
                         dn1.z * dbdy1 + dn2.z * dbdy2);
          norm_var = 0.24f * (::gl::dot(dnd_dx, dnd_dx) + ::gl::dot(dnd_dy, dnd_dy));
          if (has_uvs) {
            float duv1x = d1.u - d0.u, duv1y = d1.v - d0.v;
            float duv2x = d2.u - d0.u, duv2y = d2.v - d0.v;
            float du_dx = ::std::clamp(duv1x * dbdx1 + duv2x * dbdx2, -0.25f, 0.25f);
            float dv_dx = ::std::clamp(duv1y * dbdx1 + duv2y * dbdx2, -0.25f, 0.25f);
            float du_dy = ::std::clamp(duv1x * dbdy1 + duv2x * dbdy2, -0.25f, 0.25f);
            float dv_dy = ::std::clamp(duv1y * dbdy1 + duv2y * dbdy2, -0.25f, 0.25f);
            vm_vec4 dwp_dx_h = inst.model *
                vm_vec4((dq1.x * dbdx1 + dq2.x * dbdx2) * a_ext_q.x,
                        (dq1.y * dbdx1 + dq2.y * dbdx2) * a_ext_q.y,
                        (dq1.z * dbdx1 + dq2.z * dbdx2) * a_ext_q.z, 0.0f);
            vm_vec4 dwp_dy_h = inst.model *
                vm_vec4((dq1.x * dbdy1 + dq2.x * dbdy2) * a_ext_q.x,
                        (dq1.y * dbdy1 + dq2.y * dbdy2) * a_ext_q.y,
                        (dq1.z * dbdy1 + dq2.z * dbdy2) * a_ext_q.z, 0.0f);
            vm_vec3 dwp_dx(dwp_dx_h.x, dwp_dx_h.y, dwp_dx_h.z);
            vm_vec3 dwp_dy(dwp_dy_h.x, dwp_dy_h.y, dwp_dy_h.z);
            vm_vec4 diff =
                vm_sample_tex_grad(diff_tex, uv_u, uv_v, du_dx, dv_dx, du_dy, dv_dy);
            vm_vec4 na =
                vm_sample_tex_grad(norarm_tex, uv_u, uv_v, du_dx, dv_dx, du_dy, dv_dy);
            float nor_x = na.x * 2.0f - 1.0f;
            float nor_y = na.y * 2.0f - 1.0f;
            float nor_z = ::std::sqrt(::std::max(1.0f - (nor_x * nor_x + nor_y * nor_y), 0.04f));
            float inst_var = mix(0.88f, 1.12f, inst.inst_info.y);
            surf_albedo = vm_vec3(diff.x, diff.y, diff.z) * tint * inst_var;
            float sand_dust = smoothstep(0.58f, 0.92f, ::std::clamp(base_n.y, 0.0f, 1.0f));
            surf_albedo = mix3(surf_albedo, vm_vec3(0.42f, 0.24f, 0.13f), sand_dust * 0.26f);
            vm_vec3 map_n = ::gl::normalize(vm_vec3(nor_x * 1.15f, nor_y * 1.15f, nor_z));
            surf_n = vm_perturb_normal_cotangent(base_n, dwp_dx, dwp_dy, du_dx, dv_dx,
                                                 du_dy, dv_dy, map_n);
            surf_ao = mix(0.45f, 1.0f, na.z);
            surf_rough = ::std::clamp(na.w * inst.mat_params.x, 0.20f, 0.95f);
          } else {
            vm_vec3 n2 = base_n * base_n;
            vm_vec3 w_raw = n2 * n2;
            float w_all = w_raw.x + w_raw.y + w_raw.z;
            vm_vec3 w_pruned(w_raw.x > 0.015f * w_all ? w_raw.x : 0.0f,
                             w_raw.y > 0.015f * w_all ? w_raw.y : 0.0f,
                             w_raw.z > 0.015f * w_all ? w_raw.z : 0.0f);
            float w_den = ::std::max(w_pruned.x + w_pruned.y + w_pruned.z, 1e-4f);
            vm_vec3 w_sum(w_pruned.x / w_den, w_pruned.y / w_den, w_pruned.z / w_den);
            float ts = u.triplanar_scale;
            vm_vec3 dlp_dx(::std::clamp((dq1.x * dbdx1 + dq2.x * dbdx2) * (a_ext_q.x * ts), -0.25f, 0.25f),
                           ::std::clamp((dq1.y * dbdx1 + dq2.y * dbdx2) * (a_ext_q.y * ts), -0.25f, 0.25f),
                           ::std::clamp((dq1.z * dbdx1 + dq2.z * dbdx2) * (a_ext_q.z * ts), -0.25f, 0.25f));
            vm_vec3 dlp_dy(::std::clamp((dq1.x * dbdy1 + dq2.x * dbdy2) * (a_ext_q.x * ts), -0.25f, 0.25f),
                           ::std::clamp((dq1.y * dbdy1 + dq2.y * dbdy2) * (a_ext_q.y * ts), -0.25f, 0.25f),
                           ::std::clamp((dq1.z * dbdy1 + dq2.z * dbdy2) * (a_ext_q.z * ts), -0.25f, 0.25f));
            vm_vec3 tri_diff(0.0f);
            vm_vec3 tri_perturb(0.0f);
            int const tri_u[3] = {2, 0, 0};
            int const tri_v[3] = {1, 2, 1};
            for (int plane = 0; plane < 3; ++plane) {
              if (w_sum[plane] <= 0.0f)
                continue;
              int u_ax = tri_u[plane], v_ax = tri_v[plane];
              vm_vec4 d = vm_sample_tex_grad(diff_tex, local_pos[u_ax] * ts,
                                             local_pos[v_ax] * ts, dlp_dx[u_ax], dlp_dx[v_ax],
                                             dlp_dy[u_ax], dlp_dy[v_ax]);
              vm_vec4 nr = vm_sample_tex_grad(norarm_tex, local_pos[u_ax] * ts,
                                              local_pos[v_ax] * ts, dlp_dx[u_ax], dlp_dx[v_ax],
                                              dlp_dy[u_ax], dlp_dy[v_ax]);
              tri_diff = tri_diff + vm_vec3(d.x, d.y, d.z) * w_sum[plane];
              float tx = nr.x * 2.0f - 1.0f, ty = nr.y * 2.0f - 1.0f;
              tri_perturb[u_ax] += tx * w_sum[plane];
              tri_perturb[v_ax] += ty * w_sum[plane];
            }
            float c01 = ::std::clamp(cavity, 0.0f, 1.0f);
            float cav_pow = c01 * mix(::std::sqrt(c01), c01, 0.30f);
            vm_vec3 dark_crevice(0.08f, 0.055f, 0.042f);
            vm_vec3 carved_stone = tri_diff * tint * 1.55f;
            vm_vec3 worn_edge = vm_vec3(0.58f, 0.44f, 0.30f) * tint;
            vm_vec3 tri_albedo = mix3(dark_crevice, carved_stone,
                                      smoothstep(0.08f, 0.65f, cav_pow));
            tri_albedo = mix3(tri_albedo, worn_edge,
                              smoothstep(0.68f, 0.96f, cavity) * 0.42f);
            float dust_mask = smoothstep(0.55f, 0.92f, ::std::clamp(base_n.y, 0.0f, 1.0f));
            surf_albedo = mix3(tri_albedo, vm_vec3(0.46f, 0.27f, 0.15f), dust_mask * 0.28f);
            surf_n = ::gl::normalize(base_n + tri_perturb * 0.26f);
            surf_rough = ::std::clamp(inst.mat_params.x -
                                      0.22f * smoothstep(0.55f, 0.95f, cavity),
                                      0.28f, 0.88f);
            surf_ao = mix(0.22f, 1.0f, cav_pow);
          }
        } else {
          float norm_y = ::std::clamp(
              (world_pos.y - u.aabb_min.y) / ::std::max(u.aabb_extent.y, 0.01f), 0.0f, 1.0f);
          float strata = 0.5f + 0.5f * ::std::sin(world_pos.y * 16.0f +
              ::std::sin(world_pos.x * 2.6f + world_pos.z * 2.6f) * 1.8f +
              (uv_u - uv_v) * 6.0f);
          float cav_clamped = ::std::clamp(cavity, 0.0f, 1.0f);
          float cav_pow = ::std::pow(cav_clamped, 1.35f);
          vm_vec3 albedo = mix3(vm_vec3(0.024f, 0.028f, 0.038f),
                                vm_vec3(0.095f, 0.105f, 0.125f),
                                smoothstep(0.12f, 0.58f, cav_pow));
          albedo = mix3(albedo, vm_vec3(0.34f, 0.25f, 0.17f),
                      (smoothstep(0.38f, 0.88f, norm_y) * 0.42f + strata * 0.16f) *
                          smoothstep(0.20f, 0.72f, cav_pow));
          float ridge_mask = smoothstep(0.66f, 0.94f, cavity);
          albedo = mix3(albedo, vm_vec3(0.72f, 0.54f, 0.30f), ridge_mask * 0.58f);
          albedo = vm_vec3(albedo.x * tint.x, albedo.y * tint.y, albedo.z * tint.z);
          float base_rough = ::std::clamp(
              (0.62f - 0.36f * smoothstep(0.40f, 0.92f, cavity)) * inst.mat_params.x,
              0.18f, 0.78f);
          float roughness = ::std::sqrt(::std::clamp(base_rough * base_rough, 0.04f, 0.92f));
          float metallic = ridge_mask * 0.48f;
          surf_f0 = mix3(vm_vec3(0.045f), albedo, metallic);
          surf_albedo = albedo;
          surf_rough = roughness;
          surf_ao = mix(0.25f, 1.0f, cav_pow);
        }
        float gtao = vm_sample_gtao(gtao_buf, u.ao_half_w, u.ao_half_h, screen_u, screen_v);
        float ao_combined = ::std::clamp(gtao * surf_ao, 0.08f, 1.0f);
        float sun_vis = vm_shadow_pcf(world_pos, base_n, u.sun_dir, shadow_map,
                                      u.shadow_map_w, u.shadow_map_h, u.shadow_view_proj,
                                      u.light_info.x, fx, fy);
        vm_vec3 lit = vm_shade_surface_core(world_pos, surf_n, surf_albedo, surf_f0,
                                            surf_rough, norm_var, ao_combined, sun_vis,
                                            u.cam_pos, u.sun_dir, u.fog_start);
        rgb = vm_vec3(::std::max(lit.x, 0.0f), ::std::max(lit.y, 0.0f),
                      ::std::max(lit.z, 0.0f));
      } else if (vis_mode == 1u) {
        unsigned cluster_id = vis.cluster_id;
        unsigned hash_id = cluster_id ^ (inst_idx * 1664525u + u.total_clusters * 37u);
        unsigned hsh = hash_u32(hash_id * 2654435761u + 17u);
        float hue = static_cast<float>(hsh & 0xFFFFu) / 65535.0f;
        float sat = 0.60f + 0.28f * (static_cast<float>((hsh >> 16) & 0xFFu) / 255.0f);
        float val = 0.74f + 0.22f * (static_cast<float>((hsh >> 24) & 0xFFu) / 255.0f);
        rgb = hsv_to_rgb(hue, sat, val) * (0.30f + 0.70f * ::std::max(::gl::dot(base_n, u.sun_dir), 0.0f));
      } else if (vis_mode == 2u) {
        unsigned lod = clusters_raw[vis.cluster_id * 6u + 5u] & 0xFFu;
        rgb = lod_heatmap(lod);
      } else if (vis_mode == 3u) {
        rgb = base_n * 0.5f + vm_vec3(0.5f);
      } else {
        unsigned cold_base = u.total_clusters * 6u + vis.cluster_id * 14u;
        unsigned page_id = clusters_raw[cold_base + 10u] & 0xFFFFu;
        unsigned load_frame = page_load_frames[page_id];
        unsigned cur_frame = u.frame_index;
        unsigned age = (cur_frame >= load_frame) ? (cur_frame - load_frame) : 1000u;
        float pulse = ::std::exp(-static_cast<float>(age) / 48.0f);
        bool is_root = page_id == 0u;
        vm_vec3 page_tint = is_root ? vm_vec3(0.98f, 0.52f, 0.14f)
                                    : vm_vec3(0.12f, 0.96f, 1.0f);
        rgb = page_tint * 1.35f * ::std::min(1.0f, pulse * 0.92f + (is_root ? 0.22f : 0.0f));
      }

      if (vis_mode == 0u) {
        out_r[l] = rgb.x;
        out_g[l] = rgb.y;
        out_b[l] = rgb.z;
      } else {
        out_r[l] = ::std::clamp(rgb.x, 0.0f, 1.0f);
        out_g[l] = ::std::clamp(rgb.y, 0.0f, 1.0f);
        out_b[l] = ::std::clamp(rgb.z, 0.0f, 1.0f);
      }
      out_a[l] = 1.0f;
    }

    gl_FragColor = ::gl::lane::vec<4>(::gl::lane::pack(out_r), ::gl::lane::pack(out_g),
                                      ::gl::lane::pack(out_b), ::gl::lane::pack(out_a));
  }
};

using VmResolveProgram =
    ::gl::RenderProgram<float, VmResolveTask, VmResolveMesh, VmResolveFragment>;

struct vm_floor_uniforms {
  vm_mat4 view_proj;
  vm_vec3 ray_step_x;
  vm_vec3 ray_step_y;
  vm_vec3 ray_base;
  vm_mat4 shadow_view_proj;
  vm_vec3 cam_pos;
  float pad0;
  vm_vec3 floor_center;
  float floor_radius;
  float floor_y;
  float pad1;
  vm_vec3 sun_dir;
  float inv_shadow_size;
  vm_vec4 screen_info;
  unsigned shadow_w;
  unsigned shadow_h;
  float fog_start;
};

inline vm_vec3
vm_ray_dir(vm_floor_uniforms const& u, float fx, float fy) {
  return fx * u.ray_step_x + fy * u.ray_step_y + u.ray_base;
}

inline vm_vec3
vm_floor_pixel(vm_floor_uniforms const& u, float fx, float fy, float* du_dx, float* dv_dx,
               float* du_dy, float* dv_dy) {
  vm_vec3 n = vm_ray_dir(u, fx, fy);
  float lam = (u.floor_y - u.cam_pos.y) / n.y;
  float inv_ny = 1.0f / n.y;
  float qx = lam * u.ray_step_x.y * inv_ny;
  float qy = lam * u.ray_step_y.y * inv_ny;
  *du_dx = 0.14f * (lam * u.ray_step_x.x - n.x * qx);
  *dv_dx = 0.14f * (lam * u.ray_step_x.z - n.z * qx);
  *du_dy = 0.14f * (lam * u.ray_step_y.x - n.x * qy);
  *dv_dy = 0.14f * (lam * u.ray_step_y.z - n.z * qy);
  return vm_vec3(u.cam_pos.x + n.x * lam, u.floor_y, u.cam_pos.z + n.z * lam);
}

template<typename T>
struct VmFloorPrezCompute {
  COMPUTE_SHADER(VmFloorPrezCompute, T, 1, 1, 1);
  UNIFORM(u, vm_floor_uniforms);
  BUFFER(depth_buf, float*);
  BUFFER(vis_buf, unsigned*);

  void main() {
    vm_screen_tile(*this);
  }

  void pixel(unsigned x, unsigned y) {
    unsigned w = static_cast<unsigned>(u.screen_info.x);
    unsigned h = static_cast<unsigned>(u.screen_info.y);
    if (x >= w || y >= h)
      return;
    vm_vec3 n = vm_ray_dir(u, float(x) + 0.5f, float(y) + 0.5f);
    float len = ::gl::length(n);
    if (len <= 1e-6f || ::std::abs(n.y) < 1e-6f * len)
      return;
    float lam = (u.floor_y - u.cam_pos.y) / n.y;
    if (lam <= 0.0f)
      return;
    vm_vec3 p(u.cam_pos.x + n.x * lam, u.floor_y, u.cam_pos.z + n.z * lam);
    float dx = p.x - u.floor_center.x;
    float dz = p.z - u.floor_center.z;
    if (dx * dx + dz * dz > u.floor_radius * u.floor_radius)
      return;
    vm_vec4 cp = u.view_proj * vm_vec4(p.x, p.y, p.z, 1.0f);
    if (cp.w <= 0.0f)
      return;
    float nz = cp.z / cp.w;
    if (nz < -1.0f || nz > 1.0f)
      return;
    float d = 0.5f * (nz + 1.0f);
    unsigned di = (h - 1u - y) * w + x;
    if (d < depth_buf[di]) {
      depth_buf[di] = d;
      vis_buf[y * w + x] = 0u;
    }
  }
};
using VmFloorPrezComputeProgram = ::gl::ComputeProgram<float, VmFloorPrezCompute>;

inline vm_vec3 vm_floor_base_albedo() {
  static vm_vec3 const k = vm_srgb_to_linear(vm_vec3(0.5f)) * 0.72f;
  return k;
}

inline ::gl::lane::f vm_lane_shadow_tap_v(float const* shadow_map, unsigned w, unsigned h,
                                          ::gl::lane::f su, ::gl::lane::f sv,
                                          ::gl::lane::f z_ref) {
  using namespace ::gl::lane;
  f const swf = f(float(w)), shf = f(float(h));
  f const wm1 = f(float(w - 1u)), hm1 = f(float(h - 1u));
  f px = su * swf - f(0.5f);
  f py = sv * shf - f(0.5f);
  f x0f = floorf(px), y0f = floorf(py);
  f fx = px - i2f(f2i(x0f));
  f fy = py - i2f(f2i(y0f));
  f cx0 = clamp(x0f, f(0.0f), wm1), cx1 = clamp(x0f + f(1.0f), f(0.0f), wm1);
  f cy0 = clamp(y0f, f(0.0f), hm1), cy1 = clamp(y0f + f(1.0f), f(0.0f), hm1);
  f row0 = hm1 - cy0, row1 = hm1 - cy1;
  f i00 = row0 * swf + cx0, i01 = row0 * swf + cx1;
  f i10 = row1 * swf + cx0, i11 = row1 * swf + cx1;
  alignas(32) unsigned a[width], b[width], c[width], d[width];
  f2i(i00).store(a);
  f2i(i01).store(b);
  f2i(i10).store(c);
  f2i(i11).store(d);
  alignas(32) float va[width], vb[width], vc[width], vd[width];
  for (int k = 0; k < width; ++k) {
    va[k] = shadow_map[a[k]];
    vb[k] = shadow_map[b[k]];
    vc[k] = shadow_map[c[k]];
    vd[k] = shadow_map[d[k]];
  }
  f tl = select(lef(z_ref, pack(va)), f(1.0f), f(0.0f));
  f tr = select(lef(z_ref, pack(vb)), f(1.0f), f(0.0f));
  f bl = select(lef(z_ref, pack(vc)), f(1.0f), f(0.0f));
  f br = select(lef(z_ref, pack(vd)), f(1.0f), f(0.0f));
  f top = tl + (tr - tl) * fx;
  f bot = bl + (br - bl) * fx;
  return top + (bot - top) * fy;
}

inline void vm_bgfill_floor_group(vm_floor_uniforms const& u, float const* gtao_buf,
                                  float const* shadow_map, float* hdr_out, unsigned x,
                                  unsigned y, unsigned w, unsigned h) {
  using namespace ::gl::lane;
  unsigned const hw = static_cast<unsigned>(u.screen_info.z);
  unsigned const hh = static_cast<unsigned>(u.screen_info.w);
  alignas(32) float fxa[width];
  for (int i = 0; i < width; ++i)
    fxa[i] = float(x + i) + 0.5f;
  f fx = pack(fxa);
  f fy = f(float(y) + 0.5f);
  vec<3> n = fx * v3(u.ray_step_x) + fy * v3(u.ray_step_y) +
             v3(u.ray_base);
  f lam = (f(u.floor_y) - f(u.cam_pos.y)) / n.y;
  vec<3> wp(f(u.cam_pos.x) + n.x * lam, f(u.floor_y), f(u.cam_pos.z) + n.z * lam);

  f gpx = (fx / f(float(w))) * f(float(hw)) - f(0.5f);
  f gpy = (fy / f(float(h))) * f(float(hh)) - f(0.5f);
  f gx0 = floorf(gpx), gy0 = floorf(gpy);
  f gfx = gpx - i2f(f2i(gx0));
  f gfy = gpy - i2f(f2i(gy0));
  f hwf = f(float(hw)), hm1 = f(float(hw - 1u));
  f hhf = f(float(hh)), hmh1 = f(float(hh - 1u));
  f cx0 = clamp(gx0, f(0.0f), hm1), cx1 = clamp(gx0 + f(1.0f), f(0.0f), hm1);
  f cy0 = clamp(gy0, f(0.0f), hmh1), cy1 = clamp(gy0 + f(1.0f), f(0.0f), hmh1);
  f gi00 = cy0 * hwf + cx0, gi01 = cy0 * hwf + cx1;
  f gi10 = cy1 * hwf + cx0, gi11 = cy1 * hwf + cx1;
  alignas(32) unsigned ga[width], gb[width], gc[width], gd[width];
  f2i(gi00).store(ga);
  f2i(gi01).store(gb);
  f2i(gi10).store(gc);
  f2i(gi11).store(gd);
  alignas(32) float gva[width], gvb[width], gvc[width], gvd[width];
  for (int k = 0; k < width; ++k) {
    gva[k] = gtao_buf[ga[k]];
    gvb[k] = gtao_buf[gb[k]];
    gvc[k] = gtao_buf[gc[k]];
    gvd[k] = gtao_buf[gd[k]];
  }
  f g_tl = pack(gva), g_tr = pack(gvb), g_bl = pack(gvc), g_br = pack(gvd);
  f gtop = g_tl + (g_tr - g_tl) * gfx;
  f gbot = g_bl + (g_br - g_bl) * gfx;
  f gtao = gtop + (gbot - gtop) * gfy;

  f sun_vis;
  if (u.sun_dir.y <= -0.02f) {
    sun_vis = f(0.0f);
  } else {
    vec<3> sd = v3(u.sun_dir);
    vec<3> bp(wp.x + sd.x * f(0.10f), wp.y + f(0.14f) + sd.y * f(0.10f),
              wp.z + sd.z * f(0.10f));
    vec<3> ndc = mat4_v3(u.shadow_view_proj, bp.x, bp.y, bp.z);
    f su = ndc.x * f(0.5f) + f(0.5f);
    f sv = f(0.5f) - ndc.y * f(0.5f);
    f dw = ndc.z;
    f in_box = smoothstep(0.0f, 0.06f, su) *
               smoothstep(0.0f, 0.06f, f(1.0f) - su) *
               smoothstep(0.0f, 0.06f, sv) *
               smoothstep(0.0f, 0.06f, f(1.0f) - sv) *
               select(lef(f(0.0f), dw), f(1.0f), f(0.0f)) *
               select(lef(dw, f(1.0f)), f(1.0f), f(0.0f));
    alignas(32) float ib[width];
    in_box.store(ib);
    bool any = false;
    for (int i = 0; i < width; ++i)
      if (ib[i] > 0.001f) {
        any = true;
        break;
      }
    if (!any) {
      sun_vis = f(1.0f);
    } else {
      f z_ref = dw * f(0.5f) + f(0.5f) - f(0.000275f);
      float rad_s = u.inv_shadow_size * 1.65f;
      f ign64 = ign(fx, fy) * f(64.0f);
      alignas(32) unsigned ti[width];
      f2i(floorf(ign64)).store(ti);
      vm_trig64 const& tr = vm_trig64_tab();
      alignas(32) float ca[width], sa[width];
      for (int i = 0; i < width; ++i) {
        ca[i] = tr.c[ti[i] & 63u] * rad_s;
        sa[i] = tr.s[ti[i] & 63u] * rad_s;
      }
      f ca_v = pack(ca), sa_v = pack(sa);
      f cu = clamp(su, f(0.002f), f(0.998f)), cv = clamp(sv, f(0.002f), f(0.998f));
      f sum = vm_lane_shadow_tap_v(shadow_map, u.shadow_w, u.shadow_h, cu, cv, z_ref);
      sum += vm_lane_shadow_tap_v(shadow_map, u.shadow_w, u.shadow_h, cu + ca_v, cv + sa_v,
                                  z_ref);
      sum += vm_lane_shadow_tap_v(shadow_map, u.shadow_w, u.shadow_h, cu - ca_v, cv - sa_v,
                                  z_ref);
      sum += vm_lane_shadow_tap_v(shadow_map, u.shadow_w, u.shadow_h, cu - sa_v, cv + ca_v,
                                  z_ref);
      sum += vm_lane_shadow_tap_v(shadow_map, u.shadow_w, u.shadow_h, cu + sa_v, cv - ca_v,
                                  z_ref);
      sun_vis = select(lef(in_box, f(0.001f)), f(1.0f),
                       mix(f(1.0f), sum * f(0.2f), in_box));
    }
  }

  vec<3> to_cam(f(u.cam_pos.x) - wp.x, f(u.cam_pos.y) - wp.y, f(u.cam_pos.z) - wp.z);
  f dist = length(to_cam);
  vec<3> v = to_cam / max(dist, f(0.001f));
  vm_vec3 const k_alb = vm_floor_base_albedo();
  vec<3> albedo(f(k_alb.x), f(k_alb.y), f(k_alb.z));
  f ndotv = max(v.y, f(0.001f));
  vec<3> lo;
  float const ndotl_s = ::std::max(u.sun_dir.y, 0.0f);
  if (ndotl_s <= 0.0f) {
    lo = vec<3>(f(0.0f), f(0.0f), f(0.0f));
  } else {
    float roughness = ::std::sqrt(::std::clamp(0.88f * 0.88f, 0.06f, 0.96f));
    float a = roughness * roughness;
    float a2 = a * a;
    float k = (roughness + 1.0f) * (roughness + 1.0f) * 0.125f;
    float inv_k = 1.0f - k;
    vec<3> hs = v + v3(u.sun_dir);
    vec<3> hv = hs / sqrt(dot(hs, hs));
    f ndoth = max(hv.y, f(0.0f));
    f vdoth = max(dot(v, hv), f(0.0f));
    f denom_d = ndoth * ndoth * f(a2 - 1.0f) + f(1.0f);
    f d = f(a2) / (f(3.14159265f) * denom_d * denom_d + f(1e-5f));
    float k2 = ndotl_s * inv_k + k;
    f vis = f(0.25f) / max((ndotv * f(inv_k) + f(k)) * f(k2), f(1e-5f));
    f f1 = f(1.0f) - vdoth;
    f f2 = f1 * f1;
    f t3 = f2 * f2 * f1;
    vec<3> fres(f(0.04f) + f(0.96f) * t3, f(0.04f) + f(0.96f) * t3,
                f(0.04f) + f(0.96f) * t3);
    vec<3> spec = (d * vis) * fres;
    vec<3> kd(f(1.0f) - fres.x, f(1.0f) - fres.y, f(1.0f) - fres.z);
    lo = (kd * albedo * f(0.318309886f) + spec) * vec<3>(f(5.40f), f(3.65f), f(2.02f)) *
         (f(ndotl_s) * sun_vis);
    lo = select(lef(sun_vis, f(0.001f)), vec<3>(f(0.0f), f(0.0f), f(0.0f)), lo);
  }
  f outside_factor = f(1.0f) - smoothstep(-28.0f, -10.0f, wp.z);
  vec<3> sky_col = mix3(vec<3>(f(0.018f), f(0.036f), f(0.082f)),
                                vec<3>(f(0.11f), f(0.21f), f(0.42f)), outside_factor);
  static vm_vec3 const portal_dir = ::gl::normalize(vm_vec3(0.08f, -0.15f, -0.98f));
  float pb_t = ::std::max(portal_dir.y * 0.55f + 0.45f, 0.0f);
  vec<3> pb42(f(0.42f * pb_t * 0.42f), f(0.17f * pb_t * 0.42f), f(0.075f * pb_t * 0.42f));
  vec<3> to_bounce(f(0.4f) - wp.x, f(0.8f) - wp.y, f(-4.5f) - wp.z);
  f b_dist = length(to_bounce);
  vec<3> b_dir = to_bounce / max(b_dist, f(0.25f));
  f b_atten = f(1.0f) / (f(1.0f) + b_dist * b_dist * f(0.018f));
  f b_ndot = max(b_dir.y * f(0.65f) + f(0.35f), f(0.0f));
  vec<3> cavern(f(1.28f) * b_atten * b_ndot * f(1.15f), f(0.68f) * b_atten * b_ndot * f(1.15f),
                f(0.32f) * b_atten * b_ndot * f(1.15f));
  vec<3> indirect = ((sky_col + pb42) + cavern) * albedo * gtao;
  f r1 = f(1.0f) - ndotv;
  f r2 = r1 * r1;
  float s_rim = ::std::max(u.sun_dir.y * 0.5f + 0.5f, 0.0f);
  f rim = (r2 * r2) * f(s_rim) * (f(0.08f) + f(0.42f) * sun_vis);
  vec<3> rim_t(f(1.05f) * rim * gtao * f(0.28f), f(0.52f) * rim * gtao * f(0.28f),
               f(0.18f) * rim * gtao * f(0.28f));
  vec<3> color = (lo + indirect) + rim_t;
  f fog_on = gtf(dist, f(u.fog_start));
  alignas(32) float fm[width];
  fog_on.store(fm);
  bool any_fog = false;
  for (int i = 0; i < width; ++i)
    if (fm[i] != 0.0f) {
      any_fog = true;
      break;
    }
  if (any_fog) {
    vec<3> vd(-v.x, -v.y, -v.z);
    vec<3> hd(vd.x, max(vd.y, f(0.03f)), vd.z);
    vec<3> hnd = hd / sqrt(dot(hd, hd));
    f sun_dot = max(dot(hnd, v3(u.sun_dir)), f(0.0f));
    f t = f(1.0f) - clamp(hnd.y, f(0.0f), f(1.0f));
    vec<3> sky = mix3(vec<3>(f(0.032f), f(0.135f), f(0.44f)),
                              vec<3>(f(0.15f), f(0.34f), f(0.64f)),
                              sample_lut(t, vm_pow_145_tab(), 513u));
    vec<3> h_tint = mix3(vec<3>(f(0.52f), f(0.56f), f(0.68f)),
                                 vec<3>(f(1.15f), f(0.66f), f(0.36f)),
                                 sample_lut(sun_dot, vm_pow_14_tab(), 513u) * f(0.78f) +
                                     f(0.22f));
    sky = mix3(sky, h_tint, sample_lut(t, vm_pow_42_tab(), 513u) * f(0.88f));
    f sd2 = sun_dot * sun_dot;
    f glow6 = sd2 * sd2 * sd2 * f(0.48f);
    vec<3> haze(sky.x + f(1.65f) * glow6, sky.y + f(0.92f) * glow6, sky.z + f(0.40f) * glow6);
    vec<3> dust_col = mix3(vec<3>(f(0.72f), f(0.38f), f(0.20f)), haze * f(0.58f),
                                   f(0.42f));
    f ex = exp2f((f(0.0f) - (dist - f(u.fog_start)) * f(0.0022f)) *
                 f(1.4426950408889634f));
    f fog_amt = clamp((f(1.0f) - ex) * f(0.48f), f(0.0f), f(0.48f));
    color = select(fog_on, mix3(color, dust_col, fog_amt), color);
  }

  alignas(32) float cx[width], cyv[width], czv[width];
  color.x.store(cx);
  color.y.store(cyv);
  color.z.store(czv);
  std::size_t o = (std::size_t(y) * w + x) * 4u;
  for (int i = 0; i < width; ++i) {
    std::size_t oi = o + std::size_t(i) * 4u;
    hdr_out[oi + 0u] = ::std::max(cx[i], 0.0f);
    hdr_out[oi + 1u] = ::std::max(cyv[i], 0.0f);
    hdr_out[oi + 2u] = ::std::max(czv[i], 0.0f);
    hdr_out[oi + 3u] = 1.0f;
  }
}

template<typename T>
struct VmBgFillCompute {
  COMPUTE_SHADER(VmBgFillCompute, T, 1, 1, 1);
  UNIFORM(u, vm_floor_uniforms);
  UNIFORM(gtao_buf, float const*);
  UNIFORM(shadow_map, float const*);
  UNIFORM(floor_diff_tex, ::gl::Texture2D);
  UNIFORM(floor_nor_tex, ::gl::Texture2D);
  BUFFER(vis_buf, unsigned const*);
  BUFFER(depth_buf, float const*);
  BUFFER(hdr_out, float*);

  void main() {
    unsigned w = static_cast<unsigned>(u.screen_info.x);
    unsigned h = static_cast<unsigned>(u.screen_info.y);
    unsigned x0 = gl_WorkGroupID.x * 8u;
    unsigned y0 = gl_WorkGroupID.y * 8u;
    bool lane_ok = floor_diff_tex.data == nullptr &&
                   static_cast<unsigned>(u.screen_info.z) > 0u &&
                   static_cast<unsigned>(u.screen_info.w) > 0u && u.shadow_w > 0u &&
                   u.shadow_h > 0u;
    for (unsigned y = y0; y < y0 + 8u && y < h; ++y) {
      for (unsigned x = x0; x < x0 + 8u; x += ::gl::lane::width) {
        if (lane_ok && x + ::gl::lane::width <= w) {
          unsigned vo = y * w + x;
          unsigned di = (h - 1u - y) * w + x;
          bool ok = true;
          for (unsigned i = 0; i < ::gl::lane::width; ++i)
            if (vis_buf[vo + i] != 0u || depth_buf[di + i] >= 0.99999f) {
              ok = false;
              break;
            }
          if (ok) {
            vm_bgfill_floor_group(u, gtao_buf, shadow_map, hdr_out, x, y, w, h);
            continue;
          }
        }
        for (unsigned xx = x; xx < x0 + 8u && xx < w; ++xx)
          pixel(xx, y);
        break;
      }
    }
  }

  void pixel(unsigned x, unsigned y) {
    unsigned w = static_cast<unsigned>(u.screen_info.x);
    unsigned h = static_cast<unsigned>(u.screen_info.y);
    if (x >= w || y >= h)
      return;
    if (vis_buf[y * w + x] != 0u)
      return;
    float fx = float(x) + 0.5f;
    float fy = float(y) + 0.5f;
    float stored = depth_buf[(h - 1u - y) * w + x];
    vm_vec3 col;
    if (stored >= 0.99999f) {
      vm_vec3 n = vm_ray_dir(u, fx, fy);
      float len = ::gl::length(n);
      vm_vec3 rd = len > 1e-6f ? n / len : vm_vec3(0.0f, 0.0f, 1.0f);
      col = vm_eval_scene_sky(rd, u.sun_dir);
    } else {
      float du_dx = 0.0f, dv_dx = 0.0f, du_dy = 0.0f, dv_dy = 0.0f;
      vm_vec3 wp = vm_floor_pixel(u, fx, fy, &du_dx, &dv_dx, &du_dy, &dv_dy);
      vm_vec3 n(0.0f, 1.0f, 0.0f);
      vm_vec3 albedo = vm_floor_base_albedo();
      if (floor_diff_tex.data != nullptr) {
        float const tu = wp.x * 0.14f;
        float const tv = wp.z * 0.14f;
        vm_vec4 d =
            vm_sample_tex_grad(floor_diff_tex, tu, tv, du_dx, dv_dx, du_dy, dv_dy);
        albedo = vm_vec3(d.x * 0.82f, d.y * 0.54f, d.z * 0.36f);
        if (floor_nor_tex.data != nullptr) {
          vm_vec4 nr =
              vm_sample_tex_grad(floor_nor_tex, tu, tv, du_dx, dv_dx, du_dy, dv_dy);
          float nx = nr.x * 2.0f - 1.0f;
          float ny = nr.y * 2.0f - 1.0f;
          n = ::gl::normalize(vm_vec3(nx * 0.65f, 1.0f, ny * 0.65f));
        }
      }
      float gtao = vm_sample_gtao(gtao_buf, static_cast<unsigned>(u.screen_info.z),
                                  static_cast<unsigned>(u.screen_info.w), fx / w, fy / h);
      float sun_vis = vm_shadow_pcf(wp, n, u.sun_dir, shadow_map, u.shadow_w, u.shadow_h,
                                    u.shadow_view_proj, u.inv_shadow_size, fx, fy);
      col = vm_shade_surface_core(wp, n, albedo, vm_vec3(0.04f), 0.88f, 0.0f, gtao,
                                  sun_vis, u.cam_pos, u.sun_dir, u.fog_start);
    }
    std::size_t o = (std::size_t(y) * w + x) * 4u;
    hdr_out[o + 0u] = ::std::max(col.x, 0.0f);
    hdr_out[o + 1u] = ::std::max(col.y, 0.0f);
    hdr_out[o + 2u] = ::std::max(col.z, 0.0f);
    hdr_out[o + 3u] = 1.0f;
  }
};
using VmBgFillComputeProgram = ::gl::ComputeProgram<float, VmBgFillCompute>;

struct vm_extract_uniforms {
  float vol_strength;
  float pad0;
  float pad1;
  float pad2;
  unsigned src_w;
  unsigned src_h;
  unsigned target_w;
  unsigned target_h;
};

struct vm_blur_uniforms {
  float dir_x;
  float dir_y;
  unsigned src_w;
  unsigned src_h;
  unsigned target_w;
  unsigned target_h;
};

struct vm_composite_uniforms {
  unsigned width;
  unsigned height;
  float exposure;
  float bloom_intensity;
  float vol_strength;
  float inv_vol_w;
  float inv_vol_h;
  float pad0;
  unsigned bloom_w;
  unsigned bloom_h;
  unsigned vol_w;
  unsigned vol_h;
};

inline void
vm_store_rgb(float* out, vm_vec3 rgb) {
  out[0] = rgb.x;
  out[1] = rgb.y;
  out[2] = rgb.z;
  out[3] = 1.0f;
}

template<typename T>
struct VmBloomExtract {
  COMPUTE_SHADER(VmBloomExtract, T, 1, 1, 1);
  UNIFORM(u, vm_extract_uniforms);
  BUFFER(src, float const*);
  BUFFER(vol, float const*);
  BUFFER(dst, float*);

  void main() {
    vm_screen_tile(*this);
  }

  void pixel(unsigned x, unsigned y) {
    if (x >= u.target_w || y >= u.target_h)
      return;
    unsigned o = (y * u.target_w + x) * 4u;
    vm_vec3 rgb(0.0f);
    for (unsigned dy = 0; dy < 2; ++dy)
      for (unsigned dx = 0; dx < 2; ++dx) {
        unsigned sx = ::std::min(2 * x + dx, u.src_w - 1u);
        unsigned sy = ::std::min(2 * y + dy, u.src_h - 1u);
        unsigned i = (sy * u.src_w + sx) * 4u;
        rgb = rgb + vm_vec3(src[i], src[i + 1], src[i + 2]);
      }
    rgb = rgb * 0.25f;
    if (u.vol_strength > 0.0f)
      rgb = rgb + vm_vec3(vol[o], vol[o + 1], vol[o + 2]) * u.vol_strength;
    for (int i = 0; i < 3; ++i)
      rgb[i] = ::std::min(rgb[i], 12.0f);
    float luma = ::std::max({rgb.x, rgb.y, rgb.z});
    float thresh = 1.05f, knee = 0.52f;
    float soft = ::std::clamp(luma - thresh + knee, 0.0f, 2.0f * knee);
    float contrib = ::std::max(luma - thresh, soft * soft / (4.0f * knee + 1e-5f));
    vm_store_rgb(dst + o, rgb * (contrib / ::std::max(luma, 1e-5f)));
  }
};

template<typename T>
struct VmBloomBlur {
  COMPUTE_SHADER(VmBloomBlur, T, 1, 1, 1);
  UNIFORM(u, vm_blur_uniforms);
  BUFFER(src, float const*);
  BUFFER(dst, float*);

  void main() {
    vm_screen_tile(*this);
  }

  void pixel(unsigned x, unsigned y) {
    if (x >= u.target_w || y >= u.target_h)
      return;
    float uvx = (float(x) + 0.5f) / u.target_w;
    float uvy = (float(y) + 0.5f) / u.target_h;
    auto sample = [&](float d) {
      return vm_bilinear_rgb(src, u.src_w, u.src_h, uvx + d * (u.dir_x / u.src_w),
                             uvy + d * (u.dir_y / u.src_h));
    };
    vm_vec3 sum = sample(0.0f) * 0.22702703f +
                  (sample(1.9846f) + sample(-1.9846f)) * 0.3162162f +
                  (sample(5.4615f) + sample(-5.4615f)) * 0.0702703f;
    vm_store_rgb(dst + (y * u.target_w + x) * 4u, sum);
  }
};

inline void vm_tonemap_lane(vm_composite_uniforms const& u, float const* hdr_buf,
                            float const* bloom_buf, float const* vol_buf,
                            unsigned char* dst, unsigned x, unsigned y) {
  using namespace ::gl::lane;
  alignas(32) float fxa[width];
  for (int i = 0; i < width; ++i)
    fxa[i] = float(x + i) + 0.5f;
  f uvx = pack(fxa) / f(float(u.width));
  f uvy = f(float(y) + 0.5f) / f(float(u.height));
  std::size_t o = (std::size_t(y) * u.width + x) * 4u;
  alignas(32) float hr[width], hg[width], hb[width];
  for (int k = 0; k < width; ++k) {
    hr[k] = hdr_buf[o + std::size_t(k) * 4u];
    hg[k] = hdr_buf[o + std::size_t(k) * 4u + 1u];
    hb[k] = hdr_buf[o + std::size_t(k) * 4u + 2u];
  }
  f col_r = select(ltf(pack(hr), f(0.0f)), f(0.0f), pack(hr));
  f col_g = select(ltf(pack(hg), f(0.0f)), f(0.0f), pack(hg));
  f col_b = select(ltf(pack(hb), f(0.0f)), f(0.0f), pack(hb));
  vec<3> bloom = bilinear_rgb(bloom_buf, u.bloom_w, u.bloom_h, uvx, uvy);
  vec<3> vol;
  if (u.vol_strength > 0.0f) {
    f vdx = f(u.inv_vol_w) * f(0.72f);
    f vdy = f(u.inv_vol_h) * f(0.72f);
    vec<3> s0 = bilinear_rgb(vol_buf, u.vol_w, u.vol_h, uvx + vdx, uvy + vdy);
    vec<3> s1 = bilinear_rgb(vol_buf, u.vol_w, u.vol_h, uvx - vdx, uvy + vdy);
    vec<3> s2 = bilinear_rgb(vol_buf, u.vol_w, u.vol_h, uvx + vdx, uvy - vdy);
    vec<3> s3 = bilinear_rgb(vol_buf, u.vol_w, u.vol_h, uvx - vdx, uvy - vdy);
    vol = ((s0 + s1) + s2) + s3;
    vol = vol * f(0.25f * u.vol_strength);
  } else {
    vol = vec<3>(f(0.0f), f(0.0f), f(0.0f));
  }
  f bi = f(u.bloom_intensity);
  col_r = (col_r + vol.x) + bloom.x * bi;
  col_g = (col_g + vol.y) + bloom.y * bi;
  col_b = (col_b + vol.z) + bloom.z * bi;
  f exposure = f(u.exposure);
  col_r *= exposure;
  col_g *= exposure;
  col_b *= exposure;
  auto aces_ch = [](f cx) {
    f num = cx * (f(2.51f) * cx + f(0.03f));
    f den = cx * (f(2.43f) * cx + f(0.59f)) + f(0.14f);
    f v = num / den;
    return select(ltf(v, f(0.0f)), f(0.0f), select(gtf(v, f(1.0f)), f(1.0f), v));
  };
  f mx = aces_ch(col_r), my = aces_ch(col_g), mz = aces_ch(col_b);
  f lum = (mx * f(0.2126f) + my * f(0.7152f)) + mz * f(0.0722f);
  mx = lum + (mx - lum) * f(1.12f);
  my = lum + (my - lum) * f(1.12f);
  mz = lum + (mz - lum) * f(1.12f);
  auto clamp01 = [](f v) {
    return select(ltf(v, f(0.0f)), f(0.0f), select(gtf(v, f(1.0f)), f(1.0f), v));
  };
  mx = clamp01(mx);
  my = clamp01(my);
  mz = clamp01(mz);
  f sx = mx * mx * (f(3.0f) - f(2.0f) * mx);
  f sy = my * my * (f(3.0f) - f(2.0f) * my);
  f sz = mz * mz * (f(3.0f) - f(2.0f) * mz);
  mx = mx + (sx - mx) * f(0.12f);
  my = my + (sy - my) * f(0.12f);
  mz = mz + (sz - mz) * f(0.12f);
  f dx = uvx - f(0.5f);
  f dy = uvy - f(0.5f);
  f vig = f(1.0f) - (dx * dx + dy * dy) * f(0.24f);
  f vg = select(ltf(vig, f(0.78f)), f(0.78f), select(gtf(vig, f(1.0f)), f(1.0f), vig));
  mx *= vg;
  my *= vg;
  mz *= vg;
  alignas(32) float vz[width], vy[width], vx[width];
  sample_lut(mz, gamma_22_tab(), 4097u).store(vz);
  sample_lut(my, gamma_22_tab(), 4097u).store(vy);
  sample_lut(mx, gamma_22_tab(), 4097u).store(vx);
  for (int k = 0; k < width; ++k) {
    dst[o + std::size_t(k) * 4u] = ::gl::unorm8(vz[k]);
    dst[o + std::size_t(k) * 4u + 1u] = ::gl::unorm8(vy[k]);
    dst[o + std::size_t(k) * 4u + 2u] = ::gl::unorm8(vx[k]);
    dst[o + std::size_t(k) * 4u + 3u] = 255;
  }
}

template<typename T>
struct VmTonemap {
  COMPUTE_SHADER(VmTonemap, T, 1, 1, 1);
  UNIFORM(u, vm_composite_uniforms);
  BUFFER(hdr_buf, float const*);
  BUFFER(bloom_buf, float const*);
  BUFFER(vol_buf, float const*);
  BUFFER(dst, unsigned char*);

  void main() {
    unsigned w = u.width;
    unsigned h = u.height;
    unsigned x0 = gl_WorkGroupID.x * 8u;
    unsigned y0 = gl_WorkGroupID.y * 8u;
    for (unsigned y = y0; y < y0 + 8u && y < h; ++y) {
      for (unsigned x = x0; x < x0 + 8u; x += ::gl::lane::width) {
        if (x + ::gl::lane::width <= w) {
          vm_tonemap_lane(u, hdr_buf, bloom_buf, vol_buf, dst, x, y);
          continue;
        }
        for (unsigned xx = x; xx < x0 + 8u && xx < w; ++xx)
          pixel(xx, y);
        break;
      }
    }
  }

  void pixel(unsigned px, unsigned py) {
    if (px >= u.width || py >= u.height)
      return;
    float uvx = (float(px) + 0.5f) / u.width;
    float uvy = (float(py) + 0.5f) / u.height;
    unsigned ho = (py * u.width + px) * 4u;
    vm_vec3 hdr(hdr_buf[ho], hdr_buf[ho + 1], hdr_buf[ho + 2]);
    vm_vec3 bloom = vm_bilinear_rgb(bloom_buf, u.bloom_w, u.bloom_h, uvx, uvy);
    vm_vec3 vol(0.0f);
    if (u.vol_strength > 0.0f) {
      float vdx = u.inv_vol_w * 0.72f;
      float vdy = u.inv_vol_h * 0.72f;
      vm_vec3 s0 = vm_bilinear_rgb(vol_buf, u.vol_w, u.vol_h, uvx + vdx, uvy + vdy);
      vm_vec3 s1 = vm_bilinear_rgb(vol_buf, u.vol_w, u.vol_h, uvx - vdx, uvy + vdy);
      vm_vec3 s2 = vm_bilinear_rgb(vol_buf, u.vol_w, u.vol_h, uvx + vdx, uvy - vdy);
      vm_vec3 s3 = vm_bilinear_rgb(vol_buf, u.vol_w, u.vol_h, uvx - vdx, uvy - vdy);
      vol = (s0 + s1 + s2 + s3) * (0.25f * u.vol_strength);
    }
    vm_vec3 col(::std::max(hdr.x, 0.0f), ::std::max(hdr.y, 0.0f),
                ::std::max(hdr.z, 0.0f));
    col = col + vol + bloom * u.bloom_intensity;
    col = col * u.exposure;
    vm_vec3 mapped = aces(col);
    float lum = mapped.x * 0.2126f + mapped.y * 0.7152f + mapped.z * 0.0722f;
    mapped = vm_vec3(lum) + (mapped - vm_vec3(lum)) * 1.12f;
    mapped = vm_vec3(::std::clamp(mapped.x, 0.0f, 1.0f),
                     ::std::clamp(mapped.y, 0.0f, 1.0f),
                     ::std::clamp(mapped.z, 0.0f, 1.0f));
    vm_vec3 sc(mapped.x * mapped.x * (3.0f - 2.0f * mapped.x),
               mapped.y * mapped.y * (3.0f - 2.0f * mapped.y),
               mapped.z * mapped.z * (3.0f - 2.0f * mapped.z));
    mapped = mix3(mapped, sc, 0.12f);
    float dx = uvx - 0.5f;
    float dy = uvy - 0.5f;
    float vig = 1.0f - (dx * dx + dy * dy) * 0.24f;
    mapped = mapped * ::std::clamp(vig, 0.78f, 1.0f);
    dst[ho] = ::gl::unorm8(::gl::lane::gamma_22(mapped.z));
    dst[ho + 1] = ::gl::unorm8(::gl::lane::gamma_22(mapped.y));
    dst[ho + 2] = ::gl::unorm8(::gl::lane::gamma_22(mapped.x));
    dst[ho + 3] = 255;
  }
};

using VmBloomExtractProgram = ::gl::ComputeProgram<float, VmBloomExtract>;
using VmBloomBlurProgram = ::gl::ComputeProgram<float, VmBloomBlur>;
using VmTonemapProgram = ::gl::ComputeProgram<float, VmTonemap>;

}
