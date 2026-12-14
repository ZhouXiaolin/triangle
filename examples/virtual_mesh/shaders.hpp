#pragma once

#include <softgl/softgl.hpp>

#include "mesh_decode.hpp"

#include <algorithm>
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

struct vm_occ_candidate {
  unsigned cluster_id;
  unsigned global_inst;
  unsigned is_fallback;
  unsigned own_err_bits;
  unsigned page_slot;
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
  unsigned pos15;
  unsigned hiz_w0;
  unsigned hiz_h0;
  unsigned max_mip;
  unsigned use_hiz;
  float near_plane;
  float viewport_w;
  float viewport_h;
  vm_vec3 mat_tint;
  float triplanar_scale;
  unsigned group_index;
  vm_vec3 sun_dir;
  unsigned global_inst_offset;
  unsigned max_surv_tris;
  unsigned tile_stride;
  unsigned inv_pos_max_bits;
  float inv_pos_max;
  vm_vec3 beam_color;
  float pad_beam;
  vm_mat4 shadow_view_proj;
  vm_mat4 inv_proj;
  vm_mat4 inv_view_proj;
  vm_vec4 shadow_planes[6];
  vm_vec4 light_info;
  vm_vec4 scene_info;
  float fog_start;
  unsigned shadow_map_w;
  unsigned shadow_map_h;
  unsigned ao_half_w;
  unsigned ao_half_h;
  unsigned shadow_stop_lod;
  float shadow_proj_scale;
  float shadow_error_threshold;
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

inline bool
vm_is_occluded_by_hiz(vm_vec4 sphere, ::gl::Image2D const& hiz, unsigned hiz_w0,
                      unsigned hiz_h0, unsigned max_mip, vm_mat4 const& view_mat,
                      vm_mat4 const& proj_mat, float near_plane, unsigned flags) {
  if ((flags & 16u) == 0u)
    return false;
  if (hiz_w0 == 0u || hiz_h0 == 0u)
    return false;

  vm_vec4 vc = view_mat * vm_vec4(sphere.x, sphere.y, sphere.z, 1.0f);
  float r = sphere.w;
  float z = -vc.z;
  if (z - r <= near_plane + 0.01f)
    return false;

  float p00 = proj_mat[0][0];
  float p11 = proj_mat[1][1];
  if (::std::abs(p00) < 1e-9f || ::std::abs(p11) < 1e-9f)
    return false;

  float cx = vc.x;
  float lx2 = cx * cx + z * z;
  float min_ndc_x = -1.0f, max_ndc_x = 1.0f;
  if (lx2 > r * r) {
    float inv_l = 1.0f / ::std::sqrt(lx2);
    float ux = cx * inv_l, uz = z * inv_l;
    float sin_a = r * inv_l;
    float cos_a = ::std::sqrt(::std::max(0.0f, 1.0f - sin_a * sin_a));
    float left_x = ux * cos_a - uz * sin_a;
    float left_z = uz * cos_a + ux * sin_a;
    float right_x = ux * cos_a + uz * sin_a;
    float right_z = uz * cos_a - ux * sin_a;
    if (left_z > 1e-4f)
      min_ndc_x = p00 * (left_x / left_z);
    if (right_z > 1e-4f)
      max_ndc_x = p00 * (right_x / right_z);
  }
  float cy = vc.y;
  float ly2 = cy * cy + z * z;
  float min_ndc_y = -1.0f, max_ndc_y = 1.0f;
  if (ly2 > r * r) {
    float inv_l = 1.0f / ::std::sqrt(ly2);
    float uy = cy * inv_l, uz = z * inv_l;
    float sin_a = r * inv_l;
    float cos_a = ::std::sqrt(::std::max(0.0f, 1.0f - sin_a * sin_a));
    float bot_y = uy * cos_a - uz * sin_a;
    float bot_z = uz * cos_a + uy * sin_a;
    float top_y = uy * cos_a + uz * sin_a;
    float top_z = uz * cos_a - uy * sin_a;
    if (bot_z > 1e-4f)
      min_ndc_y = p11 * (bot_y / bot_z);
    if (top_z > 1e-4f)
      max_ndc_y = p11 * (top_y / top_z);
  }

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

  float rect_w = (uv_max_x - uv_min_x) * static_cast<float>(hiz_w0);
  float rect_h = (uv_max_y - uv_min_y) * static_cast<float>(hiz_h0);
  float max_rect = ::std::max(rect_w, rect_h);
  unsigned mip = 0u;
  if (max_rect > 3.0f) {
    float lg = ::std::ceil(::std::log2(max_rect * (1.0f / 3.0f)));
    mip = static_cast<unsigned>(::std::clamp(lg, 1.0f, static_cast<float>(max_mip)));
  }
  unsigned mip_w = ::std::max(1u, hiz_w0 >> mip);
  unsigned mip_h = ::std::max(1u, hiz_h0 >> mip);
  unsigned x0 = ::std::min(static_cast<unsigned>(uv_min_x * static_cast<float>(mip_w)), mip_w - 1u);
  unsigned x1 = ::std::min(static_cast<unsigned>(uv_max_x * static_cast<float>(mip_w)), mip_w - 1u);
  unsigned y0 = ::std::min(static_cast<unsigned>(uv_min_y * static_cast<float>(mip_h)), mip_h - 1u);
  unsigned y1 = ::std::min(static_cast<unsigned>(uv_max_y * static_cast<float>(mip_h)), mip_h - 1u);

  float d00 = ::gl::imageLoad<float>(hiz, mip, x0, y0);
  if (win_z_min <= d00 + 0.00003f)
    return false;
  if (x0 != x1 || y0 != y1) {
    float d10 = ::gl::imageLoad<float>(hiz, mip, x1, y0);
    float d01 = ::gl::imageLoad<float>(hiz, mip, x0, y1);
    float d11 = ::gl::imageLoad<float>(hiz, mip, x1, y1);
    float max_corner = ::std::max(::std::max(d10, d01), d11);
    if (win_z_min <= max_corner + 0.00003f)
      return false;
    if (x1 - x0 > 1u || y1 - y0 > 1u) {
      for (unsigned y = y0; y <= y1; ++y)
        for (unsigned x = x0; x <= x1; ++x) {
          if ((x == x0 || x == x1) && (y == y0 || y == y1))
            continue;
          float d = ::gl::imageLoad<float>(hiz, mip, x, y);
          if (win_z_min <= d + 0.00003f)
            return false;
        }
    }
  }
  return true;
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

inline float
vm_ign(float px, float py) {
  float d = px * 0.06711056f + py * 0.00583715f;
  float f = d - ::std::floor(d);
  float g = 52.9829189f * f;
  return g - ::std::floor(g);
}

inline float
vm_lin_depth(float d, vm_mat4 const& inv_proj) {
  float ndc_z = 2.0f * d - 1.0f;
  float den = inv_proj[2][3] * ndc_z + inv_proj[3][3];
  return den > 1e-6f ? 1.0f / den : 65500.0f;
}

inline vm_vec3
vm_eval_scene_sky(vm_vec3 const& dir, vm_vec3 const& sun_dir) {
  float up = ::std::clamp(dir.y, -0.1f, 1.0f);
  float sun_dot = ::std::max(::gl::dot(dir, sun_dir), 0.0f);
  vm_vec3 zenith(0.032f, 0.135f, 0.44f);
  vm_vec3 mid(0.15f, 0.34f, 0.64f);
  vm_vec3 dust_horiz(1.15f, 0.66f, 0.36f);
  vm_vec3 cool_horiz(0.52f, 0.56f, 0.68f);
  vm_vec3 sky = mix3(zenith, mid, ::std::pow(1.0f - ::std::clamp(up, 0.0f, 1.0f), 1.45f));
  vm_vec3 h_tint = mix3(cool_horiz, dust_horiz,
                        ::std::pow(sun_dot, 1.4f) * 0.78f + 0.22f);
  sky = mix3(sky, h_tint, ::std::pow(1.0f - ::std::clamp(up, 0.0f, 1.0f), 4.2f) * 0.88f);
  float glow6 = ::std::pow(sun_dot, 6.0f) * 0.48f;
  sky = vm_vec3(sky.x + 1.65f * glow6, sky.y + 0.92f * glow6, sky.z + 0.40f * glow6);
  float glow44 = ::std::pow(sun_dot, 44.0f) * 1.10f;
  sky = vm_vec3(sky.x + 2.80f * glow44, sky.y + 1.72f * glow44, sky.z + 0.82f * glow44);
  float disk = smoothstep(0.9990f, 0.9998f, sun_dot);
  return vm_vec3(sky.x + 16.0f * disk, sky.y + 11.0f * disk, sky.z + 6.0f * disk);
}

inline vm_vec3
vm_eval_horizon_haze(vm_vec3 const& dir, vm_vec3 const& sun_dir) {
  float up = ::std::clamp(dir.y, 0.0f, 1.0f);
  float sun_dot = ::std::max(::gl::dot(dir, sun_dir), 0.0f);
  vm_vec3 zenith(0.032f, 0.135f, 0.44f);
  vm_vec3 mid(0.15f, 0.34f, 0.64f);
  vm_vec3 dust_horiz(1.15f, 0.66f, 0.36f);
  vm_vec3 cool_horiz(0.52f, 0.56f, 0.68f);
  vm_vec3 base = mix3(zenith, mid, ::std::pow(1.0f - up, 1.45f));
  vm_vec3 h_tint = mix3(cool_horiz, dust_horiz,
                        ::std::pow(sun_dot, 1.4f) * 0.78f + 0.22f);
  vm_vec3 haze = mix3(base, h_tint, ::std::pow(1.0f - up, 4.2f) * 0.88f);
  float glow6 = ::std::pow(sun_dot, 6.0f) * 0.48f;
  return vm_vec3(haze.x + 1.65f * glow6, haze.y + 0.92f * glow6, haze.z + 0.40f * glow6);
}

inline float
vm_shadow_tap(float const* shadow_map, unsigned w, unsigned h, float su, float sv,
              float z_ref) {
  if (w == 0u || h == 0u)
    return 1.0f;
  float cu = ::std::clamp(su, 0.0f, 1.0f);
  float cv = ::std::clamp(sv, 0.0f, 1.0f);
  unsigned x = ::std::min(w - 1u, static_cast<unsigned>(cu * float(w)));
  unsigned ry = static_cast<unsigned>(cv * float(h));
  if (ry >= h)
    ry = h - 1u;
  return shadow_map[(h - 1u - ry) * w + x] >= z_ref ? 1.0f : 0.0f;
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
  float dw = 0.5f * ndc4.z + 0.5f;
  float in_box = smoothstep(0.0f, 0.06f, su) * smoothstep(0.0f, 0.06f, 1.0f - su) *
                 smoothstep(0.0f, 0.06f, sv) * smoothstep(0.0f, 0.06f, 1.0f - sv) *
                 (dw >= 0.0f && dw <= 1.0f ? 1.0f : 0.0f);
  if (in_box <= 0.001f)
    return 1.0f;
  float z_ref = ::std::clamp(dw - 0.00055f, 0.0f, 1.0f);
  float rad = inv_shadow_size * 1.65f;
  float ang = vm_ign(px, py) * 6.2831853f;
  float ca = ::std::cos(ang) * rad;
  float sa = ::std::sin(ang) * rad;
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
  vm_vec3 portal_dir = ::gl::normalize(vm_vec3(0.08f, -0.15f, -0.98f));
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
  vm_vec3 color = lo + indirect;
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
  if (half_w == 0u || half_h == 0u)
    return 1.0f;
  float px = u * float(half_w) - 0.5f;
  float py = v * float(half_h) - 0.5f;
  int x0 = static_cast<int>(::std::floor(px));
  int y0 = static_cast<int>(::std::floor(py));
  float fx = px - static_cast<float>(x0);
  float fy = py - static_cast<float>(y0);
  auto at = [&](int x, int y) {
    unsigned cx = x < 0 ? 0u : (unsigned(x) >= half_w ? half_w - 1u : unsigned(x));
    unsigned cy = y < 0 ? 0u : (unsigned(y) >= half_h ? half_h - 1u : unsigned(y));
    return ao_buf[cy * half_w + cx];
  };
  float a = mix(at(x0, y0), at(x0 + 1, y0), fx);
  float b = mix(at(x0, y0 + 1), at(x0 + 1, y0 + 1), fx);
  return mix(a, b, fy);
}

inline vm_vec3
vm_bilinear_rgb(float const* buf, unsigned w, unsigned h, float u, float v) {
  if (w == 0u || h == 0u)
    return vm_vec3(0.0f);
  float px = u * float(w) - 0.5f;
  float py = v * float(h) - 0.5f;
  int x0 = static_cast<int>(::std::floor(px));
  int y0 = static_cast<int>(::std::floor(py));
  float fx = px - static_cast<float>(x0);
  float fy = py - static_cast<float>(y0);
  auto at = [&](int x, int y) {
    unsigned cx = x < 0 ? 0u : (unsigned(x) >= w ? w - 1u : unsigned(x));
    unsigned cy = y < 0 ? 0u : (unsigned(y) >= h ? h - 1u : unsigned(y));
    unsigned o = (cy * w + cx) * 4u;
    return vm_vec3(buf[o], buf[o + 1], buf[o + 2]);
  };
  vm_vec3 top = mix3(at(x0, y0), at(x0 + 1, y0), fx);
  vm_vec3 bot = mix3(at(x0, y0 + 1), at(x0 + 1, y0 + 1), fx);
  return mix3(top, bot, fy);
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
  unsigned wx1 = (wx0 + 1u) % lw, wy1 = (wy0 + 1u) % lh;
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
  void main() {
    if (gl_LocalInvocationIndex == 0) {
      ctrl->total_vis_clusters = 0;
      ctrl->total_surv_tris = 0;
      ctrl->p1_vis_count = 0;
      ctrl->vis_start_idx = 0;
      ctrl->clamped_vis_clusters = 0;
      ctrl->occluded_count = 0;
      ctrl->visible_clusters = 0;
      ctrl->visible_triangles = 0;
      ctrl->frustum_culled = 0;
      ctrl->backface_culled = 0;
      ctrl->fallback_clusters = 0;
      ctrl->requested_groups = 0;
      ctrl->occluded_culled = 0;
      ctrl->phase2_rescued = 0;
      ctrl->overflow_tris = 0;
      ctrl->surv_total = 0;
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

template<typename T>
struct VmCullScene {
  COMPUTE_SHADER(VmCullScene, T, 64, 1, 1);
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

  void
  cluster_body(unsigned cid, unsigned vis_slot, unsigned const* clusters_raw,
               unsigned const* page_table, vm_mesh_instance const* instances,
               vm_visible_cluster* visible_list, vm_scene_control* ctrl,
               unsigned* group_requests, unsigned* page_last_used,
               unsigned const* page_pool, vm_occ_candidate* occ_candidates,
               ::gl::Image2D const& hiz_prev) {
    unsigned total_clusters = u.total_clusters;
    unsigned instance_count = static_cast<unsigned>(u.instance_count);
    if (cid >= total_clusters || vis_slot >= instance_count)
      return;
    unsigned flags = u.flags;
    unsigned frame_index = u.frame_index;
    bool reference_mode = (flags & 4u) != 0u;
    bool enable_hiz = (flags & 16u) != 0u;
    bool prev_hiz_ready = (flags & 32u) != 0u;
    bool has_bypass = (flags & 256u) != 0u;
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

    if (reference_mode) {
      if (own_lod != 0u)
        return;
      unsigned cold_base = total_clusters * 6u + cid * 14u;
      page_id = clusters_raw[cold_base + 10u] & 0xFFFFu;
      slot = page_table[page_id];
      if (slot == vm_page_not_resident_u)
        return;
      cluster_data_off = clusters_raw[cold_base + 12u];
      tri_cnt = (clusters_raw[cold_base + 13u] >> 16) & 0x7FFFu;
    } else {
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
      if (!is_ready && waiting_hiz_warmup)
        return;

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

      if (!is_ready) {
        if (wants_finer)
          return;
        if ((flags & 1u) != 0u && !vm_sphere_in_frustum(w_cull, u.frustum, 1.0f))
          return;
        if ((flags & 2u) != 0u &&
            vm_is_backface_culled(cull_sphere, normal_cone, inst.normal_mat, inst_pos,
                                  cull_cam_pos))
          return;
        if (enable_hiz && prev_hiz_ready &&
            vm_is_occluded_by_hiz(w_cull, hiz_prev, u.hiz_w0, u.hiz_h0, u.max_mip,
                                  u.prev_view, u.prev_proj, u.near_plane, flags))
          return;
        unsigned prio = vm_pack_stream_priority(parent_err_px) | 0x80000000u;
        unsigned prev = ::gl::atomicMax(&group_requests[own_group_id], prio);
        if (prev == 0u)
          ::gl::atomicAdd(&ctrl->requested_groups, 1u);
        return;
      }

      if (wants_finer) {
        if ((vm_group_state(child_group_id, page_table, u.group_bits_word_offset) & 1u) != 0u)
          return;
        is_fallback = true;
      }

      bool record_stats = is_ready && ((flags & 128u) != 0u);
      if ((flags & 1u) != 0u && !vm_sphere_in_frustum(w_cull, u.frustum, 1.0f)) {
        if (record_stats)
          ::gl::atomicAdd(&ctrl->frustum_culled, 1u);
        return;
      }
      if ((flags & 2u) != 0u &&
          vm_is_backface_culled(cull_sphere, normal_cone, inst.normal_mat, inst_pos,
                                cull_cam_pos)) {
        if (record_stats)
          ::gl::atomicAdd(&ctrl->backface_culled, 1u);
        return;
      }
      if (enable_hiz && prev_hiz_ready &&
          vm_is_occluded_by_hiz(w_cull, hiz_prev, u.hiz_w0, u.hiz_h0, u.max_mip,
                                u.prev_view, u.prev_proj, u.near_plane, flags)) {
        if (record_stats && (flags & 512u) == 0u)
          ::gl::atomicAdd(&ctrl->occluded_culled, 1u);
        if ((flags & 512u) == 0u) {
          unsigned occ_idx = ::gl::atomicAdd(&ctrl->occluded_count, 1u);
          if (occ_idx < u.max_visible) {
            occ_candidates[occ_idx].cluster_id = cid;
            occ_candidates[occ_idx].global_inst = vis_slot;
            occ_candidates[occ_idx].is_fallback = is_fallback ? 1u : 0u;
            occ_candidates[occ_idx].own_err_bits = ::std::bit_cast<unsigned>(own_err_px);
            occ_candidates[occ_idx].page_slot = slot;
          }
        }
        return;
      }

      if (!waiting_hiz_warmup && page_last_used[page_id] != frame_index)
        page_last_used[page_id] = frame_index;
      if (is_fallback && child_group_id != vm_invalid_group_u && !waiting_hiz_warmup) {
        unsigned prio = vm_pack_stream_priority(own_err_px);
        unsigned prev = ::gl::atomicMax(&group_requests[child_group_id], prio);
        if (prev == 0u)
          ::gl::atomicAdd(&ctrl->requested_groups, 1u);
      }
    }

    if (vm_pack_visible_cluster(cid, vis_slot, slot, cluster_data_off, tri_cnt, u,
                                clusters_raw, page_pool, visible_list, ctrl)) {
      if ((flags & 128u) != 0u) {
        ::gl::atomicAdd(&ctrl->visible_clusters, 1u);
        ::gl::atomicAdd(&ctrl->visible_triangles, tri_cnt);
        if (is_fallback)
          ::gl::atomicAdd(&ctrl->fallback_clusters, 1u);
      }
    }
  }

  void main() {
    unsigned cid = gl_GlobalInvocationID.x;
    unsigned vis_slot = gl_GlobalInvocationID.y;
    cluster_body(cid, vis_slot, clusters_raw, page_table, instances, visible_list, ctrl,
                 group_requests, page_last_used, page_pool, occ_candidates, hiz_prev);
  }
};
using VmCullSceneProgram = ::gl::ComputeProgram<float, VmCullScene>;

template<typename T>
struct VmWarmupRequests {
  COMPUTE_SHADER(VmWarmupRequests, T, 64, 1, 1);
  UNIFORM(u, vm_scene_uniforms);
  BUFFER(clusters_raw, unsigned*);
  BUFFER(page_table, unsigned*);
  BUFFER(instances, vm_mesh_instance*);
  BUFFER(group_requests, unsigned*);
  BUFFER(page_last_used, unsigned*);
  BUFFER(ctrl, vm_scene_control*);
  IMAGE(hiz, ::gl::Image2D);

  void main() {
    unsigned cid = gl_GlobalInvocationID.x;
    unsigned total_clusters = u.total_clusters;
    if (cid >= total_clusters)
      return;
    unsigned vis_slot = gl_GlobalInvocationID.y;
    unsigned instance_count = static_cast<unsigned>(u.instance_count);
    if (vis_slot >= instance_count)
      return;
    unsigned flags = u.flags;
    if ((flags & 4u) != 0u)
      return;
    bool has_bypass = (flags & 256u) != 0u;
    vm_mesh_instance const& inst = instances[vis_slot];
    vm_mat4 model = inst.model;
    float sc = inst.inst_info.x;
    vm_vec3 inst_pos(model[3].x, model[3].y, model[3].z);
    vm_vec3 cull_cam_pos = u.cull_cam_pos;
    float error_threshold = u.error_threshold;
    float proj_scale = u.proj_scale;

    unsigned hot_base = cid * 6u;
    unsigned lod_and_group = clusters_raw[hot_base + 5u];
    unsigned own_group_id = (lod_and_group >> 8) & 0xFFFFFFu;
    vm_vec4 parent_sphere(
        ::std::bit_cast<float>(clusters_raw[hot_base + 0u]),
        ::std::bit_cast<float>(clusters_raw[hot_base + 1u]),
        ::std::bit_cast<float>(clusters_raw[hot_base + 2u]),
        ::std::bit_cast<float>(clusters_raw[hot_base + 3u]));
    float parent_err_px = vm_project_error(
        ::std::bit_cast<float>(clusters_raw[hot_base + 4u]) * sc,
        vm_transform_sphere(parent_sphere, model, sc), cull_cam_pos, proj_scale);
    if (parent_err_px <= error_threshold &&
        (!has_bypass ||
         (vm_group_state(own_group_id, page_table, u.group_bits_word_offset) & 2u) == 0u))
      return;

    unsigned cold_base = total_clusters * 6u + cid * 14u;
    unsigned page_id = clusters_raw[cold_base + 10u] & 0xFFFFu;
    unsigned slot = page_table[page_id];
    bool own_grp_ready =
        (vm_group_state(own_group_id, page_table, u.group_bits_word_offset) & 1u) != 0u;
    if (slot == vm_page_not_resident_u && own_grp_ready)
      return;
    bool is_ready = (slot != vm_page_not_resident_u) && own_grp_ready;

    vm_vec4 own_sphere(
        ::std::bit_cast<float>(clusters_raw[cold_base + 4u]),
        ::std::bit_cast<float>(clusters_raw[cold_base + 5u]),
        ::std::bit_cast<float>(clusters_raw[cold_base + 6u]),
        ::std::bit_cast<float>(clusters_raw[cold_base + 7u]));
    unsigned normal_cone = clusters_raw[cold_base + 9u];
    unsigned child_group_id = clusters_raw[cold_base + 11u];
    float own_err_px = vm_project_error(::std::bit_cast<float>(clusters_raw[cold_base + 8u]) * sc,
                                        vm_transform_sphere(own_sphere, model, sc), cull_cam_pos,
                                        proj_scale);
    bool child_ready = child_group_id != vm_invalid_group_u &&
        (vm_group_state(child_group_id, page_table, u.group_bits_word_offset) & 1u) != 0u;
    bool wants_finer = child_group_id != vm_invalid_group_u &&
        (own_err_px > error_threshold ||
         (has_bypass &&
          (vm_group_state(child_group_id, page_table, u.group_bits_word_offset) & 2u) != 0u));
    bool needs_req = (!is_ready && !wants_finer) || (is_ready && wants_finer && !child_ready);
    bool is_renderable_leaf = is_ready && (!wants_finer || !child_ready);
    if (!needs_req && !is_renderable_leaf)
      return;

    vm_vec4 cull_sphere(
        ::std::bit_cast<float>(clusters_raw[cold_base + 0u]),
        ::std::bit_cast<float>(clusters_raw[cold_base + 1u]),
        ::std::bit_cast<float>(clusters_raw[cold_base + 2u]),
        ::std::bit_cast<float>(clusters_raw[cold_base + 3u]));
    vm_vec4 w_cull = vm_transform_sphere(cull_sphere, model, sc);
    if ((flags & 1u) != 0u && !vm_sphere_in_frustum(w_cull, u.frustum, 1.0f))
      return;
    if ((flags & 2u) != 0u &&
        vm_is_backface_culled(cull_sphere, normal_cone, inst.normal_mat, inst_pos,
                              cull_cam_pos))
      return;
    if (vm_is_occluded_by_hiz(w_cull, hiz, u.hiz_w0, u.hiz_h0, u.max_mip, u.cur_view,
                              u.cur_proj, u.near_plane, flags))
      return;

    if (is_renderable_leaf && page_last_used[page_id] != u.frame_index)
      page_last_used[page_id] = u.frame_index;
    if (!needs_req)
      return;
    if (!is_ready) {
      unsigned prio = vm_pack_stream_priority(parent_err_px) | 0x80000000u;
      if (::gl::atomicMax(&group_requests[own_group_id], prio) == 0u)
        ::gl::atomicAdd(&ctrl->requested_groups, 1u);
    } else {
      unsigned prio = vm_pack_stream_priority(own_err_px);
      if (::gl::atomicMax(&group_requests[child_group_id], prio) == 0u)
        ::gl::atomicAdd(&ctrl->requested_groups, 1u);
    }
  }
};
using VmWarmupRequestsProgram = ::gl::ComputeProgram<float, VmWarmupRequests>;

template<typename T>
struct VmTriCullPrepare {
  COMPUTE_SHADER(VmTriCullPrepare, T, 1, 1, 1);
  UNIFORM(u, vm_scene_uniforms);
  BUFFER(ctrl, vm_scene_control*);
  BUFFER(tri_cull_args, ::gl::DispatchIndirect*);
  UNIFORM(tri_phase, unsigned);
  void main() {
    unsigned total = ctrl->total_vis_clusters;
    unsigned max_vis = u.max_visible;
    unsigned end = ::std::min(total, max_vis);
    unsigned start = tri_phase ? ctrl->p1_vis_count : 0u;
    ctrl->vis_start_idx = start;
    ctrl->clamped_vis_clusters = end;
    if (!tri_phase)
      ctrl->p1_vis_count = end;
    unsigned cnt = (end > start) ? (end - start) : 0u;
    tri_cull_args->x = ::std::min(cnt, 65535u);
    tri_cull_args->y = 1u;
    tri_cull_args->z = 1u;
    ctrl->total_surv_tris = 0u;
  }
};
using VmTriCullPrepareProgram = ::gl::ComputeProgram<float, VmTriCullPrepare>;

template<typename T>
struct VmTriCull {
  COMPUTE_SHADER(VmTriCull, T, 128, 1, 1);
  UNIFORM(u, vm_scene_uniforms);
  BUFFER(visible_list, vm_visible_cluster*);
  BUFFER(page_pool, unsigned*);
  BUFFER(inst_mvp_norm, vm_mat4*);
  BUFFER(ctrl, vm_scene_control*);
  BUFFER(surv_tris, vm_surv_triangle*);
  IMAGE(hiz_cur, ::gl::Image2D);

  SHARED(sm_pos, 256, ::gl::vec4);
  SHARED(sm_mask, 4, unsigned);
  SHARED(sm_start, 1, unsigned);
  SHARED(sm_end, 1, unsigned);
  SHARED(sm_base, 1, unsigned);

  GROUP_MAIN() {
    unsigned lid = gl_LocalInvocationIndex;
    if (lid == 0) {
      sm_start[0] = ctrl->vis_start_idx;
      sm_end[0] = ctrl->clamped_vis_clusters;
    }
    co_await barrier();
    unsigned start_cl = sm_start[0];
    unsigned end_cl = sm_end[0];
    float vp_w = u.viewport_w;
    float vp_h = u.viewport_h;
    float hiz_wf = static_cast<float>(u.hiz_w0);
    float hiz_hf = static_cast<float>(u.hiz_h0);
    float max_mip_f = static_cast<float>(u.max_mip);
    bool do_tri_hiz = (start_cl == 0u) && (u.use_hiz != 0u) && (u.flags & 16u) != 0u &&
                      (u.flags & 32u) != 0u && u.hiz_w0 > 0u && u.hiz_h0 > 0u;
    unsigned max_surv = u.max_surv_tris;

    for (unsigned vis_idx = start_cl + gl_WorkGroupID.x; vis_idx < end_cl;
         vis_idx += 65535u) {
      vm_visible_cluster const vis = visible_list[vis_idx];
      if (lid < 4u)
        sm_mask[lid] = 0u;
      unsigned global_inst_idx = vis.global_inst_and_vert & 0x3FFFu;
      unsigned vert_count = ::std::min(256u, (vis.global_inst_and_vert >> 14) & 511u);
      unsigned tri_count = (vis.inst_and_tri >> 12) & 0xFFu;
      unsigned group_id_plus_1 = (vis.inst_and_tri >> 20) & 31u;
      unsigned data_base_word = vis.data_base_word;
      unsigned h0 = vis.h0, h1 = vis.h1, h2p = vis.h2_packed;

      vm_cluster_words cw = vm_parse_cluster_words(h0, h1, h2p);
      unsigned idx_bits = cw.idx_bits, tri_delta_bits = cw.tri_delta_bits;
      unsigned vert_bits = cw.vert_bits, tri_bit_off = cw.tri_bit_off;

      vm_mat4 mvp = inst_mvp_norm[global_inst_idx];

      for (unsigned vi = lid; vi < vert_count; vi += 128u) {
        vm_grid_pos gp = vm_decode_grid_pos(page_pool, data_base_word, vi, vert_bits, cw);
        vm_vec4 cp = mvp * vm_vec4(static_cast<float>(gp.x), static_cast<float>(gp.y),
                                   static_cast<float>(gp.z), 1.0f);
        if (cp.w > 1e-4f) {
          float inv_w = 1.0f / cp.w;
          sm_pos[vi] = vm_vec4(cp.x * inv_w, cp.y * inv_w, 0.5f * (cp.z * inv_w) + 0.5f,
                               cp.w);
        } else {
          sm_pos[vi] = cp;
        }
      }
      co_await barrier();

      bool keep = false;
      unsigned packed_vis = 0, packed_idx = 0;
      if (lid < tri_count) {
        unsigned tri_bits = idx_bits + 2u * tri_delta_bits;
        unsigned t_bit_pos = tri_bit_off + lid * tri_bits;
        unsigned t_raw = vm_read_pool_u32(page_pool, data_base_word, t_bit_pos);
        unsigned i0, i1, i2;
        vm_decode_tri_indices(t_raw, idx_bits, tri_delta_bits, i0, i1, i2);

        keep = (i0 < vert_count && i1 < vert_count && i2 < vert_count);
        if (keep) {
          vm_vec4 p0 = sm_pos[i0], p1 = sm_pos[i1], p2 = sm_pos[i2];
          if (p0.w > 1e-4f && p1.w > 1e-4f && p2.w > 1e-4f) {
            float det = (p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x);
            if (det <= 0.0f) {
              keep = false;
            } else {
              float min_nx = ::std::min(::std::min(p0.x, p1.x), p2.x);
              float max_nx = ::std::max(::std::max(p0.x, p1.x), p2.x);
              float min_ny = ::std::min(::std::min(p0.y, p1.y), p2.y);
              float max_ny = ::std::max(::std::max(p0.y, p1.y), p2.y);
              float min_nz = ::std::min(::std::min(p0.z, p1.z), p2.z);
              float max_nz = ::std::max(::std::max(p0.z, p1.z), p2.z);
              if (max_nx < -1.0f || min_nx > 1.0f || max_ny < -1.0f || min_ny > 1.0f ||
                  max_nz < 0.0f || min_nz > 1.0f) {
                keep = false;
              } else {
                float uv_x0 = min_nx * 0.5f + 0.5f;
                float uv_x1 = max_nx * 0.5f + 0.5f;
                float uv_y0 = 0.5f + min_ny * 0.5f;
                float uv_y1 = 0.5f + max_ny * 0.5f;
                if (::std::ceil(uv_x0 * vp_w - 0.504f) > ::std::floor(uv_x1 * vp_w - 0.496f) ||
                    ::std::ceil(uv_y0 * vp_h - 0.504f) > ::std::floor(uv_y1 * vp_h - 0.496f)) {
                  keep = false;
                } else if (do_tri_hiz) {
                  float uv_min_x = ::std::clamp(uv_x0, 0.0f, 1.0f);
                  float uv_max_x = ::std::clamp(uv_x1, 0.0f, 1.0f);
                  float uv_min_y = ::std::clamp(uv_y0, 0.0f, 1.0f);
                  float uv_max_y = ::std::clamp(uv_y1, 0.0f, 1.0f);
                  float rw = (uv_max_x - uv_min_x) * hiz_wf;
                  float rh = (uv_max_y - uv_min_y) * hiz_hf;
                  float max_dim = ::std::max(rw, rh);
                  unsigned mip = 0u, mw = u.hiz_w0, mh = u.hiz_h0;
                  if (max_dim > 1.0f) {
                    mip = static_cast<unsigned>(
                        ::std::clamp(::std::ceil(::std::log2(max_dim)), 1.0f, max_mip_f));
                    mw = ::std::max(1u, u.hiz_w0 >> mip);
                    mh = ::std::max(1u, u.hiz_h0 >> mip);
                  }
                  unsigned x0 = ::std::min(static_cast<unsigned>(uv_min_x * mw), mw - 1u);
                  unsigned x1 = ::std::min(static_cast<unsigned>(uv_max_x * mw), mw - 1u);
                  unsigned y0 = ::std::min(static_cast<unsigned>(uv_min_y * mh), mh - 1u);
                  unsigned y1 = ::std::min(static_cast<unsigned>(uv_max_y * mh), mh - 1u);
                  float d0 = ::gl::imageLoad<float>(hiz_cur, mip, x0, y0);
                  if (min_nz > d0 + (1.0f - d0) * 0.001f + 0.00001f) {
                    float max_d = d0;
                    if (x0 != x1 || y0 != y1) {
                      float d1 = ::gl::imageLoad<float>(hiz_cur, mip, x1, y0);
                      float d2 = ::gl::imageLoad<float>(hiz_cur, mip, x0, y1);
                      float d3 = ::gl::imageLoad<float>(hiz_cur, mip, x1, y1);
                      max_d = ::std::max(::std::max(d0, d1), ::std::max(d2, d3));
                    }
                    if (min_nz > max_d + (1.0f - max_d) * 0.001f + 0.00001f)
                      keep = false;
                  }
                }
              }
            }
          }
        }
        if (keep) {
          packed_vis = (group_id_plus_1 << 27) | ((vis_idx & 0xFFFFFu) << 7) | (lid & 0x7Fu);
          packed_idx = (i0 & 0x3FFu) | ((i1 & 0x3FFu) << 10) | ((i2 & 0x3FFu) << 20);
          ::gl::atomicOr(&sm_mask[lid >> 5], 1u << (lid & 31u));
        }
      }
      co_await barrier();

      unsigned m0 = sm_mask[0], m1 = sm_mask[1], m2 = sm_mask[2], m3 = sm_mask[3];
      unsigned c0 = ::std::popcount(m0), c1 = ::std::popcount(m1), c2 = ::std::popcount(m2);
      unsigned cnt = c0 + c1 + c2 + ::std::popcount(m3);
      if (lid == 0 && cnt > 0u)
        sm_base[0] = ::gl::atomicAdd(&ctrl->total_surv_tris, cnt);
      co_await barrier();

      if (keep) {
        unsigned w_idx = lid >> 5, bit = lid & 31u;
        unsigned mask_below = (bit == 0u) ? 0u : ((1u << bit) - 1u);
        unsigned w_mask = m0, prefix = 0u;
        if (w_idx == 1u) {
          w_mask = m1;
          prefix = c0;
        } else if (w_idx == 2u) {
          w_mask = m2;
          prefix = c0 + c1;
        } else if (w_idx == 3u) {
          w_mask = m3;
          prefix = c0 + c1 + c2;
        }
        unsigned dst = sm_base[0] + prefix + ::std::popcount(w_mask & mask_below);
        if (dst < max_surv)
          surv_tris[dst] = vm_surv_triangle{packed_vis, packed_idx};
        else
          ::gl::atomicAdd(&ctrl->overflow_tris, 1u);
      }
      co_await barrier();
    }
    co_return;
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
    ctrl->surv_total += surv;
    vis_args->task_count = surv;
    vis_args->base_instance = 0u;
  }
};
using VmVisFinalizeProgram = ::gl::ComputeProgram<float, VmVisFinalize>;

template<typename T>
struct VmCullPhase2 {
  COMPUTE_SHADER(VmCullPhase2, T, 64, 1, 1);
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
    unsigned cand = gl_GlobalInvocationID.x;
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
    if (vm_is_occluded_by_hiz(w_cull, hiz_cur, u.hiz_w0, u.hiz_h0, u.max_mip,
                              u.cur_view, u.cur_proj, u.near_plane, u.flags)) {
      ::gl::atomicAdd(&ctrl->occluded_culled, 1u);
      return;
    }

    unsigned page_id = clusters_raw[cold_base + 10u] & 0xFFFFu;
    unsigned child_group_id = clusters_raw[cold_base + 11u];
    unsigned cluster_data_off = clusters_raw[cold_base + 12u];
    unsigned tri_cnt = (clusters_raw[cold_base + 13u] >> 16) & 0x7FFFu;
    unsigned slot = page_table[page_id];
    unsigned frame_index = u.frame_index;
    if (page_last_used[page_id] != frame_index)
      page_last_used[page_id] = frame_index;

    bool is_fallback = c.is_fallback != 0u;
    if (is_fallback && child_group_id != vm_invalid_group_u) {
      float own_err_px = ::std::bit_cast<float>(c.own_err_bits);
      unsigned prio = vm_pack_stream_priority(own_err_px);
      unsigned prev = ::gl::atomicMax(&group_requests[child_group_id], prio);
      if (prev == 0u)
        ::gl::atomicAdd(&ctrl->requested_groups, 1u);
    }

    unsigned max_vis = u.max_visible;
    unsigned vis_idx = ::gl::atomicAdd(&ctrl->total_vis_clusters, 1u);
    if (vis_idx >= max_vis)
      return;
    ::gl::atomicAdd(&ctrl->phase2_rescued, 1u);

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
    unsigned bx = (h1 >> 16) & 31u, by = (h1 >> 21) & 31u, bz = (h1 >> 26) & 31u;
    unsigned vert_bits = bx + by + bz + (has_uvs ? 16u : 22u) + bu + bv;
    unsigned h2_packed = (h2 & 0xFFFF00FFu) | ((vert_bits & 0xFFu) << 8);
    unsigned data_base_word = cluster_base_word + (has_uvs ? 5u : 3u);
    unsigned global_inst_idx = u.global_inst_offset + vis_slot;
    unsigned group_id_plus_1 = (u.group_index + 1u) & 31u;
    unsigned vert_count = clusters_raw[cold_base + 13u] & 0xFFFFu;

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

    if ((u.flags & 128u) != 0u) {
      ::gl::atomicAdd(&ctrl->visible_clusters, 1u);
      ::gl::atomicAdd(&ctrl->visible_triangles, tri_cnt);
    }
  }
};
using VmCullPhase2Program = ::gl::ComputeProgram<float, VmCullPhase2>;

template<typename T>
struct VmShadowCull {
  COMPUTE_SHADER(VmShadowCull, T, 64, 1, 1);
  UNIFORM(u, vm_scene_uniforms);
  BUFFER(clusters_raw, unsigned*);
  BUFFER(page_table, unsigned*);
  BUFFER(instances, vm_mesh_instance*);
  BUFFER(shadow_visible_list, vm_visible_cluster*);
  BUFFER(ctrl, vm_scene_control*);
  BUFFER(page_pool, unsigned*);

  void main() {
    unsigned cid = gl_GlobalInvocationID.x;
    unsigned vis_slot = gl_GlobalInvocationID.y;
    unsigned total_clusters = u.total_clusters;
    unsigned instance_count = static_cast<unsigned>(u.instance_count);
    if (cid >= total_clusters || vis_slot >= instance_count)
      return;

    unsigned flags = u.flags;
    unsigned shadow_stop_lod = u.shadow_stop_lod;
    unsigned hot_base = cid * 6u;
    unsigned lod_and_group = clusters_raw[hot_base + 5u];
    unsigned own_lod = lod_and_group & 0xFFu;
    unsigned own_group_id = (lod_and_group >> 8) & 0xFFFFFFu;
    if (shadow_stop_lod > 0u && own_lod < shadow_stop_lod)
      return;
    bool has_bypass = (flags & 256u) != 0u && shadow_stop_lod == 0u;

    vm_mesh_instance const& inst = instances[vis_slot];
    float sc = inst.inst_info.x;
    float error_threshold = u.shadow_error_threshold;
    float proj_scale = u.shadow_proj_scale;

    float parent_error = ::std::bit_cast<float>(clusters_raw[hot_base + 4u]);
    float parent_err_px;
    if (parent_error > 1e20f)
      parent_err_px = 1e20f;
    else if (parent_error < 0.0f)
      parent_err_px = 0.0f;
    else
      parent_err_px = parent_error * sc * proj_scale;
    if (parent_err_px <= error_threshold) {
      if (!has_bypass ||
          (vm_group_state(own_group_id, page_table, u.group_bits_word_offset) & 2u) == 0u)
        return;
    }

    unsigned cold_base = total_clusters * 6u + cid * 14u;
    unsigned page_id = clusters_raw[cold_base + 10u] & 0xFFFFu;
    unsigned slot = page_table[page_id];
    unsigned own_state = vm_group_state(own_group_id, page_table, u.group_bits_word_offset);
    if (slot == vm_page_not_resident_u || (own_state & 1u) == 0u)
      return;

    unsigned child_group_id = clusters_raw[cold_base + 11u];
    float own_error = ::std::bit_cast<float>(clusters_raw[cold_base + 8u]);
    float own_err_px;
    if (own_error < 0.0f)
      own_err_px = 0.0f;
    else if (own_error > 1e20f)
      own_err_px = 1e20f;
    else
      own_err_px = own_error * sc * proj_scale;
    bool wants_finer = child_group_id != vm_invalid_group_u &&
        (shadow_stop_lod == 0u || own_lod > shadow_stop_lod) &&
        (own_err_px > error_threshold ||
         (has_bypass &&
          (vm_group_state(child_group_id, page_table, u.group_bits_word_offset) & 2u) != 0u));
    if (wants_finer &&
        (vm_group_state(child_group_id, page_table, u.group_bits_word_offset) & 1u) != 0u)
      return;

    vm_vec4 cull_sphere(
        ::std::bit_cast<float>(clusters_raw[cold_base + 0u]),
        ::std::bit_cast<float>(clusters_raw[cold_base + 1u]),
        ::std::bit_cast<float>(clusters_raw[cold_base + 2u]),
        ::std::bit_cast<float>(clusters_raw[cold_base + 3u]));
    vm_vec4 w_cull = vm_transform_sphere(cull_sphere, inst.model, sc);
    if (!vm_sphere_in_frustum(w_cull, u.shadow_planes, 1.0f))
      return;

    unsigned cluster_data_off = clusters_raw[cold_base + 12u];
    unsigned tri_cnt = (clusters_raw[cold_base + 13u] >> 16) & 0x7FFFu;
    vm_pack_visible_cluster(cid, vis_slot, slot, cluster_data_off, tri_cnt, u,
                            clusters_raw, page_pool, shadow_visible_list, ctrl);
  }
};
using VmShadowCullProgram = ::gl::ComputeProgram<float, VmShadowCull>;

template<typename T>
struct VmShadowTriCull {
  COMPUTE_SHADER(VmShadowTriCull, T, 128, 1, 1);
  UNIFORM(u, vm_scene_uniforms);
  BUFFER(visible_list, vm_visible_cluster*);
  BUFFER(page_pool, unsigned*);
  BUFFER(ctrl, vm_scene_control*);
  BUFFER(surv_tris, vm_surv_triangle*);

  SHARED(sm_mask, 4, unsigned);
  SHARED(sm_start, 1, unsigned);
  SHARED(sm_end, 1, unsigned);
  SHARED(sm_base, 1, unsigned);

  GROUP_MAIN() {
    unsigned lid = gl_LocalInvocationIndex;
    if (lid == 0) {
      sm_start[0] = ctrl->vis_start_idx;
      sm_end[0] = ctrl->clamped_vis_clusters;
    }
    co_await barrier();
    unsigned start_cl = sm_start[0];
    unsigned end_cl = sm_end[0];
    unsigned max_surv = u.max_surv_tris;

    for (unsigned vis_idx = start_cl + gl_WorkGroupID.x; vis_idx < end_cl;
         vis_idx += 65535u) {
      vm_visible_cluster const vis = visible_list[vis_idx];
      if (lid < 4u)
        sm_mask[lid] = 0u;
      co_await barrier();
      unsigned vert_count = ::std::min(256u, (vis.global_inst_and_vert >> 14) & 511u);
      unsigned tri_count = (vis.inst_and_tri >> 12) & 0xFFu;
      unsigned group_id_plus_1 = (vis.inst_and_tri >> 20) & 31u;
      unsigned data_base_word = vis.data_base_word;
      vm_cluster_words cw = vm_parse_cluster_words(vis.h0, vis.h1, vis.h2_packed);
      unsigned idx_bits = cw.idx_bits, tri_delta_bits = cw.tri_delta_bits;
      unsigned tri_bits = idx_bits + 2u * tri_delta_bits;

      bool keep = false;
      unsigned packed_vis = 0, packed_idx = 0;
      if (lid < tri_count) {
        unsigned t_bit_pos = cw.tri_bit_off + lid * tri_bits;
        unsigned t_raw = vm_read_pool_u32(page_pool, data_base_word, t_bit_pos);
        unsigned i0, i1, i2;
        vm_decode_tri_indices(t_raw, idx_bits, tri_delta_bits, i0, i1, i2);
        keep = (i0 < vert_count && i1 < vert_count && i2 < vert_count);
        if (keep) {
          packed_vis = (group_id_plus_1 << 27) | ((vis_idx & 0xFFFFFu) << 7) |
                       (lid & 0x7Fu);
          packed_idx = (i0 & 0x3FFu) | ((i1 & 0x3FFu) << 10) | ((i2 & 0x3FFu) << 20);
          ::gl::atomicOr(&sm_mask[lid >> 5], 1u << (lid & 31u));
        }
      }
      co_await barrier();

      unsigned m0 = sm_mask[0], m1 = sm_mask[1], m2 = sm_mask[2], m3 = sm_mask[3];
      unsigned c0 = ::std::popcount(m0), c1 = ::std::popcount(m1), c2 = ::std::popcount(m2);
      unsigned cnt = c0 + c1 + c2 + ::std::popcount(m3);
      if (lid == 0 && cnt > 0u)
        sm_base[0] = ::gl::atomicAdd(&ctrl->total_surv_tris, cnt);
      co_await barrier();

      if (keep) {
        unsigned w_idx = lid >> 5, bit = lid & 31u;
        unsigned mask_below = (bit == 0u) ? 0u : ((1u << bit) - 1u);
        unsigned w_mask = m0, prefix = 0u;
        if (w_idx == 1u) {
          w_mask = m1;
          prefix = c0;
        } else if (w_idx == 2u) {
          w_mask = m2;
          prefix = c0 + c1;
        } else if (w_idx == 3u) {
          w_mask = m3;
          prefix = c0 + c1 + c2;
        }
        unsigned dst = sm_base[0] + prefix + ::std::popcount(w_mask & mask_below);
        if (dst < max_surv)
          surv_tris[dst] = vm_surv_triangle{packed_vis, packed_idx};
        else
          ::gl::atomicAdd(&ctrl->overflow_tris, 1u);
      }
      co_await barrier();
    }
    co_return;
  }
};
using VmShadowTriCullProgram = ::gl::ComputeProgram<float, VmShadowTriCull>;

template<typename T>
struct VmTileClassify {
  COMPUTE_SHADER(VmTileClassify, T, 8, 8, 1);
  UNIFORM(u, vm_scene_uniforms);
  BUFFER(vis_buf, unsigned*);
  BUFFER(tile_list, unsigned*);
  BUFFER(tile_args, ::gl::MeshTasksIndirect*);

  SHARED(sm_asset_mask, 1, unsigned);

  GROUP_MAIN() {
    unsigned px = gl_WorkGroupID.x * 8u + gl_LocalInvocationID.x;
    unsigned py = gl_WorkGroupID.y * 8u + gl_LocalInvocationID.y;
    if (gl_LocalInvocationIndex == 0)
      sm_asset_mask[0] = 0u;
    co_await barrier();

    unsigned width = static_cast<unsigned>(u.viewport_w);
    unsigned height = static_cast<unsigned>(u.viewport_h);
    if (px < width && py < height) {
      unsigned v = vis_buf[py * width + px];
      if (v != 0u) {
        unsigned g_idx = (v >> 27);
        if (g_idx != 0u && g_idx <= 32u)
          ::gl::atomicOr(&sm_asset_mask[0], 1u << (g_idx - 1u));
      }
    }
    co_await barrier();

    unsigned lid = gl_LocalInvocationIndex;
    if (lid < 32u) {
      unsigned mask = sm_asset_mask[0];
      if (((mask >> lid) & 1u) != 0u) {
        unsigned tiles_x = (width + 7u) >> 3u;
        unsigned tiles_y = (height + 7u) >> 3u;
        unsigned tile_stride = tiles_x * tiles_y;
        unsigned slot = ::gl::atomicAdd(&tile_args[lid].task_count, 1u);
        if (slot < tile_stride)
          tile_list[lid * tile_stride + slot] = (gl_WorkGroupID.x << 16) | gl_WorkGroupID.y;
      }
    }
    co_return;
  }
};
using VmTileClassifyProgram = ::gl::ComputeProgram<float, VmTileClassify>;

template<typename T>
struct VmGtaoCompute {
  COMPUTE_SHADER(VmGtaoCompute, T, 8, 8, 1);
  UNIFORM(u, vm_scene_uniforms);
  IMAGE(depth, ::gl::Image2D);
  BUFFER(ao_out, float*);
  BUFFER(z_out, float*);

  void main() {
    unsigned gx = gl_GlobalInvocationID.x;
    unsigned gy = gl_GlobalInvocationID.y;
    unsigned half_w = u.ao_half_w;
    unsigned half_h = u.ao_half_h;
    if (gx >= half_w || gy >= half_h)
      return;
    unsigned w = static_cast<unsigned>(u.viewport_w);
    unsigned h = static_cast<unsigned>(u.viewport_h);
    unsigned sx = ::std::min(2u * gx, w - 1u);
    unsigned py = ::std::min(2u * gy, h - 1u);
    float d = ::gl::imageLoad<float>(depth, 0, sx, h - 1u - py);
    if (d >= 0.99999f) {
      ao_out[gy * half_w + gx] = 1.0f;
      z_out[gy * half_w + gx] = 65500.0f;
      return;
    }
    float z0 = vm_lin_depth(d, u.inv_proj);
    if (z0 >= 60000.0f) {
      ao_out[gy * half_w + gx] = 1.0f;
      z_out[gy * half_w + gx] = 65500.0f;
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

    auto z_at_color = [&](int cx, int cy) -> float {
      unsigned px = cx < 0 ? 0u : (unsigned(cx) >= w ? w - 1u : unsigned(cx));
      unsigned pyy = cy < 0 ? 0u : (unsigned(cy) >= h ? h - 1u : unsigned(cy));
      return vm_lin_depth(::gl::imageLoad<float>(depth, 0, px, h - 1u - pyy), u.inv_proj);
    };
    float z_l = z_at_color(int(2u * gx) - 1, int(2u * gy));
    float z_r = z_at_color(int(2u * gx) + 1, int(2u * gy));
    float z_u = z_at_color(int(2u * gx), int(2u * gy) - 1);
    float z_d = z_at_color(int(2u * gx), int(2u * gy) + 1);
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

    float jitter = vm_ign(float(gx), float(gy));
    float base_angle = jitter * 3.14159265f;
    float aspect = float(w) / ::std::max(float(h), 1.0f);
    float rot_x = ::std::cos(base_angle);
    float rot_y = ::std::sin(base_angle);
    float occ_sum = 0.0f;
    float base_px = uv_x * float(w);
    float base_py = uv_y * float(h);
    for (int slice = 0; slice < 3; ++slice) {
      float dir_rad_x = rot_x * max_uv_rad;
      float dir_rad_y = rot_y * aspect * max_uv_rad;
      float dir_ndc_x = dir_rad_x * ndc_scale_x;
      float dir_ndc_y = dir_rad_y * ndc_scale_y;
      float max_sin_p = 0.0f;
      float max_sin_n = 0.0f;
      for (int si = 1; si <= 4; ++si) {
        float step_frac = (float(si) - 0.35f + jitter * 0.45f) * 0.25f;
        float s2 = step_frac * step_frac;
        for (int sign = 0; sign < 2; ++sign) {
          float sgn = sign == 0 ? 1.0f : -1.0f;
          float tx = base_px + sgn * dir_rad_x * float(w) * s2;
          float ty = base_py + sgn * dir_rad_y * float(h) * s2;
          if (tx < 0.0f || tx >= float(w) || ty < 0.0f || ty >= float(h))
            continue;
          unsigned tpx = static_cast<unsigned>(tx);
          unsigned tpy = static_cast<unsigned>(ty);
          float sz = vm_lin_depth(
              ::gl::imageLoad<float>(depth, 0, tpx, h - 1u - tpy), u.inv_proj);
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
    ao_out[gy * half_w + gx] = ao;
    z_out[gy * half_w + gx] = view_dist;
  }
};
using VmGtaoComputeProgram = ::gl::ComputeProgram<float, VmGtaoCompute>;

template<typename T>
struct VmGtaoBlur {
  COMPUTE_SHADER(VmGtaoBlur, T, 8, 8, 1);
  UNIFORM(u, vm_scene_uniforms);
  BUFFER(ao_in, float const*);
  BUFFER(z_in, float const*);
  BUFFER(ao_out, float*);
  UNIFORM(dir, unsigned);

  void main() {
    unsigned gx = gl_GlobalInvocationID.x;
    unsigned gy = gl_GlobalInvocationID.y;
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
  COMPUTE_SHADER(VmVolMarch, T, 8, 8, 1);
  UNIFORM(u, vm_scene_uniforms);
  IMAGE(depth, ::gl::Image2D);
  BUFFER(shadow_map, float const*);
  BUFFER(vol_out, float*);

  void main() {
    unsigned gx = gl_GlobalInvocationID.x;
    unsigned gy = gl_GlobalInvocationID.y;
    unsigned full_w = static_cast<unsigned>(u.viewport_w);
    unsigned full_h = static_cast<unsigned>(u.viewport_h);
    unsigned half_w = (full_w + 1u) >> 1u;
    unsigned half_h = (full_h + 1u) >> 1u;
    if (gx >= half_w || gy >= half_h)
      return;
    unsigned px = ::std::min(2u * gx, full_w - 1u);
    unsigned py = ::std::min(2u * gy, full_h - 1u);
    float d = ::gl::imageLoad<float>(depth, 0, px, full_h - 1u - py);

    float ndc_x = (float(px) + 0.5f) / float(full_w) * 2.0f - 1.0f;
    float ndc_y = 1.0f - (float(py) + 0.5f) / float(full_h) * 2.0f;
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

    float jitter = vm_ign(float(px), float(py));
    int num_steps = 20;
    float dt = march_dist / float(num_steps);
    float strength = u.scene_info.z;

    vm_vec4 s_cam = u.shadow_view_proj * vm_vec4(u.cam_pos, 1.0f);
    vm_vec4 s_dir = u.shadow_view_proj * vm_vec4(ray_dir * dt, 0.0f);
    float suv_x = s_cam.x * 0.5f + 0.5f + s_dir.x * 0.5f * jitter;
    float suv_y = 0.5f - s_cam.y * 0.5f - s_dir.y * 0.5f * jitter;
    float ref_z = 0.5f * s_cam.z + 0.5f - 0.0008f + 0.5f * s_dir.z * jitter;
    float uv_dir_x = s_dir.x * 0.5f;
    float uv_dir_y = -s_dir.y * 0.5f;
    float d_dir = 0.5f * s_dir.z;
    vm_vec3 w_step = ray_dir * dt;
    vm_vec3 wp(u.cam_pos.x + w_step.x * jitter, u.cam_pos.y + w_step.y * jitter,
               u.cam_pos.z + w_step.z * jitter);

    unsigned sw = u.shadow_map_w;
    unsigned sh = u.shadow_map_h;
    float accum = 0.0f;
    for (int i = 0; i < num_steps; ++i) {
      if (suv_x >= 0.005f && suv_x <= 0.995f && suv_y >= 0.005f && suv_y <= 0.995f &&
          ref_z >= 0.0f && ref_z <= 1.0f) {
        unsigned tx = ::std::min(sw - 1u, static_cast<unsigned>(suv_x * float(sw)));
        unsigned ry = static_cast<unsigned>(suv_y * float(sh));
        if (ry >= sh)
          ry = sh - 1u;
        float stored = shadow_map[(sh - 1u - ry) * sw + tx];
      if (stored >= ref_z) {
        float h_dens = ::std::exp(-::std::max(wp.y - 0.5f, 0.0f) * 0.048f);
        float zone = smoothstep(-28.0f, -10.0f, wp.z) * (1.0f - smoothstep(4.0f, 20.0f, wp.z));
        accum += h_dens * (0.28f + 1.45f * zone);
      }
      }
      suv_x += uv_dir_x;
      suv_y += uv_dir_y;
      ref_z += d_dir;
      wp.x += w_step.x;
      wp.y += w_step.y;
      wp.z += w_step.z;
    }

    float beam_strength = accum * dt * phase * strength;
    float m = ::std::min(beam_strength, 1.15f);
    vm_vec3 beam_col(u.beam_color.x, u.beam_color.y, u.beam_color.z);
    unsigned o = (gy * half_w + gx) * 4u;
    vol_out[o + 0] = beam_col.x * m;
    vol_out[o + 1] = beam_col.y * m;
    vol_out[o + 2] = beam_col.z * m;
    vol_out[o + 3] = 1.0f;
  }
};
using VmVolMarchProgram = ::gl::ComputeProgram<float, VmVolMarch>;

struct VmVisPayload {
  unsigned packed_vis;
  unsigned packed_idx;
};

template<typename T>
struct VmVisTask {
  TASK_SHADER_EMIT(VmVisTask, T);
  TASK_PAYLOAD(VmVisPayload);
  UNIFORM(surv_tris, vm_surv_triangle*);
  void main() {
    unsigned idx = gl_BaseInstance + gl_WorkGroupID.x;
    vm_surv_triangle s = surv_tris[idx];
    taskPayloadSharedEXT.packed_vis = s.packed_vis;
    taskPayloadSharedEXT.packed_idx = s.packed_idx;
    EmitMeshTasks(1, 1, 1);
  }
};

template<typename T>
struct VmVisMesh {
  MESH_SHADER(VmVisMesh, T);
  MESH_PAYLOAD(VmVisPayload);
  static constexpr std::size_t gl_MaxVertices = 3;
  UNIFORM(u, vm_scene_uniforms);
  UNIFORM(visible_list, vm_visible_cluster const*);
  UNIFORM(page_pool, unsigned const*);
  UNIFORM(inst_mvp_norm, vm_mat4 const*);
  FLAT_VARYING_OUT(vis_id, unsigned);

  void
  main() {
    unsigned packed_vis = taskPayloadSharedEXT.packed_vis;
    unsigned packed_idx = taskPayloadSharedEXT.packed_idx;
    unsigned vis_idx = (packed_vis >> 7) & 0xFFFFFu;
    vm_visible_cluster const vis = visible_list[vis_idx];
    unsigned mvp_idx = vis.global_inst_and_vert & 0x3FFFu;
    unsigned data_base_word = vis.data_base_word;
    unsigned h0 = vis.h0, h1 = vis.h1;
    unsigned vert_count = ::std::min(256u, (vis.global_inst_and_vert >> 14) & 511u);
    unsigned l0 = packed_idx & 0x3FFu, l1 = (packed_idx >> 10u) & 0x3FFu,
            l2 = (packed_idx >> 20u) & 0x3FFu;
    if (l0 >= vert_count || l1 >= vert_count || l2 >= vert_count) {
      gl_VertexCount = 0;
      return;
    }
    vm_cluster_words cw = vm_parse_cluster_words(h0, h1, vis.h2_packed);
    vm_mat4 mvp = inst_mvp_norm[mvp_idx];
    unsigned locals[3] = {l0, l1, l2};

    for (unsigned corner = 0; corner < 3; ++corner) {
      vm_grid_pos gp =
          vm_decode_grid_pos(page_pool, data_base_word, locals[corner], cw.vert_bits, cw);
      gl_Position[corner] = mvp * vm_vec4(static_cast<float>(gp.x), static_cast<float>(gp.y),
                                          static_cast<float>(gp.z), 1.0f);
      vis_id[corner] = packed_vis;
    }
    gl_VertexCount = 3;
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

      vm_decoded_vertex d0 = vm_decode_vertex(page_pool, data_base_word, i0, vert_bits, cw,
                                              has_uvs, min_u, min_v, bu, bv);
      vm_decoded_vertex d1 = vm_decode_vertex(page_pool, data_base_word, i1, vert_bits, cw,
                                              has_uvs, min_u, min_v, bu, bv);
      vm_decoded_vertex d2 = vm_decode_vertex(page_pool, data_base_word, i2, vert_bits, cw,
                                              has_uvs, min_u, min_v, bu, bv);

      vm_vec4 c0 = mvp_q * vm_vec4(static_cast<float>(d0.gx), static_cast<float>(d0.gy),
                                   static_cast<float>(d0.gz), 1.0f);
      vm_vec4 c1 = mvp_q * vm_vec4(static_cast<float>(d1.gx), static_cast<float>(d1.gy),
                                   static_cast<float>(d1.gz), 1.0f);
      vm_vec4 c2 = mvp_q * vm_vec4(static_cast<float>(d2.gx), static_cast<float>(d2.gy),
                                   static_cast<float>(d2.gz), 1.0f);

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
            vm_vec4 diff = vm_sample_tex_grad(diff_tex, uv_u, uv_v, du_dx, dv_dx, du_dy, dv_dy);
            vm_vec4 na = vm_sample_tex_grad(norarm_tex, uv_u, uv_v, du_dx, dv_dx, du_dy, dv_dy);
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
            if (w_sum.x > 0.0f) {
              vm_vec4 d = vm_sample_tex_grad(diff_tex, local_pos.z * ts, local_pos.y * ts,
                                             dlp_dx.z, dlp_dx.y, dlp_dy.z, dlp_dy.y);
              vm_vec4 nr = vm_sample_tex_grad(norarm_tex, local_pos.z * ts, local_pos.y * ts,
                                              dlp_dx.z, dlp_dx.y, dlp_dy.z, dlp_dy.y);
              tri_diff = tri_diff + vm_vec3(d.x, d.y, d.z) * w_sum.x;
              float tx = nr.x * 2.0f - 1.0f, ty = nr.y * 2.0f - 1.0f;
              tri_perturb.y += ty * w_sum.x;
              tri_perturb.z += tx * w_sum.x;
            }
            if (w_sum.y > 0.0f) {
              vm_vec4 d = vm_sample_tex_grad(diff_tex, local_pos.x * ts, local_pos.z * ts,
                                             dlp_dx.x, dlp_dx.z, dlp_dy.x, dlp_dy.z);
              vm_vec4 nr = vm_sample_tex_grad(norarm_tex, local_pos.x * ts, local_pos.z * ts,
                                              dlp_dx.x, dlp_dx.z, dlp_dy.x, dlp_dy.z);
              tri_diff = tri_diff + vm_vec3(d.x, d.y, d.z) * w_sum.y;
              float tx = nr.x * 2.0f - 1.0f, ty = nr.y * 2.0f - 1.0f;
              tri_perturb.x += tx * w_sum.y;
              tri_perturb.z += ty * w_sum.y;
            }
            if (w_sum.z > 0.0f) {
              vm_vec4 d = vm_sample_tex_grad(diff_tex, local_pos.x * ts, local_pos.y * ts,
                                             dlp_dx.x, dlp_dx.y, dlp_dy.x, dlp_dy.y);
              vm_vec4 nr = vm_sample_tex_grad(norarm_tex, local_pos.x * ts, local_pos.y * ts,
                                              dlp_dx.x, dlp_dx.y, dlp_dy.x, dlp_dy.y);
              tri_diff = tri_diff + vm_vec3(d.x, d.y, d.z) * w_sum.z;
              float tx = nr.x * 2.0f - 1.0f, ty = nr.y * 2.0f - 1.0f;
              tri_perturb.x += tx * w_sum.z;
              tri_perturb.y += ty * w_sum.z;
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
  vm_mat4 inv_view_proj;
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
vm_pixel_dir(vm_mat4 const& inv_view_proj, float fx, float fy, unsigned w, unsigned h) {
  float ndc_x = fx / ::std::max(w, 1u) * 2.0f - 1.0f;
  float ndc_y = 1.0f - fy / ::std::max(h, 1u) * 2.0f;
  vm_vec4 pn = inv_view_proj * vm_vec4(ndc_x, ndc_y, -1.0f, 1.0f);
  vm_vec4 pf = inv_view_proj * vm_vec4(ndc_x, ndc_y, 1.0f, 1.0f);
  vm_vec3 nw(pn.x / pn.w, pn.y / pn.w, pn.z / pn.w);
  vm_vec3 fw(pf.x / pf.w, pf.y / pf.w, pf.z / pf.w);
  vm_vec3 dir = fw - nw;
  float len = ::gl::length(dir);
  return len > 1e-6f ? dir / len : vm_vec3(0.0f, 0.0f, 1.0f);
}

inline bool
vm_ray_ground(vm_vec3 const& ro, vm_vec3 const& rd, vm_mat4 const& view_proj,
              float floor_y, vm_vec3 const& floor_center, float floor_radius,
              vm_vec3* out_pos, float* out_depth) {
  if (::std::abs(rd.y) < 1e-6f)
    return false;
  float t = (floor_y - ro.y) / rd.y;
  if (t <= 0.0f)
    return false;
  vm_vec3 p(ro.x + rd.x * t, ro.y + rd.y * t, ro.z + rd.z * t);
  float dx = p.x - floor_center.x;
  float dz = p.z - floor_center.z;
  if (dx * dx + dz * dz > floor_radius * floor_radius)
    return false;
  vm_vec4 cp = view_proj * vm_vec4(p.x, p.y, p.z, 1.0f);
  if (cp.w <= 0.0f)
    return false;
  float nz = cp.z / cp.w;
  if (nz < -1.0f || nz > 1.0f)
    return false;
  *out_pos = p;
  *out_depth = 0.5f * (nz + 1.0f);
  return true;
}

template<typename T>
struct VmFloorPrezCompute {
  COMPUTE_SHADER(VmFloorPrezCompute, T, 8, 8, 1);
  UNIFORM(u, vm_floor_uniforms);
  BUFFER(depth_buf, float*);
  BUFFER(vis_buf, unsigned*);

  void main() {
    unsigned w = static_cast<unsigned>(u.screen_info.x);
    unsigned h = static_cast<unsigned>(u.screen_info.y);
    unsigned x = gl_WorkGroupID.x * 8u + gl_LocalInvocationID.x;
    unsigned y = gl_WorkGroupID.y * 8u + gl_LocalInvocationID.y;
    if (x >= w || y >= h)
      return;
    vm_vec3 rd = vm_pixel_dir(u.inv_view_proj, float(x) + 0.5f, float(y) + 0.5f, w, h);
    vm_vec3 p(0.0f);
    float d = 0.0f;
    if (!vm_ray_ground(u.cam_pos, rd, u.view_proj, u.floor_y, u.floor_center,
                       u.floor_radius, &p, &d))
      return;
    unsigned di = (h - 1u - y) * w + x;
    if (d < depth_buf[di]) {
      depth_buf[di] = d;
      vis_buf[y * w + x] = 0u;
    }
  }
};
using VmFloorPrezComputeProgram = ::gl::ComputeProgram<float, VmFloorPrezCompute>;

template<typename T>
struct VmBgFillCompute {
  COMPUTE_SHADER(VmBgFillCompute, T, 8, 8, 1);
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
    unsigned x = gl_WorkGroupID.x * 8u + gl_LocalInvocationID.x;
    unsigned y = gl_WorkGroupID.y * 8u + gl_LocalInvocationID.y;
    if (x >= w || y >= h)
      return;
    if (vis_buf[y * w + x] != 0u)
      return;
    float fx = float(x) + 0.5f;
    float fy = float(y) + 0.5f;
    vm_vec3 rd = vm_pixel_dir(u.inv_view_proj, fx, fy, w, h);
    vm_vec3 wp(0.0f);
    float d = 0.0f;
    float stored = depth_buf[(h - 1u - y) * w + x];
    bool ground = stored < 0.99999f &&
                  vm_ray_ground(u.cam_pos, rd, u.view_proj, u.floor_y, u.floor_center,
                                u.floor_radius, &wp, &d);
    vm_vec3 col;
    if (ground) {
      vm_vec3 n(0.0f, 1.0f, 0.0f);
      vm_vec3 albedo = vm_srgb_to_linear(vm_vec3(0.5f)) * 0.72f;
      if (floor_diff_tex.data != nullptr) {
        float const tu = wp.x * 0.14f;
        float const tv = wp.z * 0.14f;
        vm_vec4 d = vm_sample_tex_grad(floor_diff_tex, tu, tv, 0.0f, 0.0f, 0.0f, 0.0f);
        albedo = vm_vec3(d.x * 0.82f, d.y * 0.54f, d.z * 0.36f);
        if (floor_nor_tex.data != nullptr) {
          vm_vec4 nr = vm_sample_tex_grad(floor_nor_tex, tu, tv, 0.0f, 0.0f, 0.0f, 0.0f);
          float nx = nr.x * 2.0f - 1.0f;
          float ny = nr.y * 2.0f - 1.0f;
          n = ::gl::normalize(vm_vec3(nx * 0.65f, 1.0f, ny * 0.65f));
        }
      }
      float gtao = vm_sample_gtao(gtao_buf, static_cast<unsigned>(u.screen_info.z),
                                  static_cast<unsigned>(u.screen_info.w), fx / w, fy / h);
      float sun_vis = vm_shadow_pcf(wp, n, u.sun_dir, shadow_map, u.shadow_w, u.shadow_h,
                                    u.shadow_view_proj, u.inv_shadow_size, fx, fy);
      col = vm_shade_surface_core(wp, n, albedo, vm_vec3(0.04f), 0.85f, 0.0f, gtao,
                                  sun_vis, u.cam_pos, u.sun_dir, u.fog_start);
    } else {
      col = vm_eval_scene_sky(rd, u.sun_dir);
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
  float width;
  float height;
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

template<typename T>
struct VmFullTask {
  TASK_SHADER(VmFullTask, T);
  void main() {
    gl_TaskCount = 1;
  }
};

template<typename T>
struct VmFullMesh {
  MESH_SHADER(VmFullMesh, T);
  static constexpr std::size_t gl_MaxVertices = 3;

  void main() {
    gl_Position[0] = vm_vec4(-1.0f, -1.0f, 0.0f, 1.0f);
    gl_Position[1] = vm_vec4(3.0f, -1.0f, 0.0f, 1.0f);
    gl_Position[2] = vm_vec4(-1.0f, 3.0f, 0.0f, 1.0f);
    gl_VertexCount = 3;
  }
};

template<typename T>
struct VmBloomExtractFragment {
  FRAGMENT_SHADER(VmBloomExtractFragment, T);
  UNIFORM(u, vm_extract_uniforms);
  UNIFORM(src, float const*);
  UNIFORM(vol, float const*);

  void main() {
    float out_r[::gl::lane::width] = {};
    float out_g[::gl::lane::width] = {};
    float out_b[::gl::lane::width] = {};
    float out_a[::gl::lane::width] = {};
    unsigned sw = u.src_w, sh = u.src_h;
    for (int l = 0; l < ::gl::lane::width; ++l) {
      if (!gl_CoverageMask[l])
        continue;
      float fx = gl_FragCoord.x[l];
      float fy = gl_FragCoord.y[l];
      int px = static_cast<int>(fx);
      int py = static_cast<int>(fy);
      float ar = 0.0f, ag = 0.0f, ab = 0.0f;
      for (int dy = 0; dy < 2; ++dy)
        for (int dx = 0; dx < 2; ++dx) {
          unsigned sx = ::std::min(unsigned(2 * px + dx), sw - 1u);
          unsigned sy = ::std::min(unsigned(2 * py + dy), sh - 1u);
          unsigned o = (sy * sw + sx) * 4u;
          ar += src[o];
          ag += src[o + 1];
          ab += src[o + 2];
        }
      ar *= 0.25f;
      ag *= 0.25f;
      ab *= 0.25f;
      if (u.vol_strength > 0.0f) {
        unsigned vx = ::std::min(px, int(u.target_w) - 1);
        unsigned vy = ::std::min(py, int(u.target_h) - 1);
        unsigned vo = (vy * u.target_w + vx) * 4u;
        ar += vol[vo] * u.vol_strength;
        ag += vol[vo + 1] * u.vol_strength;
        ab += vol[vo + 2] * u.vol_strength;
      }
      ar = ::std::min(ar, 12.0f);
      ag = ::std::min(ag, 12.0f);
      ab = ::std::min(ab, 12.0f);
      float luma = ::std::max(ar, ::std::max(ag, ab));
      float thresh = 1.05f;
      float knee = 0.52f;
      float soft = ::std::clamp(luma - thresh + knee, 0.0f, 2.0f * knee);
      float soft_contrib = soft * soft / (4.0f * knee + 1e-5f);
      float contrib = ::std::max(luma - thresh, soft_contrib) / ::std::max(luma, 1e-5f);
      float k = ::std::max(contrib, 0.0f);
      out_r[l] = ar * k;
      out_g[l] = ag * k;
      out_b[l] = ab * k;
      out_a[l] = 1.0f;
    }
    gl_FragColor = ::gl::lane::vec<4>(::gl::lane::pack(out_r), ::gl::lane::pack(out_g),
                                      ::gl::lane::pack(out_b), ::gl::lane::pack(out_a));
  }
};

template<typename T>
struct VmBloomBlurFragment {
  FRAGMENT_SHADER(VmBloomBlurFragment, T);
  UNIFORM(u, vm_blur_uniforms);
  UNIFORM(src, float const*);

  void main() {
    float out_r[::gl::lane::width] = {};
    float out_g[::gl::lane::width] = {};
    float out_b[::gl::lane::width] = {};
    float out_a[::gl::lane::width] = {};
    float tw = static_cast<float>(u.target_w);
    float th = static_cast<float>(u.target_h);
    for (int l = 0; l < ::gl::lane::width; ++l) {
      if (!gl_CoverageMask[l])
        continue;
      float fx = gl_FragCoord.x[l];
      float fy = gl_FragCoord.y[l];
      int px = static_cast<int>(fx);
      int py = static_cast<int>(fy);
      float uvx = (float(px) + 0.5f) / tw;
      float uvy = (float(py) + 0.5f) / th;
      float step_x = u.dir_x / float(u.src_w);
      float step_y = u.dir_y / float(u.src_h);
      vm_vec3 sum =
          vm_bilinear_rgb(src, u.src_w, u.src_h, uvx, uvy) * 0.22702703f;
      vm_vec3 o1 = vm_bilinear_rgb(src, u.src_w, u.src_h, uvx + step_x * 1.9846f,
                                   uvy + step_y * 1.9846f);
      vm_vec3 o2 = vm_bilinear_rgb(src, u.src_w, u.src_h, uvx - step_x * 1.9846f,
                                   uvy - step_y * 1.9846f);
      vm_vec3 o3 = vm_bilinear_rgb(src, u.src_w, u.src_h, uvx + step_x * 5.4615f,
                                   uvy + step_y * 5.4615f);
      vm_vec3 o4 = vm_bilinear_rgb(src, u.src_w, u.src_h, uvx - step_x * 5.4615f,
                                   uvy - step_y * 5.4615f);
      sum = sum + (o1 + o2) * 0.3162162f + (o3 + o4) * 0.0702703f;
      out_r[l] = sum.x;
      out_g[l] = sum.y;
      out_b[l] = sum.z;
      out_a[l] = 1.0f;
    }
    gl_FragColor = ::gl::lane::vec<4>(::gl::lane::pack(out_r), ::gl::lane::pack(out_g),
                                      ::gl::lane::pack(out_b), ::gl::lane::pack(out_a));
  }
};

template<typename T>
struct VmTonemapFragment {
  FRAGMENT_SHADER(VmTonemapFragment, T);
  UNIFORM(u, vm_composite_uniforms);
  UNIFORM(hdr_buf, float const*);
  UNIFORM(bloom_buf, float const*);
  UNIFORM(vol_buf, float const*);

  void main() {
    float out_r[::gl::lane::width] = {};
    float out_g[::gl::lane::width] = {};
    float out_b[::gl::lane::width] = {};
    float out_a[::gl::lane::width] = {};
    unsigned fw = static_cast<unsigned>(u.width);
    for (int l = 0; l < ::gl::lane::width; ++l) {
      if (!gl_CoverageMask[l])
        continue;
      float fx = gl_FragCoord.x[l];
      float fy = gl_FragCoord.y[l];
      unsigned px = static_cast<unsigned>(fx);
      unsigned py = static_cast<unsigned>(fy);
      float uvx = (float(px) + 0.5f) / u.width;
      float uvy = (float(py) + 0.5f) / u.height;
      unsigned ho = (py * fw + px) * 4u;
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
      out_r[l] = ::std::pow(::std::clamp(mapped.x, 0.0f, 1.0f), 1.0f / 2.2f);
      out_g[l] = ::std::pow(::std::clamp(mapped.y, 0.0f, 1.0f), 1.0f / 2.2f);
      out_b[l] = ::std::pow(::std::clamp(mapped.z, 0.0f, 1.0f), 1.0f / 2.2f);
      out_a[l] = 1.0f;
    }
    gl_FragColor = ::gl::lane::vec<4>(::gl::lane::pack(out_r), ::gl::lane::pack(out_g),
                                      ::gl::lane::pack(out_b), ::gl::lane::pack(out_a));
  }
};

using VmBloomExtractProgram =
    ::gl::RenderProgram<float, VmFullTask, VmFullMesh, VmBloomExtractFragment>;
using VmBloomBlurProgram =
    ::gl::RenderProgram<float, VmFullTask, VmFullMesh, VmBloomBlurFragment>;
using VmTonemapProgram =
    ::gl::RenderProgram<float, VmFullTask, VmFullMesh, VmTonemapFragment>;

}
