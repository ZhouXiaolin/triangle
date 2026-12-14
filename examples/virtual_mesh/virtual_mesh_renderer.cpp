#include "virtual_mesh_renderer.hpp"

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include "hiz.hpp"
#include "residency.hpp"
#include "shaders.hpp"

#include <softgl/softgl.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace virtual_mesh {
namespace {

using vec3 = ::gl::vec3;
using vec4 = ::gl::vec4;
using mat4 = ::gl::mat4;

constexpr unsigned kMaxAssets = 31;
constexpr unsigned kMaxVisibleCap = 1u << 16;
constexpr unsigned kMaxSurvTris = 1u << 17;
constexpr unsigned kShadowMapSize = 1024;
constexpr float kFovDegrees = 45.0f;

mat4
to_mat4(float const* m) {
  mat4 r;
  for (int c = 0; c < 4; ++c)
    for (int row = 0; row < 4; ++row)
      r[c][row] = m[c * 4 + row];
  return r;
}

mat4
normal_matrix(mat4 const& m) {
  float a[3][3];
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      a[r][c] = m[c][r];
  float cof[3][3];
  cof[0][0] = a[1][1] * a[2][2] - a[1][2] * a[2][1];
  cof[0][1] = a[1][2] * a[2][0] - a[1][0] * a[2][2];
  cof[0][2] = a[1][0] * a[2][1] - a[1][1] * a[2][0];
  cof[1][0] = a[0][2] * a[2][1] - a[0][1] * a[2][2];
  cof[1][1] = a[0][0] * a[2][2] - a[0][2] * a[2][0];
  cof[1][2] = a[0][1] * a[2][0] - a[0][0] * a[2][1];
  cof[2][0] = a[0][1] * a[1][2] - a[0][2] * a[1][1];
  cof[2][1] = a[0][2] * a[1][0] - a[0][0] * a[1][2];
  cof[2][2] = a[0][0] * a[1][1] - a[0][1] * a[1][0];
  float det = a[0][0] * cof[0][0] + a[0][1] * cof[0][1] + a[0][2] * cof[0][2];
  float inv = ::std::abs(det) > 1e-12f ? 1.0f / det : 0.0f;
  mat4 nm(0.0f);
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      nm[c][r] = cof[r][c] * inv;
  nm[3] = vec4(0.0f, 0.0f, 0.0f, 1.0f);
  return nm;
}

mat4
invert_mat4(mat4 const& m) {
  float a[4][4];
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c)
      a[r][c] = m[c][r];
  float cof[4][4];
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      float minor[3][3];
      int mi = 0;
      for (int rr = 0; rr < 4; ++rr) {
        if (rr == r)
          continue;
        int mj = 0;
        for (int cc = 0; cc < 4; ++cc) {
          if (cc == c)
            continue;
          minor[mi][mj++] = a[rr][cc];
        }
        ++mi;
      }
      float det3 = minor[0][0] * (minor[1][1] * minor[2][2] - minor[1][2] * minor[2][1]) -
                   minor[0][1] * (minor[1][0] * minor[2][2] - minor[1][2] * minor[2][0]) +
                   minor[0][2] * (minor[1][0] * minor[2][1] - minor[1][1] * minor[2][0]);
      cof[r][c] = ((r + c) & 1) ? -det3 : det3;
    }
  }
  float det = a[0][0] * cof[0][0] + a[0][1] * cof[0][1] + a[0][2] * cof[0][2] +
              a[0][3] * cof[0][3];
  mat4 inv(0.0f);
  float const s = ::std::abs(det) > 1e-12f ? 1.0f / det : 0.0f;
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c)
      inv[c][r] = cof[c][r] * s;
  return inv;
}

void
extract_planes(mat4 const& m, vec4* planes) {
  auto row = [&](int r) { return vec4(m[0][r], m[1][r], m[2][r], m[3][r]); };
  vec4 r0 = row(0), r1 = row(1), r2 = row(2), r3 = row(3);
  planes[0] = r3 + r0;
  planes[1] = r3 - r0;
  planes[2] = r3 + r1;
  planes[3] = r3 - r1;
  planes[4] = r3 + r2;
  planes[5] = r3 - r2;
  for (int i = 0; i < 6; ++i)
    planes[i] = planes[i] / ::gl::length(vec3(planes[i]));
}

mat4
grid_to_local_matrix(vec3 const& aabb_min, vec3 const& aabb_extent, float inv_pos_max) {
  mat4 a;
  a[0] = vec4(aabb_extent.x * inv_pos_max, 0.0f, 0.0f, 0.0f);
  a[1] = vec4(0.0f, aabb_extent.y * inv_pos_max, 0.0f, 0.0f);
  a[2] = vec4(0.0f, 0.0f, aabb_extent.z * inv_pos_max, 0.0f);
  a[3] = vec4(aabb_min.x, aabb_min.y, aabb_min.z, 1.0f);
  return a;
}

unsigned
fbits(float f) {
  return ::std::bit_cast<unsigned>(f);
}

}

struct AssetRuntime {
  struct MaterialTextures {
    std::vector<float> diff_pixels;
    std::vector<float> diff_mips;
    std::vector<unsigned char> norarm_pixels;
    std::vector<unsigned char> norarm_mips;
    ::gl::Texture2D diff;
    ::gl::Texture2D norarm;
    float tri_scale = 1.0f;
  };

  VgmAsset asset;
  vm_page_pool pool;
  MaterialTextures materials;

  std::vector<unsigned> clusters_raw;
  std::vector<vm_mesh_instance> instances;
  std::vector<vm_visible_cluster> visible_list;
  std::vector<vm_occ_candidate> occ_candidates;
  std::vector<vm_surv_triangle> surv_tris;
  std::vector<vm_visible_cluster> shadow_visible_list;
  std::vector<vm_surv_triangle> shadow_surv_tris;
  vm_scene_control ctrl{};
  vm_scene_control shadow_ctrl{};
  vm_scene_uniforms u{};
  ::gl::DispatchIndirect tri_cull_args{};
  ::gl::MeshTasksIndirect vis_args{};
  ::gl::DispatchIndirect shadow_tricull_args{};
  ::gl::MeshTasksIndirect shadow_vis_args{};

  unsigned instance_count = 0;
  unsigned global_inst_offset = 0;
  unsigned group_index = 0;
  unsigned max_visible = 0;
  unsigned shadow_stop_lod = 0;
  vec3 aabb_min{0.0f};
  vec3 aabb_extent{1.0f};
  float inv_pos_max = 1.0f / 16383.0f;

  vm_scene_control* ctrl_ptr = &ctrl;
  unsigned* clusters_raw_ptr = nullptr;
  unsigned const* clusters_raw_ro_ptr = nullptr;
  unsigned* page_table_ptr = nullptr;
  vm_mesh_instance* instances_ptr = nullptr;
  vm_mesh_instance const* instances_ro_ptr = nullptr;
  vm_visible_cluster* visible_list_ptr = nullptr;
  vm_visible_cluster const* visible_list_ro_ptr = nullptr;
  unsigned* group_requests_ptr = nullptr;
  unsigned* page_last_used_ptr = nullptr;
  unsigned* page_pool_ptr = nullptr;
  unsigned const* page_pool_ro_ptr = nullptr;
  unsigned const* page_load_frames_ro_ptr = nullptr;
  vm_occ_candidate* occ_ptr = nullptr;
  vm_surv_triangle* surv_tris_ptr = nullptr;
  vm_visible_cluster* shadow_visible_list_ptr = nullptr;
  vm_visible_cluster const* shadow_visible_list_ro_ptr = nullptr;
  vm_surv_triangle* shadow_surv_tris_ptr = nullptr;
  vm_scene_control* shadow_ctrl_ptr = &shadow_ctrl;
  ::gl::DispatchIndirect* tri_cull_args_ptr = &tri_cull_args;
  ::gl::MeshTasksIndirect* vis_args_ptr = &vis_args;
  ::gl::DispatchIndirect* shadow_tricull_args_ptr = &shadow_tricull_args;
  ::gl::MeshTasksIndirect* shadow_vis_args_ptr = &shadow_vis_args;
  ::gl::MeshTasksIndirect* tile_args_rec_ptr = nullptr;

  ::gl::DescriptorSet<VmResetProgram> reset_set;
  ::gl::DescriptorSet<VmCullSceneProgram> cull_set;
  ::gl::DescriptorSet<VmWarmupRequestsProgram> warmup_set;
  ::gl::DescriptorSet<VmTriCullPrepareProgram> prep_set;
  ::gl::DescriptorSet<VmTriCullProgram> tricull_set;
  ::gl::DescriptorSet<VmVisFinalizeProgram> visfin_set;
  ::gl::DescriptorSet<VmCullPhase2Program> p2_set;
  ::gl::DescriptorSet<VmVisProgram> vis_set;
  ::gl::DescriptorSet<VmResolveProgram> resolve_set;
  ::gl::DescriptorSet<VmResetProgram> shadow_reset_set;
  ::gl::DescriptorSet<VmShadowCullProgram> shadow_cull_set;
  ::gl::DescriptorSet<VmTriCullPrepareProgram> shadow_prep_set;
  ::gl::DescriptorSet<VmShadowTriCullProgram> shadow_tricull_set;
  ::gl::DescriptorSet<VmVisFinalizeProgram> shadow_visfin_set;
  ::gl::DescriptorSet<VmShadowVisProgram> shadow_vis_set;

  AssetRuntime(VgmAsset a, unsigned slot_cap, vm_shared_blocks* shared_pool = nullptr)
    : asset(::std::move(a)), pool(asset, slot_cap, shared_pool) {
    using namespace ::gl;
    total_setup();
  }

  void total_setup() {
    unsigned const tc = asset.header.total_clusters;
    clusters_raw.assign(std::size_t(tc) * 20u, 0u);
    unsigned const cold_base_word = tc * 6u;
    for (unsigned cid = 0; cid < tc; ++cid) {
      VgmClusterMeta const& m = asset.clusters[cid];
      unsigned* hot = clusters_raw.data() + std::size_t(cid) * 6u;
      hot[0] = fbits(m.parent_sphere[0]);
      hot[1] = fbits(m.parent_sphere[1]);
      hot[2] = fbits(m.parent_sphere[2]);
      hot[3] = fbits(m.parent_sphere[3]);
      hot[4] = fbits(m.parent_error);
      hot[5] = (m.group_id << 8) | (m.lod_level & 0xFFu);
      unsigned* cold = clusters_raw.data() + cold_base_word + std::size_t(cid) * 14u;
      cold[0] = fbits(m.cull_sphere[0]);
      cold[1] = fbits(m.cull_sphere[1]);
      cold[2] = fbits(m.cull_sphere[2]);
      cold[3] = fbits(m.cull_sphere[3]);
      cold[4] = fbits(m.own_sphere[0]);
      cold[5] = fbits(m.own_sphere[1]);
      cold[6] = fbits(m.own_sphere[2]);
      cold[7] = fbits(m.own_sphere[3]);
      cold[8] = fbits(m.own_error);
      cold[9] = m.normal_cone;
      cold[10] = m.page_id & 0xFFFFu;
      cold[11] = m.child_group_id;
      cold[12] = m.cluster_data_off;
      cold[13] = (m.tri_count << 16) | (m.vert_count & 0xFFFFu);
    }

    unsigned const root_flags = asset.pages.empty() ? 0u : asset.pages[0].vmz8_flags;
    has_uvs_ = (root_flags & 1u) != 0u;
    pos15_ = (root_flags & 2u) != 0u;
    inv_pos_max = 1.0f / (pos15_ ? 32767.0f : 16383.0f);
    aabb_min = vec3(asset.header.aabb_min[0], asset.header.aabb_min[1],
                    asset.header.aabb_min[2]);
    vec3 aabb_max(asset.header.aabb_max[0], asset.header.aabb_max[1],
                  asset.header.aabb_max[2]);
    aabb_extent = vec3(::std::max(aabb_max.x - aabb_min.x, 1e-4f),
                       ::std::max(aabb_max.y - aabb_min.y, 1e-4f),
                       ::std::max(aabb_max.z - aabb_min.z, 1e-4f));

    page_table_ptr = pool.table.data();
    group_requests_ptr = pool.group_requests.data();
    page_last_used_ptr = pool.page_last_used.data();
    unsigned* const backing = pool.shared ? pool.shared->words.data() : pool.pool_words.data();
    page_pool_ptr = backing;
    page_pool_ro_ptr = backing;
    page_load_frames_ro_ptr = pool.page_load_frames.data();
    {
      std::vector<unsigned char> mark(pool.total_pages, 0);
      for (VgmClusterMeta const& m : asset.clusters) {
        if (m.lod_level != 0u)
          continue;
        unsigned const p = m.page_id;
        if (p < pool.total_pages && !mark[p]) {
          mark[p] = 1;
          reference_pages.push_back(p);
        }
      }
      ::std::sort(reference_pages.begin(), reference_pages.end());
    }
    refresh_pointers();
  }

  bool has_uvs() const { return has_uvs_; }
  bool pos15() const { return pos15_; }

  void refresh_pointers() {
    clusters_raw_ptr = clusters_raw.data();
    clusters_raw_ro_ptr = clusters_raw.data();
    instances_ptr = instances.data();
    instances_ro_ptr = instances.data();
    visible_list_ptr = visible_list.data();
    visible_list_ro_ptr = visible_list.data();
    occ_ptr = occ_candidates.data();
    surv_tris_ptr = surv_tris.data();
    shadow_visible_list_ptr = shadow_visible_list.data();
    shadow_visible_list_ro_ptr = shadow_visible_list.data();
    shadow_surv_tris_ptr = shadow_surv_tris.data();
  }

  void resize_buffers(unsigned inst) {
    instance_count = inst;
    unsigned const upper =
        ::std::min(std::uint64_t(asset.header.total_clusters) * inst,
                   std::uint64_t(kMaxVisibleCap));
    unsigned const new_max = upper ? upper : 1u;
    if (new_max > visible_list.size()) {
      visible_list.resize(new_max, vm_visible_cluster{});
      occ_candidates.resize(new_max, vm_occ_candidate{});
      shadow_visible_list.resize(new_max, vm_visible_cluster{});
    }
    if (surv_tris.size() < kMaxSurvTris)
      surv_tris.resize(kMaxSurvTris, vm_surv_triangle{});
    if (shadow_surv_tris.size() < kMaxSurvTris)
      shadow_surv_tris.resize(kMaxSurvTris, vm_surv_triangle{});
    max_visible = new_max;
    refresh_pointers();
  }

  unsigned add_instance(float const* model, Renderer::Material const& material) {
    vm_mesh_instance inst;
    inst.model = to_mat4(model);
    vec3 c0(inst.model[0].x, inst.model[0].y, inst.model[0].z);
    vec3 c1(inst.model[1].x, inst.model[1].y, inst.model[1].z);
    vec3 c2(inst.model[2].x, inst.model[2].y, inst.model[2].z);
    if (::gl::dot(c0, ::gl::cross(c1, c2)) == 0.0f)
      throw std::runtime_error("virtual_mesh: instance model is singular");
    float const l0 = ::gl::length(c0);
    float const l1 = ::gl::length(c1);
    float const l2 = ::gl::length(c2);
    bool const ortho =
        ::std::abs(::gl::dot(c0, c1)) <= 1e-5f * l0 * l1 &&
        ::std::abs(::gl::dot(c0, c2)) <= 1e-5f * l0 * l2 &&
        ::std::abs(::gl::dot(c1, c2)) <= 1e-5f * l1 * l2;
    float const bound = ortho ? ::std::max(l0, ::std::max(l1, l2))
                              : ::std::sqrt(l0 * l0 + l1 * l1 + l2 * l2);
    float sc = bound;
    if (material.max_scale > 0.0f && material.max_scale > sc)
      sc = material.max_scale;
    inst.normal_mat = normal_matrix(inst.model);
    vec3 inst_pos(inst.model[3].x, inst.model[3].y, inst.model[3].z);
    vec3 center((asset.header.aabb_min[0] + asset.header.aabb_max[0]) * 0.5f,
                (asset.header.aabb_min[1] + asset.header.aabb_max[1]) * 0.5f,
                (asset.header.aabb_min[2] + asset.header.aabb_max[2]) * 0.5f);
    vec4 local_sphere(center.x, center.y, center.z, 0.5f * ::gl::length(aabb_extent));
    vec4 world = vm_transform_sphere(local_sphere, inst.model, sc);
    inst.world_sphere = world;
    float const tint_var = float(((instance_count * 2654435761u) >> 16) & 0xFFFFu) / 65535.0f;
    inst.inst_info = vec4(sc, tint_var, material.uniform_scale != 0.0f ? 1.0f : 0.0f, 0.0f);
    inst.tint = vec4(material.tint[0], material.tint[1], material.tint[2], 0.0f);
    inst.mat_params = vec4(material.roughness_scale, 0.0f, 0.0f, 0.0f);
    instances.push_back(inst);
    resize_buffers(unsigned(instances.size()));
    return instance_count - 1u;
  }

  unsigned has_uvs_ = 0;
  unsigned pos15_ = 0;
  std::vector<unsigned> reference_pages;
};

struct Renderer::Impl {
  int width;
  int height;

  float azimuth = 0.9f;
  float elevation = 0.5f;
  float distance = 12.0f;
  vec3 target{0.0f};
  float scene_diagonal = 10.0f;
  float scene_radius = 10.0f;
  bool camera_moved = false;
  vec3 cam_eye{0.0f};
  vec3 cam_target{0.0f};
  vec3 cam_up{0.0f, 1.0f, 0.0f};
  bool free_camera = false;
  float fov_degrees = kFovDegrees;
  float cam_near = 0.1f;
  float cam_far = 1000.0f;
  vec3 sun_dir = ::gl::normalize(vec3(0.74f, 0.56f, 0.36f));
  float floor_y_override = 0.0f;
  bool floor_y_set = false;
  float fog_start = 60.0f;
  float vol_strength = 1.0f;
  float vol_max_ray_dist = 88.0f;
  vec3 beam_color{1.38f, 1.18f, 0.74f};
  bool shadow_focus_set = false;
  vec3 shadow_focus_center{0.0f};
  float shadow_focus_half_extent = 120.0f;
  float shadow_focus_depth_range = 420.0f;
  float vol_attenuation = 1.0f;
  bool hiz_valid = false;
  mat4 hiz_view{1.0f};
  mat4 hiz_proj{1.0f};

  mat4 view_proj{1.0f};
  mat4 cur_view{1.0f};
  mat4 cur_proj{1.0f};
  mat4 prev_view{1.0f};
  mat4 prev_proj{1.0f};
  vec4 planes[6]{};
  vec3 cam_pos{0.0f};
  float near_plane = 0.5f;
  float proj_scale = 1.0f;

  unsigned frame_index = 0;
  unsigned culling = 3;
  int mode = 0;
  float lod_threshold = 1.0f;
  unsigned pool_pages_hint = 0xFFFFFFFFu;
  unsigned page_budget = 64u;
  bool use_hiz_enabled = true;
  bool reference_enabled = false;
  bool shadow_enabled = true;

  std::vector<unsigned> vis_buf;
  std::vector<float> depth;
  std::vector<vm_mat4> inst_mvp_norm;
  std::vector<unsigned> tile_list;
  std::vector<::gl::MeshTasksIndirect> tile_args;
  std::size_t hiz_levels = 1;
  unsigned hiz_w = 1;
  unsigned hiz_h = 1;
  std::vector<std::vector<float>> hiz_storage;
  std::array<void*, ::gl::Image2D::max_levels> hiz_ptrs{};
  ::gl::Image2D hiz_image{};
  ::gl::Image2D depth_image{};

  std::vector<float> shadow_depth;
  std::vector<vm_mat4> shadow_inst_mvp_norm;
  mat4 shadow_vp{1.0f};
  vec4 shadow_planes[6]{};
  bool shadow_valid = false;
  bool shadow_pending = false;
  bool shadow_vp_dirty = true;
  bool shadow_inst_dirty = true;
  unsigned shadow_frame = 0;
  float inv_shadow_size = 1.0f / 1024.0f;
  float shadow_proj_scale = 1000.0f;

  mat4 inv_proj{1.0f};
  mat4 inv_view_proj{1.0f};

  unsigned half_w = 1;
  unsigned half_h = 1;
  unsigned qtr_w = 1;
  unsigned qtr_h = 1;
  struct FloorTextures {
    std::vector<float> diff_pixels;
    std::vector<float> diff_mips;
    std::vector<unsigned char> norarm_pixels;
    std::vector<unsigned char> norarm_mips;
    ::gl::Texture2D diff;
    ::gl::Texture2D norarm;
  } floor_textures;
  std::vector<float> hdr_buf;
  std::vector<float> ao_a;
  std::vector<float> ao_b;
  std::vector<float> z_half;
  std::vector<float> vol_buf;
  std::vector<float> bloom_half;
  std::vector<float> bloom_qa;
  std::vector<float> bloom_qb;

  vm_floor_uniforms floor_u{};
  vm_extract_uniforms extract_u{};
  vm_blur_uniforms blur_h_u{};
  vm_blur_uniforms blur_v_u{};
  vm_composite_uniforms composite_u{};

  ::gl::Image2D* hiz_img_ptr = &hiz_image;
  ::gl::Image2D* depth_img_ptr = &depth_image;
  vm_mat4* inst_mvp_norm_ptr = nullptr;
  vm_mat4 const* inst_mvp_norm_ro_ptr = nullptr;
  unsigned* vis_buf_ptr = nullptr;
  unsigned const* vis_buf_ro_ptr = nullptr;
  unsigned* tile_list_ptr = nullptr;
  unsigned const* tile_list_ro_ptr = nullptr;
  ::gl::MeshTasksIndirect* tile_args_ptr = nullptr;
  vm_mat4* shadow_inst_mvp_norm_ptr = nullptr;
  vm_mat4 const* shadow_inst_mvp_norm_ro_ptr = nullptr;
  float const* shadow_map_ro_ptr = nullptr;
  float* depth_ptr = nullptr;
  float const* depth_ro_ptr = nullptr;
  float* hdr_ptr = nullptr;
  float const* gtao_ro_ptr = nullptr;
  float* ao_a_ptr = nullptr;
  float* ao_b_ptr = nullptr;
  float* z_half_ptr = nullptr;
  float const* z_ro_ptr = nullptr;
  float const* hdr_ro_ptr = nullptr;
  float* vol_ptr = nullptr;
  float const* vol_ro_ptr = nullptr;
  float const* gtao_h_in_ptr = nullptr;
  float* gtao_h_out_ptr = nullptr;
  float const* gtao_v_in_ptr = nullptr;
  float* gtao_v_out_ptr = nullptr;
  float const* bloom_half_ro_ptr = nullptr;
  float const* bloom_qa_ro_ptr = nullptr;
  float const* bloom_qb_ro_ptr = nullptr;

  std::vector<std::unique_ptr<AssetRuntime>> assets;
  std::vector<vm_page_pool*> pool_ptrs;
  std::unique_ptr<vm_shared_blocks> shared_blocks;
  std::size_t pool_budget_bytes = 0;
  bool pool_budget_set = false;

  std::unique_ptr<::gl::ComputePipeline<VmResetProgram>> reset_pipe;
  std::unique_ptr<::gl::ComputePipeline<VmCullSceneProgram>> cull_pipe;
  std::unique_ptr<::gl::ComputePipeline<VmWarmupRequestsProgram>> warmup_pipe;
  std::unique_ptr<::gl::ComputePipeline<VmTriCullPrepareProgram>> prep_pipe;
  std::unique_ptr<::gl::ComputePipeline<VmTriCullProgram>> tricull_pipe;
  std::unique_ptr<::gl::ComputePipeline<VmVisFinalizeProgram>> visfin_pipe;
  std::unique_ptr<::gl::ComputePipeline<VmCullPhase2Program>> p2_pipe;
  std::unique_ptr<::gl::ComputePipeline<VmTileClassifyProgram>> classify_pipe;
  std::unique_ptr<::gl::ComputePipeline<HiZBaseProgram>> hiz_base_pipe;
  std::unique_ptr<::gl::ComputePipeline<HiZReduceProgram>> hiz_reduce_pipe;
  std::unique_ptr<::gl::ComputePipeline<VmShadowCullProgram>> shadow_cull_pipe;
  std::unique_ptr<::gl::ComputePipeline<VmShadowTriCullProgram>> shadow_tricull_pipe;
  std::unique_ptr<::gl::ComputePipeline<VmGtaoComputeProgram>> gtao_compute_pipe;
  std::unique_ptr<::gl::ComputePipeline<VmGtaoBlurProgram>> gtao_blur_pipe;
  std::unique_ptr<::gl::ComputePipeline<VmVolMarchProgram>> vol_pipe;
  std::unique_ptr<::gl::GraphicsPipeline<VmVisProgram>> vis_pipe;
  std::unique_ptr<::gl::GraphicsPipeline<VmResolveProgram>> resolve_pipe;
  std::unique_ptr<::gl::GraphicsPipeline<VmShadowVisProgram>> shadow_vis_pipe;
  std::unique_ptr<::gl::ComputePipeline<VmFloorPrezComputeProgram>> floor_prez_pipe;
  std::unique_ptr<::gl::ComputePipeline<VmBgFillComputeProgram>> bg_fill_pipe;
  std::unique_ptr<::gl::GraphicsPipeline<VmBloomExtractProgram>> bloom_extract_pipe;
  std::unique_ptr<::gl::GraphicsPipeline<VmBloomBlurProgram>> bloom_blur_pipe;
  std::unique_ptr<::gl::GraphicsPipeline<VmTonemapProgram>> tonemap_pipe;

  ::gl::DescriptorSet<HiZBaseProgram> hiz_base_set;
  ::gl::DescriptorSet<HiZReduceProgram> hiz_reduce_set;
  ::gl::DescriptorSet<VmTileClassifyProgram> classify_set;
  ::gl::DescriptorSet<VmGtaoComputeProgram> gtao_set;
  ::gl::DescriptorSet<VmGtaoBlurProgram> gtao_blur_h_set;
  ::gl::DescriptorSet<VmGtaoBlurProgram> gtao_blur_v_set;
  ::gl::DescriptorSet<VmVolMarchProgram> vol_set;
  ::gl::DescriptorSet<VmFloorPrezComputeProgram> floor_prez_set;
  ::gl::DescriptorSet<VmBgFillComputeProgram> bg_fill_set;
  ::gl::DescriptorSet<VmBloomExtractProgram> bloom_extract_set;
  ::gl::DescriptorSet<VmBloomBlurProgram> bloom_blur_h_set;
  ::gl::DescriptorSet<VmBloomBlurProgram> bloom_blur_v_set;
  ::gl::DescriptorSet<VmTonemapProgram> tonemap_set;

  ::gl::CommandBuffer commands;
  ::gl::Queue queue;

  Stats stats;

  Impl(int w, int h) : width(w), height(h) {
    vis_buf.assign(std::size_t(w) * h, 0u);
    depth.assign(std::size_t(w) * h, 1.0f);
    tile_list.assign(std::size_t(kMaxAssets) * tile_stride(), 0u);
    tile_args.assign(kMaxAssets, ::gl::MeshTasksIndirect{});
    inst_mvp_norm.assign(1024, vm_mat4{1.0f});
    shadow_depth.assign(std::size_t(kShadowMapSize) * kShadowMapSize, 1.0f);
    shadow_inst_mvp_norm.assign(1024, vm_mat4{1.0f});
    half_w = (unsigned(w) + 1u) >> 1u;
    half_h = (unsigned(h) + 1u) >> 1u;
    qtr_w = (unsigned(w) + 3u) >> 2u;
    qtr_h = (unsigned(h) + 3u) >> 2u;
    hdr_buf.assign(std::size_t(w) * h * 4u, 0.0f);
    ao_a.assign(std::size_t(half_w) * half_h, 1.0f);
    ao_b.assign(std::size_t(half_w) * half_h, 1.0f);
    z_half.assign(std::size_t(half_w) * half_h, 65500.0f);
    vol_buf.assign(std::size_t(half_w) * half_h * 4u, 0.0f);
    bloom_half.assign(std::size_t(half_w) * half_h * 4u, 0.0f);
    bloom_qa.assign(std::size_t(qtr_w) * qtr_h * 4u, 0.0f);
    bloom_qb.assign(std::size_t(qtr_w) * qtr_h * 4u, 0.0f);

    hiz_w = 1u;
    while (hiz_w < unsigned(w))
      hiz_w <<= 1u;
    hiz_h = 1u;
    while (hiz_h < unsigned(h))
      hiz_h <<= 1u;
    hiz_levels = ::std::min<::std::size_t>(::gl::image_mip_level_count(hiz_w, hiz_h),
                                           ::gl::Image2D::max_levels);
    hiz_storage.assign(hiz_levels, {});
    for (std::size_t l = 0; l < hiz_levels; ++l) {
      std::size_t lw = ::gl::image_level_width(hiz_w, l);
      std::size_t lh = ::gl::image_level_height(hiz_h, l);
      hiz_storage[l].assign(lw * lh, 1.0f);
      hiz_ptrs[l] = hiz_storage[l].data();
    }
    hiz_image = ::gl::Image2D::create(::gl::ImageFormat::R32_SFLOAT, hiz_w, hiz_h,
                                      hiz_levels, hiz_ptrs.data());
    void* depth_pixel[1] = {depth.data()};
    depth_image = ::gl::Image2D::create(::gl::ImageFormat::D32_SFLOAT, w, h, 1,
                                        depth_pixel);

    refresh_shared_pointers();

    reset_pipe = ::std::make_unique<::gl::ComputePipeline<VmResetProgram>>(VmResetProgram{});
    cull_pipe = ::std::make_unique<::gl::ComputePipeline<VmCullSceneProgram>>(VmCullSceneProgram{});
    warmup_pipe =
        ::std::make_unique<::gl::ComputePipeline<VmWarmupRequestsProgram>>(VmWarmupRequestsProgram{});
    prep_pipe = ::std::make_unique<::gl::ComputePipeline<VmTriCullPrepareProgram>>(VmTriCullPrepareProgram{});
    tricull_pipe = ::std::make_unique<::gl::ComputePipeline<VmTriCullProgram>>(VmTriCullProgram{});
    visfin_pipe = ::std::make_unique<::gl::ComputePipeline<VmVisFinalizeProgram>>(VmVisFinalizeProgram{});
    p2_pipe = ::std::make_unique<::gl::ComputePipeline<VmCullPhase2Program>>(VmCullPhase2Program{});
    classify_pipe = ::std::make_unique<::gl::ComputePipeline<VmTileClassifyProgram>>(VmTileClassifyProgram{});
    hiz_base_pipe = ::std::make_unique<::gl::ComputePipeline<HiZBaseProgram>>(HiZBaseProgram{});
    hiz_reduce_pipe = ::std::make_unique<::gl::ComputePipeline<HiZReduceProgram>>(HiZReduceProgram{});
    shadow_cull_pipe =
        ::std::make_unique<::gl::ComputePipeline<VmShadowCullProgram>>(VmShadowCullProgram{});
    shadow_tricull_pipe = ::std::make_unique<::gl::ComputePipeline<VmShadowTriCullProgram>>(
        VmShadowTriCullProgram{});
    gtao_compute_pipe = ::std::make_unique<::gl::ComputePipeline<VmGtaoComputeProgram>>(
        VmGtaoComputeProgram{});
    gtao_blur_pipe = ::std::make_unique<::gl::ComputePipeline<VmGtaoBlurProgram>>(
        VmGtaoBlurProgram{});
    vol_pipe = ::std::make_unique<::gl::ComputePipeline<VmVolMarchProgram>>(VmVolMarchProgram{});

    ::gl::PipelineState vis_state;
    vis_state.cull = ::gl::Cull::None;
    vis_state.depth_test = true;
    vis_state.depth_write = true;
    vis_state.depth_compare = ::gl::DepthCompare::Less;
    vis_pipe = ::std::make_unique<::gl::GraphicsPipeline<VmVisProgram>>(
        VmVisProgram(kMaxSurvTris, kMaxSurvTris), vis_state);

    ::gl::PipelineState resolve_state;
    resolve_state.cull = ::gl::Cull::None;
    resolve_state.depth_test = false;
    resolve_state.depth_write = false;
    resolve_state.blend.enable = true;
    resolve_state.blend.src_color = ::gl::BlendFactor::SrcAlpha;
    resolve_state.blend.dst_color = ::gl::BlendFactor::OneMinusSrcAlpha;
    resolve_state.blend.color_op = ::gl::BlendOp::Add;
    resolve_state.blend.src_alpha = ::gl::BlendFactor::Zero;
    resolve_state.blend.dst_alpha = ::gl::BlendFactor::One;
    resolve_state.blend.alpha_op = ::gl::BlendOp::Add;
    resolve_pipe = ::std::make_unique<::gl::GraphicsPipeline<VmResolveProgram>>(
        VmResolveProgram(tile_stride(), tile_stride()), resolve_state);

    shadow_vis_pipe = ::std::make_unique<::gl::GraphicsPipeline<VmShadowVisProgram>>(
        VmShadowVisProgram(kMaxSurvTris, kMaxSurvTris), vis_state);

    floor_prez_pipe = ::std::make_unique<::gl::ComputePipeline<VmFloorPrezComputeProgram>>(
        VmFloorPrezComputeProgram{});
    bg_fill_pipe = ::std::make_unique<::gl::ComputePipeline<VmBgFillComputeProgram>>(
        VmBgFillComputeProgram{});

    ::gl::PipelineState post_state;
    post_state.cull = ::gl::Cull::None;
    post_state.depth_test = false;
    post_state.depth_write = false;
    bloom_extract_pipe = ::std::make_unique<::gl::GraphicsPipeline<VmBloomExtractProgram>>(
        VmBloomExtractProgram(1, 1), post_state);
    bloom_blur_pipe = ::std::make_unique<::gl::GraphicsPipeline<VmBloomBlurProgram>>(
        VmBloomBlurProgram(1, 1), post_state);
    tonemap_pipe = ::std::make_unique<::gl::GraphicsPipeline<VmTonemapProgram>>(
        VmTonemapProgram(1, 1), post_state);

    hiz_base_set.set_image("depth", &depth_img_ptr);
    hiz_base_set.set_image("pyramid", &hiz_img_ptr);
    hiz_reduce_set.set_image("pyramid", &hiz_img_ptr);
  }

  unsigned tile_stride() const {
    unsigned tx = (unsigned(width) + 7u) >> 3u;
    unsigned ty = (unsigned(height) + 7u) >> 3u;
    return tx * ty;
  }

  void refresh_shared_pointers() {
    inst_mvp_norm_ptr = inst_mvp_norm.data();
    inst_mvp_norm_ro_ptr = inst_mvp_norm.data();
    vis_buf_ptr = vis_buf.data();
    vis_buf_ro_ptr = vis_buf.data();
    tile_list_ptr = tile_list.data();
    tile_list_ro_ptr = tile_list.data();
    tile_args_ptr = tile_args.data();
    shadow_inst_mvp_norm_ptr = shadow_inst_mvp_norm.data();
    shadow_inst_mvp_norm_ro_ptr = shadow_inst_mvp_norm.data();
    shadow_map_ro_ptr = shadow_depth.data();
    depth_ptr = depth.data();
    depth_ro_ptr = depth.data();
    hdr_ptr = hdr_buf.data();
    gtao_ro_ptr = ao_a.data();
    ao_a_ptr = ao_a.data();
    ao_b_ptr = ao_b.data();
    z_half_ptr = z_half.data();
    z_ro_ptr = z_half.data();
    hdr_ro_ptr = hdr_buf.data();
    vol_ptr = vol_buf.data();
    vol_ro_ptr = vol_buf.data();
    gtao_h_in_ptr = ao_a.data();
    gtao_h_out_ptr = ao_b.data();
    gtao_v_in_ptr = ao_b.data();
    gtao_v_out_ptr = ao_a.data();
    bloom_half_ro_ptr = bloom_half.data();
    bloom_qa_ro_ptr = bloom_qa.data();
    bloom_qb_ro_ptr = bloom_qb.data();
  }

  void bind_shared_descriptors() {
    vm_scene_uniforms& u0 = assets.front()->u;
    classify_set.set_uniform("u", &u0);
    classify_set.set_buffer("vis_buf", &vis_buf_ptr);
    classify_set.set_buffer("tile_list", &tile_list_ptr);
    classify_set.set_buffer("tile_args", &tile_args_ptr);
    gtao_set.set_uniform("u", &u0);
    gtao_set.set_image("depth", &depth_img_ptr);
    gtao_set.set_buffer("ao_out", &ao_a_ptr);
    gtao_set.set_buffer("z_out", &z_half_ptr);
    gtao_blur_h_set.set_uniform("u", &u0);
    gtao_blur_h_set.set_buffer("ao_in", &gtao_h_in_ptr);
    gtao_blur_h_set.set_buffer("z_in", &z_ro_ptr);
    gtao_blur_h_set.set_buffer("ao_out", &gtao_h_out_ptr);
    gtao_blur_v_set.set_uniform("u", &u0);
    gtao_blur_v_set.set_buffer("ao_in", &gtao_v_in_ptr);
    gtao_blur_v_set.set_buffer("z_in", &z_ro_ptr);
    gtao_blur_v_set.set_buffer("ao_out", &gtao_v_out_ptr);
    vol_set.set_uniform("u", &u0);
    vol_set.set_image("depth", &depth_img_ptr);
    vol_set.set_buffer("shadow_map", &shadow_map_ro_ptr);
    vol_set.set_buffer("vol_out", &vol_ptr);
    floor_prez_set.set_uniform("u", &floor_u);
    floor_prez_set.set_buffer("depth_buf", &depth_ptr);
    floor_prez_set.set_buffer("vis_buf", &vis_buf_ptr);
    bg_fill_set.set_uniform("u", &floor_u);
    bg_fill_set.set_uniform("gtao_buf", &gtao_ro_ptr);
    bg_fill_set.set_uniform("shadow_map", &shadow_map_ro_ptr);
    bg_fill_set.set_uniform("floor_diff_tex", &floor_textures.diff);
    bg_fill_set.set_uniform("floor_nor_tex", &floor_textures.norarm);
    bg_fill_set.set_buffer("vis_buf", &vis_buf_ro_ptr);
    bg_fill_set.set_buffer("depth_buf", &depth_ro_ptr);
    bg_fill_set.set_buffer("hdr_out", &hdr_ptr);
    bloom_extract_set.set_uniform("u", &extract_u);
    bloom_extract_set.set_uniform("src", &hdr_ro_ptr);
    bloom_extract_set.set_uniform("vol", &vol_ro_ptr);
    bloom_blur_h_set.set_uniform("u", &blur_h_u);
    bloom_blur_h_set.set_uniform("src", &bloom_half_ro_ptr);
    bloom_blur_v_set.set_uniform("u", &blur_v_u);
    bloom_blur_v_set.set_uniform("src", &bloom_qa_ro_ptr);
    tonemap_set.set_uniform("u", &composite_u);
    tonemap_set.set_uniform("hdr_buf", &hdr_ro_ptr);
    tonemap_set.set_uniform("bloom_buf", &bloom_qb_ro_ptr);
    tonemap_set.set_uniform("vol_buf", &vol_ro_ptr);
  }

  void bind_asset_descriptors(AssetRuntime& a) {
    a.reset_set.set_uniform("u", &a.u);
    a.reset_set.set_buffer("ctrl", &a.ctrl_ptr);

    a.cull_set.set_uniform("u", &a.u);
    a.cull_set.set_buffer("clusters_raw", &a.clusters_raw_ptr);
    a.cull_set.set_buffer("page_table", &a.page_table_ptr);
    a.cull_set.set_buffer("instances", &a.instances_ptr);
    a.cull_set.set_buffer("visible_list", &a.visible_list_ptr);
    a.cull_set.set_buffer("ctrl", &a.ctrl_ptr);
    a.cull_set.set_buffer("group_requests", &a.group_requests_ptr);
    a.cull_set.set_buffer("page_last_used", &a.page_last_used_ptr);
    a.cull_set.set_buffer("page_pool", &a.page_pool_ptr);
    a.cull_set.set_buffer("occ_candidates", &a.occ_ptr);
    a.cull_set.set_image("hiz_prev", &hiz_img_ptr);
    a.warmup_set.set_uniform("u", &a.u);
    a.warmup_set.set_buffer("clusters_raw", &a.clusters_raw_ptr);
    a.warmup_set.set_buffer("page_table", &a.page_table_ptr);
    a.warmup_set.set_buffer("instances", &a.instances_ptr);
    a.warmup_set.set_buffer("group_requests", &a.group_requests_ptr);
    a.warmup_set.set_buffer("page_last_used", &a.page_last_used_ptr);
    a.warmup_set.set_buffer("ctrl", &a.ctrl_ptr);
    a.warmup_set.set_image("hiz", &hiz_img_ptr);

    a.prep_set.set_uniform("u", &a.u);
    a.prep_set.set_buffer("ctrl", &a.ctrl_ptr);
    a.prep_set.set_buffer("tri_cull_args", &a.tri_cull_args_ptr);

    a.tricull_set.set_uniform("u", &a.u);
    a.tricull_set.set_buffer("visible_list", &a.visible_list_ptr);
    a.tricull_set.set_buffer("page_pool", &a.page_pool_ptr);
    a.tricull_set.set_buffer("inst_mvp_norm", &inst_mvp_norm_ptr);
    a.tricull_set.set_buffer("ctrl", &a.ctrl_ptr);
    a.tricull_set.set_buffer("surv_tris", &a.surv_tris_ptr);
    a.tricull_set.set_image("hiz_cur", &hiz_img_ptr);

    a.visfin_set.set_uniform("u", &a.u);
    a.visfin_set.set_buffer("ctrl", &a.ctrl_ptr);
    a.visfin_set.set_buffer("vis_args", &a.vis_args_ptr);

    a.p2_set.set_uniform("u", &a.u);
    a.p2_set.set_buffer("clusters_raw", &a.clusters_raw_ptr);
    a.p2_set.set_buffer("page_table", &a.page_table_ptr);
    a.p2_set.set_buffer("instances", &a.instances_ptr);
    a.p2_set.set_buffer("visible_list", &a.visible_list_ptr);
    a.p2_set.set_buffer("ctrl", &a.ctrl_ptr);
    a.p2_set.set_buffer("group_requests", &a.group_requests_ptr);
    a.p2_set.set_buffer("page_last_used", &a.page_last_used_ptr);
    a.p2_set.set_buffer("page_pool", &a.page_pool_ptr);
    a.p2_set.set_buffer("occ_candidates", &a.occ_ptr);
    a.p2_set.set_image("hiz_cur", &hiz_img_ptr);

    a.vis_set.set_uniform("surv_tris", &a.surv_tris_ptr);
    a.vis_set.set_uniform("u", &a.u);
    a.vis_set.set_uniform("visible_list", &a.visible_list_ro_ptr);
    a.vis_set.set_uniform("page_pool", &a.page_pool_ro_ptr);
    a.vis_set.set_uniform("inst_mvp_norm", &inst_mvp_norm_ro_ptr);

    a.resolve_set.set_uniform("u", &a.u);
    a.resolve_set.set_uniform("tile_list", &tile_list_ro_ptr);
    a.resolve_set.set_uniform("vis_buf", &vis_buf_ro_ptr);
    a.resolve_set.set_uniform("visible_list", &a.visible_list_ro_ptr);
    a.resolve_set.set_uniform("instances", &a.instances_ro_ptr);
    a.resolve_set.set_uniform("inst_mvp_norm", &inst_mvp_norm_ro_ptr);
    a.resolve_set.set_uniform("page_pool", &a.page_pool_ro_ptr);
    a.resolve_set.set_uniform("clusters_raw", &a.clusters_raw_ro_ptr);
    a.resolve_set.set_uniform("page_load_frames", &a.page_load_frames_ro_ptr);
    a.resolve_set.set_uniform("shadow_map", &shadow_map_ro_ptr);
    a.resolve_set.set_uniform("gtao_buf", &gtao_ro_ptr);
    a.resolve_set.set_uniform("diff_tex", &a.materials.diff);
    a.resolve_set.set_uniform("norarm_tex", &a.materials.norarm);

    a.shadow_reset_set.set_uniform("u", &a.u);
    a.shadow_reset_set.set_buffer("ctrl", &a.shadow_ctrl_ptr);
    a.shadow_cull_set.set_uniform("u", &a.u);
    a.shadow_cull_set.set_buffer("clusters_raw", &a.clusters_raw_ptr);
    a.shadow_cull_set.set_buffer("page_table", &a.page_table_ptr);
    a.shadow_cull_set.set_buffer("instances", &a.instances_ptr);
    a.shadow_cull_set.set_buffer("shadow_visible_list", &a.shadow_visible_list_ptr);
    a.shadow_cull_set.set_buffer("ctrl", &a.shadow_ctrl_ptr);
    a.shadow_cull_set.set_buffer("page_pool", &a.page_pool_ptr);
    a.shadow_prep_set.set_uniform("u", &a.u);
    a.shadow_prep_set.set_buffer("ctrl", &a.shadow_ctrl_ptr);
    a.shadow_prep_set.set_buffer("tri_cull_args", &a.shadow_tricull_args_ptr);
    a.shadow_tricull_set.set_uniform("u", &a.u);
    a.shadow_tricull_set.set_buffer("visible_list", &a.shadow_visible_list_ptr);
    a.shadow_tricull_set.set_buffer("page_pool", &a.page_pool_ptr);
    a.shadow_tricull_set.set_buffer("ctrl", &a.shadow_ctrl_ptr);
    a.shadow_tricull_set.set_buffer("surv_tris", &a.shadow_surv_tris_ptr);
    a.shadow_visfin_set.set_uniform("u", &a.u);
    a.shadow_visfin_set.set_buffer("ctrl", &a.shadow_ctrl_ptr);
    a.shadow_visfin_set.set_buffer("vis_args", &a.shadow_vis_args_ptr);
    a.shadow_vis_set.set_uniform("surv_tris", &a.shadow_surv_tris_ptr);
    a.shadow_vis_set.set_uniform("u", &a.u);
    a.shadow_vis_set.set_uniform("visible_list", &a.shadow_visible_list_ro_ptr);
    a.shadow_vis_set.set_uniform("page_pool", &a.page_pool_ro_ptr);
    a.shadow_vis_set.set_uniform("inst_mvp_norm", &shadow_inst_mvp_norm_ro_ptr);
  }

  void update_camera() {
    if (free_camera) {
      cam_pos = cam_eye;
      target = cam_target;
      cur_view = ::gl::lookAt(cam_pos, target, cam_up);
      cur_proj = ::gl::perspective(::gl::radians(fov_degrees), float(width) / float(height),
                                   cam_near, cam_far);
      view_proj = cur_proj * cur_view;
      extract_planes(view_proj, planes);
      proj_scale = 0.5f * float(height) / ::std::tan(::gl::radians(fov_degrees * 0.5f));
      inv_proj = invert_mat4(cur_proj);
      inv_view_proj = invert_mat4(view_proj);
      prev_view = hiz_valid ? hiz_view : cur_view;
      prev_proj = hiz_valid ? hiz_proj : cur_proj;
      return;
    }
    {
      float ce = ::std::cos(elevation), se = ::std::sin(elevation);
      cam_pos = vec3(target.x + distance * ce * ::std::sin(azimuth),
                     target.y + distance * se,
                     target.z + distance * ce * ::std::cos(azimuth));
    }
    float aspect = float(width) / float(height);
    float diag = ::std::max(scene_diagonal, 1.0f);
    near_plane = ::std::max(0.05f, distance - diag * 1.5f);
    float far = distance + diag * 4.0f + 10.0f;
    cur_view = ::gl::lookAt(cam_pos, target, vec3(0.0f, 1.0f, 0.0f));
    cur_proj = ::gl::perspective(::gl::radians(fov_degrees), aspect, near_plane, far);
    view_proj = cur_proj * cur_view;
    extract_planes(view_proj, planes);
    proj_scale = 0.5f * float(height) / ::std::tan(::gl::radians(fov_degrees * 0.5f));
    inv_proj = invert_mat4(cur_proj);
    inv_view_proj = invert_mat4(view_proj);
    prev_view = hiz_valid ? hiz_view : cur_view;
    prev_proj = hiz_valid ? hiz_proj : cur_proj;
  }

  void update_shadow_params() {
    vec3 sun = ::gl::normalize(sun_dir);
    vec3 center;
    float half_extent;
    float depth_span;
    if (shadow_focus_set) {
      center = shadow_focus_center;
      half_extent = shadow_focus_half_extent;
      depth_span = shadow_focus_depth_range;
    } else {
      vec3 bmin(1e30f, 1e30f, 1e30f);
      vec3 bmax(-1e30f, -1e30f, -1e30f);
      for (auto const& a : assets) {
        for (auto const& inst : a->instances) {
          vec3 c(inst.world_sphere.x, inst.world_sphere.y, inst.world_sphere.z);
          float r = ::std::max(inst.world_sphere.w, 0.0f);
          bmin = vec3(::std::min(bmin.x, c.x - r), ::std::min(bmin.y, c.y - r),
                      ::std::min(bmin.z, c.z - r));
          bmax = vec3(::std::max(bmax.x, c.x + r), ::std::max(bmax.y, c.y + r),
                      ::std::max(bmax.z, c.z + r));
        }
      }
      if (bmin.x > bmax.x)
        bmin = vec3(-1.0f, -1.0f, -1.0f), bmax = vec3(1.0f, 1.0f, 1.0f);
      center = vec3((bmin.x + bmax.x) * 0.5f, (bmin.y + bmax.y) * 0.5f,
                    (bmin.z + bmax.z) * 0.5f);
      vec3 r_ax = ::gl::normalize(::gl::cross(vec3(0.0f, 1.0f, 0.0f), sun));
      vec3 u_ax = ::gl::cross(sun, r_ax);
      float min_r = 1e30f, max_r = -1e30f, min_u = 1e30f, max_u = -1e30f;
      float min_l = 1e30f, max_l = -1e30f;
      for (int i = 0; i < 8; ++i) {
        vec3 corner((i & 1) ? bmax.x : bmin.x, (i & 2) ? bmax.y : bmin.y,
                    (i & 4) ? bmax.z : bmin.z);
        vec3 d(corner.x - center.x, corner.y - center.y, corner.z - center.z);
        float lr = ::gl::dot(d, r_ax), lu = ::gl::dot(d, u_ax), ll = ::gl::dot(d, sun);
        min_r = ::std::min(min_r, lr);
        max_r = ::std::max(max_r, lr);
        min_u = ::std::min(min_u, lu);
        max_u = ::std::max(max_u, lu);
        min_l = ::std::min(min_l, ll);
        max_l = ::std::max(max_l, ll);
      }
    }
    vec3 r_ax = ::gl::normalize(::gl::cross(vec3(0.0f, 1.0f, 0.0f), sun));
    vec3 u_ax = ::gl::cross(sun, r_ax);
    float cut = 2.0f * half_extent / float(kShadowMapSize);
    float cx_ls = ::gl::dot(center, r_ax);
    float cy_ls = ::gl::dot(center, u_ax);
    float cz_ls = ::gl::dot(center, sun);
    float cx_snap = ::std::floor(cx_ls / cut) * cut;
    float cy_snap = ::std::floor(cy_ls / cut) * cut;
    vec3 snapped(r_ax.x * cx_snap + u_ax.x * cy_snap + sun.x * cz_ls,
                 r_ax.y * cx_snap + u_ax.y * cy_snap + sun.y * cz_ls,
                 r_ax.z * cx_snap + u_ax.z * cy_snap + sun.z * cz_ls);
    shadow_proj_scale = float(kShadowMapSize) / (2.0f * half_extent);
    vec3 eye(snapped.x + sun.x * depth_span * 0.5f, snapped.y + sun.y * depth_span * 0.5f,
             snapped.z + sun.z * depth_span * 0.5f);
    float inv_h = 1.0f / half_extent;
    float inv_d = 1.0f / depth_span;
    mat4 vp(0.0f);
    vp[0][0] = inv_h * r_ax.x;
    vp[1][0] = inv_h * r_ax.y;
    vp[2][0] = inv_h * r_ax.z;
    vp[3][0] = -inv_h * ::gl::dot(r_ax, snapped);
    vp[0][1] = inv_h * u_ax.x;
    vp[1][1] = inv_h * u_ax.y;
    vp[2][1] = inv_h * u_ax.z;
    vp[3][1] = -inv_h * ::gl::dot(u_ax, snapped);
    vp[0][2] = -2.0f * inv_d * sun.x;
    vp[1][2] = -2.0f * inv_d * sun.y;
    vp[2][2] = -2.0f * inv_d * sun.z;
    vp[3][2] = 2.0f * inv_d * ::gl::dot(sun, eye) - 1.0f;
    vp[3][3] = 1.0f;
    shadow_vp = vp;
    extract_planes(vp, shadow_planes);
  }

  void update_shadow_stop_lods() {
    bool changed = false;
    for (auto& a : assets) {
      int max_bypassed = -1;
      for (int l = 31; l >= 0; --l) {
        if (a->pool.dag.bypass_count_by_lod[l] > 0) {
          max_bypassed = l;
          break;
        }
      }
      unsigned max_lod = a->asset.header.max_lod_level;
      unsigned stop = 0;
      if (max_bypassed >= 0 && unsigned(max_bypassed) < max_lod &&
          unsigned(max_bypassed + 1) < 32u)
        stop = unsigned(max_bypassed + 1);
      if (stop != a->shadow_stop_lod) {
        a->shadow_stop_lod = stop;
        changed = true;
      }
    }
    if (changed)
      shadow_pending = true;
  }

  void update_instance_matrices() {
    std::size_t need = 0;
    for (auto const& a : assets)
      need += a->instances.size();
    if (need > inst_mvp_norm.size())
      inst_mvp_norm.resize(need, vm_mat4{1.0f});
    if (need > shadow_inst_mvp_norm.size())
      shadow_inst_mvp_norm.resize(need, vm_mat4{1.0f});
    refresh_shared_pointers();
    bool const shadow_now = shadow_inst_dirty;
    unsigned offset = 0;
    for (auto& a : assets) {
      a->global_inst_offset = offset;
      mat4 grid_local = grid_to_local_matrix(a->aabb_min, a->aabb_extent, a->inv_pos_max);
      for (std::size_t l = 0; l < a->instances.size(); ++l) {
        std::size_t g = offset + l;
        mat4 world_local = a->instances[l].model * grid_local;
        inst_mvp_norm[g] = view_proj * world_local;
        if (shadow_now)
          shadow_inst_mvp_norm[g] = shadow_vp * world_local;
      }
      offset += unsigned(a->instances.size());
    }
    shadow_inst_dirty = false;
  }

  void fill_uniforms(unsigned base_flags) {
    vec3 sun = ::gl::normalize(sun_dir);
    float floor_y = floor_y_set ? floor_y_override : 0.0f;
    if (!floor_y_set) {
      bool any_inst = false;
      for (auto const& a : assets)
        for (auto const& inst : a->instances)
          for (int c = 0; c < 8; ++c) {
            vec3 corner(a->aabb_min.x + ((c & 1) ? a->aabb_extent.x : 0.0f),
                        a->aabb_min.y + ((c & 2) ? a->aabb_extent.y : 0.0f),
                        a->aabb_min.z + ((c & 4) ? a->aabb_extent.z : 0.0f));
            vec4 wp = inst.model * vec4(corner.x, corner.y, corner.z, 1.0f);
            floor_y = any_inst ? ::std::min(floor_y, wp.y) : wp.y;
            any_inst = true;
          }
    }
    float ao_radius = ::std::clamp(scene_diagonal * 0.15f, 0.5f, 6.0f);
    for (auto& a : assets) {
      vm_scene_uniforms& u = a->u;
      u.view_proj = view_proj;
      u.prev_view = prev_view;
      u.prev_proj = prev_proj;
      u.cur_view = cur_view;
      u.cur_proj = cur_proj;
      for (int i = 0; i < 6; ++i)
        u.frustum[i] = planes[i];
      u.cam_pos = cam_pos;
      u.cull_cam_pos = cam_pos;
      u.proj_scale = proj_scale;
      u.error_threshold = lod_threshold;
      u.frame_index = frame_index;
      u.vis_mode = unsigned(mode);
      u.hiz_w0 = hiz_w;
      u.hiz_h0 = hiz_h;
      u.max_mip = unsigned(hiz_levels > 0 ? hiz_levels - 1 : 0);
      u.use_hiz = use_hiz_enabled ? 1u : 0u;
      u.near_plane = near_plane;
      u.viewport_w = float(width);
      u.viewport_h = float(height);
      u.mat_tint = vec3(1.0f);
      u.triplanar_scale = a->materials.tri_scale;
      u.sun_dir = sun;
      u.tile_stride = tile_stride();

      u.aabb_min = a->aabb_min;
      u.aabb_extent = a->aabb_extent;
      u.inv_pos_max = a->inv_pos_max;
      u.page_stride_words = a->pool.page_stride_words;
      u.total_clusters = a->asset.header.total_clusters;
      u.group_bits_word_offset = a->pool.group_bits_word_offset;
      u.instance_count = a->instance_count;
      u.has_uvs = a->has_uvs();
      u.pos15 = a->pos15();
      u.group_index = a->group_index;
      u.global_inst_offset = a->global_inst_offset;
      u.max_visible = a->max_visible;
      u.max_surv_tris = kMaxSurvTris;

      u.shadow_view_proj = shadow_vp;
      u.inv_proj = inv_proj;
      u.inv_view_proj = inv_view_proj;
      for (int i = 0; i < 6; ++i)
        u.shadow_planes[i] = shadow_planes[i];
      u.light_info = vec4(inv_shadow_size, 0.00055f, ao_radius, 1.38f);
      u.scene_info = vec4(0.0f, floor_y, vol_strength * vol_attenuation, vol_max_ray_dist);
      u.fog_start = fog_start;
      u.beam_color = beam_color;
      u.shadow_map_w = kShadowMapSize;
      u.shadow_map_h = kShadowMapSize;
      u.shadow_stop_lod = a->shadow_stop_lod;
      u.shadow_proj_scale = shadow_proj_scale;
      u.shadow_error_threshold = 5.0f;
      u.ao_half_w = half_w;
      u.ao_half_h = half_h;

      unsigned flags = base_flags;
      if (a->pool.has_bypass_groups())
        flags |= 256u;
      u.flags = flags;
    }

    floor_u.view_proj = view_proj;
    floor_u.inv_view_proj = inv_view_proj;
    floor_u.shadow_view_proj = shadow_vp;
    floor_u.cam_pos = cam_pos;
    floor_u.floor_center = vec3(target.x, 0.0f, target.z);
    floor_u.floor_radius = ::std::max(scene_radius * 2.5f, 320.0f);
    floor_u.floor_y = floor_y;
    floor_u.sun_dir = sun;
    floor_u.inv_shadow_size = inv_shadow_size;
    floor_u.screen_info = vec4(float(width), float(height), float(half_w), float(half_h));
    floor_u.shadow_w = kShadowMapSize;
    floor_u.shadow_h = kShadowMapSize;
    floor_u.fog_start = fog_start;

    extract_u.vol_strength = 1.0f;
    extract_u.src_w = unsigned(width);
    extract_u.src_h = unsigned(height);
    extract_u.target_w = half_w;
    extract_u.target_h = half_h;

    blur_h_u.dir_x = 1.0f;
    blur_h_u.dir_y = 0.0f;
    blur_h_u.src_w = half_w;
    blur_h_u.src_h = half_h;
    blur_h_u.target_w = qtr_w;
    blur_h_u.target_h = qtr_h;

    blur_v_u.dir_x = 0.0f;
    blur_v_u.dir_y = 1.0f;
    blur_v_u.src_w = qtr_w;
    blur_v_u.src_h = qtr_h;
    blur_v_u.target_w = qtr_w;
    blur_v_u.target_h = qtr_h;

    composite_u.width = float(width);
    composite_u.height = float(height);
    composite_u.exposure = 0.94f;
    composite_u.bloom_intensity = 0.16f;
    composite_u.vol_strength = 1.0f;
    composite_u.inv_vol_w = 1.0f / float(half_w);
    composite_u.inv_vol_h = 1.0f / float(half_h);
    composite_u.bloom_w = qtr_w;
    composite_u.bloom_h = qtr_h;
    composite_u.vol_w = half_w;
    composite_u.vol_h = half_h;
  }

  void build_hiz() {
    unsigned w = hiz_w, h = hiz_h;
    commands.bind_pipeline(*hiz_base_pipe);
    commands.bind_descriptor_set(hiz_base_set);
    commands.dispatch((w + 7u) >> 3u, (h + 7u) >> 3u, 1u);
    for (std::size_t l = 0; l + 1 < hiz_levels; ++l) {
      unsigned dw = unsigned(::gl::image_level_width(w, l + 1));
      unsigned dh = unsigned(::gl::image_level_height(h, l + 1));
      commands.bind_pipeline(*hiz_reduce_pipe);
      commands.bind_descriptor_set(hiz_reduce_set);
      commands.push_constants("source_level", unsigned(l));
      commands.dispatch((dw + 7u) >> 3u, (dh + 7u) >> 3u, 1u);
    }
  }

  void render(unsigned char (*bgra)[4], float dt) {
    auto const t_begin = ::std::chrono::high_resolution_clock::now();
    (void)dt;
    ++frame_index;

    update_camera();

    unsigned req_pages = 0, inst_pages = 0, ev_pages = 0, rej_pages = 0;
    unsigned ref_missing = 0;
    for (auto& a : assets) {
      if (camera_moved)
        a->pool.notify_camera_or_lod_changed(frame_index, false);
      a->pool.update_feedback_frame(frame_index);
    }
    unsigned ev_before = 0;
    for (auto& a : assets)
      ev_before += a->pool.total_evictions;
    if (reference_enabled) {
      for (auto& a : assets) {
        std::vector<std::vector<std::uint8_t>> payloads;
        std::vector<vm_install_item> items;
        std::vector<unsigned> ref_prot;
        for (unsigned p : a->reference_pages) {
          if (a->pool.is_resident(p)) {
            ref_prot.push_back(p);
            continue;
          }
          ++req_pages;
          try {
            payloads.push_back(decode_vmz8_page(a->asset, p));
          } catch (std::exception const&) {
            ++rej_pages;
            continue;
          }
          items.push_back(vm_install_item{p, payloads.back(), 0x0FFFFFFFu});
        }
        vm_batch_stats const bs = a->pool.install_pages_batch(
            items, frame_index, std::span<unsigned const>(ref_prot));
        inst_pages += bs.installed;
        rej_pages += bs.rejected;
        for (unsigned p : a->reference_pages)
          if (!a->pool.is_resident(p))
            ++ref_missing;
      }
    } else {
      std::vector<VgmAsset const*> asset_ptrs;
      asset_ptrs.reserve(assets.size());
      for (auto const& a : assets)
        asset_ptrs.push_back(&a->asset);
      vm_stream_stats const g = vm_stream_step_async(
          std::span<vm_page_pool*>(pool_ptrs),
          std::span<VgmAsset const* const>(asset_ptrs),
          frame_index, page_budget);
      req_pages += g.requested_pages;
      inst_pages += g.installed;
      rej_pages += g.rejected;
    }
    unsigned ev_after = 0;
    for (auto& a : assets)
      ev_after += a->pool.total_evictions;
    ev_pages = ev_after - ev_before;
    if (inst_pages || ev_pages) {
      hiz_valid = false;
      shadow_pending = true;
    }
    bool const cam_moved = camera_moved;
    camera_moved = false;

    if (shadow_enabled)
      update_shadow_stop_lods();
    if (shadow_vp_dirty) {
      update_shadow_params();
      shadow_vp_dirty = false;
    }
    update_instance_matrices();

    bool const shadow_chain = mode == 0 && !assets.empty() &&
        shadow_enabled && (!shadow_valid ||
         (shadow_pending && (!cam_moved || frame_index >= shadow_frame + 6u)));

    bool const prev_hiz_ready = use_hiz_enabled && hiz_valid;
    unsigned base_flags = 128u;
    if (culling & 1u) base_flags |= 1u;
    if (culling & 2u) base_flags |= 2u;
    if (reference_enabled) base_flags |= 4u;
    if (use_hiz_enabled) base_flags |= 16u;
    if (prev_hiz_ready) base_flags |= 32u;
    fill_uniforms(base_flags);

    for (auto& a : assets)
      bind_asset_descriptors(*a);
    if (!assets.empty())
      bind_shared_descriptors();

    for (std::size_t i = 0; i < assets.size(); ++i) {
      tile_args[i] = ::gl::MeshTasksIndirect{};
      assets[i]->tile_args_rec_ptr = &tile_args[i];
    }

    std::uint32_t* pixels = reinterpret_cast<std::uint32_t*>(bgra);
    std::fill(pixels, pixels + std::size_t(width) * height, std::uint32_t(0xFF201810));

    auto const t_cpu_start = ::std::chrono::high_resolution_clock::now();

    commands.reset();
    if (!assets.empty()) {
      commands.bind_pipeline(*reset_pipe);
      for (auto& a : assets) {
        commands.bind_descriptor_set(a->reset_set);
        commands.dispatch(1u, 1u, 1u);
      }
      commands.bind_pipeline(*cull_pipe);
      for (auto& a : assets) {
        if (!a->instance_count)
          continue;
        commands.bind_descriptor_set(a->cull_set);
        unsigned cx = (a->u.total_clusters + 63u) >> 6u;
        commands.dispatch(cx, a->instance_count, 1u);
      }
      commands.bind_pipeline(*prep_pipe);
      commands.push_constants("tri_phase", 0u);
      for (auto& a : assets) {
        commands.bind_descriptor_set(a->prep_set);
        commands.dispatch(1u, 1u, 1u);
      }
      commands.bind_pipeline(*tricull_pipe);
      for (auto& a : assets) {
        commands.bind_descriptor_set(a->tricull_set);
        commands.dispatch_indirect(a->tri_cull_args_ptr);
      }
      commands.bind_pipeline(*visfin_pipe);
      for (auto& a : assets) {
        commands.bind_descriptor_set(a->visfin_set);
        commands.dispatch(1u, 1u, 1u);
      }

      if (shadow_chain) {
        commands.bind_pipeline(*reset_pipe);
        for (auto& a : assets) {
          commands.bind_descriptor_set(a->shadow_reset_set);
          commands.dispatch(1u, 1u, 1u);
        }
        commands.bind_pipeline(*shadow_cull_pipe);
        for (auto& a : assets) {
          if (!a->instance_count)
            continue;
          commands.bind_descriptor_set(a->shadow_cull_set);
          unsigned cx = (a->u.total_clusters + 63u) >> 6u;
          commands.dispatch(cx, a->instance_count, 1u);
        }
        commands.bind_pipeline(*prep_pipe);
        commands.push_constants("tri_phase", 0u);
        for (auto& a : assets) {
          commands.bind_descriptor_set(a->shadow_prep_set);
          commands.dispatch(1u, 1u, 1u);
        }
        commands.bind_pipeline(*shadow_tricull_pipe);
        for (auto& a : assets) {
          commands.bind_descriptor_set(a->shadow_tricull_set);
          commands.dispatch_indirect(a->shadow_tricull_args_ptr);
        }
        commands.bind_pipeline(*visfin_pipe);
        for (auto& a : assets) {
          commands.bind_descriptor_set(a->shadow_visfin_set);
          commands.dispatch(1u, 1u, 1u);
        }
        commands.begin_rendering(::gl::ImageView{},
                                 ::gl::DepthView{std::size_t(kShadowMapSize),
                                                 std::size_t(kShadowMapSize),
                                                 shadow_depth.data()},
                                 ::gl::LoadOp::Load, ::gl::LoadOp::Clear);
        commands.bind_pipeline(*shadow_vis_pipe);
        for (auto& a : assets) {
          commands.bind_descriptor_set(a->shadow_vis_set);
          commands.draw_indirect(a->shadow_vis_args_ptr, 1);
        }
        commands.end_rendering();
      }

      ::gl::ImageView vis_view =
          ::gl::ImageView::r32uint(std::size_t(width), std::size_t(height), vis_buf.data());
      ::gl::DepthView depth_view{std::size_t(width), std::size_t(height),
                                 depth.data()};
      commands.begin_rendering(vis_view, depth_view, ::gl::LoadOp::Clear,
                               ::gl::LoadOp::Clear, ::gl::ClearValue::r32uint(0u));
      commands.bind_pipeline(*vis_pipe);
      for (auto& a : assets) {
        commands.bind_descriptor_set(a->vis_set);
        commands.draw_indirect(a->vis_args_ptr, 1);
      }
      commands.end_rendering();

      if (mode == 0) {
        commands.bind_pipeline(*floor_prez_pipe);
        commands.bind_descriptor_set(floor_prez_set);
        commands.dispatch((unsigned(width) + 7u) >> 3u, (unsigned(height) + 7u) >> 3u, 1u);
      }

      build_hiz();

      commands.bind_pipeline(*p2_pipe);
      for (auto& a : assets) {
        if (!a->instance_count)
          continue;
        commands.bind_descriptor_set(a->p2_set);
        unsigned px = (a->u.max_visible + 63u) >> 6u;
        commands.dispatch(px, 1u, 1u);
      }
      commands.bind_pipeline(*prep_pipe);
      commands.push_constants("tri_phase", 1u);
      for (auto& a : assets) {
        commands.bind_descriptor_set(a->prep_set);
        commands.dispatch(1u, 1u, 1u);
      }
      commands.bind_pipeline(*tricull_pipe);
      for (auto& a : assets) {
        commands.bind_descriptor_set(a->tricull_set);
        commands.dispatch_indirect(a->tri_cull_args_ptr);
      }
      commands.bind_pipeline(*visfin_pipe);
      for (auto& a : assets) {
        commands.bind_descriptor_set(a->visfin_set);
        commands.dispatch(1u, 1u, 1u);
      }

      commands.begin_rendering(vis_view, depth_view, ::gl::LoadOp::Load,
                               ::gl::LoadOp::Load);
      commands.bind_pipeline(*vis_pipe);
      for (auto& a : assets) {
        commands.bind_descriptor_set(a->vis_set);
        commands.draw_indirect(a->vis_args_ptr, 1);
      }
      commands.end_rendering();

      build_hiz();

      if (use_hiz_enabled && !prev_hiz_ready && !reference_enabled) {
        commands.bind_pipeline(*warmup_pipe);
        for (auto& a : assets) {
          if (!a->instance_count)
            continue;
          commands.bind_descriptor_set(a->warmup_set);
          commands.dispatch((a->u.total_clusters + 63u) >> 6u, a->instance_count, 1u);
        }
      }

      if (mode == 0) {
        commands.bind_pipeline(*gtao_compute_pipe);
        commands.bind_descriptor_set(gtao_set);
        commands.dispatch((half_w + 7u) >> 3u, (half_h + 7u) >> 3u, 1u);
        commands.bind_pipeline(*gtao_blur_pipe);
        commands.bind_descriptor_set(gtao_blur_h_set);
        commands.push_constants("dir", 0u);
        commands.dispatch((half_w + 7u) >> 3u, (half_h + 7u) >> 3u, 1u);
        commands.bind_descriptor_set(gtao_blur_v_set);
        commands.push_constants("dir", 1u);
        commands.dispatch((half_w + 7u) >> 3u, (half_h + 7u) >> 3u, 1u);
      }

      commands.bind_pipeline(*classify_pipe);
      commands.bind_descriptor_set(classify_set);
      unsigned w = unsigned(width), h = unsigned(height);
      commands.dispatch((w + 7u) >> 3u, (h + 7u) >> 3u, 1u);

      if (mode == 0) {
        ::gl::ClearValue hdr_clear;
        hdr_clear.color[0] = 0.02f;
        hdr_clear.color[1] = 0.02f;
        hdr_clear.color[2] = 0.03f;
        hdr_clear.color[3] = 1.0f;
        commands.begin_rendering(
            ::gl::ImageView::rgba32(std::size_t(width), std::size_t(height),
                                    reinterpret_cast<float (*)[4]>(hdr_buf.data())),
            depth_view, ::gl::LoadOp::Clear, ::gl::LoadOp::Load, hdr_clear);
        commands.bind_pipeline(*resolve_pipe);
        for (auto& a : assets) {
          commands.bind_descriptor_set(a->resolve_set);
          commands.draw_indirect(a->tile_args_rec_ptr, 1);
        }
        commands.end_rendering();

        commands.bind_pipeline(*bg_fill_pipe);
        commands.bind_descriptor_set(bg_fill_set);
        commands.dispatch((unsigned(width) + 7u) >> 3u, (unsigned(height) + 7u) >> 3u, 1u);

        commands.bind_pipeline(*vol_pipe);
        commands.bind_descriptor_set(vol_set);
        commands.dispatch((half_w + 7u) >> 3u, (half_h + 7u) >> 3u, 1u);

        commands.begin_rendering(
            ::gl::ImageView::rgba32(std::size_t(half_w), std::size_t(half_h),
                                    reinterpret_cast<float (*)[4]>(bloom_half.data())),
            ::gl::DepthView{}, ::gl::LoadOp::Clear, ::gl::LoadOp::Load);
        commands.bind_pipeline(*bloom_extract_pipe);
        commands.bind_descriptor_set(bloom_extract_set);
        commands.draw_fullscreen();
        commands.end_rendering();

        commands.begin_rendering(
            ::gl::ImageView::rgba32(std::size_t(qtr_w), std::size_t(qtr_h),
                                    reinterpret_cast<float (*)[4]>(bloom_qa.data())),
            ::gl::DepthView{}, ::gl::LoadOp::Clear, ::gl::LoadOp::Load);
        commands.bind_pipeline(*bloom_blur_pipe);
        commands.bind_descriptor_set(bloom_blur_h_set);
        commands.draw_fullscreen();
        commands.end_rendering();

        commands.begin_rendering(
            ::gl::ImageView::rgba32(std::size_t(qtr_w), std::size_t(qtr_h),
                                    reinterpret_cast<float (*)[4]>(bloom_qb.data())),
            ::gl::DepthView{}, ::gl::LoadOp::Clear, ::gl::LoadOp::Load);
        commands.bind_pipeline(*bloom_blur_pipe);
        commands.bind_descriptor_set(bloom_blur_v_set);
        commands.draw_fullscreen();
        commands.end_rendering();

        commands.begin_rendering(
            ::gl::ImageView::bgra8(std::size_t(width), std::size_t(height), bgra),
            ::gl::DepthView{}, ::gl::LoadOp::Clear, ::gl::LoadOp::Load);
        commands.bind_pipeline(*tonemap_pipe);
        commands.bind_descriptor_set(tonemap_set);
        commands.draw_fullscreen();
        commands.end_rendering();
      } else {
        commands.begin_rendering(
            ::gl::ImageView::bgra8(std::size_t(width), std::size_t(height), bgra),
            ::gl::DepthView{}, ::gl::LoadOp::Load, ::gl::LoadOp::Load);
        commands.bind_pipeline(*resolve_pipe);
        for (auto& a : assets) {
          commands.bind_descriptor_set(a->resolve_set);
          commands.draw_indirect(a->tile_args_rec_ptr, 1);
        }
        commands.end_rendering();
      }
    }

    auto const t_submit_start = ::std::chrono::high_resolution_clock::now();
    queue.submit(commands);
    auto const t_submit_end = ::std::chrono::high_resolution_clock::now();
    if (use_hiz_enabled && !assets.empty()) {
      hiz_valid = true;
      hiz_view = cur_view;
      hiz_proj = cur_proj;
    }
    if (shadow_chain) {
      shadow_valid = true;
      shadow_frame = frame_index;
      shadow_pending = false;
    }

    Stats s;
    s.visible_clusters = 0;
    s.visible_triangles = 0;
    s.frustum_culled = 0;
    s.backface_culled = 0;
    s.fallback_clusters = 0;
    s.requested_groups = 0;
    s.occluded_culled = 0;
    s.phase2_visible = 0;
    s.overflow_triangles = 0;
    s.resident_pages = 0;
    s.max_slots = 0;
    s.active_bypass_groups = 0;
    for (auto& a : assets) {
      s.visible_clusters += a->ctrl.visible_clusters;
      s.visible_triangles += a->ctrl.visible_triangles;
      s.frustum_culled += a->ctrl.frustum_culled;
      s.backface_culled += a->ctrl.backface_culled;
      s.fallback_clusters += a->ctrl.fallback_clusters;
      s.requested_groups += a->ctrl.requested_groups;
      s.occluded_culled += a->ctrl.occluded_culled;
      s.phase2_visible += a->ctrl.phase2_rescued;
      s.overflow_triangles += a->ctrl.overflow_tris;
      s.surviving_triangles += a->ctrl.surv_total;
      vm_pool_summary sum = a->pool.get_summary();
      s.resident_pages += sum.resident_pages;
      s.max_slots += sum.max_slots;
      s.active_bypass_groups += sum.active_bypass_groups;
    }
    s.requested_pages = req_pages;
    s.installed_pages = inst_pages;
    s.evicted_pages = ev_pages;
    s.rejected_pages = rej_pages;
    s.reference_missing_pages = ref_missing;
    if (shared_blocks) {
      s.pool_used_bytes = shared_blocks->used_blocks * vm_shared_blocks::kBlockBytes;
      s.pool_capacity_bytes =
          shared_blocks->capacity_blocks * vm_shared_blocks::kBlockBytes;
    }

    auto const t_end = ::std::chrono::high_resolution_clock::now();
    s.total_ms =
        ::std::chrono::duration<double, ::std::milli>(t_end - t_begin).count();
    s.record_ms = ::std::chrono::duration<double, ::std::milli>(t_submit_start - t_cpu_start)
                      .count();
    s.submit_ms = ::std::chrono::duration<double, ::std::milli>(t_submit_end - t_submit_start)
                      .count();
    stats = s;
  }
};

Renderer::Renderer(int width, int height) {
  if (width <= 0 || height <= 0)
    throw std::runtime_error("virtual_mesh: renderer width and height must be positive");
  impl_ = ::std::make_unique<Impl>(width, height);
}

Renderer::~Renderer() = default;

unsigned reference_slot_need(AssetRuntime const& runtime) {
  unsigned const roots =
      ::std::min<unsigned>(runtime.asset.header.root_page_count,
                           runtime.pool.total_pages);
  unsigned need = roots;
  for (unsigned p : runtime.reference_pages)
    if (p >= roots)
      ++need;
  return need;
}

unsigned root_blocks_of(VgmAsset const& a) {
  unsigned const roots =
      ::std::min<unsigned>(a.header.root_page_count, unsigned(a.header.total_pages));
  unsigned b = 0;
  for (unsigned r = 0; r < roots; ++r)
    b += (a.pages[r].decoded_byte_size + vm_shared_blocks::kBlockBytes - 1u) /
         vm_shared_blocks::kBlockBytes;
  return b;
}

unsigned reference_extra_blocks(AssetRuntime const& r) {
  unsigned const roots =
      ::std::min<unsigned>(r.asset.header.root_page_count, r.pool.total_pages);
  unsigned b = 0;
  for (unsigned p : r.reference_pages)
    if (p >= roots)
      b += (r.asset.pages[p].decoded_byte_size + vm_shared_blocks::kBlockBytes - 1u) /
           vm_shared_blocks::kBlockBytes;
  return b;
}

std::vector<unsigned> lod0_pages_of(VgmAsset const& a) {
  std::vector<unsigned> out;
  std::vector<unsigned char> mark(a.header.total_pages, 0);
  for (VgmClusterMeta const& m : a.clusters) {
    if (m.lod_level != 0u)
      continue;
    unsigned const p = m.page_id;
    if (p < a.header.total_pages && !mark[p]) {
      mark[p] = 1;
      out.push_back(p);
    }
  }
  return out;
}

unsigned
Renderer::asset(std::string const& path) {
  if (impl_->assets.size() >= kMaxAssets)
    throw std::runtime_error("virtual_mesh: asset limit reached");
  VgmAsset loaded = load_vgm_asset(path);
  unsigned const slot_cap = impl_->pool_pages_hint;
  vm_shared_blocks* shared_ptr = impl_->shared_blocks.get();
  if (impl_->pool_budget_set && !shared_ptr) {
    unsigned const capacity =
        unsigned(impl_->pool_budget_bytes / vm_shared_blocks::kBlockBytes);
    impl_->shared_blocks = ::std::make_unique<vm_shared_blocks>(capacity);
    shared_ptr = impl_->shared_blocks.get();
  }
  unsigned const new_roots =
      ::std::min<unsigned>(loaded.header.root_page_count,
                           unsigned(loaded.header.total_pages));
  std::vector<unsigned> const new_ref = lod0_pages_of(loaded);
  if (impl_->reference_enabled) {
    unsigned ref_need_new = new_roots;
    for (unsigned p : new_ref)
      if (p >= new_roots)
        ++ref_need_new;
    unsigned const max_slots_new =
        ::std::min<unsigned>(loaded.header.total_pages,
                             ::std::max(slot_cap, new_roots));
    if (ref_need_new > max_slots_new)
      throw std::runtime_error("virtual_mesh: reference mode needs " +
                               ::std::to_string(ref_need_new) +
                               " pool slots but the pool holds " +
                               ::std::to_string(max_slots_new));
  }
  if (shared_ptr) {
    unsigned root_need = root_blocks_of(loaded);
    for (auto const& ar : impl_->assets)
      root_need += root_blocks_of(ar->asset);
    if (root_need > shared_ptr->capacity_blocks)
      throw std::runtime_error("virtual_mesh: shared pool budget " +
                               ::std::to_string(impl_->pool_budget_bytes) +
                               " bytes needs " + ::std::to_string(root_need) +
                               " blocks for root pages but the pool holds " +
                               ::std::to_string(shared_ptr->capacity_blocks) + " blocks");
    if (impl_->reference_enabled) {
      unsigned ref_blocks = root_need;
      for (auto const& ar : impl_->assets)
        ref_blocks += reference_extra_blocks(*ar);
      for (unsigned p : new_ref)
        if (p >= new_roots)
          ref_blocks += (loaded.pages[p].decoded_byte_size +
                             vm_shared_blocks::kBlockBytes - 1u) /
                        vm_shared_blocks::kBlockBytes;
      if (ref_blocks > shared_ptr->capacity_blocks)
        throw std::runtime_error("virtual_mesh: reference mode needs " +
                                 ::std::to_string(ref_blocks) +
                                 " shared blocks but the pool holds " +
                                 ::std::to_string(shared_ptr->capacity_blocks));
    }
  }
  auto runtime = ::std::make_unique<AssetRuntime>(::std::move(loaded), slot_cap, shared_ptr);
  runtime->group_index = unsigned(impl_->assets.size());
  runtime->resize_buffers(0);
  if (impl_->assets.empty()) {
    vec3 center(runtime->aabb_min.x + runtime->aabb_extent.x * 0.5f,
                runtime->aabb_min.y + runtime->aabb_extent.y * 0.5f,
                runtime->aabb_min.z + runtime->aabb_extent.z * 0.5f);
    impl_->target = center;
    impl_->scene_diagonal = ::gl::length(runtime->aabb_extent);
    impl_->distance = ::std::max(2.0f, impl_->scene_diagonal * 1.6f);
  }
  impl_->hiz_valid = false;
  impl_->shadow_valid = false;
  impl_->shadow_vp_dirty = true;
  impl_->shadow_inst_dirty = true;
  impl_->assets.push_back(::std::move(runtime));
  impl_->pool_ptrs.push_back(&impl_->assets.back()->pool);
  if (shared_ptr)
    impl_->assets.back()->pool.shared_evict_hook = [this](unsigned need, unsigned prio) {
      vm_shared_blocks* sh = impl_->shared_blocks.get();
      std::span<vm_page_pool*> pp{impl_->pool_ptrs.begin(), impl_->pool_ptrs.end()};
      if (sh->free_blocks() < need &&
          !vm_shared_evict_for_blocks(pp, impl_->frame_index, need, prio))
        return false;
      if (sh->free_blocks() < need)
        return false;
      vm_shared_compact(pp, sh, need);
      return sh->free_blocks() >= need;
    };
  return unsigned(impl_->assets.size() - 1u);
}

unsigned
Renderer::instance(unsigned asset_index, float const* model, Material const& material) {
  if (asset_index >= impl_->assets.size())
    throw std::runtime_error("virtual_mesh: asset index out of range");
  if (!model)
    throw std::runtime_error("virtual_mesh: instance model is null");
  for (int i = 0; i < 16; ++i) {
    unsigned const bits = ::std::bit_cast<unsigned>(model[i]);
    if ((bits & 0x7F800000u) == 0x7F800000u)
      throw std::runtime_error("virtual_mesh: instance model has non-finite values");
  }
  unsigned total_instances = 0;
  for (auto const& ar : impl_->assets)
    total_instances += unsigned(ar->instances.size());
  if (total_instances >= 16384u)
    throw std::runtime_error("virtual_mesh: total instance limit 16384 reached");
  AssetRuntime& a = *impl_->assets[asset_index];
  if (a.instances.size() >= 4096u)
    throw std::runtime_error("virtual_mesh: per-asset instance limit 4096 reached");
  impl_->hiz_valid = false;
  impl_->shadow_valid = false;
  impl_->shadow_vp_dirty = true;
  impl_->shadow_inst_dirty = true;
  unsigned inst_idx = a.add_instance(model, material);
  vm_mesh_instance const& inst = a.instances[inst_idx];
  vec3 c(inst.world_sphere.x, inst.world_sphere.y, inst.world_sphere.z);
  float r = ::std::max(inst.world_sphere.w, 0.0f);
  impl_->scene_radius = ::std::max(impl_->scene_radius, ::gl::length(c) + r);
  return inst_idx;
}

void
Renderer::set_material_textures(unsigned asset_index, std::string const& diffuse,
                                std::string const& normal, std::string const& arm,
                                float tri_scale) {
  if (asset_index >= impl_->assets.size())
    throw std::runtime_error("virtual_mesh: asset index out of range");
  unsigned const ts_bits = ::std::bit_cast<unsigned>(tri_scale);
  if ((ts_bits & 0x7F800000u) == 0x7F800000u || tri_scale <= 0.0f)
    throw std::runtime_error("virtual_mesh: tri_scale must be positive and finite");
  auto load = [](std::string const& path, char const* what, int* w, int* h) {
    std::unique_ptr<unsigned char, void (*)(void*)> img(
        ::stbi_load(path.c_str(), w, h, nullptr, 4), &::stbi_image_free);
    if (!img)
      throw std::runtime_error(std::string("virtual_mesh: cannot load ") + what +
                               " texture '" + path + "': " + ::stbi_failure_reason());
    return img;
  };
  int dw = 0, dh = 0, nw = 0, nh = 0, aw = 0, ah = 0;
  auto diff_img = load(diffuse, "diffuse", &dw, &dh);
  auto norm_img = load(normal, "normal", &nw, &nh);
  auto arm_img = load(arm, "ARM", &aw, &ah);
  if (nw != aw || nh != ah)
    throw std::runtime_error("virtual_mesh: normal and ARM textures must share size, got " +
                             std::to_string(nw) + "x" + std::to_string(nh) + " and " +
                             std::to_string(aw) + "x" + std::to_string(ah));
  AssetRuntime& a = *impl_->assets[asset_index];
  AssetRuntime::MaterialTextures m;
  std::size_t const diff_px = std::size_t(dw) * std::size_t(dh);
  std::size_t const nor_px = std::size_t(nw) * std::size_t(nh);
  m.diff_pixels.resize(diff_px * 4u);
  m.norarm_pixels.resize(nor_px * 4u);
  auto const& lut = ::gl::detail::srgb_lut();
  unsigned char const* diff_raw = diff_img.get();
  unsigned char const* norm_raw = norm_img.get();
  unsigned char const* arm_raw = arm_img.get();
  for (std::size_t i = 0; i < diff_px; ++i) {
    m.diff_pixels[i * 4u + 0u] = lut[diff_raw[i * 4u + 0u]];
    m.diff_pixels[i * 4u + 1u] = lut[diff_raw[i * 4u + 1u]];
    m.diff_pixels[i * 4u + 2u] = lut[diff_raw[i * 4u + 2u]];
    m.diff_pixels[i * 4u + 3u] = float(diff_raw[i * 4u + 3u]) / 255.0f;
  }
  for (std::size_t i = 0; i < nor_px; ++i) {
    m.norarm_pixels[i * 4u + 0u] = norm_raw[i * 4u + 0u];
    m.norarm_pixels[i * 4u + 1u] = norm_raw[i * 4u + 1u];
    m.norarm_pixels[i * 4u + 2u] = arm_raw[i * 4u + 0u];
    m.norarm_pixels[i * 4u + 3u] = arm_raw[i * 4u + 1u];
  }
  m.diff = ::gl::Texture2D(m.diff_pixels.data(), std::size_t(dw), std::size_t(dh),
                           ::gl::TextureFormat::RGBA32F);
  ::gl::build_mipmaps(m.diff, m.diff_mips);
  m.norarm = ::gl::Texture2D(m.norarm_pixels.data(), std::size_t(nw), std::size_t(nh),
                             ::gl::TextureFormat::RGBA8);
  ::gl::build_mipmaps(m.norarm, m.norarm_mips);
  m.tri_scale = tri_scale;
  a.materials = ::std::move(m);
}

void
Renderer::set_floor_textures(std::string const& diffuse, std::string const& normal) {
  auto& ft = impl_->floor_textures;
  auto load = [](std::string const& path, char const* what, int* w, int* h) {
    std::unique_ptr<unsigned char, void (*)(void*)> img(
        ::stbi_load(path.c_str(), w, h, nullptr, 4), &::stbi_image_free);
    if (!img)
      throw std::runtime_error(std::string("virtual_mesh: cannot load ") + what +
                               " texture '" + path + "': " + ::stbi_failure_reason());
    return img;
  };
  int dw = 0, dh = 0, nw = 0, nh = 0;
  auto diff_img = load(diffuse, "floor diffuse", &dw, &dh);
  auto norm_img = load(normal, "floor normal", &nw, &nh);
  std::size_t const diff_px = std::size_t(dw) * std::size_t(dh);
  std::size_t const nor_px = std::size_t(nw) * std::size_t(nh);
  ft.diff_pixels.resize(diff_px * 4u);
  ft.norarm_pixels.resize(nor_px * 4u);
  auto const& lut = ::gl::detail::srgb_lut();
  unsigned char const* diff_raw = diff_img.get();
  unsigned char const* norm_raw = norm_img.get();
  for (std::size_t i = 0; i < diff_px; ++i) {
    ft.diff_pixels[i * 4u + 0u] = lut[diff_raw[i * 4u + 0u]];
    ft.diff_pixels[i * 4u + 1u] = lut[diff_raw[i * 4u + 1u]];
    ft.diff_pixels[i * 4u + 2u] = lut[diff_raw[i * 4u + 2u]];
    ft.diff_pixels[i * 4u + 3u] = 1.0f;
  }
  for (std::size_t i = 0; i < nor_px; ++i) {
    ft.norarm_pixels[i * 4u + 0u] = norm_raw[i * 4u + 0u];
    ft.norarm_pixels[i * 4u + 1u] = norm_raw[i * 4u + 1u];
    ft.norarm_pixels[i * 4u + 2u] = 255u;
    ft.norarm_pixels[i * 4u + 3u] = 255u;
  }
  ft.diff = ::gl::Texture2D(ft.diff_pixels.data(), std::size_t(dw), std::size_t(dh),
                            ::gl::TextureFormat::RGBA32F);
  ::gl::build_mipmaps(ft.diff, ft.diff_mips);
  ft.norarm = ::gl::Texture2D(ft.norarm_pixels.data(), std::size_t(nw), std::size_t(nh),
                              ::gl::TextureFormat::RGBA8);
  ::gl::build_mipmaps(ft.norarm, ft.norarm_mips);
}

void
Renderer::render(unsigned char (*bgra)[4], float dt) {
  impl_->render(bgra, dt);
}

void
Renderer::orbit(float dx, float dy) {
  if (impl_->free_camera) {
    vec3 fwd(impl_->cam_target.x - impl_->cam_eye.x,
             impl_->cam_target.y - impl_->cam_eye.y,
             impl_->cam_target.z - impl_->cam_eye.z);
    float dist = ::gl::length(fwd);
    if (dist < 1e-4f)
      return;
    fwd = fwd / dist;
    vec3 right = ::gl::normalize(::gl::cross(fwd, impl_->cam_up));
    vec3 up = ::gl::normalize(::gl::cross(right, fwd));
    float yaw = -dx * 0.005f;
    float pitch = dy * 0.005f;
    vec3 new_fwd(right * ::std::sin(yaw) + fwd * ::std::cos(yaw));
    new_fwd = ::gl::normalize(new_fwd * ::std::cos(pitch) + up * ::std::sin(pitch));
    impl_->cam_target = vec3(impl_->cam_eye.x + new_fwd.x * dist,
                             impl_->cam_eye.y + new_fwd.y * dist,
                             impl_->cam_eye.z + new_fwd.z * dist);
  } else {
    impl_->azimuth -= dx * 0.005f;
    impl_->elevation = ::std::clamp(impl_->elevation + dy * 0.005f, -1.48f, 1.48f);
  }
  impl_->camera_moved = true;
  impl_->hiz_valid = false;
}

void
Renderer::zoom(float amount) {
  if (impl_->free_camera) {
    vec3 fwd(impl_->cam_target.x - impl_->cam_eye.x,
             impl_->cam_target.y - impl_->cam_eye.y,
             impl_->cam_target.z - impl_->cam_eye.z);
    float dist = ::gl::length(fwd);
    if (dist < 1e-4f)
      return;
    fwd = fwd / dist;
    float new_dist = ::std::max(0.5f, dist * (1.0f - amount * 0.1f));
    impl_->cam_target = vec3(impl_->cam_eye.x + fwd.x * new_dist,
                             impl_->cam_eye.y + fwd.y * new_dist,
                             impl_->cam_eye.z + fwd.z * new_dist);
  } else {
    float lo = ::std::max(1.0f, impl_->scene_diagonal * 0.3f);
    float hi = impl_->scene_diagonal * 6.0f + 20.0f;
    impl_->distance = ::std::clamp(impl_->distance * (1.0f - amount * 0.1f), lo, hi);
  }
  impl_->camera_moved = true;
  impl_->hiz_valid = false;
}

void
Renderer::set_lod_threshold(float pixels) {
  impl_->lod_threshold = ::std::max(0.0f, pixels);
  impl_->hiz_valid = false;
}

float
Renderer::lod_threshold() const {
  return impl_->lod_threshold;
}

void
Renderer::set_camera_eye_target(float const eye[3], float const target[3], float fov_y_deg) {
  impl_->free_camera = true;
  impl_->cam_eye = vec3(eye[0], eye[1], eye[2]);
  impl_->cam_target = vec3(target[0], target[1], target[2]);
  impl_->cam_up = vec3(0.0f, 1.0f, 0.0f);
  impl_->fov_degrees = fov_y_deg;
  vec3 d(impl_->cam_target.x - impl_->cam_eye.x,
         impl_->cam_target.y - impl_->cam_eye.y,
         impl_->cam_target.z - impl_->cam_eye.z);
  float diag = ::std::max(::gl::length(d), 1.0f);
  impl_->cam_near = 0.1f;
  impl_->cam_far = diag * 12.0f + 400.0f;
  impl_->hiz_valid = false;
  impl_->shadow_pending = true;
}

void
Renderer::clear_camera_override() {
  impl_->free_camera = false;
  impl_->fov_degrees = kFovDegrees;
  impl_->hiz_valid = false;
}

void
Renderer::set_sun_dir(float const dir[3]) {
  vec3 s(dir[0], dir[1], dir[2]);
  float const len = ::gl::length(s);
  if (len < 1e-6f)
    throw std::runtime_error("virtual_mesh: sun direction must be non-zero");
  impl_->sun_dir = s / len;
  impl_->shadow_valid = false;
  impl_->shadow_vp_dirty = true;
  impl_->hiz_valid = false;
}

void
Renderer::set_floor_y(float y) {
  impl_->floor_y_override = y;
  impl_->floor_y_set = true;
}

void
Renderer::set_fog_start(float distance) {
  impl_->fog_start = distance;
}

void
Renderer::set_vol_strength(float strength) {
  impl_->vol_strength = strength;
}

void
Renderer::set_vol_max_ray_dist(float distance) {
  impl_->vol_max_ray_dist = distance;
}

void
Renderer::set_beam_color(float const rgb[3]) {
  impl_->beam_color = vec3(rgb[0], rgb[1], rgb[2]);
}

void
Renderer::set_shadow_focus(float const center[3], float half_extent, float depth_range) {
  impl_->shadow_focus_set = true;
  impl_->shadow_focus_center = vec3(center[0], center[1], center[2]);
  impl_->shadow_focus_half_extent = half_extent;
  impl_->shadow_focus_depth_range = depth_range;
  impl_->shadow_valid = false;
  impl_->shadow_vp_dirty = true;
  impl_->hiz_valid = false;
}

void
Renderer::set_vol_attenuation(float atten) {
  impl_->vol_attenuation = ::std::clamp(atten, 0.0f, 1.0f);
}

void
Renderer::set_culling(unsigned flags) {
  impl_->culling = flags;
  impl_->hiz_valid = false;
}

unsigned
Renderer::culling() const {
  return impl_->culling;
}

void
Renderer::set_mode(int mode) {
  bool const shaded_old = impl_->mode == 0;
  impl_->mode = mode;
  if (shaded_old != (mode == 0))
    impl_->hiz_valid = false;
}

int
Renderer::mode() const {
  return impl_->mode;
}

void
Renderer::set_pool_pages(unsigned pages) {
  impl_->pool_pages_hint = pages;
}

void
Renderer::set_pool_budget_bytes(std::size_t bytes) {
  if (!impl_->assets.empty())
    throw std::runtime_error("virtual_mesh: pool budget must be set before assets are added");
  impl_->pool_budget_bytes = bytes;
  impl_->pool_budget_set = true;
}

std::size_t
Renderer::pool_budget_bytes() const {
  return impl_->pool_budget_bytes;
}

unsigned
Renderer::pool_pages() const {
  return impl_->pool_pages_hint;
}

void
Renderer::set_page_budget(unsigned per_frame) {
  impl_->page_budget = per_frame ? per_frame : 1u;
}

unsigned
Renderer::page_budget() const {
  return impl_->page_budget;
}

void
Renderer::set_use_hiz(bool enabled) {
  impl_->use_hiz_enabled = enabled;
  impl_->hiz_valid = false;
}

bool
Renderer::use_hiz() const {
  return impl_->use_hiz_enabled;
}

void
Renderer::set_reference(bool enabled) {
  if (enabled) {
    for (auto const& ar : impl_->assets) {
      unsigned const need = reference_slot_need(*ar);
      if (need > ar->pool.max_slots)
        throw std::runtime_error("virtual_mesh: reference mode needs " +
                                 ::std::to_string(need) +
                                 " pool slots but the pool holds " +
                                 ::std::to_string(ar->pool.max_slots));
    }
    if (impl_->shared_blocks) {
      unsigned ref_blocks = 0;
      for (auto const& ar : impl_->assets)
        ref_blocks += root_blocks_of(ar->asset) + reference_extra_blocks(*ar);
      if (ref_blocks > impl_->shared_blocks->capacity_blocks)
        throw std::runtime_error("virtual_mesh: reference mode needs " +
                                 ::std::to_string(ref_blocks) +
                                 " shared blocks but the pool holds " +
                                 ::std::to_string(
                                     impl_->shared_blocks->capacity_blocks));
    }
  }
  impl_->reference_enabled = enabled;
  impl_->hiz_valid = false;
}

bool
Renderer::reference() const {
  return impl_->reference_enabled;
}

void
Renderer::set_shadow_enabled(bool enabled) {
  impl_->shadow_enabled = enabled;
}

bool
Renderer::shadow_enabled() const {
  return impl_->shadow_enabled;
}

int
Renderer::width() const {
  return impl_->width;
}

int
Renderer::height() const {
  return impl_->height;
}

Renderer::Info
Renderer::info() const {
  Info info;
  info.width = impl_->width;
  info.height = impl_->height;
  info.asset_count = impl_->assets.size();
  for (auto const& a : impl_->assets) {
    info.instance_count += a->instances.size();
    info.total_clusters += a->asset.header.total_clusters;
    info.total_pages += a->asset.header.total_pages;
    info.total_groups += a->asset.header.total_groups;
  }
  return info;
}

Renderer::Stats
Renderer::stats() const {
  return impl_->stats;
}

Renderer::AssetInfo
Renderer::asset_info(unsigned asset_index) const {
  AssetInfo ai;
  if (asset_index >= impl_->assets.size())
    return ai;
  AssetRuntime const& a = *impl_->assets[asset_index];
  vm_pool_summary sum = a.pool.get_summary();
  ai.asset_index = asset_index;
  ai.total_clusters = a.asset.header.total_clusters;
  ai.total_pages = a.asset.header.total_pages;
  ai.total_groups = a.asset.header.total_groups;
  ai.root_page_count = a.asset.header.root_page_count;
  ai.max_slots = sum.max_slots;
  ai.resident_pages = sum.resident_pages;
  ai.instances = a.instances.size();
  ai.bound_radius = 0.5f * ::gl::length(a.aabb_extent);
  return ai;
}

}
