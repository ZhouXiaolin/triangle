#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace virtual_mesh {

inline constexpr std::uint32_t vgm_magic = 0x334D4756u;
inline constexpr std::uint32_t vgm_version = 3u;
inline constexpr std::uint32_t vgm_flag_bitpacked = 16u;
inline constexpr std::uint32_t vmz8_magic = 0x385A4D56u;
inline constexpr std::uint32_t vmz8_stream_count = 19u;
inline constexpr std::uint32_t vmz8_flags_known = 1u | 2u | 16u;
inline constexpr std::uint32_t vmz8_cluster_header_words = 3u;
inline constexpr std::uint32_t vmz8_cluster_header_words_with_uvs = 5u;
inline constexpr std::uint32_t invalid_page = 0xFFFFu;
inline constexpr std::uint32_t invalid_group = 0xFFFFFFFFu;
inline constexpr std::uint32_t max_group_id = 0xFFFFFFu;
inline constexpr std::uint32_t max_cluster_verts = 255u;
inline constexpr std::uint32_t max_cluster_tris = 128u;
inline constexpr std::size_t vgm_header_bytes = 128u;
inline constexpr std::size_t cluster_meta_bytes = 80u;
inline constexpr std::size_t page_dir_bytes = 32u;
inline constexpr std::size_t group_dir_bytes = 16u;
inline constexpr std::size_t group_dep_bytes = 4u;
inline constexpr std::size_t vmz8_header_bytes = 92u;
inline constexpr std::size_t vmz8_stream_lengths_offset = 16u;
inline constexpr std::size_t vmz8_cluster_header_bytes = 2u;

struct VgmHeader {
  std::uint32_t flags = 0;
  std::uint32_t total_clusters = 0;
  std::uint32_t total_pages = 0;
  std::uint32_t root_page_count = 0;
  std::uint32_t max_lod_level = 0;
  std::uint32_t source_triangle_count = 0;
  std::uint32_t source_vertex_count = 0;
  std::uint32_t total_dag_triangles = 0;
  std::uint32_t max_page_bytes = 0;
  std::uint32_t total_groups = 0;
  float aabb_min[3] = {0.0f, 0.0f, 0.0f};
  float aabb_max[3] = {0.0f, 0.0f, 0.0f};
  std::uint64_t cluster_meta_offset = 0;
  std::uint64_t page_table_offset = 0;
  std::uint64_t group_dir_offset = 0;
  std::uint64_t group_deps_offset = 0;
  std::uint64_t page_data_offset = 0;
  std::uint32_t total_group_deps = 0;
  std::uint32_t root_group_id = 0;
};

struct VgmClusterMeta {
  float cull_sphere[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float own_sphere[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float parent_sphere[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float own_error = 0.0f;
  float parent_error = 0.0f;
  std::uint32_t normal_cone = 0;
  std::uint32_t page_id = 0;
  std::uint32_t child_page_id = 0;
  std::uint32_t child_group_id = 0;
  std::uint32_t cluster_data_off = 0;
  std::uint32_t vert_count = 0;
  std::uint32_t tri_count = 0;
  std::uint32_t lod_level = 0;
  std::uint32_t group_id = 0;
};

struct VgmPageEntry {
  std::uint64_t byte_offset = 0;
  std::uint32_t byte_size = 0;
  std::uint32_t decoded_byte_size = 0;
  std::uint32_t cluster_start = 0;
  std::uint32_t cluster_count = 0;
  std::uint32_t group_count = 0;
  std::uint32_t lod_level = 0;
  std::uint32_t vmz8_flags = 0;
};

struct VgmGroupEntry {
  std::uint32_t page_id = 0;
  std::uint32_t parent_group_offset = 0;
  std::uint32_t parent_group_count = 0;
  std::uint32_t lod_level = 0;
};

struct VgmAsset {
  std::vector<std::uint8_t> bytes;
  VgmHeader header;
  std::vector<VgmClusterMeta> clusters;
  std::vector<VgmPageEntry> pages;
  std::vector<VgmGroupEntry> groups;
  std::vector<std::uint32_t> group_deps;
};

struct VgmInput {
  std::span<std::uint8_t const> bytes;

  void require(std::uint64_t offset, std::uint64_t size, char const* what) const {
    std::uint64_t const total = bytes.size();
    if (offset > total || size > total - offset)
      throw std::runtime_error(std::string(what) + ": out of range at byte " + std::to_string(offset));
  }

  std::uint8_t u8(std::uint64_t offset, char const* what) const {
    require(offset, 1u, what);
    return bytes[static_cast<std::size_t>(offset)];
  }

  std::uint32_t u32(std::uint64_t offset, char const* what) const {
    require(offset, 4u, what);
    std::uint8_t const* p = bytes.data() + static_cast<std::size_t>(offset);
    return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) |
        (std::uint32_t(p[2]) << 16) | (std::uint32_t(p[3]) << 24);
  }

  std::uint64_t u64(std::uint64_t offset, char const* what) const {
    require(offset, 8u, what);
    std::uint8_t const* p = bytes.data() + static_cast<std::size_t>(offset);
    return std::uint64_t(p[0]) | (std::uint64_t(p[1]) << 8) |
        (std::uint64_t(p[2]) << 16) | (std::uint64_t(p[3]) << 24) |
        (std::uint64_t(p[4]) << 32) | (std::uint64_t(p[5]) << 40) |
        (std::uint64_t(p[6]) << 48) | (std::uint64_t(p[7]) << 56);
  }

  float f32(std::uint64_t offset, char const* what) const {
    return std::bit_cast<float>(u32(offset, what));
  }
};

inline std::uint64_t vgm_checked_add(std::uint64_t a, std::uint64_t b, char const* what) {
  std::uint64_t const sum = a + b;
  if (sum < a)
    throw std::runtime_error(std::string(what) + ": range overflow");
  return sum;
}

inline std::uint64_t vgm_checked_mul(std::uint64_t a, std::uint64_t b, char const* what) {
  if (b != 0u && a > (std::numeric_limits<std::uint64_t>::max)() / b)
    throw std::runtime_error(std::string(what) + ": range overflow");
  return a * b;
}

inline VgmAsset parse_vgm_asset(std::span<std::uint8_t const> bytes) {
  VgmInput const input{bytes};
  input.require(0u, vgm_header_bytes, "vgm header");
  if (input.u32(0u, "vgm header magic") != vgm_magic)
    throw std::runtime_error("vgm header: bad magic");
  if (input.u32(4u, "vgm header version") != vgm_version)
    throw std::runtime_error("vgm header: unsupported version");

  VgmHeader header{};
  header.flags = input.u32(8u, "vgm header flags");
  if ((header.flags & vgm_flag_bitpacked) == 0u)
    throw std::runtime_error("vgm header: bit-packed flag missing");
  header.total_clusters = input.u32(12u, "vgm header total clusters");
  header.total_pages = input.u32(16u, "vgm header total pages");
  header.root_page_count = input.u32(20u, "vgm header root page count");
  header.max_lod_level = input.u32(24u, "vgm header max lod level");
  header.source_triangle_count = input.u32(28u, "vgm header source triangle count");
  header.source_vertex_count = input.u32(32u, "vgm header source vertex count");
  header.total_dag_triangles = input.u32(36u, "vgm header total dag triangles");
  header.max_page_bytes = input.u32(40u, "vgm header max page bytes");
  header.total_groups = input.u32(44u, "vgm header total groups");
  for (std::size_t i = 0; i < 3; ++i) {
    header.aabb_min[i] = input.f32(48u + 4u * i, "vgm header aabb min");
    header.aabb_max[i] = input.f32(64u + 4u * i, "vgm header aabb max");
  }
  header.cluster_meta_offset = input.u64(80u, "vgm header cluster meta offset");
  header.page_table_offset = input.u64(88u, "vgm header page table offset");
  header.group_dir_offset = input.u64(96u, "vgm header group dir offset");
  header.group_deps_offset = input.u64(104u, "vgm header group deps offset");
  header.page_data_offset = input.u64(112u, "vgm header page data offset");
  header.total_group_deps = input.u32(120u, "vgm header total group deps");
  header.root_group_id = input.u32(124u, "vgm header root group id");

  if (header.total_clusters == 0u || header.total_pages == 0u || header.total_groups == 0u)
    throw std::runtime_error("vgm header: zero cluster/page/group count");
  if (header.total_groups > max_group_id + 1u)
    throw std::runtime_error("vgm header: group count exceeds 24-bit id limit");
  if (header.root_group_id >= header.total_groups)
    throw std::runtime_error("vgm header: root group id out of range");
  for (std::size_t i = 0; i < 3; ++i)
    if (header.aabb_min[i] > header.aabb_max[i])
      throw std::runtime_error("vgm header: aabb min exceeds max");

  std::uint64_t const total = bytes.size();
  if (header.cluster_meta_offset != vgm_header_bytes)
    throw std::runtime_error("vgm header: cluster meta table does not follow header");
  std::uint64_t table_end = vgm_checked_add(header.cluster_meta_offset,
      vgm_checked_mul(header.total_clusters, cluster_meta_bytes, "cluster meta table"),
      "cluster meta table");
  if (header.page_table_offset != table_end)
    throw std::runtime_error("vgm header: page table offset does not follow cluster meta table");
  table_end = vgm_checked_add(header.page_table_offset,
      vgm_checked_mul(header.total_pages, page_dir_bytes, "page table"), "page table");
  if (header.group_dir_offset != table_end)
    throw std::runtime_error("vgm header: group dir offset does not follow page table");
  table_end = vgm_checked_add(header.group_dir_offset,
      vgm_checked_mul(header.total_groups, group_dir_bytes, "group dir table"), "group dir table");
  if (header.group_deps_offset != table_end)
    throw std::runtime_error("vgm header: group deps offset does not follow group dir table");
  std::uint64_t const deps_end = vgm_checked_add(header.group_deps_offset,
      vgm_checked_mul(header.total_group_deps, group_dep_bytes, "group deps table"),
      "group deps table");
  if (header.page_data_offset < deps_end)
    throw std::runtime_error("vgm header: page data overlaps group deps table");
  if (header.page_data_offset > total)
    throw std::runtime_error("vgm header: page data offset beyond end of file");

  VgmAsset asset;
  asset.header = header;
  asset.clusters.resize(header.total_clusters);
  asset.pages.resize(header.total_pages);
  asset.groups.resize(header.total_groups);
  asset.group_deps.resize(header.total_group_deps);

  std::uint64_t cursor = header.page_data_offset;
  std::uint64_t covered_clusters = 0u;
  for (std::size_t p = 0; p < asset.pages.size(); ++p) {
    std::string const ctx = "page " + std::to_string(p);
    std::uint64_t const o = header.page_table_offset + p * page_dir_bytes;
    VgmPageEntry& page = asset.pages[p];
    page.byte_offset = input.u64(o, ctx.c_str());
    page.byte_size = input.u32(o + 8u, ctx.c_str());
    page.decoded_byte_size = input.u32(o + 12u, ctx.c_str());
    page.cluster_start = input.u32(o + 16u, ctx.c_str());
    page.cluster_count = input.u32(o + 20u, ctx.c_str());
    page.group_count = input.u32(o + 24u, ctx.c_str());
    page.lod_level = input.u32(o + 28u, ctx.c_str());

    if (page.decoded_byte_size % 4u != 0u)
      throw std::runtime_error(ctx + ": decoded byte size not 4-byte aligned");
    if (page.decoded_byte_size > header.max_page_bytes)
      throw std::runtime_error(ctx + ": decoded byte size exceeds max page bytes");
    if (page.lod_level > header.max_lod_level)
      throw std::runtime_error(ctx + ": lod level exceeds max lod level");
    if (page.cluster_start != covered_clusters)
      throw std::runtime_error(ctx + ": cluster start does not continue previous page");
    covered_clusters += page.cluster_count;
    if (page.byte_offset != cursor)
      throw std::runtime_error(ctx + ": wire byte offset does not continue previous page");
    input.require(page.byte_offset, page.byte_size, (ctx + " wire").c_str());
    cursor += page.byte_size;

    std::uint64_t const w = page.byte_offset;
    if (input.u32(w, (ctx + " vmz8 magic").c_str()) != vmz8_magic)
      throw std::runtime_error(ctx + ": vmz8 magic mismatch");
    if (input.u32(w + 4u, (ctx + " vmz8 decoded size").c_str()) != page.decoded_byte_size)
      throw std::runtime_error(ctx + ": vmz8 decoded byte size mismatch");
    if (input.u32(w + 8u, (ctx + " vmz8 cluster count").c_str()) != page.cluster_count)
      throw std::runtime_error(ctx + ": vmz8 cluster count mismatch");
    std::uint32_t const vmz8_flags = input.u32(w + 12u, (ctx + " vmz8 flags").c_str());
    if ((vmz8_flags & ~vmz8_flags_known) != 0u)
      throw std::runtime_error(ctx + ": unknown vmz8 flags");
    page.vmz8_flags = vmz8_flags;
    std::uint64_t stream_total = 0u;
    for (std::size_t s = 0; s < vmz8_stream_count; ++s)
      stream_total += input.u32(w + vmz8_stream_lengths_offset + 4u * s,
          (ctx + " vmz8 stream length").c_str());
    std::uint64_t const wire_bytes = vmz8_header_bytes +
        2u * static_cast<std::uint64_t>(page.cluster_count) + stream_total;
    if (wire_bytes != page.byte_size)
      throw std::runtime_error(ctx + ": wire byte size does not match header and streams");
    for (std::size_t c = 0; c < page.cluster_count; ++c) {
      std::string const cluster_ctx = ctx + " cluster " + std::to_string(c);
      std::uint64_t const ho = w + vmz8_header_bytes + c * vmz8_cluster_header_bytes;
      std::uint8_t const tri = input.u8(ho + 1u, cluster_ctx.c_str());
      if (tri > max_cluster_tris)
        throw std::runtime_error(cluster_ctx + ": triangle count exceeds limit");
    }
  }
  if (covered_clusters != header.total_clusters)
    throw std::runtime_error("page cluster coverage does not match total clusters");
  if (cursor != total)
    throw std::runtime_error("page wire coverage does not reach end of file");

  std::uint64_t tri_sum = 0u;
  for (std::size_t c = 0; c < asset.clusters.size(); ++c) {
    std::string const ctx = "cluster " + std::to_string(c);
    std::uint64_t const o = header.cluster_meta_offset + c * cluster_meta_bytes;
    VgmClusterMeta& meta = asset.clusters[c];
    for (std::size_t i = 0; i < 4; ++i) {
      meta.cull_sphere[i] = input.f32(o + 4u * i, ctx.c_str());
      meta.own_sphere[i] = input.f32(o + 16u + 4u * i, ctx.c_str());
      meta.parent_sphere[i] = input.f32(o + 32u + 4u * i, ctx.c_str());
    }
    meta.own_error = input.f32(o + 48u, ctx.c_str());
    meta.parent_error = input.f32(o + 52u, ctx.c_str());
    meta.normal_cone = input.u32(o + 56u, ctx.c_str());
    std::uint32_t const page_and_child_page = input.u32(o + 60u, ctx.c_str());
    meta.page_id = page_and_child_page & 0xFFFFu;
    meta.child_page_id = page_and_child_page >> 16;
    meta.child_group_id = input.u32(o + 64u, ctx.c_str());
    meta.cluster_data_off = input.u32(o + 68u, ctx.c_str());
    std::uint32_t const vert_and_tri = input.u32(o + 72u, ctx.c_str());
    meta.vert_count = vert_and_tri & 0xFFFFu;
    meta.tri_count = vert_and_tri >> 16;
    std::uint32_t const lod_and_group = input.u32(o + 76u, ctx.c_str());
    meta.lod_level = lod_and_group & 0xFFu;
    meta.group_id = lod_and_group >> 8;

    if (meta.page_id >= header.total_pages)
      throw std::runtime_error(ctx + ": page id out of range");
    if (meta.child_page_id != invalid_page && meta.child_page_id >= header.total_pages)
      throw std::runtime_error(ctx + ": child page id out of range");
    if (meta.child_group_id != invalid_group && meta.child_group_id >= header.total_groups)
      throw std::runtime_error(ctx + ": child group id out of range");
    if (meta.vert_count == 0u || meta.vert_count > max_cluster_verts)
      throw std::runtime_error(ctx + ": vertex count out of range");
    if (meta.tri_count == 0u || meta.tri_count > max_cluster_tris)
      throw std::runtime_error(ctx + ": triangle count out of range");
    if (meta.lod_level > header.max_lod_level)
      throw std::runtime_error(ctx + ": lod level exceeds max lod level");
    if (meta.group_id >= header.total_groups)
      throw std::runtime_error(ctx + ": group id out of range");
    VgmPageEntry const& owning_page = asset.pages[meta.page_id];
    std::uint32_t const page_words = owning_page.decoded_byte_size / 4u;
    std::uint32_t const header_words = (owning_page.vmz8_flags & 1u) != 0u
        ? vmz8_cluster_header_words_with_uvs
        : vmz8_cluster_header_words;
    if (page_words < header_words)
      throw std::runtime_error(ctx + ": page too small for cluster header");
    if (meta.cluster_data_off > page_words - header_words)
      throw std::runtime_error(ctx + ": cluster header does not fit in page");
    tri_sum += meta.tri_count;
  }
  if (tri_sum != header.total_dag_triangles)
    throw std::runtime_error("cluster triangle count sum does not match total dag triangles");

  for (std::size_t g = 0; g < asset.groups.size(); ++g) {
    std::string const ctx = "group " + std::to_string(g);
    std::uint64_t const o = header.group_dir_offset + g * group_dir_bytes;
    VgmGroupEntry& entry = asset.groups[g];
    entry.page_id = input.u32(o, ctx.c_str());
    entry.parent_group_offset = input.u32(o + 4u, ctx.c_str());
    entry.parent_group_count = input.u32(o + 8u, ctx.c_str());
    entry.lod_level = input.u32(o + 12u, ctx.c_str());

    if (entry.page_id != invalid_page && entry.page_id >= header.total_pages)
      throw std::runtime_error(ctx + ": page id out of range");
    if (entry.lod_level > header.max_lod_level)
      throw std::runtime_error(ctx + ": lod level exceeds max lod level");
    if (std::uint64_t(entry.parent_group_offset) + entry.parent_group_count >
        header.total_group_deps)
      throw std::runtime_error(ctx + ": parent group range out of range");
  }

  std::vector<std::uint64_t> group_page_stamp(header.total_groups, 0u);
  for (std::size_t p = 0; p < asset.pages.size(); ++p) {
    VgmPageEntry const& page = asset.pages[p];
    std::string const ctx = "page " + std::to_string(p);
    std::uint64_t const cluster_begin = page.cluster_start;
    std::uint64_t const cluster_end = cluster_begin + page.cluster_count;
    std::uint32_t distinct_groups = 0u;
    for (std::uint64_t c = cluster_begin; c < cluster_end; ++c) {
      std::string const cluster_ctx = ctx + " cluster " + std::to_string(c);
      VgmClusterMeta const& meta = asset.clusters[static_cast<std::size_t>(c)];
      if (meta.page_id != static_cast<std::uint32_t>(p))
        throw std::runtime_error(cluster_ctx + ": page id does not match owning page");
      std::uint64_t const ho = page.byte_offset + vmz8_header_bytes +
          (c - cluster_begin) * vmz8_cluster_header_bytes;
      std::uint8_t const wire_vert = input.u8(ho, cluster_ctx.c_str());
      std::uint8_t const wire_tri = input.u8(ho + 1u, cluster_ctx.c_str());
      if (meta.vert_count != wire_vert)
        throw std::runtime_error(
            cluster_ctx + ": vertex count does not match wire cluster header");
      if (meta.tri_count != wire_tri)
        throw std::runtime_error(
            cluster_ctx + ": triangle count does not match wire cluster header");
      if (asset.groups[meta.group_id].page_id != meta.page_id)
        throw std::runtime_error(
            cluster_ctx + ": owning group page id does not match cluster page id");
      std::uint64_t const stamp = static_cast<std::uint64_t>(p) + 1u;
      if (group_page_stamp[meta.group_id] != stamp) {
        group_page_stamp[meta.group_id] = stamp;
        ++distinct_groups;
      }
    }
    if (distinct_groups != page.group_count)
      throw std::runtime_error(
          ctx + ": distinct group count does not match page group count");
  }

  std::vector<std::pair<std::uint64_t, std::uint64_t>> dep_ranges;
  dep_ranges.reserve(asset.groups.size());
  for (std::size_t g = 0; g < asset.groups.size(); ++g)
    dep_ranges.emplace_back(asset.groups[g].parent_group_offset,
        asset.groups[g].parent_group_count);
  std::sort(dep_ranges.begin(), dep_ranges.end());
  std::uint64_t dep_cursor = 0u;
  for (std::size_t g = 0; g < dep_ranges.size(); ++g) {
    if (dep_ranges[g].first != dep_cursor)
      throw std::runtime_error("group dependency ranges are not exactly contiguous");
    dep_cursor += dep_ranges[g].second;
  }
  if (dep_cursor != header.total_group_deps)
    throw std::runtime_error("group dependency coverage does not match total group deps");

  for (std::size_t d = 0; d < asset.group_deps.size(); ++d)
    asset.group_deps[d] = input.u32(header.group_deps_offset + d * group_dep_bytes,
        "group deps table");

  for (std::size_t g = 0; g < asset.groups.size(); ++g) {
    std::string const ctx = "group " + std::to_string(g);
    for (std::uint32_t k = 0; k < asset.groups[g].parent_group_count; ++k) {
      std::uint32_t const dep =
          asset.group_deps[asset.groups[g].parent_group_offset + k];
      if (dep >= header.total_groups)
        throw std::runtime_error(ctx + ": dependency " + std::to_string(k) +
            " group id out of range");
      if (dep == static_cast<std::uint32_t>(g))
        throw std::runtime_error(ctx + ": self dependency");
    }
  }

  return asset;
}

inline VgmAsset load_vgm_asset(std::string const& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file)
    throw std::runtime_error("cannot open vgm asset: " + path);
  file.seekg(0, std::ios::end);
  std::streamoff const length = file.tellg();
  file.seekg(0, std::ios::beg);
  if (length < 0)
    throw std::runtime_error("cannot determine vgm asset size: " + path);
  std::uint64_t const size = static_cast<std::uint64_t>(length);
  if (size > (std::numeric_limits<std::size_t>::max)())
    throw std::runtime_error("vgm asset too large: " + path);
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
  if (size != 0u) {
    file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
    if (static_cast<std::uint64_t>(file.gcount()) != size)
      throw std::runtime_error("vgm asset truncated: " + path);
  }
  VgmAsset asset = parse_vgm_asset(std::span<std::uint8_t const>(bytes));
  asset.bytes = std::move(bytes);
  return asset;
}

}
