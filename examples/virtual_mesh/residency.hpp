#pragma once

#include "page_decode_queue.hpp"
#include "vgm_asset.hpp"
#include "vmz8_decoder.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace virtual_mesh {

inline constexpr std::uint32_t vm_page_not_resident = 0xFFFFFFFFu;

using vm_resident_fn = std::function<bool(unsigned)>;

struct vm_dag {
  unsigned group_count = 0;
  unsigned page_count = 0;
  unsigned root_page_count = 0;
  std::span<unsigned> group_bit_words;

  std::vector<unsigned char> group_covered;
  std::vector<unsigned char> group_ready;
  std::vector<unsigned char> group_bypassed;
  std::vector<unsigned char> group_force_refine;
  std::vector<unsigned char> group_lod;
  std::vector<unsigned char> deferred_bypass_mark;
  std::vector<unsigned> group_covered_children;
  std::vector<unsigned> group_ready_children;
  std::vector<unsigned> group_bypassed_parents;
  std::vector<unsigned> group_force_refine_children;
  std::vector<unsigned> group_page_ids;
  std::vector<unsigned> can_bypass;
  std::vector<unsigned> page_ready_children;
  std::vector<unsigned> page_ready_group_count;
  std::vector<unsigned> page_bypassed_parents;
  std::array<int, 32> force_refine_count_by_lod{};
  std::array<int, 32> bypass_count_by_lod{};
  int active_bypass_count = 0;
  int topo_order = 0;

  std::vector<unsigned> parent_off;
  std::vector<unsigned> parent_flat;
  std::vector<unsigned> child_off;
  std::vector<unsigned> child_flat;
  std::vector<unsigned> page_group_off;
  std::vector<unsigned> page_group_flat;

  std::vector<unsigned> hot_bypass_stamp;
  std::vector<unsigned> deact_stamp;
  unsigned hot_bypass_gen = 1;
  unsigned deact_gen = 1;

  std::vector<unsigned> cov_queue;
  std::vector<unsigned> newly_covered;
  std::vector<unsigned> act_queue;
  std::vector<unsigned> newly_bypassed;
  std::vector<unsigned> deact_queue;
  std::vector<unsigned> bypass_invalidate_queue;
  std::vector<unsigned> uncov_queue;
  std::array<std::vector<unsigned>, 32> lod_buckets;

  vm_dag(VgmAsset const& asset, std::span<unsigned> bits) {
    group_count = asset.header.total_groups;
    page_count = asset.header.total_pages;
    root_page_count = asset.header.root_page_count;
    group_bit_words = bits;

    group_covered.assign(group_count, 0);
    group_ready.assign(group_count, 0);
    group_bypassed.assign(group_count, 0);
    group_force_refine.assign(group_count, 0);
    group_lod.assign(group_count, 0);
    deferred_bypass_mark.assign(group_count, 0);
    group_covered_children.assign(group_count, 0);
    group_ready_children.assign(group_count, 0);
    group_bypassed_parents.assign(group_count, 0);
    group_force_refine_children.assign(group_count, 0);
    group_page_ids.assign(group_count, invalid_page);
    can_bypass.assign(group_count, 0);
    page_ready_children.assign(page_count, 0);
    page_ready_group_count.assign(page_count, 0);
    page_bypassed_parents.assign(page_count, 0);
    hot_bypass_stamp.assign(group_count, 0);
    deact_stamp.assign(group_count, 0);

    parent_off.assign(group_count + 1, 0);
    unsigned total_parents = 0;
    for (unsigned g = 0; g < group_count; ++g) {
      parent_off[g] = total_parents;
      total_parents += asset.groups[g].parent_group_count;
    }
    parent_off[group_count] = total_parents;
    parent_flat.assign(total_parents, 0);
    for (unsigned g = 0; g < group_count; ++g) {
      std::copy(asset.group_deps.begin() + asset.groups[g].parent_group_offset,
          asset.group_deps.begin() + asset.groups[g].parent_group_offset +
              asset.groups[g].parent_group_count,
          parent_flat.begin() + parent_off[g]);
    }

    bool all_earlier = true;
    bool all_later = true;
    for (unsigned g = 0; g < group_count; ++g) {
      for (unsigned i = parent_off[g]; i < parent_off[g + 1]; ++i) {
        unsigned const p = parent_flat[i];
        if (p >= g)
          all_earlier = false;
        if (p <= g)
          all_later = false;
      }
    }
    topo_order = all_earlier ? 1 : all_later ? -1 : 0;

    std::vector<unsigned> child_count(group_count, 0);
    for (unsigned g = 0; g < group_count; ++g) {
      for (unsigned k = 0; k < asset.groups[g].parent_group_count; ++k)
        ++child_count[asset.group_deps[asset.groups[g].parent_group_offset + k]];
    }
    child_off.assign(group_count + 1, 0);
    for (unsigned g = 0; g < group_count; ++g)
      child_off[g + 1] = child_off[g] + child_count[g];
    child_flat.assign(child_off[group_count], 0);
    {
      std::vector<unsigned> cursor(child_off.begin(), child_off.end() - 1);
      for (unsigned g = 0; g < group_count; ++g) {
        for (unsigned k = 0; k < asset.groups[g].parent_group_count; ++k) {
          unsigned p = asset.group_deps[asset.groups[g].parent_group_offset + k];
          child_flat[cursor[p]++] = g;
        }
      }
    }

    std::vector<unsigned> page_group_count(page_count, 0);
    for (unsigned g = 0; g < group_count; ++g) {
      group_page_ids[g] = asset.groups[g].page_id;
      group_lod[g] = static_cast<unsigned char>(asset.groups[g].lod_level & 31u);
      unsigned pid = asset.groups[g].page_id;
      if (pid < page_count)
        ++page_group_count[pid];
    }
    page_group_off.assign(page_count + 1, 0);
    for (unsigned p = 0; p < page_count; ++p)
      page_group_off[p + 1] = page_group_off[p] + page_group_count[p];
    page_group_flat.assign(page_group_off[page_count], 0);
    {
      std::vector<unsigned> cursor(page_group_off.begin(), page_group_off.end() - 1);
      for (unsigned g = 0; g < group_count; ++g) {
        unsigned pid = asset.groups[g].page_id;
        if (pid < page_count)
          page_group_flat[cursor[pid]++] = g;
      }
    }

    std::vector<unsigned char> has_leaf(group_count, 0);
    std::vector<unsigned char> has_child(group_count, 0);
    for (unsigned c = 0; c < asset.clusters.size(); ++c) {
      unsigned own_g = asset.clusters[c].group_id;
      if (own_g >= group_count)
        continue;
      if (asset.clusters[c].child_group_id == invalid_group)
        has_leaf[own_g] = 1;
      else
        has_child[own_g] = 1;
    }
    for (unsigned g = 0; g < group_count; ++g) {
      can_bypass[g] = (has_child[g] != 0 && has_leaf[g] == 0 &&
              asset.groups[g].page_id >= root_page_count &&
              child_off[g + 1] > child_off[g] && parent_off[g + 1] > parent_off[g])
          ? 1u
          : 0u;
    }
  }

  void set_group_bits(unsigned gid) {
    unsigned const shift = (gid & 15u) * 2u;
    unsigned const bits = (group_ready[gid] ? 1u : 0u) | (group_force_refine[gid] ? 2u : 0u);
    unsigned const old_w = group_bit_words[gid >> 4];
    group_bit_words[gid >> 4] = (old_w & ~(3u << shift)) | (bits << shift);
  }

  void update_force_refine(unsigned gid) {
    unsigned const want = (group_bypassed_parents[gid] > 0 ||
            group_force_refine_children[gid] > 0)
        ? 1u
        : 0u;
    if (want == group_force_refine[gid])
      return;
    group_force_refine[gid] = static_cast<unsigned char>(want);
    force_refine_count_by_lod[group_lod[gid]] += want ? 1 : -1;
    set_group_bits(gid);
    for (unsigned i = parent_off[gid]; i < parent_off[gid + 1]; ++i) {
      unsigned const p = parent_flat[i];
      if (want)
        ++group_force_refine_children[p];
      else
        --group_force_refine_children[p];
      update_force_refine(p);
    }
  }

  void inc_bypassed_parent(unsigned gid) {
    ++group_bypassed_parents[gid];
    unsigned const page = group_page_ids[gid];
    if (page < page_count)
      ++page_bypassed_parents[page];
    update_force_refine(gid);
  }

  void dec_bypassed_parent(unsigned gid) {
    --group_bypassed_parents[gid];
    unsigned const page = group_page_ids[gid];
    if (page < page_count)
      --page_bypassed_parents[page];
    update_force_refine(gid);
  }

  void deactivate_subtree_down(unsigned root_gid) {
    if (!group_ready[root_gid])
      return;
    deact_queue.clear();
    ++deact_gen;
    if (deact_gen >= 0xFFFFFFFEu) {
      std::fill(deact_stamp.begin(), deact_stamp.end(), 0u);
      deact_gen = 1;
    }
    unsigned const d_gen = deact_gen;
    deact_stamp[root_gid] = d_gen;
    deact_queue.push_back(root_gid);
    for (std::size_t head = 0; head < deact_queue.size(); ++head) {
      unsigned const g = deact_queue[head];
      for (unsigned i = child_off[g]; i < child_off[g + 1]; ++i) {
        unsigned const cg = child_flat[i];
        if (group_ready[cg] && deact_stamp[cg] != d_gen) {
          deact_stamp[cg] = d_gen;
          deact_queue.push_back(cg);
        }
      }
    }
    if (deact_queue.size() > 1) {
      unsigned min_l = 31;
      unsigned max_l = 0;
      for (unsigned gid : deact_queue) {
        unsigned const l = group_lod[gid];
        lod_buckets[l].push_back(gid);
        min_l = std::min(min_l, l);
        max_l = std::max(max_l, l);
      }
      deact_queue.clear();
      for (unsigned l = min_l; l <= max_l; ++l) {
        deact_queue.insert(deact_queue.end(), lod_buckets[l].begin(), lod_buckets[l].end());
        lod_buckets[l].clear();
      }
    }
    for (unsigned gid : deact_queue) {
      if (!group_ready[gid])
        continue;
      if (group_bypassed[gid]) {
        group_bypassed[gid] = 0;
        --active_bypass_count;
        --bypass_count_by_lod[group_lod[gid]];
        deferred_bypass_mark[gid] = 1;
        for (unsigned k = child_off[gid]; k < child_off[gid + 1]; ++k)
          dec_bypassed_parent(child_flat[k]);
      }
      group_ready[gid] = 0;
      unsigned const page = group_page_ids[gid];
      if (page < page_count)
        --page_ready_group_count[page];
      set_group_bits(gid);
      for (unsigned k = parent_off[gid]; k < parent_off[gid + 1]; ++k) {
        unsigned const p = parent_flat[k];
        if (group_ready_children[p] > 0) {
          --group_ready_children[p];
          unsigned const ppid = group_page_ids[p];
          if (ppid < page_count && page_ready_children[ppid] > 0)
            --page_ready_children[ppid];
        }
        if (group_bypassed[p])
          bypass_invalidate_queue.push_back(p);
      }
    }
    deact_queue.clear();
  }

  void drain_bypass_invalidations() {
    std::size_t head = 0;
    while (head < bypass_invalidate_queue.size()) {
      unsigned const bp = bypass_invalidate_queue[head++];
      if (group_ready[bp])
        deactivate_subtree_down(bp);
    }
    bypass_invalidate_queue.clear();
  }

  void on_pages_installed(std::span<unsigned const> page_ids,
                          vm_resident_fn const& is_resident) {
    if (page_ids.empty())
      return;
    cov_queue.clear();
    newly_covered.clear();
    for (unsigned pid : page_ids) {
      for (unsigned j = page_group_off[pid]; j < page_group_off[pid + 1]; ++j) {
        unsigned const g = page_group_flat[j];
        if (group_bypassed[g]) {
          group_bypassed[g] = 0;
          --active_bypass_count;
          --bypass_count_by_lod[group_lod[g]];
          for (unsigned k = child_off[g]; k < child_off[g + 1]; ++k)
            dec_bypassed_parent(child_flat[k]);
        }
        if (!group_covered[g]) {
          group_covered[g] = 1;
          newly_covered.push_back(g);
          cov_queue.push_back(g);
        } else if (!group_ready[g]) {
          newly_covered.push_back(g);
          deferred_bypass_mark[g] = 0;
        }
      }
    }

    std::size_t c_head = 0;
    while (c_head < cov_queue.size()) {
      unsigned const g = cov_queue[c_head++];
      for (unsigned i = parent_off[g]; i < parent_off[g + 1]; ++i) {
        unsigned const p = parent_flat[i];
        unsigned const next_cov_ch = ++group_covered_children[p];
        if (!group_covered[p] && can_bypass[p] &&
            next_cov_ch == child_off[p + 1] - child_off[p]) {
          group_covered[p] = 1;
          newly_covered.push_back(p);
          cov_queue.push_back(p);
        }
      }
    }
    cov_queue.clear();

    for (unsigned gid = 0; gid < group_count; ++gid) {
      if (!deferred_bypass_mark[gid])
        continue;
      if (!group_covered[gid] || group_ready[gid]) {
        deferred_bypass_mark[gid] = 0;
        continue;
      }
      bool pars_ready = true;
      for (unsigned k = parent_off[gid]; k < parent_off[gid + 1]; ++k) {
        if (!group_ready[parent_flat[k]]) {
          pars_ready = false;
          break;
        }
      }
      if (!pars_ready)
        continue;
      if (is_resident(group_page_ids[gid])) {
        deferred_bypass_mark[gid] = 0;
        newly_covered.push_back(gid);
        continue;
      }
      bool ch_feasible = true;
      for (unsigned k = child_off[gid]; k < child_off[gid + 1]; ++k) {
        unsigned const cg = child_flat[k];
        if (group_ready[cg])
          continue;
        for (unsigned m = parent_off[cg]; m < parent_off[cg + 1]; ++m) {
          unsigned const op = parent_flat[m];
          if (op != gid && !group_ready[op] && !group_covered[op]) {
            ch_feasible = false;
            break;
          }
        }
        if (!ch_feasible)
          break;
      }
      if (ch_feasible)
        newly_covered.push_back(gid);
    }

    if (newly_covered.empty())
      return;

    act_queue.clear();
    newly_bypassed.clear();
    if (newly_covered.size() > 1) {
      unsigned min_l = 31;
      unsigned max_l = 0;
      for (unsigned gid : newly_covered) {
        unsigned const l = group_lod[gid];
        lod_buckets[l].push_back(gid);
        min_l = std::min(min_l, l);
        max_l = std::max(max_l, l);
      }
      for (unsigned l = max_l;; --l) {
        act_queue.insert(act_queue.end(), lod_buckets[l].begin(), lod_buckets[l].end());
        lod_buckets[l].clear();
        if (l == min_l)
          break;
      }
    } else {
      act_queue.push_back(newly_covered[0]);
    }
    newly_covered.clear();

    std::size_t a_head = 0;
    while (a_head < act_queue.size()) {
      unsigned const gid = act_queue[a_head++];
      if (group_ready[gid] || !group_covered[gid])
        continue;
      bool pars_ok = true;
      for (unsigned i = parent_off[gid]; i < parent_off[gid + 1]; ++i) {
        if (!group_ready[parent_flat[i]]) {
          pars_ok = false;
          break;
        }
      }
      if (!pars_ok)
        continue;
      unsigned const page = group_page_ids[gid];
      bool const is_bypass = !is_resident(page);
      group_ready[gid] = 1;
      if (page < page_count)
        ++page_ready_group_count[page];
      group_bypassed[gid] = is_bypass ? 1 : 0;
      deferred_bypass_mark[gid] = 0;
      if (is_bypass) {
        ++active_bypass_count;
        ++bypass_count_by_lod[group_lod[gid]];
        newly_bypassed.push_back(gid);
        for (unsigned k = child_off[gid]; k < child_off[gid + 1]; ++k)
          inc_bypassed_parent(child_flat[k]);
      }
      set_group_bits(gid);
      for (unsigned i = parent_off[gid]; i < parent_off[gid + 1]; ++i) {
        unsigned const pg = parent_flat[i];
        ++group_ready_children[pg];
        unsigned const ppage = group_page_ids[pg];
        if (ppage < page_count)
          ++page_ready_children[ppage];
      }
      for (unsigned i = child_off[gid]; i < child_off[gid + 1]; ++i) {
        unsigned const cg = child_flat[i];
        if (!group_ready[cg] && group_covered[cg])
          act_queue.push_back(cg);
      }
    }
    act_queue.clear();

    if (!newly_bypassed.empty()) {
      bypass_invalidate_queue.clear();
      for (unsigned gid : newly_bypassed) {
        if (!group_bypassed[gid])
          continue;
        bool all_ch_ready = child_off[gid + 1] > child_off[gid];
        for (unsigned k = child_off[gid]; k < child_off[gid + 1]; ++k) {
          if (!group_ready[child_flat[k]]) {
            all_ch_ready = false;
            break;
          }
        }
        if (!all_ch_ready)
          bypass_invalidate_queue.push_back(gid);
      }
      newly_bypassed.clear();
      if (!bypass_invalidate_queue.empty())
        drain_bypass_invalidations();
    }
  }

  void on_page_evicted(unsigned pid, vm_resident_fn const& is_resident) {
    bypass_invalidate_queue.clear();
    unsigned const gs = page_group_off[pid];
    unsigned const ge = page_group_off[pid + 1];
    for (unsigned j = gs; j < ge; ++j) {
      unsigned const g = page_group_flat[j];
      if (group_ready[g])
        deactivate_subtree_down(g);
    }
    if (!bypass_invalidate_queue.empty())
      drain_bypass_invalidations();

    uncov_queue.clear();
    for (unsigned j = gs; j < ge; ++j) {
      unsigned const g = page_group_flat[j];
      if (!group_covered[g])
        continue;
      if (can_bypass[g] && group_covered_children[g] == child_off[g + 1] - child_off[g]) {
        deferred_bypass_mark[g] = 1;
        continue;
      }
      group_covered[g] = 0;
      uncov_queue.push_back(g);
    }
    std::size_t u_head = 0;
    while (u_head < uncov_queue.size()) {
      unsigned const g = uncov_queue[u_head++];
      for (unsigned i = parent_off[g]; i < parent_off[g + 1]; ++i) {
        unsigned const p = parent_flat[i];
        --group_covered_children[p];
        if (group_covered[p] && !is_resident(group_page_ids[p])) {
          group_covered[p] = 0;
          uncov_queue.push_back(p);
        }
      }
    }
    uncov_queue.clear();
  }

  void begin_hot_bypass_mark() {
    if (active_bypass_count == 0)
      return;
    hot_bypass_gen += 2;
    if (hot_bypass_gen >= 0xFFFFFFFEu) {
      std::fill(hot_bypass_stamp.begin(), hot_bypass_stamp.end(), 0u);
      hot_bypass_gen = 1;
    }
  }

  void mark_bypass_chain_up(unsigned start_p) {
    unsigned const gen = hot_bypass_gen;
    hot_bypass_stamp[start_p] = gen;
    for (unsigned i = parent_off[start_p]; i < parent_off[start_p + 1]; ++i) {
      unsigned const pp = parent_flat[i];
      if (group_bypassed[pp] && hot_bypass_stamp[pp] != gen)
        mark_bypass_chain_up(pp);
    }
  }

  void mark_hot_page_bypass_ancestors(unsigned pid) {
    if (active_bypass_count == 0 || page_bypassed_parents[pid] == 0)
      return;
    unsigned const gen = hot_bypass_gen;
    for (unsigned j = page_group_off[pid]; j < page_group_off[pid + 1]; ++j) {
      unsigned const g = page_group_flat[j];
      if (!group_ready[g] || group_bypassed_parents[g] == 0)
        continue;
      for (unsigned k = parent_off[g]; k < parent_off[g + 1]; ++k) {
        unsigned const p = parent_flat[k];
        if (group_bypassed[p] && hot_bypass_stamp[p] != gen)
          mark_bypass_chain_up(p);
      }
    }
  }

  bool has_hot_bypass_ancestor(unsigned start_p) {
    unsigned const gen = hot_bypass_gen;
    unsigned const st = hot_bypass_stamp[start_p];
    if (st == gen)
      return true;
    unsigned const cold_gen = gen + 1;
    if (st == cold_gen)
      return false;
    for (unsigned i = parent_off[start_p]; i < parent_off[start_p + 1]; ++i) {
      unsigned const pp = parent_flat[i];
      if (group_bypassed[pp] && has_hot_bypass_ancestor(pp)) {
        hot_bypass_stamp[start_p] = gen;
        return true;
      }
    }
    hot_bypass_stamp[start_p] = cold_gen;
    return false;
  }

  bool is_protecting_hot_bypass(unsigned pid) {
    if (active_bypass_count == 0 || page_bypassed_parents[pid] == 0)
      return false;
    for (unsigned j = page_group_off[pid]; j < page_group_off[pid + 1]; ++j) {
      unsigned const g = page_group_flat[j];
      if (!group_ready[g] || group_bypassed_parents[g] == 0)
        continue;
      for (unsigned k = parent_off[g]; k < parent_off[g + 1]; ++k) {
        unsigned const p = parent_flat[k];
        if (group_bypassed[p] && has_hot_bypass_ancestor(p))
          return true;
      }
    }
    return false;
  }

  bool has_any_ready_group(unsigned pid) const {
    return pid < page_count && page_ready_group_count[pid] > 0;
  }
};

struct vm_shared_blocks {
  static constexpr unsigned kBlockWords = 1024u;
  static constexpr unsigned kBlockBytes = 4096u;
  std::vector<unsigned> words;
  unsigned capacity_blocks = 0;
  unsigned used_blocks = 0;
  std::vector<std::pair<unsigned, unsigned>> free_runs;

  explicit vm_shared_blocks(unsigned capacity) {
    capacity_blocks = capacity;
    words.assign(static_cast<std::size_t>(capacity) * kBlockWords + kBlockWords, 0u);
    if (capacity > 0)
      free_runs.push_back({0u, capacity});
  }

  unsigned free_blocks() const {
    unsigned n = 0;
    for (auto const& r : free_runs)
      n += r.second;
    return n;
  }

  bool alloc(unsigned n, unsigned* base_out) {
    for (std::size_t i = 0; i < free_runs.size(); ++i) {
      std::pair<unsigned, unsigned>& r = free_runs[i];
      if (r.second < n)
        continue;
      unsigned const start = r.first;
      *base_out = start;
      r.first += n;
      r.second -= n;
      used_blocks += n;
      if (r.second == 0)
        free_runs.erase(free_runs.begin() + static_cast<std::ptrdiff_t>(i));
      return true;
    }
    return false;
  }

  void give(unsigned base, unsigned n) {
    used_blocks -= n;
    std::size_t i = 0;
    while (i < free_runs.size() && free_runs[i].first < base)
      ++i;
    free_runs.insert(free_runs.begin() + static_cast<std::ptrdiff_t>(i), {base, n});
    std::size_t j = 0;
    while (j + 1 < free_runs.size()) {
      std::pair<unsigned, unsigned>& a = free_runs[j];
      std::pair<unsigned, unsigned>& b = free_runs[j + 1];
      if (a.first + a.second == b.first) {
        a.second += b.second;
        free_runs.erase(free_runs.begin() + static_cast<std::ptrdiff_t>(j + 1));
      } else {
        ++j;
      }
    }
  }
};

struct vm_install_item {
  unsigned page_id = 0;
  std::span<std::uint8_t const> payload;
  unsigned priority = 0;
};

struct vm_admit_cand {
  unsigned page_id = 0;
  unsigned lod = 0;
  unsigned prio = 0;
};

struct vm_batch_stats {
  unsigned installed = 0;
  unsigned evicted = 0;
  unsigned rejected = 0;
  std::vector<unsigned> rejected_ids;
};

struct vm_pool_summary {
  unsigned resident_pages = 0;
  unsigned max_slots = 0;
  unsigned total_pages = 0;
  std::uint64_t resident_geometry_bytes = 0;
  unsigned total_evictions = 0;
  unsigned total_installs = 0;
  int active_bypass_groups = 0;
};

struct vm_page_pool {
  VgmAsset const& asset;
  unsigned max_page_bytes = 0;
  unsigned page_stride_words = 0;
  unsigned max_slots = 0;
  unsigned total_pages = 0;
  unsigned group_bits_word_offset = 0;

  std::vector<unsigned> pool_words;
  std::vector<unsigned> table;
  std::vector<unsigned> page_load_frames;
  std::vector<unsigned> page_last_used;
  std::vector<unsigned> group_requests;

  vm_dag dag;

  std::vector<std::int32_t> page_to_slot;
  std::vector<std::int32_t> slot_to_page;
  std::vector<unsigned> page_priority;
  std::vector<unsigned char> pinned;
  std::vector<unsigned> evicted_at_camera_epoch;
  unsigned camera_epoch = 1;
  unsigned camera_cut_epoch = 0;
  unsigned last_camera_change_frame = 0;
  unsigned last_observed_frame = 0;
  unsigned last_feedback_gpu_frame = 0;

  std::vector<unsigned> free_slots;
  unsigned resident_page_count = 0;
  std::uint64_t resident_geometry_bytes = 0;
  unsigned total_evictions = 0;
  unsigned total_installs = 0;

  std::vector<unsigned char> protected_mark;
  std::vector<unsigned> protected_list;
  std::vector<unsigned char> prev_admitted;
  bool last_admission_clipped = false;
  unsigned ghost_bypass_max_lod = 0;
  std::vector<unsigned char> pending_mark;
  std::vector<unsigned> pending_list;
  std::vector<unsigned char> ready_defer_counts;
  std::vector<unsigned char> decode_inflight;
  std::map<unsigned, std::vector<std::uint8_t>> decode_deferred;
  vm_page_decode_queue decode_queue;
  std::vector<unsigned char> peel_page_state;
  std::vector<unsigned> peel_queue;
  std::vector<unsigned> peel_rem_children;
  std::vector<unsigned> peel_group_gen;
  unsigned peel_gen = 1;
  bool last_has_cooldown_victims = false;
  std::vector<unsigned char> batch_protect;
  std::vector<unsigned char> evict_prot_view;
  vm_shared_blocks* shared = nullptr;
  std::function<bool(unsigned, unsigned)> shared_evict_hook;

  vm_page_pool(VgmAsset const& a, unsigned slot_cap, vm_shared_blocks* shared_pool = nullptr)
      : asset(a),
        table(static_cast<std::size_t>(a.header.total_pages) +
                  std::max(1u, (a.header.total_groups + 15u) >> 4),
            0u),
        dag(a, std::span<unsigned>(
                  table.data() + a.header.total_pages,
                  table.size() - static_cast<std::size_t>(a.header.total_pages))) {
    max_page_bytes = a.header.max_page_bytes;
    page_stride_words = max_page_bytes >> 2;
    shared = shared_pool;
    if (shared)
      page_stride_words = vm_shared_blocks::kBlockWords;
    total_pages = a.header.total_pages;
    unsigned const roots = std::min(a.header.root_page_count, total_pages);
    max_slots = std::min(total_pages, std::max(slot_cap, roots));
    group_bits_word_offset = total_pages;
    std::fill(table.begin(), table.begin() + total_pages, vm_page_not_resident);

    page_load_frames.assign(total_pages, 0u);
    page_last_used.assign(total_pages, 0u);
    group_requests.assign(a.header.total_groups, 0u);
    page_to_slot.assign(total_pages, -1);
    slot_to_page.assign(max_slots, -1);
    page_priority.assign(total_pages, 0u);
    pinned.assign(total_pages, 0);
    evicted_at_camera_epoch.assign(total_pages, 0u);
    protected_mark.assign(total_pages, 0);
    batch_protect.assign(total_pages, 0);
    prev_admitted.assign(total_pages, 0);
    pending_mark.assign(total_pages, 0);
    ready_defer_counts.assign(total_pages, 0);
    decode_inflight.assign(total_pages, 0);
    decode_queue.init(total_pages);
    peel_page_state.assign(total_pages, 0);
    peel_rem_children.assign(dag.group_count, 0);
    peel_group_gen.assign(dag.group_count, 0);
    unsigned max_non_root_lod = 0;
    for (unsigned p = roots; p < total_pages; ++p) {
      unsigned const l = asset.pages[p].lod_level & 0xffu;
      if (l > max_non_root_lod)
        max_non_root_lod = l;
    }
    ghost_bypass_max_lod = max_non_root_lod > 2u ? max_non_root_lod - 2u : 0u;
    if (!shared)
      pool_words.assign(static_cast<std::size_t>(max_slots) * page_stride_words + 4u, 0u);
    for (unsigned s = max_slots; s-- > 0;)
      free_slots.push_back(s);

    std::vector<unsigned> installed_roots;
    for (unsigned r = 0; r < roots; ++r) {
      pinned[r] = 1;
      std::vector<std::uint8_t> payload;
      try {
        payload = decode_vmz8_page(asset, r);
      } catch (...) {
        for (unsigned q : installed_roots) {
          int const slot = remove_page(q);
          if (slot >= 0)
            free_slots.push_back(static_cast<unsigned>(slot));
        }
        throw;
      }
      vm_install_item item{r, payload, 0x0FFFFFFFu};
      vm_batch_stats const bs =
          install_pages_batch(std::span<vm_install_item const>(&item, 1), 0);
      if (bs.installed != 1u) {
        for (unsigned q : installed_roots) {
          int const slot = remove_page(q);
          if (slot >= 0)
            free_slots.push_back(static_cast<unsigned>(slot));
        }
        throw std::runtime_error("virtual_mesh: root page " + ::std::to_string(r) +
                                 " install rejected");
      }
      installed_roots.push_back(r);
    }
  }

  bool is_resident(unsigned page_id) const {
    return page_id < page_to_slot.size() && page_to_slot[page_id] >= 0;
  }

  bool is_group_ready(unsigned group_id) const {
    return group_id < dag.group_count && dag.group_ready[group_id] != 0;
  }

  bool has_bypass_groups() const { return dag.active_bypass_count > 0; }

  bool has_pending_cooldown_victims() const { return last_has_cooldown_victims; }

  bool was_evicted_in_current_epoch(unsigned page_id) const {
    return page_id < evicted_at_camera_epoch.size() &&
        evicted_at_camera_epoch[page_id] == camera_epoch;
  }

  void notify_camera_or_lod_changed(unsigned current_frame, bool is_camera_cut) {
    ++camera_epoch;
    if (is_camera_cut)
      camera_cut_epoch = camera_epoch;
    last_observed_frame = std::max(last_observed_frame, current_frame);
    last_camera_change_frame = std::max(last_observed_frame, last_feedback_gpu_frame);
  }

  void update_feedback_frame(unsigned feedback_frame) {
    last_observed_frame = std::max(last_observed_frame, feedback_frame);
    last_feedback_gpu_frame = std::max(last_feedback_gpu_frame, feedback_frame);
  }

  bool is_page_evictable(unsigned pid) const {
    return !pinned[pid] && dag.page_ready_children[pid] == 0;
  }

  unsigned page_block_count(unsigned pid) const {
    return (asset.pages[pid].decoded_byte_size + vm_shared_blocks::kBlockBytes - 1u) /
        vm_shared_blocks::kBlockBytes;
  }

  bool take_shared_blocks(unsigned pid, unsigned* base_out, unsigned incoming_prio) {
    if (!shared)
      return true;
    unsigned const need = page_block_count(pid);
    if (shared->alloc(need, base_out))
      return true;
    if (shared_evict_hook && shared_evict_hook(need, incoming_prio))
      return shared->alloc(need, base_out);
    return false;
  }

  void release_shared_blocks(unsigned pid) {
    if (!shared || table[pid] == vm_page_not_resident)
      return;
    shared->give(table[pid], page_block_count(pid));
  }

  vm_pool_summary get_summary() const {
    return vm_pool_summary{resident_page_count, max_slots, total_pages,
        resident_geometry_bytes, total_evictions, total_installs,
        dag.active_bypass_count};
  }

  void prepare_evict_hot_marks(unsigned current_frame) {
    if (dag.active_bypass_count == 0)
      return;
    unsigned const ref_frame = last_feedback_gpu_frame;
    bool const is_cut = camera_cut_epoch == camera_epoch;
    unsigned const prev_evict_age = is_cut ? 1u : 2u;
    unsigned const prev_evict_load = is_cut ? 1u : 2u;
    unsigned const cur_evict_age = is_cut ? 2u : 3u;
    unsigned const cur_evict_load = is_cut ? 2u : 3u;
    dag.begin_hot_bypass_mark();
    for (unsigned slot = 0; slot < max_slots; ++slot) {
      if (slot_to_page[slot] < 0)
        continue;
      unsigned const pid = static_cast<unsigned>(slot_to_page[slot]);
      if (pinned[pid] || protected_mark[pid]) {
        dag.mark_hot_page_bypass_ancestors(pid);
        continue;
      }
      unsigned const load_age = current_frame > page_load_frames[pid]
          ? current_frame - page_load_frames[pid] : 0u;
      unsigned const last_used = page_last_used[pid];
      unsigned const age = ref_frame > last_used ? ref_frame - last_used : 0u;
      bool const from_prev_cam = last_camera_change_frame > 0 &&
          page_load_frames[pid] <= last_camera_change_frame &&
          last_used <= last_camera_change_frame;
      if ((current_frame > 16 &&
              load_age < (from_prev_cam ? prev_evict_load : cur_evict_load)) ||
          age < (from_prev_cam ? prev_evict_age : cur_evict_age))
        dag.mark_hot_page_bypass_ancestors(pid);
    }
  }

  bool evict_victim_score(unsigned pid, unsigned current_frame, unsigned incoming_prio,
                          std::span<unsigned char const> protected_pages,
                          double* score_out) {
    unsigned const ref_frame = last_feedback_gpu_frame;
    bool const install_settled =
        static_cast<int>(current_frame) - static_cast<int>(last_camera_change_frame) > 120;
    bool const is_cut = camera_cut_epoch == camera_epoch;
    unsigned const prev_evict_age = is_cut ? 1u : 2u;
    unsigned const prev_evict_load = is_cut ? 1u : 2u;
    unsigned const cur_evict_age = is_cut ? 2u : 3u;
    unsigned const cur_evict_load = is_cut ? 2u : 3u;
    if (protected_pages[pid])
      return false;
    if (!is_page_evictable(pid))
      return false;
    if (dag.active_bypass_count > 0 && dag.is_protecting_hot_bypass(pid))
      return false;
    unsigned const load_age = current_frame > page_load_frames[pid]
        ? current_frame - page_load_frames[pid] : 0u;
    unsigned const last_used = page_last_used[pid];
    unsigned const age = ref_frame > last_used ? ref_frame - last_used : 0u;
    bool const from_prev_cam = last_camera_change_frame > 0 &&
        page_load_frames[pid] <= last_camera_change_frame &&
        last_used <= last_camera_change_frame;
    if (current_frame > 16 &&
        load_age < (from_prev_cam ? prev_evict_load : cur_evict_load))
      return false;
    if (!from_prev_cam && !dag.has_any_ready_group(pid))
      return false;
    unsigned const stale_age = from_prev_cam ? prev_evict_age : cur_evict_age;
    if (age < stale_age && (install_settled || load_age < 7 || incoming_prio == 0 ||
            incoming_prio <= page_priority[pid] * 3u))
      return false;
    double const active_penalty =
        age < stale_age ? 1e11 + static_cast<double>(page_priority[pid]) : 0.0;
    unsigned const tier = std::min(7u, asset.pages[pid].lod_level);
    *score_out = static_cast<double>(tier) * 1e7 +
        static_cast<double>(last_used) + active_penalty;
    return true;
  }

  int remove_page(unsigned pid) {
    unsigned const slot = static_cast<unsigned>(page_to_slot[pid]);
    page_to_slot[pid] = -1;
    slot_to_page[slot] = -1;
    page_priority[pid] = 0;
    evicted_at_camera_epoch[pid] = camera_epoch;
    --resident_page_count;
    resident_geometry_bytes -= asset.pages[pid].decoded_byte_size;
    ++total_evictions;
    release_shared_blocks(pid);
    table[pid] = vm_page_not_resident;
    dag.on_page_evicted(pid, [this](unsigned p) { return is_resident(p); });
    return static_cast<int>(slot);
  }

  int evict_one_lru(unsigned incoming_prio, unsigned current_frame) {
    prepare_evict_hot_marks(current_frame);
    evict_prot_view.assign(protected_mark.begin(), protected_mark.end());
    for (unsigned q = 0; q < total_pages; ++q)
      if (batch_protect[q])
        evict_prot_view[q] = 1;
    int best_page = -1;
    double best_score = 1e300;
    for (unsigned slot = 0; slot < max_slots; ++slot) {
      if (slot_to_page[slot] < 0)
        continue;
      unsigned const pid = static_cast<unsigned>(slot_to_page[slot]);
      double score = 0.0;
      if (!evict_victim_score(pid, current_frame, incoming_prio,
                              std::span<unsigned char const>(evict_prot_view), &score))
        continue;
      if (score < best_score) {
        best_score = score;
        best_page = static_cast<int>(pid);
      }
    }
    if (best_page < 0)
      return -1;
    return remove_page(static_cast<unsigned>(best_page));
  }

  unsigned filter_admissible_candidates(std::span<vm_admit_cand const> candidates,
                                        unsigned& free_left, unsigned committed_all,
                                        unsigned current_frame,
                                        std::span<unsigned char const> protected_pages,
                                        std::vector<unsigned char>& allowed_out,
                                        unsigned* stale_blocks_out = nullptr,
                                        std::vector<unsigned>* active_prios_out = nullptr,
                                        bool scan_only = false) {
    last_observed_frame = std::max(last_observed_frame, current_frame);
    last_has_cooldown_victims = false;
    std::fill(allowed_out.begin(), allowed_out.end(), 0);
    if (candidates.empty() && !scan_only)
      return 0;

    unsigned free_budget = free_left;
    unsigned const ref_frame = last_feedback_gpu_frame;
    bool const admit_settled =
        static_cast<int>(current_frame) - static_cast<int>(last_camera_change_frame) > 24;

    unsigned stale_evictable = 0;
    bool has_cooldown = false;
    std::vector<unsigned> active_evictable_prios;
    peel_queue.clear();
    bool has_stale_parent = false;
    std::vector<unsigned> touched_stale_pages;

    bool const is_cut = camera_cut_epoch == camera_epoch;
    unsigned const prev_admit_age = is_cut ? 1u : 3u;
    unsigned const prev_admit_load = is_cut ? 1u : 3u;
    unsigned const cur_admit_age = is_cut ? 2u : 5u;
    unsigned const cur_admit_load = is_cut ? 2u : 5u;
    bool const check_hot = dag.active_bypass_count > 0;
    if (check_hot) {
      dag.begin_hot_bypass_mark();
      for (unsigned slot = 0; slot < max_slots; ++slot) {
        if (slot_to_page[slot] < 0)
          continue;
        unsigned const pid = static_cast<unsigned>(slot_to_page[slot]);
        if (pinned[pid] || protected_pages[pid]) {
          dag.mark_hot_page_bypass_ancestors(pid);
          continue;
        }
        unsigned const load_age =
            current_frame > page_load_frames[pid] ? current_frame - page_load_frames[pid] : 0u;
        unsigned const last_used = page_last_used[pid];
        unsigned const age = ref_frame > last_used ? ref_frame - last_used : 0u;
        bool const from_prev_cam = last_camera_change_frame > 0 &&
            page_load_frames[pid] <= last_camera_change_frame &&
            last_used <= last_camera_change_frame;
        if ((current_frame > 16 &&
                load_age < (from_prev_cam ? prev_admit_load : cur_admit_load - 1u)) ||
            age < (from_prev_cam ? prev_admit_age : cur_admit_age - 1u))
          dag.mark_hot_page_bypass_ancestors(pid);
      }
    }

    for (unsigned slot = 0; slot < max_slots; ++slot) {
      if (slot_to_page[slot] < 0)
        continue;
      unsigned const pid = static_cast<unsigned>(slot_to_page[slot]);
      if (pinned[pid])
        continue;
      if (protected_pages[pid])
        continue;
      unsigned const load_age =
          current_frame > page_load_frames[pid] ? current_frame - page_load_frames[pid] : 0u;
      unsigned const last_used = page_last_used[pid];
      unsigned const age = ref_frame > last_used ? ref_frame - last_used : 0u;
      bool const evict_now = is_page_evictable(pid);
      bool const from_prev_cam = last_camera_change_frame > 0 &&
          page_load_frames[pid] <= last_camera_change_frame &&
          last_used <= last_camera_change_frame;
      unsigned const min_load_age = from_prev_cam ? prev_admit_load : cur_admit_load;
      unsigned const min_stale_age = from_prev_cam ? prev_admit_age : cur_admit_age;
      if (current_frame > 16 && load_age < min_load_age) {
        if ((from_prev_cam || (last_used > 0 && age > 0)) &&
            (evict_now || asset.pages[pid].lod_level <= 2u))
          has_cooldown = true;
        continue;
      }
      if (!from_prev_cam && !dag.has_any_ready_group(pid))
        continue;
      if (age >= min_stale_age) {
        if (evict_now) {
          if (check_hot && dag.is_protecting_hot_bypass(pid))
            continue;
          ++stale_evictable;
          peel_page_state[pid] = 1;
          peel_queue.push_back(pid);
          touched_stale_pages.push_back(pid);
        } else if (asset.pages[pid].lod_level <= 2u) {
          if (check_hot && dag.is_protecting_hot_bypass(pid))
            continue;
          peel_page_state[pid] = 2;
          has_stale_parent = true;
          touched_stale_pages.push_back(pid);
        }
      } else if (evict_now && !admit_settled && load_age >= 9u &&
                 asset.pages[pid].lod_level == 0u) {
        if (check_hot && dag.is_protecting_hot_bypass(pid))
          continue;
        active_evictable_prios.push_back(page_priority[pid]);
      } else if ((from_prev_cam || (last_used > 0 && age > 0)) &&
                 (evict_now || asset.pages[pid].lod_level <= 2u)) {
        has_cooldown = true;
      }
    }
    last_has_cooldown_victims = has_cooldown;

    if (has_stale_parent && !peel_queue.empty()) {
      unsigned p_gen = ++peel_gen;
      if (p_gen >= 0xFFFFFFFEu) {
        std::fill(peel_group_gen.begin(), peel_group_gen.end(), 0u);
        peel_gen = 1;
        p_gen = 1;
      }
      std::size_t head = 0;
      while (head < peel_queue.size()) {
        unsigned const pid = peel_queue[head++];
        for (unsigned j = dag.page_group_off[pid]; j < dag.page_group_off[pid + 1]; ++j) {
          unsigned const gid = dag.page_group_flat[j];
          if (!dag.group_ready[gid])
            continue;
          for (unsigned k = dag.parent_off[gid]; k < dag.parent_off[gid + 1]; ++k) {
            unsigned const pg = dag.parent_flat[k];
            unsigned rem = peel_group_gen[pg] == p_gen
                ? peel_rem_children[pg]
                : dag.group_ready_children[pg];
            if (rem == 0)
              continue;
            --rem;
            peel_group_gen[pg] = p_gen;
            peel_rem_children[pg] = rem;
            if (rem != 0)
              continue;
            unsigned const ppid = dag.group_page_ids[pg];
            if (ppid >= total_pages || peel_page_state[ppid] != 2)
              continue;
            bool all_zero = true;
            for (unsigned m = dag.page_group_off[ppid]; m < dag.page_group_off[ppid + 1]; ++m) {
              unsigned const og = dag.page_group_flat[m];
              unsigned const o_rem = peel_group_gen[og] == p_gen
                  ? peel_rem_children[og]
                  : dag.group_ready_children[og];
              if (o_rem > 0) {
                all_zero = false;
                break;
              }
            }
            if (all_zero) {
              peel_page_state[ppid] = 1;
              ++stale_evictable;
              peel_queue.push_back(ppid);
            }
          }
        }
      }
    }
    unsigned scan_stale_blocks = 0;
    if (stale_blocks_out != nullptr) {
      for (unsigned p : peel_queue)
        if (peel_page_state[p] == 1)
          scan_stale_blocks += page_block_count(p);
    }
    for (unsigned p : touched_stale_pages)
      peel_page_state[p] = 0;
    peel_queue.clear();
    if (scan_only) {
      if (stale_blocks_out != nullptr)
        *stale_blocks_out = scan_stale_blocks;
      if (active_prios_out != nullptr)
        *active_prios_out = ::std::move(active_evictable_prios);
      return 0;
    }

    unsigned const cap_margin =
        free_budget == 0 ? (is_cut ? 2u : (stale_evictable > 24 ? 4u : 2u)) : 0u;
    unsigned rem_committed = committed_all + cap_margin;
    unsigned const used_free = std::min(free_budget, rem_committed);
    free_budget -= used_free;
    rem_committed -= used_free;
    unsigned const used_stale = std::min(stale_evictable, rem_committed);
    stale_evictable -= used_stale;
    rem_committed -= used_stale;

    std::sort(active_evictable_prios.begin(), active_evictable_prios.end());
    std::size_t active_cursor =
        std::min(active_evictable_prios.size(), static_cast<std::size_t>(rem_committed));

    unsigned admitted = 0;
    for (vm_admit_cand const& c : candidates) {
      if (page_to_slot[c.page_id] >= 0)
        continue;
      if (free_budget > 0) {
        --free_budget;
        allowed_out[c.page_id] = 1;
        ++admitted;
        continue;
      }
      if (evicted_at_camera_epoch[c.page_id] == camera_epoch)
        continue;
      if (stale_evictable > 0) {
        --stale_evictable;
        allowed_out[c.page_id] = 1;
        ++admitted;
        continue;
      }
      if (active_cursor < active_evictable_prios.size() &&
          static_cast<double>(c.prio) >
              static_cast<double>(active_evictable_prios[active_cursor]) * 3.5) {
        ++active_cursor;
        allowed_out[c.page_id] = 1;
        ++admitted;
        continue;
      }
      break;
    }
    free_left = free_budget;
    return admitted;
  }

  vm_batch_stats install_pages_batch(std::span<vm_install_item const> items,
                                     unsigned current_frame,
                                     std::span<unsigned const> extra_protected = {},
                                     bool stamp_rejected = true) {
    vm_batch_stats stats;
    if (items.empty())
      return stats;
    std::vector<vm_install_item> sorted(items.begin(), items.end());
    std::sort(sorted.begin(), sorted.end(),
        [](vm_install_item const& a, vm_install_item const& b) {
          unsigned const da = a.priority > 0 ? 1u : 0u;
          unsigned const db = b.priority > 0 ? 1u : 0u;
          if (db != da)
            return da > db;
          return a.page_id < b.page_id;
        });
    protected_list.clear();
    for (vm_install_item const& it : sorted) {
      if (!protected_mark[it.page_id]) {
        protected_mark[it.page_id] = 1;
        protected_list.push_back(it.page_id);
      }
    }
    for (unsigned p : extra_protected) {
      if (p < total_pages && !protected_mark[p]) {
        protected_mark[p] = 1;
        protected_list.push_back(p);
      }
    }

    std::vector<unsigned> newly_installed;
    for (vm_install_item const& it : sorted) {
      unsigned const pid = it.page_id;
      if (page_to_slot[pid] >= 0)
        continue;
      unsigned const prio = it.priority;
      int slot;
      if (!free_slots.empty()) {
        slot = static_cast<int>(free_slots.back());
        free_slots.pop_back();
      } else {
        slot = evict_one_lru(prio, current_frame);
        if (slot < 0) {
          if (stamp_rejected && prio > 0)
            evicted_at_camera_epoch[pid] = camera_epoch;
          ++stats.rejected;
          stats.rejected_ids.push_back(pid);
          continue;
        }
        ++stats.evicted;
      }
      unsigned base = 0;
      if (shared && !take_shared_blocks(pid, &base, prio)) {
        free_slots.push_back(static_cast<unsigned>(slot));
        if (stamp_rejected && prio > 0)
          evicted_at_camera_epoch[pid] = camera_epoch;
        ++stats.rejected;
        stats.rejected_ids.push_back(pid);
        continue;
      }
      page_to_slot[pid] = slot;
      slot_to_page[slot] = static_cast<std::int32_t>(pid);
      bool const opportunistic = prio == 0;
      page_last_used[pid] = opportunistic ? 0u : std::max(current_frame, last_feedback_gpu_frame);
      page_load_frames[pid] = opportunistic ? 0u : current_frame;
      page_priority[pid] = opportunistic ? 0u : prio;
      ++resident_page_count;
      resident_geometry_bytes += it.payload.size();
      ++total_installs;
      table[pid] = shared ? base : static_cast<unsigned>(slot);
      unsigned* const dst = shared
          ? shared->words.data() +
                static_cast<std::size_t>(base) * vm_shared_blocks::kBlockWords
          : pool_words.data() + static_cast<std::size_t>(slot) * page_stride_words;
      std::memcpy(dst, it.payload.data(), it.payload.size());
      newly_installed.push_back(pid);
    }

    for (unsigned p : protected_list)
      protected_mark[p] = 0;

    if (!newly_installed.empty())
      dag.on_pages_installed(newly_installed,
          [this](unsigned p) { return is_resident(p); });
    stats.installed = static_cast<unsigned>(newly_installed.size());
    return stats;
  }
};

inline bool vm_shared_evict_for_blocks(std::span<vm_page_pool*> pools,
                                       unsigned current_frame, unsigned need_blocks,
                                       unsigned incoming_prio) {
  vm_shared_blocks* shared = pools.empty() ? nullptr : pools.front()->shared;
  if (!shared)
    return false;
  for (vm_page_pool* p : pools)
    p->prepare_evict_hot_marks(current_frame);
  std::vector<std::vector<unsigned char>> prot_views(pools.size());
  for (std::size_t i = 0; i < pools.size(); ++i) {
    vm_page_pool& p = *pools[i];
    prot_views[i].assign(p.protected_mark.begin(), p.protected_mark.end());
    for (unsigned q = 0; q < p.total_pages; ++q)
      if (p.batch_protect[q])
        prot_views[i][q] = 1;
  }
  while (shared->free_blocks() < need_blocks) {
    unsigned best_pool = 0;
    unsigned best_page = 0;
    double best_score = 1e300;
    for (std::size_t i = 0; i < pools.size(); ++i) {
      vm_page_pool& p = *pools[i];
      for (unsigned slot = 0; slot < p.max_slots; ++slot) {
        if (p.slot_to_page[slot] < 0)
          continue;
        unsigned const pid = static_cast<unsigned>(p.slot_to_page[slot]);
        double score = 0.0;
        if (!p.evict_victim_score(pid, current_frame, incoming_prio,
                                  std::span<unsigned char const>(prot_views[i]), &score))
          continue;
        if (score < best_score) {
          best_score = score;
          best_pool = unsigned(i);
          best_page = pid;
        }
      }
    }
    if (best_score >= 1e300)
      return false;
    int const slot = pools[best_pool]->remove_page(best_page);
    if (slot >= 0)
      pools[best_pool]->free_slots.push_back(static_cast<unsigned>(slot));
  }
  return true;
}

inline void vm_shared_compact(std::span<vm_page_pool*> pools, vm_shared_blocks* shared,
                              unsigned need_blocks) {
  if (!shared || shared->free_blocks() < need_blocks)
    return;
  for (auto const& r : shared->free_runs)
    if (r.second >= need_blocks)
      return;
  struct resident_block {
    unsigned pos = 0;
    unsigned dst = 0;
    unsigned len = 0;
    std::size_t pool = 0;
    unsigned pid = 0;
  };
  std::vector<resident_block> resident;
  for (std::size_t i = 0; i < pools.size(); ++i) {
    vm_page_pool& p = *pools[i];
    for (unsigned slot = 0; slot < p.max_slots; ++slot) {
      if (p.slot_to_page[slot] < 0)
        continue;
      unsigned const pid = static_cast<unsigned>(p.slot_to_page[slot]);
      resident.push_back(resident_block{p.table[pid], 0u, p.page_block_count(pid), i, pid});
    }
  }
  ::std::sort(resident.begin(), resident.end(),
              [](resident_block const& a, resident_block const& b) { return a.pos < b.pos; });
  unsigned write_pos = 0;
  bool any_move = false;
  for (auto& rb : resident) {
    rb.dst = write_pos;
    if (rb.dst != rb.pos)
      any_move = true;
    write_pos += rb.len;
  }
  if (!any_move)
    return;
  std::vector<std::vector<unsigned>> temps;
  for (resident_block const& rb : resident) {
    if (rb.dst == rb.pos)
      continue;
    temps.push_back(
        std::vector<unsigned>(static_cast<std::size_t>(rb.len) * vm_shared_blocks::kBlockWords));
    ::std::memcpy(temps.back().data(),
                  shared->words.data() +
                      static_cast<std::size_t>(rb.pos) * vm_shared_blocks::kBlockWords,
                  temps.back().size() * 4u);
  }
  std::size_t t = 0;
  for (resident_block const& rb : resident) {
    if (rb.dst == rb.pos)
      continue;
    ::std::memcpy(shared->words.data() +
                      static_cast<std::size_t>(rb.dst) * vm_shared_blocks::kBlockWords,
                  temps[t].data(), temps[t].size() * 4u);
    ++t;
  }
  shared->free_runs.clear();
  unsigned cursor = 0;
  for (resident_block const& rb : resident) {
    pools[rb.pool]->table[rb.pid] = rb.dst;
    if (rb.dst > cursor)
      shared->free_runs.push_back({cursor, rb.dst - cursor});
    cursor = rb.dst + rb.len;
  }
  if (cursor < shared->capacity_blocks)
    shared->free_runs.push_back({cursor, shared->capacity_blocks - cursor});
}

struct vm_stream_stats {
  unsigned requested_pages = 0;
  unsigned installed = 0;
  unsigned evicted = 0;
  unsigned rejected = 0;
  unsigned blocked = 0;
  unsigned pending_pages = 0;
};

struct vm_pool_demand {
  std::vector<unsigned> prot_list;
  std::vector<unsigned char> page_demanded;
  std::vector<unsigned> page_prio;
  std::vector<unsigned> touched;
  unsigned requested = 0;
  unsigned blocked = 0;
  unsigned stale_blocks = 0;
  std::vector<unsigned> active_prios;
};

inline void vm_admit_append(vm_page_pool& pool, std::span<unsigned const> touched,
                            std::span<unsigned char const> admit_stamp,
                            std::span<unsigned char const> page_demanded) {
  std::fill(pool.prev_admitted.begin(), pool.prev_admitted.end(), 0);
  for (unsigned p : touched) {
    if (!admit_stamp[p])
      continue;
    pool.pending_mark[p] = 1;
    pool.pending_list.push_back(p);
    pool.prev_admitted[p] = 1;
  }
  for (unsigned p : pool.pending_list)
    if (page_demanded[p])
      pool.prev_admitted[p] = 1;
}

inline void vm_collect_demand(vm_page_pool& pool, unsigned current_frame,
                              bool shared_mode, unsigned committed_all,
                              vm_pool_demand& d) {
  unsigned const group_count = pool.dag.group_count;
  unsigned const total_pages = pool.total_pages;

  std::vector<unsigned> raw_req(group_count, 0u);
  for (unsigned g = 0; g < group_count; ++g) {
    raw_req[g] = pool.group_requests[g];
    pool.group_requests[g] = 0u;
  }

  std::vector<unsigned char> prot_mark(total_pages, 0);
  auto protect_page = [&](unsigned pid) {
    if (pid < total_pages && pool.is_resident(pid) && !prot_mark[pid]) {
      prot_mark[pid] = 1;
      d.prot_list.push_back(pid);
      pool.batch_protect[pid] = 1;
    }
  };

  std::vector<unsigned> prop_prio(group_count, 0u);
  std::function<void(unsigned, unsigned)> expand =
      [&](unsigned gid, unsigned prio) {
        if (prio <= prop_prio[gid])
          return;
        prop_prio[gid] = prio;
        for (unsigned i = pool.dag.parent_off[gid]; i < pool.dag.parent_off[gid + 1]; ++i) {
          unsigned const pg = pool.dag.parent_flat[i];
          if (!pool.dag.group_ready[pg])
            expand(pg, prio < 0x0FFFFFFFu ? prio + 1u : 0x0FFFFFFFu);
          else
            protect_page(pool.dag.group_page_ids[pg]);
        }
      };
  for (unsigned g = 0; g < group_count; ++g) {
    unsigned const req_p = raw_req[g] & 0x0FFFFFFFu;
    if (req_p == 0)
      continue;
    if (!pool.dag.group_ready[g])
      expand(g, req_p);
  }

  bool const tight = static_cast<std::uint64_t>(pool.max_slots) * 100u <
      static_cast<std::uint64_t>(total_pages) * 45u;
  int const bypass_cap = tight ? -1 : static_cast<int>(pool.ghost_bypass_max_lod);
  bool const enforce_admitted = pool.free_slots.empty() && pool.last_admission_clipped;

  std::vector<unsigned> cand;
  if (pool.dag.topo_order == 1) {
    for (unsigned g = group_count; g-- > 0;)
      if (raw_req[g] != 0 || prop_prio[g] != 0)
        cand.push_back(g);
  } else {
    for (unsigned g = 0; g < group_count; ++g)
      if (raw_req[g] != 0 || prop_prio[g] != 0)
        cand.push_back(g);
  }

  std::vector<unsigned> eff_prio(group_count, 0u);
  for (unsigned g : cand)
    eff_prio[g] = std::max(raw_req[g] & 0x0FFFFFFFu, prop_prio[g]);

  std::vector<unsigned char> cov_stamp(group_count, 0);

  std::vector<unsigned char> ch_bypassed(group_count, 0);
  d.page_prio.assign(total_pages, 0u);
  d.page_demanded.assign(total_pages, 0);

  for (unsigned g : cand) {
    unsigned const prio = eff_prio[g];
    if (prio == 0)
      continue;
    unsigned const page = pool.dag.group_page_ids[g];
    bool const is_res = page < total_pages && pool.is_resident(page);
    if (pool.dag.group_ready[g]) {
      if (is_res)
        protect_page(page);
      cov_stamp[g] = 1;
      continue;
    }
    bool bypassed = false;
    bool const direct = (raw_req[g] & 0x80000000u) != 0;
    if (pool.dag.topo_order != 0 && !direct && prop_prio[g] > 0 &&
        pool.dag.can_bypass[g] &&
        static_cast<int>(pool.dag.group_lod[g]) <= bypass_cap && !is_res &&
        !(page < total_pages && pool.pending_mark[page])) {
      bool all_ok = pool.dag.child_off[g + 1] > pool.dag.child_off[g];
      for (unsigned k = pool.dag.child_off[g]; k < pool.dag.child_off[g + 1]; ++k) {
        unsigned const cg = pool.dag.child_flat[k];
        bool const cg_ready = pool.dag.group_ready[cg] != 0;
        if (cov_stamp[cg] == 0 && !cg_ready) {
          all_ok = false;
          break;
        }
        if (!cg_ready && !ch_bypassed[cg]) {
          unsigned const cg_page = pool.dag.group_page_ids[cg];
          bool const cg_res = cg_page < total_pages && pool.is_resident(cg_page);
          if (!cg_res) {
            if (pool.was_evicted_in_current_epoch(cg_page)) {
              all_ok = false;
              break;
            }
            if (enforce_admitted && !pool.prev_admitted[cg_page] &&
                !(cg_page < total_pages && pool.pending_mark[cg_page])) {
              all_ok = false;
              break;
            }
          }
        }
      }
      if (all_ok) {
        bypassed = true;
        ch_bypassed[g] = 1;
        for (unsigned k = pool.dag.child_off[g]; k < pool.dag.child_off[g + 1]; ++k) {
          unsigned const cg_page = pool.dag.group_page_ids[pool.dag.child_flat[k]];
          if (cg_page < total_pages && pool.is_resident(cg_page))
            protect_page(cg_page);
        }
      }
    }
    if (!bypassed) {
      if (is_res) {
        protect_page(page);
      } else if (page < total_pages) {
        if (prio > d.page_prio[page])
          d.page_prio[page] = prio;
        d.page_demanded[page] = 1;
      }
    }
    cov_stamp[g] = 1;
  }

  for (unsigned p : pool.pending_list) {
    for (unsigned j = pool.dag.page_group_off[p]; j < pool.dag.page_group_off[p + 1]; ++j) {
      unsigned const g = pool.dag.page_group_flat[j];
      for (unsigned k = pool.dag.parent_off[g]; k < pool.dag.parent_off[g + 1]; ++k) {
        unsigned const ppid = pool.dag.group_page_ids[pool.dag.parent_flat[k]];
        protect_page(ppid);
      }
    }
  }

  unsigned raw_count = 0;
  for (unsigned p = 0; p < total_pages; ++p) {
    if (!d.page_demanded[p] || pool.is_resident(p))
      continue;
    ++raw_count;
    if (!pool.pending_mark[p])
      d.touched.push_back(p);
  }
  d.requested = raw_count;

  std::sort(d.touched.begin(), d.touched.end(), [&](unsigned a, unsigned b) {
    if (d.page_prio[a] != d.page_prio[b])
      return d.page_prio[a] > d.page_prio[b];
    unsigned const la = pool.asset.pages[a].lod_level;
    unsigned const lb = pool.asset.pages[b].lod_level;
    if (la != lb)
      return la > lb;
    return a < b;
  });

  if (shared_mode) {
    std::vector<unsigned char> no_stamp;
    std::vector<vm_admit_cand> no_cands;
    unsigned no_free = 0;
    pool.filter_admissible_candidates(
        std::span<vm_admit_cand const>(no_cands), no_free, 0u, current_frame,
        std::span<unsigned char const>(prot_mark), no_stamp, &d.stale_blocks,
        &d.active_prios, true);
    return;
  }

  std::vector<unsigned char> admit_stamp(total_pages, 0);
  std::vector<vm_admit_cand> cands;
  cands.reserve(d.touched.size());
  for (unsigned p : d.touched)
    cands.push_back(vm_admit_cand{p, pool.asset.pages[p].lod_level, d.page_prio[p]});
  unsigned free_left = static_cast<unsigned>(pool.free_slots.size());
  unsigned const admitted_count = pool.filter_admissible_candidates(
      std::span<vm_admit_cand const>(cands), free_left, committed_all, current_frame,
      std::span<unsigned char const>(prot_mark), admit_stamp);
  d.blocked = static_cast<unsigned>(d.touched.size()) - admitted_count;
  pool.last_admission_clipped =
      !d.touched.empty() && admitted_count < static_cast<unsigned>(d.touched.size());
  vm_admit_append(pool, d.touched, admit_stamp, d.page_demanded);
}

struct vm_pending_entry {
  unsigned asset = 0;
  unsigned pid = 0;
  unsigned prio = 0;
  unsigned lod = 0;
  bool demanded = false;
};

inline void vm_install_selected(vm_page_pool& pool, unsigned current_frame,
                                std::span<unsigned const> selected,
                                std::span<unsigned const> prot,
                                std::span<unsigned char const> page_demanded,
                                std::span<unsigned const> page_prio, vm_stream_stats& stats) {
  std::vector<std::vector<std::uint8_t>> payloads;
  std::vector<vm_install_item> items;
  std::vector<unsigned> kept_selected;
  payloads.reserve(selected.size());
  items.reserve(selected.size());
  kept_selected.reserve(selected.size());
  for (unsigned pid : selected) {
    unsigned const prio = page_demanded[pid] ? std::max(1u, page_prio[pid]) : 0u;
    try {
      payloads.push_back(decode_vmz8_page(pool.asset, pid));
    } catch (std::exception const&) {
      ++stats.rejected;
      pool.pending_mark[pid] = 0;
      pool.ready_defer_counts[pid] = 0;
      continue;
    }
    items.push_back(vm_install_item{pid, payloads.back(), prio});
    kept_selected.push_back(pid);
  }
  vm_batch_stats const bs = pool.install_pages_batch(
      std::span<vm_install_item const>(items), current_frame, prot, false);
  stats.installed += bs.installed;
  stats.evicted += bs.evicted;
  stats.rejected += bs.rejected;
  if (!bs.rejected_ids.empty()) {
    std::vector<unsigned char> rej_stamp(pool.total_pages, 0);
    for (unsigned pid : bs.rejected_ids)
      rej_stamp[pid] = 1;
    for (unsigned pid : kept_selected) {
      if (!rej_stamp[pid]) {
        pool.pending_mark[pid] = 0;
        pool.ready_defer_counts[pid] = 0;
        continue;
      }
      unsigned const defers = pool.ready_defer_counts[pid];
      bool const still_demanded = page_demanded[pid] != 0;
      if (still_demanded && defers < 24) {
        pool.ready_defer_counts[pid] = static_cast<unsigned char>(defers + 1);
        continue;
      }
      pool.pending_mark[pid] = 0;
      pool.ready_defer_counts[pid] = 0;
      if (still_demanded)
        pool.evicted_at_camera_epoch[pid] = pool.camera_epoch;
    }
  } else {
    for (unsigned pid : kept_selected) {
      pool.pending_mark[pid] = 0;
      pool.ready_defer_counts[pid] = 0;
    }
  }
  std::vector<unsigned> kept;
  kept.reserve(pool.pending_list.size());
  for (unsigned p : pool.pending_list)
    if (pool.pending_mark[p])
      kept.push_back(p);
  pool.pending_list.swap(kept);
}

inline bool vm_drop_pending(vm_page_pool& pool, unsigned pid) {
  std::size_t const n = pool.pending_list.size();
  for (std::size_t i = 0; i < n; ++i) {
    if (pool.pending_list[i] != pid)
      continue;
    pool.pending_list[i] = pool.pending_list.back();
    pool.pending_list.pop_back();
    return true;
  }
  return false;
}

inline vm_stream_stats vm_stream_step_global(std::span<vm_page_pool*> pools,
                                             unsigned current_frame, unsigned budget) {
  vm_stream_stats stats;
  if (pools.empty())
    return stats;
  bool const shared_mode = pools.front()->shared != nullptr;
  unsigned committed_all = 0;
  if (!shared_mode) {
    for (vm_page_pool* p : pools)
      committed_all += static_cast<unsigned>(p->pending_list.size());
  }
  std::vector<vm_pool_demand> demands(pools.size());
  for (std::size_t i = 0; i < pools.size(); ++i) {
    vm_collect_demand(*pools[i], current_frame, shared_mode, committed_all, demands[i]);
    stats.requested_pages += demands[i].requested;
    stats.blocked += demands[i].blocked;
  }

  std::vector<vm_pending_entry> all;
  for (std::size_t i = 0; i < pools.size(); ++i) {
    vm_page_pool& pool = *pools[i];
    for (unsigned pid : pool.pending_list) {
      bool const demanded = demands[i].page_demanded[pid] != 0;
      all.push_back(vm_pending_entry{unsigned(i), pid,
          demanded ? std::max(1u, demands[i].page_prio[pid]) : 0u,
          pool.asset.pages[pid].lod_level, demanded});
    }
    if (shared_mode) {
      for (unsigned pid : demands[i].touched)
        all.push_back(vm_pending_entry{unsigned(i), pid,
            std::max(1u, demands[i].page_prio[pid]),
            pool.asset.pages[pid].lod_level, true});
    }
  }
  unsigned const n_assets = unsigned(pools.size());
  unsigned const rr = current_frame % n_assets;
  std::sort(all.begin(), all.end(), [&](vm_pending_entry const& a, vm_pending_entry const& b) {
    if (a.demanded != b.demanded)
      return a.demanded > b.demanded;
    if (a.prio != b.prio)
      return a.prio > b.prio;
    if (a.lod != b.lod)
      return a.lod > b.lod;
    unsigned const ra = (a.asset + rr) % n_assets;
    unsigned const rb = (b.asset + rr) % n_assets;
    if (ra != rb)
      return ra < rb;
    return a.pid < b.pid;
  });
  unsigned const take =
      static_cast<unsigned>(std::min<std::size_t>(all.size(), budget));

  std::vector<std::vector<unsigned char>> stamps;
  if (shared_mode) {
    vm_shared_blocks* shared = pools.front()->shared;
    unsigned committed_blocks = 0;
    for (vm_page_pool* p : pools)
      for (unsigned pid : p->pending_list)
        committed_blocks += p->page_block_count(pid);
    unsigned free_left = shared->free_blocks();
    free_left = committed_blocks >= free_left ? 0u : free_left - committed_blocks;
    unsigned stale_left = 0;
    std::vector<unsigned> active_prios;
    for (vm_pool_demand const& d : demands) {
      stale_left += d.stale_blocks;
      active_prios.insert(active_prios.end(), d.active_prios.begin(),
                          d.active_prios.end());
    }
    ::std::sort(active_prios.begin(), active_prios.end());
    stamps.assign(pools.size(), std::vector<unsigned char>());
    for (std::size_t i = 0; i < pools.size(); ++i)
      stamps[i].assign(pools[i]->total_pages, 0);
    std::size_t active_cursor = 0;
    for (unsigned i = 0; i < take; ++i) {
      vm_pending_entry const& e = all[i];
      vm_page_pool& pool = *pools[e.asset];
      if (pool.pending_mark[e.pid])
        continue;
      unsigned const blocks = pool.page_block_count(e.pid);
      bool ok = false;
      if (blocks <= free_left) {
        free_left -= blocks;
        ok = true;
      } else if (blocks <= stale_left) {
        stale_left -= blocks;
        ok = true;
      } else if (active_cursor < active_prios.size() &&
                 static_cast<double>(e.prio) >
                     static_cast<double>(active_prios[active_cursor]) * 3.5) {
        ++active_cursor;
        ok = true;
      }
      if (ok)
        stamps[e.asset][e.pid] = 1;
    }
    for (std::size_t i = 0; i < pools.size(); ++i) {
      unsigned admitted_new = 0;
      for (unsigned pid : demands[i].touched)
        if (stamps[i][pid])
          ++admitted_new;
      unsigned const blocked_i =
          static_cast<unsigned>(demands[i].touched.size()) - admitted_new;
      stats.blocked += blocked_i;
      pools[i]->last_admission_clipped =
          !demands[i].touched.empty() && blocked_i > 0;
      vm_admit_append(*pools[i], demands[i].touched,
                      std::span<unsigned char const>(stamps[i]),
                      std::span<unsigned char const>(demands[i].page_demanded));
    }
  }

  std::vector<std::vector<unsigned>> per_asset(n_assets);
  for (unsigned i = 0; i < take; ++i) {
    vm_pending_entry const& e = all[i];
    if (shared_mode && !pools[e.asset]->pending_mark[e.pid] && !stamps[e.asset][e.pid])
      continue;
    per_asset[e.asset].push_back(e.pid);
  }
  for (std::size_t i = 0; i < pools.size(); ++i) {
    if (per_asset[i].empty())
      continue;
    vm_install_selected(*pools[i], current_frame,
                        std::span<unsigned const>(per_asset[i]),
                        std::span<unsigned const>(demands[i].prot_list),
                        std::span<unsigned char const>(demands[i].page_demanded),
                        std::span<unsigned const>(demands[i].page_prio), stats);
  }
  for (vm_page_pool* p : pools)
    std::fill(p->batch_protect.begin(), p->batch_protect.end(), 0);
  stats.pending_pages = 0;
  for (vm_page_pool* p : pools)
    stats.pending_pages += static_cast<unsigned>(p->pending_list.size());
  return stats;
}

inline vm_stream_stats vm_stream_step(vm_page_pool& pool, unsigned current_frame,
                                      unsigned budget) {
  std::vector<vm_page_pool*> one{&pool};
  return vm_stream_step_global(std::span<vm_page_pool*>(one), current_frame, budget);
}

inline unsigned vm_drain_decodes(vm_page_pool& pool) {
  unsigned rejected = 0;
  for (vm_page_decode_queue::result& r : pool.decode_queue.drain()) {
    if (r.page_id >= pool.total_pages)
      continue;
    pool.decode_inflight[r.page_id] = 0;
    if (r.failed) {
      pool.pending_mark[r.page_id] = 0;
      pool.pending_list.erase(
          ::std::remove(pool.pending_list.begin(), pool.pending_list.end(),
                        r.page_id),
          pool.pending_list.end());
      pool.ready_defer_counts[r.page_id] = 0;
      pool.decode_deferred.erase(r.page_id);
      ++rejected;
    } else {
      pool.decode_deferred[r.page_id] = ::std::move(r.payload);
    }
  }
  return rejected;
}

inline vm_stream_stats vm_stream_step_async(std::span<vm_page_pool*> pools,
                                            std::span<VgmAsset const* const> assets,
                                            unsigned current_frame, unsigned budget) {
  vm_stream_stats stats;
  if (pools.empty())
    return stats;
  bool const shared_mode = pools.front()->shared != nullptr;
  unsigned committed_all = 0;
  if (!shared_mode) {
    for (vm_page_pool* p : pools)
      committed_all += static_cast<unsigned>(p->pending_list.size());
  }
  std::vector<vm_pool_demand> demands(pools.size());
  for (std::size_t i = 0; i < pools.size(); ++i) {
    vm_collect_demand(*pools[i], current_frame, shared_mode, committed_all, demands[i]);
    stats.requested_pages += demands[i].requested;
    stats.blocked += demands[i].blocked;
  }

  for (vm_page_pool* p : pools)
    stats.rejected += vm_drain_decodes(*p);

  std::vector<vm_pending_entry> all;
  for (std::size_t i = 0; i < pools.size(); ++i) {
    vm_page_pool& pool = *pools[i];
    for (unsigned pid : pool.pending_list) {
      bool const demanded = demands[i].page_demanded[pid] != 0;
      all.push_back(vm_pending_entry{unsigned(i), pid,
          demanded ? std::max(1u, demands[i].page_prio[pid]) : 0u,
          pool.asset.pages[pid].lod_level, demanded});
    }
    if (shared_mode) {
      for (unsigned pid : demands[i].touched)
        all.push_back(vm_pending_entry{unsigned(i), pid,
            std::max(1u, demands[i].page_prio[pid]),
            pool.asset.pages[pid].lod_level, true});
    }
  }
  unsigned const n_assets = unsigned(pools.size());
  unsigned const rr = current_frame % n_assets;
  ::std::sort(all.begin(), all.end(), [&](vm_pending_entry const& a,
                                          vm_pending_entry const& b) {
    if (a.demanded != b.demanded)
      return a.demanded > b.demanded;
    if (a.prio != b.prio)
      return a.prio > b.prio;
    if (a.lod != b.lod)
      return a.lod > b.lod;
    unsigned const ra = (a.asset + rr) % n_assets;
    unsigned const rb = (b.asset + rr) % n_assets;
    if (ra != rb)
      return ra < rb;
    return a.pid < b.pid;
  });
  unsigned const take =
      static_cast<unsigned>(std::min<std::size_t>(all.size(), budget));

  std::vector<std::vector<unsigned char>> stamps;
  if (shared_mode) {
    vm_shared_blocks* shared = pools.front()->shared;
    unsigned committed_blocks = 0;
    for (vm_page_pool* p : pools)
      for (unsigned pid : p->pending_list)
        committed_blocks += p->page_block_count(pid);
    unsigned free_left = shared->free_blocks();
    free_left = committed_blocks >= free_left ? 0u : free_left - committed_blocks;
    unsigned stale_left = 0;
    std::vector<unsigned> active_prios;
    for (vm_pool_demand const& d : demands) {
      stale_left += d.stale_blocks;
      active_prios.insert(active_prios.end(), d.active_prios.begin(),
                          d.active_prios.end());
    }
    ::std::sort(active_prios.begin(), active_prios.end());
    stamps.assign(pools.size(), std::vector<unsigned char>());
    for (std::size_t i = 0; i < pools.size(); ++i)
      stamps[i].assign(pools[i]->total_pages, 0);
    std::size_t active_cursor = 0;
    for (unsigned i = 0; i < take; ++i) {
      vm_pending_entry const& e = all[i];
      vm_page_pool& pool = *pools[e.asset];
      if (pool.pending_mark[e.pid])
        continue;
      unsigned const blocks = pool.page_block_count(e.pid);
      bool ok = false;
      if (blocks <= free_left) {
        free_left -= blocks;
        ok = true;
      } else if (blocks <= stale_left) {
        stale_left -= blocks;
        ok = true;
      } else if (active_cursor < active_prios.size() &&
                 static_cast<double>(e.prio) >
                     static_cast<double>(active_prios[active_cursor]) * 3.5) {
        ++active_cursor;
        ok = true;
      }
      if (ok)
        stamps[e.asset][e.pid] = 1;
    }
    for (std::size_t i = 0; i < pools.size(); ++i) {
      unsigned admitted_new = 0;
      for (unsigned pid : demands[i].touched)
        if (stamps[i][pid])
          ++admitted_new;
      unsigned const blocked_i =
          static_cast<unsigned>(demands[i].touched.size()) - admitted_new;
      stats.blocked += blocked_i;
      pools[i]->last_admission_clipped =
          !demands[i].touched.empty() && blocked_i > 0;
      vm_admit_append(*pools[i], demands[i].touched,
                      std::span<unsigned char const>(stamps[i]),
                      std::span<unsigned char const>(demands[i].page_demanded));
    }
  }

  std::vector<std::vector<vm_install_item>> per_asset(n_assets);
  std::vector<std::vector<unsigned>> per_asset_pending(n_assets);
  for (unsigned i = 0; i < take; ++i) {
    vm_pending_entry const& e = all[i];
    vm_page_pool& pool = *pools[e.asset];
    if (!pool.pending_mark[e.pid])
      continue;
    unsigned const prio = e.demanded ? std::max(1u, e.prio) : 0u;
    auto deferred = pool.decode_deferred.find(e.pid);
    if (deferred != pool.decode_deferred.end()) {
      per_asset[e.asset].push_back(
          vm_install_item{e.pid, deferred->second, prio});
      per_asset_pending[e.asset].push_back(e.pid);
      continue;
    }
    if (pool.decode_inflight[e.pid])
      continue;
    if (e.asset >= assets.size() || !assets[e.asset])
      continue;
    if (!pool.decode_queue.submit(*assets[e.asset], e.asset, e.pid)) {
      vm_drop_pending(pool, e.pid);
      pool.pending_mark[e.pid] = 0;
      pool.ready_defer_counts[e.pid] = 0;
      ++stats.rejected;
      continue;
    }
    pool.decode_inflight[e.pid] = 1;
  }

  for (std::size_t i = 0; i < pools.size(); ++i) {
    vm_page_pool& pool = *pools[i];
    if (per_asset[i].empty())
      continue;
    vm_batch_stats const bs = pool.install_pages_batch(
        std::span<vm_install_item const>(per_asset[i]), current_frame,
        std::span<unsigned const>(demands[i].prot_list), false);
    stats.installed += bs.installed;
    stats.evicted += bs.evicted;
    stats.rejected += bs.rejected;
    std::vector<unsigned char> rej_stamp(pool.total_pages, 0);
    for (unsigned pid : bs.rejected_ids)
      rej_stamp[pid] = 1;
    for (std::size_t j = 0; j < per_asset[i].size(); ++j) {
      unsigned const pid = per_asset_pending[i][j];
      pool.decode_inflight[pid] = 0;
      if (!rej_stamp[pid]) {
        pool.decode_deferred.erase(pid);
        vm_drop_pending(pool, pid);
        pool.pending_mark[pid] = 0;
        pool.ready_defer_counts[pid] = 0;
        continue;
      }
      unsigned const defers = pool.ready_defer_counts[pid];
      bool const still_demanded = demands[i].page_demanded[pid] != 0;
      if (still_demanded && defers < 24) {
        pool.ready_defer_counts[pid] = static_cast<unsigned char>(defers + 1);
        continue;
      }
      pool.decode_deferred.erase(pid);
      vm_drop_pending(pool, pid);
      pool.pending_mark[pid] = 0;
      pool.ready_defer_counts[pid] = 0;
      if (still_demanded)
        pool.evicted_at_camera_epoch[pid] = pool.camera_epoch;
    }
    std::vector<unsigned> kept;
    kept.reserve(pool.pending_list.size());
    for (unsigned p : pool.pending_list)
      if (pool.pending_mark[p])
        kept.push_back(p);
    pool.pending_list.swap(kept);
  }

  for (vm_page_pool* p : pools)
    std::fill(p->batch_protect.begin(), p->batch_protect.end(), 0);
  stats.pending_pages = 0;
  for (vm_page_pool* p : pools)
    stats.pending_pages += static_cast<unsigned>(p->pending_list.size());
  return stats;
}

}
