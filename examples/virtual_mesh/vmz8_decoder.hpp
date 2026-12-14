#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "vgm_asset.hpp"

namespace virtual_mesh {
namespace vmz8_detail {

inline std::uint8_t vmz8_wire_u8(std::span<std::uint8_t const> wire, std::size_t pos,
                                 std::size_t end) {
  if (pos >= end || end > wire.size())
    throw std::runtime_error("vmz8 page decode: stream read beyond stream end");
  return wire[pos];
}

inline std::int32_t vmz8_imul(std::int32_t a, std::int32_t b) {
  return static_cast<std::int32_t>(static_cast<std::uint32_t>(a) * static_cast<std::uint32_t>(b));
}

inline std::int32_t vmz8_ceil_log2(std::int32_t n) {
  if (n <= 1)
    return 0;
  return 32 - std::countl_zero<std::uint32_t>(static_cast<std::uint32_t>(n - 1));
}

inline std::int32_t vmz8_round_div_exact(std::int32_t num, std::int32_t den) {
  const std::int32_t half = den >> 1;
  return (num >= 0 ? num + half : num - half) / den;
}

inline std::int32_t vmz8_zigzag(std::int32_t u) {
  return (u >> 1) ^ -(u & 1);
}

inline std::int32_t vmz8_div_trunc_i32(std::int64_t num, std::int64_t den) {
  return std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(num / den));
}

struct vmz8_scratch {
  std::vector<std::int32_t> sc_gx, sc_gy, sc_gz;
  std::vector<std::uint8_t> sc_cav;
  std::vector<std::uint8_t> sc_idx, sc_rot_idx;
  std::vector<std::uint8_t> sc_eb_u, sc_eb_v;
  std::vector<std::int16_t> sc_eb_prev, sc_eb_next;
  std::vector<std::int16_t> sc_he_opp;
  std::vector<std::uint8_t> sc_is_bnd;
  std::vector<std::uint8_t> sc_par_cnt;
  std::vector<std::uint8_t> sc_par_a, sc_par_b, sc_par_c;
  std::vector<std::uint8_t> sc_adj_cnt;
  std::vector<std::uint8_t> sc_adj_v;
  std::vector<std::int32_t> sc_dnx, sc_dny;
  std::vector<std::int32_t> sc_u16, sc_v16;

  std::vector<std::int32_t> ht_head, ht_gen;
  std::int32_t cur_gen = 1;
  std::int32_t num_sv = 0;
  std::size_t sv_cap = 0;
  std::vector<std::int32_t> sv_next, sv_key_lo, sv_key_hi, sv_gx, sv_gy, sv_gz;
  std::vector<std::uint8_t> sv_cav, sv_has_attr, sv_nx, sv_ny, sv_has_nor;
  std::vector<std::uint16_t> sv_u, sv_v;
  std::vector<std::uint16_t> sv_geo_cnt;
  std::vector<double> sv_geo_x, sv_geo_y, sv_geo_z;
  std::vector<std::uint8_t> sv_rev_next_cnt, sv_rev_prev_cnt;
  std::vector<std::int32_t> sv_rev_next, sv_rev_prev;

  std::size_t cl_cap = 0;
  std::vector<std::int32_t> cl_nv, cl_nt, cl_max_tri_delta, cl_v_off, cl_t_off;
  std::vector<std::int32_t> cl_min_x, cl_max_x, cl_min_y, cl_max_y, cl_min_z, cl_max_z;
  std::vector<std::int32_t> cl_min_u, cl_max_u, cl_min_v, cl_max_v;

  std::size_t v_cap = 0;
  std::vector<std::int32_t> v_gx, v_gy, v_gz, v_seam_id;
  std::vector<std::uint16_t> v_u16, v_v16;
  std::vector<std::uint8_t> v_cav, v_is_bnd, v_adj_cnt;
  std::vector<std::uint8_t> v_adj_v;
  std::vector<double> v_gnx, v_gny, v_gnz;

  std::size_t t_cap = 0;
  std::vector<std::uint8_t> v_rot_idx;

  std::vector<std::uint8_t> bnd_from_cnt, bnd_to_cnt;
  std::vector<std::uint8_t> bnd_from, bnd_to;
  std::vector<std::uint8_t> bnd_edge_u, bnd_edge_v;
  std::vector<std::int32_t> cl_seam_tmp;
  std::vector<std::int32_t> cand_tmp;
  std::int32_t bnd_edge_cnt = 0;

  std::array<std::size_t, 19> stream_end{};
  std::size_t eb_pos = 0, ex_pos = 0, zip_pos = 0, seam_attr_pos = 0, seam_nor_pos = 0;
  std::size_t dxp_pos = 0, dyp_pos = 0, dzp_pos = 0, dxo_pos = 0, dyo_pos = 0, dzo_pos = 0;
  std::size_t nx_int_pos = 0, ny_int_pos = 0, nx_bnd_pos = 0, ny_bnd_pos = 0;
  std::size_t cav_pos = 0;
  std::size_t uv_u_pos = 0, uv_v_pos = 0;
  std::size_t rb_pos = 0;
  std::uint32_t rb_acc = 0;
  std::int32_t rb_cnt = 0;

  std::int32_t st_min_x = 0, st_max_x = 0, st_min_y = 0, st_max_y = 0, st_min_z = 0, st_max_z = 0;
  std::int32_t st_min_u = 0, st_max_u = 0, st_min_v = 0, st_max_v = 0;
};

inline void vmz8_scratch_init(vmz8_scratch& s, std::size_t cl_count, std::size_t tot_v,
                              std::size_t tot_t) {
  s.sc_gx.assign(256, 0);
  s.sc_gy.assign(256, 0);
  s.sc_gz.assign(256, 0);
  s.sc_cav.assign(256, 0);
  s.sc_idx.assign(384, 0);
  s.sc_rot_idx.assign(384, 0);
  s.sc_eb_u.assign(512, 0);
  s.sc_eb_v.assign(512, 0);
  s.sc_eb_prev.assign(512, 0);
  s.sc_eb_next.assign(512, 0);
  s.sc_he_opp.assign(65536, -1);
  s.sc_is_bnd.assign(256, 0);
  s.sc_par_cnt.assign(256, 0);
  s.sc_par_a.assign(1024, 0);
  s.sc_par_b.assign(1024, 0);
  s.sc_par_c.assign(1024, 0);
  s.sc_adj_cnt.assign(256, 0);
  s.sc_adj_v.assign(2048, 0);
  s.sc_dnx.assign(256, 0);
  s.sc_dny.assign(256, 0);
  s.sc_u16.assign(256, 0);
  s.sc_v16.assign(256, 0);
  s.ht_head.assign(8192, 0);
  s.ht_gen.assign(8192, 0);
  s.cur_gen = 1;
  s.num_sv = 0;
  s.sv_cap = 4096;
  while (s.sv_cap < tot_v)
    s.sv_cap <<= 1;
  s.sv_next.assign(s.sv_cap, 0);
  s.sv_key_lo.assign(s.sv_cap, 0);
  s.sv_key_hi.assign(s.sv_cap, 0);
  s.sv_gx.assign(s.sv_cap, 0);
  s.sv_gy.assign(s.sv_cap, 0);
  s.sv_gz.assign(s.sv_cap, 0);
  s.sv_cav.assign(s.sv_cap, 0);
  s.sv_has_attr.assign(s.sv_cap, 0);
  s.sv_u.assign(s.sv_cap, 0);
  s.sv_v.assign(s.sv_cap, 0);
  s.sv_nx.assign(s.sv_cap, 0);
  s.sv_ny.assign(s.sv_cap, 0);
  s.sv_has_nor.assign(s.sv_cap, 0);
  s.sv_geo_cnt.assign(s.sv_cap, 0);
  s.sv_geo_x.assign(s.sv_cap, 0.0);
  s.sv_geo_y.assign(s.sv_cap, 0.0);
  s.sv_geo_z.assign(s.sv_cap, 0.0);
  s.sv_rev_next_cnt.assign(s.sv_cap, 0);
  s.sv_rev_prev_cnt.assign(s.sv_cap, 0);
  s.sv_rev_next.assign(s.sv_cap * 4u, 0);
  s.sv_rev_prev.assign(s.sv_cap * 4u, 0);
  s.cl_cap = 128;
  while (s.cl_cap < cl_count)
    s.cl_cap <<= 1;
  s.cl_nv.assign(s.cl_cap, 0);
  s.cl_nt.assign(s.cl_cap, 0);
  s.cl_max_tri_delta.assign(s.cl_cap, 0);
  s.cl_v_off.assign(s.cl_cap, 0);
  s.cl_t_off.assign(s.cl_cap, 0);
  s.cl_min_x.assign(s.cl_cap, 0);
  s.cl_max_x.assign(s.cl_cap, 0);
  s.cl_min_y.assign(s.cl_cap, 0);
  s.cl_max_y.assign(s.cl_cap, 0);
  s.cl_min_z.assign(s.cl_cap, 0);
  s.cl_max_z.assign(s.cl_cap, 0);
  s.cl_min_u.assign(s.cl_cap, 0);
  s.cl_max_u.assign(s.cl_cap, 0);
  s.cl_min_v.assign(s.cl_cap, 0);
  s.cl_max_v.assign(s.cl_cap, 0);
  s.v_cap = 4096;
  while (s.v_cap < tot_v)
    s.v_cap <<= 1;
  s.v_gx.assign(s.v_cap, 0);
  s.v_gy.assign(s.v_cap, 0);
  s.v_gz.assign(s.v_cap, 0);
  s.v_seam_id.assign(s.v_cap, 0);
  s.v_cav.assign(s.v_cap, 0);
  s.v_u16.assign(s.v_cap, 0);
  s.v_v16.assign(s.v_cap, 0);
  s.v_is_bnd.assign(s.v_cap, 0);
  s.v_adj_cnt.assign(s.v_cap, 0);
  s.v_adj_v.assign(s.v_cap * 8u, 0);
  s.v_gnx.assign(s.v_cap, 0.0);
  s.v_gny.assign(s.v_cap, 0.0);
  s.v_gnz.assign(s.v_cap, 0.0);
  s.t_cap = 6144;
  while (s.t_cap < tot_t)
    s.t_cap <<= 1;
  s.v_rot_idx.assign(s.t_cap * 3u, 0);
  s.bnd_from_cnt.assign(256, 0);
  s.bnd_to_cnt.assign(256, 0);
  s.bnd_from.assign(1024, 0);
  s.bnd_to.assign(1024, 0);
  s.bnd_edge_u.assign(384, 0);
  s.bnd_edge_v.assign(384, 0);
  s.cl_seam_tmp.assign(256, 0);
  s.cand_tmp.assign(4, 0);
  s.bnd_edge_cnt = 0;
  s.eb_pos = 0;
  s.ex_pos = 0;
  s.zip_pos = 0;
  s.seam_attr_pos = 0;
  s.seam_nor_pos = 0;
  s.dxp_pos = 0;
  s.dyp_pos = 0;
  s.dzp_pos = 0;
  s.dxo_pos = 0;
  s.dyo_pos = 0;
  s.dzo_pos = 0;
  s.nx_int_pos = 0;
  s.ny_int_pos = 0;
  s.nx_bnd_pos = 0;
  s.ny_bnd_pos = 0;
  s.cav_pos = 0;
  s.uv_u_pos = 0;
  s.uv_v_pos = 0;
  s.rb_pos = 0;
  s.rb_acc = 0;
  s.rb_cnt = 0;
  s.st_min_x = 0;
  s.st_max_x = 0;
  s.st_min_y = 0;
  s.st_max_y = 0;
  s.st_min_z = 0;
  s.st_max_z = 0;
  s.st_min_u = 0;
  s.st_max_u = 0;
  s.st_min_v = 0;
  s.st_max_v = 0;
}

inline std::int32_t vmz8_find_or_insert_seam_vert(vmz8_scratch& s, std::int32_t x, std::int32_t y,
                                                  std::int32_t z) {
  const std::int32_t h =
      (vmz8_imul(x, 73856093) ^ vmz8_imul(y, 19349663) ^ vmz8_imul(z, 83492791)) & 8191;
  const std::int32_t k_lo = (x & 0x7fff) | ((y & 0x7fff) << 15);
  const std::int32_t k_hi = z & 0x7fff;
  std::int32_t head = -1;
  if (s.ht_gen[static_cast<std::size_t>(h)] == s.cur_gen) {
    head = s.ht_head[static_cast<std::size_t>(h)];
    for (std::int32_t id = head; id >= 0; id = s.sv_next[static_cast<std::size_t>(id)]) {
      if (s.sv_key_lo[static_cast<std::size_t>(id)] == k_lo &&
          s.sv_key_hi[static_cast<std::size_t>(id)] == k_hi)
        return id;
    }
  }
  const std::int32_t id = s.num_sv++;
  const std::size_t su = static_cast<std::size_t>(id);
  s.sv_next[su] = head;
  s.ht_head[static_cast<std::size_t>(h)] = id;
  s.ht_gen[static_cast<std::size_t>(h)] = s.cur_gen;
  s.sv_key_lo[su] = k_lo;
  s.sv_key_hi[su] = k_hi;
  s.sv_gx[su] = x;
  s.sv_gy[su] = y;
  s.sv_gz[su] = z;
  s.sv_has_attr[su] = 0;
  s.sv_has_nor[su] = 0;
  s.sv_geo_cnt[su] = 0;
  s.sv_geo_x[su] = 0.0;
  s.sv_geo_y[su] = 0.0;
  s.sv_geo_z[su] = 0.0;
  s.sv_rev_next_cnt[su] = 0;
  s.sv_rev_prev_cnt[su] = 0;
  return id;
}

inline std::int32_t vmz8_read_exp192_slow(vmz8_scratch& s, std::span<std::uint8_t const> wire,
                                          std::int32_t sym) {
  const std::int32_t adj = sym - 192;
  const std::int32_t ex = (adj >> 2) + 2;
  std::uint32_t acc = s.rb_acc;
  std::int32_t cnt = s.rb_cnt;
  std::size_t pos = s.rb_pos;
  while (cnt < ex) {
    acc |= static_cast<std::uint32_t>(vmz8_wire_u8(wire, pos++, s.stream_end[18])) << cnt;
    cnt += 8;
  }
  const std::int32_t u =
      (((4 | (adj & 3)) << ex) |
       static_cast<std::int32_t>(acc & static_cast<std::uint32_t>((1 << ex) - 1))) +
      176;
  s.rb_acc = acc >> ex;
  s.rb_cnt = cnt - ex;
  s.rb_pos = pos;
  return u;
}

inline std::int32_t vmz8_decode_edgebreaker(vmz8_scratch& s, std::span<std::uint8_t const> wire,
                                            std::int32_t nv, std::int32_t nt) {
  std::size_t eb_pos = s.eb_pos;
  std::size_t ex_pos = s.ex_pos;
  const std::int32_t eb_cap = static_cast<std::int32_t>(s.sc_eb_u.size());
  std::int32_t hwm = 0;
  std::int32_t out_t = 0;
  std::int32_t max_tri_delta = 1;

  while (out_t < nt) {
    std::int32_t na;
    std::int32_t nb;
    std::int32_t nc;
    if (out_t == 0) {
      na = 0;
      nb = 1;
      nc = 2;
      hwm = 3;
      if (na >= nv || nb >= nv || nc >= nv)
        throw std::runtime_error("vmz8 page decode: edgebreaker vertex index out of range");
    } else {
      const std::uint8_t d0 = vmz8_wire_u8(wire, ex_pos, s.stream_end[1]);
      ++ex_pos;
      if (d0 == 0) {
        if (hwm >= nv)
          throw std::runtime_error("vmz8 page decode: edgebreaker vertex overflow");
        na = hwm++;
      } else {
        na = hwm - static_cast<std::int32_t>(d0);
      }
      if (na < 0 || na >= nv)
        throw std::runtime_error("vmz8 page decode: edgebreaker vertex index out of range");
      const std::uint8_t d1 = vmz8_wire_u8(wire, ex_pos, s.stream_end[1]);
      ++ex_pos;
      if (d1 == 0) {
        if (hwm >= nv)
          throw std::runtime_error("vmz8 page decode: edgebreaker vertex overflow");
        nb = hwm++;
      } else {
        nb = hwm - static_cast<std::int32_t>(d1);
      }
      if (nb < 0 || nb >= nv)
        throw std::runtime_error("vmz8 page decode: edgebreaker vertex index out of range");
      const std::uint8_t d2 = vmz8_wire_u8(wire, ex_pos, s.stream_end[1]);
      ++ex_pos;
      if (d2 == 0) {
        if (hwm >= nv)
          throw std::runtime_error("vmz8 page decode: edgebreaker vertex overflow");
        nc = hwm++;
      } else {
        nc = hwm - static_cast<std::int32_t>(d2);
      }
      if (nc < 0 || nc >= nv)
        throw std::runtime_error("vmz8 page decode: edgebreaker vertex index out of range");
    }
    {
      const std::size_t t3 = static_cast<std::size_t>(out_t) * 3u;
      s.sc_idx[t3] = static_cast<std::uint8_t>(na);
      s.sc_idx[t3 + 1u] = static_cast<std::uint8_t>(nb);
      s.sc_idx[t3 + 2u] = static_cast<std::uint8_t>(nc);
      ++out_t;
      std::int32_t v0 = na, v1 = nb, v2 = nc;
      if (nb < v0 && nb <= nc) {
        v0 = nb;
        v1 = nc;
        v2 = na;
      } else if (nc < v0 && nc < nb) {
        v0 = nc;
        v1 = na;
        v2 = nb;
      }
      s.sc_rot_idx[t3] = static_cast<std::uint8_t>(v0);
      s.sc_rot_idx[t3 + 1u] = static_cast<std::uint8_t>(v1);
      s.sc_rot_idx[t3 + 2u] = static_cast<std::uint8_t>(v2);
      const std::int32_t rd1 = v1 - v0;
      const std::int32_t rd2 = v2 - v0;
      if (rd1 > max_tri_delta)
        max_tri_delta = rd1;
      if (rd2 > max_tri_delta)
        max_tri_delta = rd2;
    }
    if (out_t == nt)
      break;

    std::int32_t edge_count = 3;
    s.sc_eb_u[0] = static_cast<std::uint8_t>(na);
    s.sc_eb_v[0] = static_cast<std::uint8_t>(nb);
    s.sc_eb_prev[0] = 2;
    s.sc_eb_next[0] = 1;
    s.sc_eb_u[1] = static_cast<std::uint8_t>(nb);
    s.sc_eb_v[1] = static_cast<std::uint8_t>(nc);
    s.sc_eb_prev[1] = 0;
    s.sc_eb_next[1] = 2;
    s.sc_eb_u[2] = static_cast<std::uint8_t>(nc);
    s.sc_eb_v[2] = static_cast<std::uint8_t>(na);
    s.sc_eb_prev[2] = 1;
    s.sc_eb_next[2] = 0;
    std::int32_t g = 1;
    std::int32_t ring_live = 3;

    while (ring_live > 0 && out_t < nt) {
      const std::uint8_t code = vmz8_wire_u8(wire, eb_pos, s.stream_end[0]);
      ++eb_pos;
      if (code > 5)
        throw std::runtime_error("vmz8 page decode: edgebreaker code out of range");
      if (g < 0 || g >= eb_cap)
        throw std::runtime_error("vmz8 page decode: edgebreaker edge index out of range");
      const std::size_t gu = static_cast<std::size_t>(g);
      const std::int32_t u = s.sc_eb_u[gu];
      const std::int32_t v = s.sc_eb_v[gu];
      const std::int32_t ep = s.sc_eb_prev[gu];
      const std::int32_t en = s.sc_eb_next[gu];
      if (ep < 0 || ep >= eb_cap || en < 0 || en >= eb_cap)
        throw std::runtime_error("vmz8 page decode: edgebreaker ring index out of range");

      if (code == 5) {
        --ring_live;
        s.sc_eb_next[static_cast<std::size_t>(ep)] = static_cast<std::int16_t>(en);
        s.sc_eb_prev[static_cast<std::size_t>(en)] = static_cast<std::int16_t>(ep);
        g = en;
        continue;
      }

      std::int32_t nw = 0;
      if (code == 0) {
        if (edge_count + 2 > eb_cap)
          throw std::runtime_error("vmz8 page decode: edgebreaker edge overflow");
        if (hwm >= nv)
          throw std::runtime_error("vmz8 page decode: edgebreaker vertex overflow");
        nw = hwm++;
        const std::int32_t e_l = edge_count++;
        const std::int32_t e_r = edge_count++;
        const std::size_t el = static_cast<std::size_t>(e_l);
        const std::size_t er = static_cast<std::size_t>(e_r);
        s.sc_eb_u[el] = static_cast<std::uint8_t>(u);
        s.sc_eb_v[el] = static_cast<std::uint8_t>(nw);
        s.sc_eb_u[er] = static_cast<std::uint8_t>(nw);
        s.sc_eb_v[er] = static_cast<std::uint8_t>(v);
        ring_live += 1;
        if (ring_live == 2) {
          s.sc_eb_prev[el] = static_cast<std::int16_t>(e_r);
          s.sc_eb_next[el] = static_cast<std::int16_t>(e_r);
          s.sc_eb_prev[er] = static_cast<std::int16_t>(e_l);
          s.sc_eb_next[er] = static_cast<std::int16_t>(e_l);
        } else {
          s.sc_eb_prev[el] = static_cast<std::int16_t>(ep);
          s.sc_eb_next[static_cast<std::size_t>(ep)] = static_cast<std::int16_t>(e_l);
          s.sc_eb_next[el] = static_cast<std::int16_t>(e_r);
          s.sc_eb_prev[er] = static_cast<std::int16_t>(e_l);
          s.sc_eb_next[er] = static_cast<std::int16_t>(en);
          s.sc_eb_prev[static_cast<std::size_t>(en)] = static_cast<std::int16_t>(e_r);
        }
        g = e_r;
      } else if (code == 2) {
        nw = s.sc_eb_v[static_cast<std::size_t>(en)];
        if (nw < 0 || nw >= nv)
          throw std::runtime_error("vmz8 page decode: edgebreaker vertex index out of range");
        if (edge_count + 1 > eb_cap)
          throw std::runtime_error("vmz8 page decode: edgebreaker edge overflow");
        const std::int32_t e_l = edge_count++;
        const std::size_t el = static_cast<std::size_t>(e_l);
        s.sc_eb_u[el] = static_cast<std::uint8_t>(u);
        s.sc_eb_v[el] = static_cast<std::uint8_t>(nw);
        ring_live -= 1;
        if (ring_live == 1) {
          s.sc_eb_prev[el] = static_cast<std::int16_t>(e_l);
          s.sc_eb_next[el] = static_cast<std::int16_t>(e_l);
        } else {
          const std::int32_t nn = s.sc_eb_next[static_cast<std::size_t>(en)];
          s.sc_eb_prev[el] = static_cast<std::int16_t>(ep);
          s.sc_eb_next[static_cast<std::size_t>(ep)] = static_cast<std::int16_t>(e_l);
          s.sc_eb_next[el] = static_cast<std::int16_t>(nn);
          s.sc_eb_prev[static_cast<std::size_t>(nn)] = static_cast<std::int16_t>(e_l);
        }
        g = e_l;
      } else if (code == 1) {
        nw = s.sc_eb_u[static_cast<std::size_t>(ep)];
        if (nw < 0 || nw >= nv)
          throw std::runtime_error("vmz8 page decode: edgebreaker vertex index out of range");
        if (edge_count + 1 > eb_cap)
          throw std::runtime_error("vmz8 page decode: edgebreaker edge overflow");
        const std::int32_t e_r = edge_count++;
        const std::size_t er = static_cast<std::size_t>(e_r);
        s.sc_eb_u[er] = static_cast<std::uint8_t>(nw);
        s.sc_eb_v[er] = static_cast<std::uint8_t>(v);
        ring_live -= 1;
        if (ring_live == 1) {
          s.sc_eb_prev[er] = static_cast<std::int16_t>(e_r);
          s.sc_eb_next[er] = static_cast<std::int16_t>(e_r);
        } else {
          const std::int32_t pp = s.sc_eb_prev[static_cast<std::size_t>(ep)];
          s.sc_eb_prev[er] = static_cast<std::int16_t>(pp);
          s.sc_eb_next[static_cast<std::size_t>(pp)] = static_cast<std::int16_t>(e_r);
          s.sc_eb_next[er] = static_cast<std::int16_t>(en);
          s.sc_eb_prev[static_cast<std::size_t>(en)] = static_cast<std::int16_t>(e_r);
        }
        g = e_r;
      } else if (code == 3) {
        nw = s.sc_eb_u[static_cast<std::size_t>(ep)];
        if (nw < 0 || nw >= nv)
          throw std::runtime_error("vmz8 page decode: edgebreaker vertex index out of range");
        ring_live -= 3;
        if (ring_live > 0) {
          const std::int32_t pp = s.sc_eb_prev[static_cast<std::size_t>(ep)];
          const std::int32_t nn = s.sc_eb_next[static_cast<std::size_t>(en)];
          s.sc_eb_next[static_cast<std::size_t>(pp)] = static_cast<std::int16_t>(nn);
          s.sc_eb_prev[static_cast<std::size_t>(nn)] = static_cast<std::int16_t>(pp);
          g = nn;
        }
      } else {
        nw = hwm - static_cast<std::int32_t>(vmz8_wire_u8(wire, ex_pos, s.stream_end[1]));
        ++ex_pos;
        if (nw < 0 || nw >= nv)
          throw std::runtime_error("vmz8 page decode: edgebreaker vertex index out of range");
        if (edge_count + 2 > eb_cap)
          throw std::runtime_error("vmz8 page decode: edgebreaker edge overflow");
        const std::int32_t e_l = edge_count++;
        const std::int32_t e_r = edge_count++;
        const std::size_t el = static_cast<std::size_t>(e_l);
        const std::size_t er = static_cast<std::size_t>(e_r);
        s.sc_eb_u[el] = static_cast<std::uint8_t>(u);
        s.sc_eb_v[el] = static_cast<std::uint8_t>(nw);
        s.sc_eb_u[er] = static_cast<std::uint8_t>(nw);
        s.sc_eb_v[er] = static_cast<std::uint8_t>(v);
        ring_live += 1;
        if (ring_live == 2) {
          s.sc_eb_prev[el] = static_cast<std::int16_t>(e_r);
          s.sc_eb_next[el] = static_cast<std::int16_t>(e_r);
          s.sc_eb_prev[er] = static_cast<std::int16_t>(e_l);
          s.sc_eb_next[er] = static_cast<std::int16_t>(e_l);
        } else {
          s.sc_eb_prev[el] = static_cast<std::int16_t>(ep);
          s.sc_eb_next[static_cast<std::size_t>(ep)] = static_cast<std::int16_t>(e_l);
          s.sc_eb_next[el] = static_cast<std::int16_t>(e_r);
          s.sc_eb_prev[er] = static_cast<std::int16_t>(e_l);
          s.sc_eb_next[er] = static_cast<std::int16_t>(en);
          s.sc_eb_prev[static_cast<std::size_t>(en)] = static_cast<std::int16_t>(e_r);
        }
        g = e_r;
      }

      const std::size_t t3 = static_cast<std::size_t>(out_t) * 3u;
      s.sc_idx[t3] = static_cast<std::uint8_t>(v);
      s.sc_idx[t3 + 1u] = static_cast<std::uint8_t>(u);
      s.sc_idx[t3 + 2u] = static_cast<std::uint8_t>(nw);
      ++out_t;
      std::int32_t v0 = v, v1 = u, v2 = nw;
      if (u < v0 && u <= nw) {
        v0 = u;
        v1 = nw;
        v2 = v;
      } else if (nw < v0 && nw < u) {
        v0 = nw;
        v1 = v;
        v2 = u;
      }
      s.sc_rot_idx[t3] = static_cast<std::uint8_t>(v0);
      s.sc_rot_idx[t3 + 1u] = static_cast<std::uint8_t>(v1);
      s.sc_rot_idx[t3 + 2u] = static_cast<std::uint8_t>(v2);
      const std::int32_t rd1 = v1 - v0;
      const std::int32_t rd2 = v2 - v0;
      if (rd1 > max_tri_delta)
        max_tri_delta = rd1;
      if (rd2 > max_tri_delta)
        max_tri_delta = rd2;
    }
  }

  s.eb_pos = eb_pos;
  s.ex_pos = ex_pos;
  return max_tri_delta;
}

inline void vmz8_build_topology(vmz8_scratch& s, std::int32_t nv, std::int32_t nt) {
  const std::size_t nt3 = static_cast<std::size_t>(nt) * 3u;
  for (std::size_t t3 = 0; t3 < nt3; t3 += 3u) {
    const std::int32_t a = s.sc_idx[t3];
    const std::int32_t b = s.sc_idx[t3 + 1u];
    const std::int32_t c0 = s.sc_idx[t3 + 2u];
    const std::size_t ab = static_cast<std::size_t>(a * nv + b);
    const std::size_t bc = static_cast<std::size_t>(b * nv + c0);
    const std::size_t ca = static_cast<std::size_t>(c0 * nv + a);
    if (s.sc_he_opp[ab] < 0)
      s.sc_he_opp[ab] = static_cast<std::int16_t>(c0);
    if (s.sc_he_opp[bc] < 0)
      s.sc_he_opp[bc] = static_cast<std::int16_t>(a);
    if (s.sc_he_opp[ca] < 0)
      s.sc_he_opp[ca] = static_cast<std::int16_t>(b);
  }
  std::fill(s.sc_is_bnd.begin(), s.sc_is_bnd.begin() + nv, 0);
  std::fill(s.sc_par_cnt.begin(), s.sc_par_cnt.begin() + nv, 0);
  std::fill(s.sc_adj_cnt.begin(), s.sc_adj_cnt.begin() + nv, 0);
  std::fill(s.bnd_from_cnt.begin(), s.bnd_from_cnt.begin() + nv, 0);
  std::fill(s.bnd_to_cnt.begin(), s.bnd_to_cnt.begin() + nv, 0);
  std::int32_t ec = 0;

  for (std::size_t t3 = 0; t3 < nt3; t3 += 3u) {
    const std::int32_t a = s.sc_idx[t3];
    const std::int32_t b = s.sc_idx[t3 + 1u];
    const std::int32_t c0 = s.sc_idx[t3 + 2u];

    std::int32_t opp = s.sc_he_opp[static_cast<std::size_t>(b * nv + a)];
    if (opp < 0) {
      s.sc_is_bnd[static_cast<std::size_t>(a)] = 1;
      s.sc_is_bnd[static_cast<std::size_t>(b)] = 1;
      s.bnd_edge_u[static_cast<std::size_t>(ec)] = static_cast<std::uint8_t>(a);
      s.bnd_edge_v[static_cast<std::size_t>(ec)] = static_cast<std::uint8_t>(b);
      ++ec;
      if (a < b) {
        const std::int32_t k = s.bnd_from_cnt[static_cast<std::size_t>(b)];
        if (k < 4) {
          s.bnd_from_cnt[static_cast<std::size_t>(b)] = static_cast<std::uint8_t>(k + 1);
          s.bnd_from[static_cast<std::size_t>(b) * 4u + static_cast<std::size_t>(k)] =
              static_cast<std::uint8_t>(a);
        }
      } else if (b < a) {
        const std::int32_t k = s.bnd_to_cnt[static_cast<std::size_t>(a)];
        if (k < 4) {
          s.bnd_to_cnt[static_cast<std::size_t>(a)] = static_cast<std::uint8_t>(k + 1);
          s.bnd_to[static_cast<std::size_t>(a) * 4u + static_cast<std::size_t>(k)] =
              static_cast<std::uint8_t>(b);
        }
      }
    } else if (a < c0 && b < c0 && opp < c0) {
      const std::int32_t cnt = s.sc_par_cnt[static_cast<std::size_t>(c0)];
      if (cnt < 4) {
        const std::size_t slot = static_cast<std::size_t>(c0) * 4u + static_cast<std::size_t>(cnt);
        s.sc_par_cnt[static_cast<std::size_t>(c0)] = static_cast<std::uint8_t>(cnt + 1);
        s.sc_par_a[slot] = static_cast<std::uint8_t>(a);
        s.sc_par_b[slot] = static_cast<std::uint8_t>(b);
        s.sc_par_c[slot] = static_cast<std::uint8_t>(opp);
      }
    }
    if (a < b) {
      const std::int32_t cnt = s.sc_adj_cnt[static_cast<std::size_t>(b)];
      if (cnt < 8) {
        s.sc_adj_cnt[static_cast<std::size_t>(b)] = static_cast<std::uint8_t>(cnt + 1);
        s.sc_adj_v[static_cast<std::size_t>(b) * 8u + static_cast<std::size_t>(cnt)] =
            static_cast<std::uint8_t>(a);
      }
    } else if (b < a) {
      const std::int32_t cnt = s.sc_adj_cnt[static_cast<std::size_t>(a)];
      if (cnt < 8) {
        s.sc_adj_cnt[static_cast<std::size_t>(a)] = static_cast<std::uint8_t>(cnt + 1);
        s.sc_adj_v[static_cast<std::size_t>(a) * 8u + static_cast<std::size_t>(cnt)] =
            static_cast<std::uint8_t>(b);
      }
    }

    opp = s.sc_he_opp[static_cast<std::size_t>(c0 * nv + b)];
    if (opp < 0) {
      s.sc_is_bnd[static_cast<std::size_t>(b)] = 1;
      s.sc_is_bnd[static_cast<std::size_t>(c0)] = 1;
      s.bnd_edge_u[static_cast<std::size_t>(ec)] = static_cast<std::uint8_t>(b);
      s.bnd_edge_v[static_cast<std::size_t>(ec)] = static_cast<std::uint8_t>(c0);
      ++ec;
      if (b < c0) {
        const std::int32_t k = s.bnd_from_cnt[static_cast<std::size_t>(c0)];
        if (k < 4) {
          s.bnd_from_cnt[static_cast<std::size_t>(c0)] = static_cast<std::uint8_t>(k + 1);
          s.bnd_from[static_cast<std::size_t>(c0) * 4u + static_cast<std::size_t>(k)] =
              static_cast<std::uint8_t>(b);
        }
      } else if (c0 < b) {
        const std::int32_t k = s.bnd_to_cnt[static_cast<std::size_t>(b)];
        if (k < 4) {
          s.bnd_to_cnt[static_cast<std::size_t>(b)] = static_cast<std::uint8_t>(k + 1);
          s.bnd_to[static_cast<std::size_t>(b) * 4u + static_cast<std::size_t>(k)] =
              static_cast<std::uint8_t>(c0);
        }
      }
    } else if (b < a && c0 < a && opp < a) {
      const std::int32_t cnt = s.sc_par_cnt[static_cast<std::size_t>(a)];
      if (cnt < 4) {
        const std::size_t slot = static_cast<std::size_t>(a) * 4u + static_cast<std::size_t>(cnt);
        s.sc_par_cnt[static_cast<std::size_t>(a)] = static_cast<std::uint8_t>(cnt + 1);
        s.sc_par_a[slot] = static_cast<std::uint8_t>(b);
        s.sc_par_b[slot] = static_cast<std::uint8_t>(c0);
        s.sc_par_c[slot] = static_cast<std::uint8_t>(opp);
      }
    }
    if (b < c0) {
      const std::int32_t cnt = s.sc_adj_cnt[static_cast<std::size_t>(c0)];
      if (cnt < 8) {
        s.sc_adj_cnt[static_cast<std::size_t>(c0)] = static_cast<std::uint8_t>(cnt + 1);
        s.sc_adj_v[static_cast<std::size_t>(c0) * 8u + static_cast<std::size_t>(cnt)] =
            static_cast<std::uint8_t>(b);
      }
    } else if (c0 < b) {
      const std::int32_t cnt = s.sc_adj_cnt[static_cast<std::size_t>(b)];
      if (cnt < 8) {
        s.sc_adj_cnt[static_cast<std::size_t>(b)] = static_cast<std::uint8_t>(cnt + 1);
        s.sc_adj_v[static_cast<std::size_t>(b) * 8u + static_cast<std::size_t>(cnt)] =
            static_cast<std::uint8_t>(c0);
      }
    }

    opp = s.sc_he_opp[static_cast<std::size_t>(a * nv + c0)];
    if (opp < 0) {
      s.sc_is_bnd[static_cast<std::size_t>(c0)] = 1;
      s.sc_is_bnd[static_cast<std::size_t>(a)] = 1;
      s.bnd_edge_u[static_cast<std::size_t>(ec)] = static_cast<std::uint8_t>(c0);
      s.bnd_edge_v[static_cast<std::size_t>(ec)] = static_cast<std::uint8_t>(a);
      ++ec;
      if (c0 < a) {
        const std::int32_t k = s.bnd_from_cnt[static_cast<std::size_t>(a)];
        if (k < 4) {
          s.bnd_from_cnt[static_cast<std::size_t>(a)] = static_cast<std::uint8_t>(k + 1);
          s.bnd_from[static_cast<std::size_t>(a) * 4u + static_cast<std::size_t>(k)] =
              static_cast<std::uint8_t>(c0);
        }
      } else if (a < c0) {
        const std::int32_t k = s.bnd_to_cnt[static_cast<std::size_t>(c0)];
        if (k < 4) {
          s.bnd_to_cnt[static_cast<std::size_t>(c0)] = static_cast<std::uint8_t>(k + 1);
          s.bnd_to[static_cast<std::size_t>(c0) * 4u + static_cast<std::size_t>(k)] =
              static_cast<std::uint8_t>(a);
        }
      }
    } else if (c0 < b && a < b && opp < b) {
      const std::int32_t cnt = s.sc_par_cnt[static_cast<std::size_t>(b)];
      if (cnt < 4) {
        const std::size_t slot = static_cast<std::size_t>(b) * 4u + static_cast<std::size_t>(cnt);
        s.sc_par_cnt[static_cast<std::size_t>(b)] = static_cast<std::uint8_t>(cnt + 1);
        s.sc_par_a[slot] = static_cast<std::uint8_t>(c0);
        s.sc_par_b[slot] = static_cast<std::uint8_t>(a);
        s.sc_par_c[slot] = static_cast<std::uint8_t>(opp);
      }
    }
    if (c0 < a) {
      const std::int32_t cnt = s.sc_adj_cnt[static_cast<std::size_t>(a)];
      if (cnt < 8) {
        s.sc_adj_cnt[static_cast<std::size_t>(a)] = static_cast<std::uint8_t>(cnt + 1);
        s.sc_adj_v[static_cast<std::size_t>(a) * 8u + static_cast<std::size_t>(cnt)] =
            static_cast<std::uint8_t>(c0);
      }
    } else if (a < c0) {
      const std::int32_t cnt = s.sc_adj_cnt[static_cast<std::size_t>(c0)];
      if (cnt < 8) {
        s.sc_adj_cnt[static_cast<std::size_t>(c0)] = static_cast<std::uint8_t>(cnt + 1);
        s.sc_adj_v[static_cast<std::size_t>(c0) * 8u + static_cast<std::size_t>(cnt)] =
            static_cast<std::uint8_t>(a);
      }
    }
  }
  for (std::size_t t3 = 0; t3 < nt3; t3 += 3u) {
    const std::int32_t a = s.sc_idx[t3];
    const std::int32_t b = s.sc_idx[t3 + 1u];
    const std::int32_t c0 = s.sc_idx[t3 + 2u];
    s.sc_he_opp[static_cast<std::size_t>(a * nv + b)] = -1;
    s.sc_he_opp[static_cast<std::size_t>(b * nv + c0)] = -1;
    s.sc_he_opp[static_cast<std::size_t>(c0 * nv + a)] = -1;
  }
  s.bnd_edge_cnt = ec;
}

inline std::int32_t vmz8_gather_zip_cands(vmz8_scratch& s, std::int32_t i) {
  std::int32_t cnt = 0;
  const std::int32_t fc = s.bnd_from_cnt[static_cast<std::size_t>(i)];
  const std::size_t f_base = static_cast<std::size_t>(i) * 4u;
  for (std::int32_t k = 0; k < fc && cnt < 3; k++) {
    const std::int32_t u_sid =
        s.cl_seam_tmp[static_cast<std::size_t>(s.bnd_from[f_base + static_cast<std::size_t>(k)])];
    if (u_sid < 0)
      continue;
    const std::int32_t rc = s.sv_rev_next_cnt[static_cast<std::size_t>(u_sid)];
    const std::size_t r_base = static_cast<std::size_t>(u_sid) * 4u;
    for (std::int32_t r = 0; r < rc && cnt < 3; r++) {
      const std::int32_t t_sid = s.sv_rev_next[r_base + static_cast<std::size_t>(r)];
      if (cnt == 0 || (cnt == 1 && s.cand_tmp[0] != t_sid) ||
          (cnt == 2 && s.cand_tmp[0] != t_sid && s.cand_tmp[1] != t_sid)) {
        s.cand_tmp[static_cast<std::size_t>(cnt++)] = t_sid;
      }
    }
  }
  const std::int32_t tc = s.bnd_to_cnt[static_cast<std::size_t>(i)];
  for (std::int32_t k = 0; k < tc && cnt < 3; k++) {
    const std::int32_t u_sid =
        s.cl_seam_tmp[static_cast<std::size_t>(s.bnd_to[f_base + static_cast<std::size_t>(k)])];
    if (u_sid < 0)
      continue;
    const std::int32_t rc = s.sv_rev_prev_cnt[static_cast<std::size_t>(u_sid)];
    const std::size_t r_base = static_cast<std::size_t>(u_sid) * 4u;
    for (std::int32_t r = 0; r < rc && cnt < 3; r++) {
      const std::int32_t t_sid = s.sv_rev_prev[r_base + static_cast<std::size_t>(r)];
      if (cnt == 0 || (cnt == 1 && s.cand_tmp[0] != t_sid) ||
          (cnt == 2 && s.cand_tmp[0] != t_sid && s.cand_tmp[1] != t_sid)) {
        s.cand_tmp[static_cast<std::size_t>(cnt++)] = t_sid;
      }
    }
  }
  return cnt;
}

inline void vmz8_insert_cluster_boundary_edges(vmz8_scratch& s) {
  const std::int32_t ec = s.bnd_edge_cnt;
  for (std::int32_t e = 0; e < ec; e++) {
    const std::size_t eu = static_cast<std::size_t>(e);
    const std::int32_t sid_a = s.cl_seam_tmp[static_cast<std::size_t>(s.bnd_edge_u[eu])];
    const std::int32_t sid_b = s.cl_seam_tmp[static_cast<std::size_t>(s.bnd_edge_v[eu])];
    if (sid_a < 0 || sid_b < 0)
      continue;
    const std::size_t b_sid = static_cast<std::size_t>(sid_b);
    const std::int32_t n_cnt = s.sv_rev_next_cnt[b_sid];
    if (n_cnt < 4) {
      const std::size_t base = b_sid * 4u;
      bool dup = false;
      for (std::int32_t k = 0; k < n_cnt; k++)
        if (s.sv_rev_next[base + static_cast<std::size_t>(k)] == sid_a) {
          dup = true;
          break;
        }
      if (!dup) {
        s.sv_rev_next[base + static_cast<std::size_t>(n_cnt)] = sid_a;
        s.sv_rev_next_cnt[b_sid] = static_cast<std::uint8_t>(n_cnt + 1);
      }
    }
    const std::size_t a_sid = static_cast<std::size_t>(sid_a);
    const std::int32_t p_cnt = s.sv_rev_prev_cnt[a_sid];
    if (p_cnt < 4) {
      const std::size_t base = a_sid * 4u;
      bool dup = false;
      for (std::int32_t k = 0; k < p_cnt; k++)
        if (s.sv_rev_prev[base + static_cast<std::size_t>(k)] == sid_b) {
          dup = true;
          break;
        }
      if (!dup) {
        s.sv_rev_prev[base + static_cast<std::size_t>(p_cnt)] = sid_b;
        s.sv_rev_prev_cnt[a_sid] = static_cast<std::uint8_t>(p_cnt + 1);
      }
    }
  }
}

inline void vmz8_pass1_no_uv(vmz8_scratch& s, std::span<std::uint8_t const> wire,
                             std::int32_t nv, std::int32_t pos_max, bool has_prior_seams,
                             std::int32_t prev_cl_x0, std::int32_t prev_cl_y0,
                             std::int32_t prev_cl_z0) {
  std::size_t zip_pos = s.zip_pos;
  std::size_t sa_pos = s.seam_attr_pos;
  std::size_t dxp_pos = s.dxp_pos;
  std::size_t dyp_pos = s.dyp_pos;
  std::size_t dzp_pos = s.dzp_pos;
  std::size_t dxo_pos = s.dxo_pos;
  std::size_t dyo_pos = s.dyo_pos;
  std::size_t dzo_pos = s.dzo_pos;
  std::size_t cav_pos = s.cav_pos;
  std::int32_t min_x = pos_max, min_y = pos_max, min_z = pos_max;
  std::int32_t max_x = 0, max_y = 0, max_z = 0;

  for (std::int32_t i = 0; i < nv; i++) {
    const std::size_t iu = static_cast<std::size_t>(i);
    const bool bnd = s.sc_is_bnd[iu] != 0;
    const std::int32_t n_par = s.sc_par_cnt[iu];
    std::int32_t gx = 0, gy = 0, gz = 0;
    bool zipped = false;
    std::int32_t hit_sid = -1;

    if (has_prior_seams && ((s.bnd_from_cnt[iu] | s.bnd_to_cnt[iu]) != 0)) {
      const std::int32_t c_cnt = vmz8_gather_zip_cands(s, i);
      if (c_cnt > 0) {
        const std::uint8_t z = vmz8_wire_u8(wire, zip_pos, s.stream_end[2]);
        ++zip_pos;
        if (z > 0) {
          const std::int32_t cand = static_cast<std::int32_t>(z) - 1;
          if (cand >= c_cnt)
            throw std::runtime_error("vmz8 page decode: zip candidate index out of range");
          hit_sid = s.cand_tmp[static_cast<std::size_t>(cand)];
          gx = s.sv_gx[static_cast<std::size_t>(hit_sid)];
          gy = s.sv_gy[static_cast<std::size_t>(hit_sid)];
          gz = s.sv_gz[static_cast<std::size_t>(hit_sid)];
          zipped = true;
        }
      }
    }

    if (!zipped) {
      std::int32_t px = prev_cl_x0, py = prev_cl_y0, pz = prev_cl_z0;
      std::int32_t dx = 0, dy = 0, dz = 0;
      if (n_par > 0) {
        const std::size_t base = iu * 4u;
        const std::int32_t ref_a = s.sc_par_a[base];
        const std::int32_t ref_b = s.sc_par_b[base];
        const std::int32_t ref_c = s.sc_par_c[base];
        if (n_par == 1) {
          px = s.sc_gx[static_cast<std::size_t>(ref_a)] +
               s.sc_gx[static_cast<std::size_t>(ref_b)] -
               s.sc_gx[static_cast<std::size_t>(ref_c)];
          py = s.sc_gy[static_cast<std::size_t>(ref_a)] +
               s.sc_gy[static_cast<std::size_t>(ref_b)] -
               s.sc_gy[static_cast<std::size_t>(ref_c)];
          pz = s.sc_gz[static_cast<std::size_t>(ref_a)] +
               s.sc_gz[static_cast<std::size_t>(ref_b)] -
               s.sc_gz[static_cast<std::size_t>(ref_c)];
        } else if (n_par == 2) {
          const std::int32_t a1 = s.sc_par_a[base + 1u];
          const std::int32_t b1 = s.sc_par_b[base + 1u];
          const std::int32_t c1 = s.sc_par_c[base + 1u];
          const std::int32_t sx2 =
              s.sc_gx[static_cast<std::size_t>(ref_a)] +
              s.sc_gx[static_cast<std::size_t>(ref_b)] -
              s.sc_gx[static_cast<std::size_t>(ref_c)] +
              s.sc_gx[static_cast<std::size_t>(a1)] + s.sc_gx[static_cast<std::size_t>(b1)] -
              s.sc_gx[static_cast<std::size_t>(c1)];
          const std::int32_t sy2 =
              s.sc_gy[static_cast<std::size_t>(ref_a)] +
              s.sc_gy[static_cast<std::size_t>(ref_b)] -
              s.sc_gy[static_cast<std::size_t>(ref_c)] +
              s.sc_gy[static_cast<std::size_t>(a1)] + s.sc_gy[static_cast<std::size_t>(b1)] -
              s.sc_gy[static_cast<std::size_t>(c1)];
          const std::int32_t sz2 =
              s.sc_gz[static_cast<std::size_t>(ref_a)] +
              s.sc_gz[static_cast<std::size_t>(ref_b)] -
              s.sc_gz[static_cast<std::size_t>(ref_c)] +
              s.sc_gz[static_cast<std::size_t>(a1)] + s.sc_gz[static_cast<std::size_t>(b1)] -
              s.sc_gz[static_cast<std::size_t>(c1)];
          px = sx2 >= 0 ? (sx2 + 1) / 2 : -((1 - sx2) / 2);
          py = sy2 >= 0 ? (sy2 + 1) / 2 : -((1 - sy2) / 2);
          pz = sz2 >= 0 ? (sz2 + 1) / 2 : -((1 - sz2) / 2);
        } else {
          std::int32_t sum_x = 0, sum_y = 0, sum_z = 0;
          for (std::int32_t k = 0; k < n_par; k++) {
            const std::int32_t a = s.sc_par_a[base + static_cast<std::size_t>(k)];
            const std::int32_t b = s.sc_par_b[base + static_cast<std::size_t>(k)];
            const std::int32_t c0 = s.sc_par_c[base + static_cast<std::size_t>(k)];
            sum_x += s.sc_gx[static_cast<std::size_t>(a)] +
                     s.sc_gx[static_cast<std::size_t>(b)] - s.sc_gx[static_cast<std::size_t>(c0)];
            sum_y += s.sc_gy[static_cast<std::size_t>(a)] +
                     s.sc_gy[static_cast<std::size_t>(b)] - s.sc_gy[static_cast<std::size_t>(c0)];
            sum_z += s.sc_gz[static_cast<std::size_t>(a)] +
                     s.sc_gz[static_cast<std::size_t>(b)] - s.sc_gz[static_cast<std::size_t>(c0)];
          }
          px = vmz8_round_div_exact(sum_x, n_par);
          py = vmz8_round_div_exact(sum_y, n_par);
          pz = vmz8_round_div_exact(sum_z, n_par);
        }
        std::int32_t sym = vmz8_wire_u8(wire, dxp_pos, s.stream_end[5]);
        ++dxp_pos;
        std::int32_t u = sym < 192 ? sym : vmz8_read_exp192_slow(s, wire, sym);
        const std::int32_t ldx = vmz8_zigzag(u);
        sym = vmz8_wire_u8(wire, dyp_pos, s.stream_end[6]);
        ++dyp_pos;
        u = sym < 192 ? sym : vmz8_read_exp192_slow(s, wire, sym);
        const std::int32_t ldy = vmz8_zigzag(u);
        sym = vmz8_wire_u8(wire, dzp_pos, s.stream_end[7]);
        ++dzp_pos;
        u = sym < 192 ? sym : vmz8_read_exp192_slow(s, wire, sym);
        const std::int32_t ldz = vmz8_zigzag(u);

        const std::int32_t e1x = s.sc_gx[static_cast<std::size_t>(ref_a)] -
                                 s.sc_gx[static_cast<std::size_t>(ref_c)];
        const std::int32_t e1y = s.sc_gy[static_cast<std::size_t>(ref_a)] -
                                 s.sc_gy[static_cast<std::size_t>(ref_c)];
        const std::int32_t e1z = s.sc_gz[static_cast<std::size_t>(ref_a)] -
                                 s.sc_gz[static_cast<std::size_t>(ref_c)];
        const std::int32_t e2x = s.sc_gx[static_cast<std::size_t>(ref_b)] -
                                 s.sc_gx[static_cast<std::size_t>(ref_c)];
        const std::int32_t e2y = s.sc_gy[static_cast<std::size_t>(ref_b)] -
                                 s.sc_gy[static_cast<std::size_t>(ref_c)];
        const std::int32_t e2z = s.sc_gz[static_cast<std::size_t>(ref_b)] -
                                 s.sc_gz[static_cast<std::size_t>(ref_c)];
        const std::int32_t nx_t = e1y * e2z - e1z * e2y;
        const std::int32_t ny_t = e1z * e2x - e1x * e2z;
        const std::int32_t nz_t = e1x * e2y - e1y * e2x;
        const std::int32_t ax = nx_t < 0 ? -nx_t : nx_t;
        const std::int32_t ay = ny_t < 0 ? -ny_t : ny_t;
        const std::int32_t az = nz_t < 0 ? -nz_t : nz_t;
        if (az >= ax && az >= ay && az > 0) {
          dx = ldx;
          dy = ldy;
          const std::int64_t num =
              static_cast<std::int64_t>(nx_t) * dx + static_cast<std::int64_t>(ny_t) * dy;
          dz = num != 0
                   ? ldz + static_cast<std::int32_t>(
                               (-3 * num) / (4 * static_cast<std::int64_t>(nz_t)))
                   : ldz;
        } else if (ay >= ax && ay > 0) {
          dx = ldx;
          dz = ldz;
          const std::int64_t num =
              static_cast<std::int64_t>(nx_t) * dx + static_cast<std::int64_t>(nz_t) * dz;
          dy = num != 0
                   ? ldy + static_cast<std::int32_t>(
                               (-3 * num) / (4 * static_cast<std::int64_t>(ny_t)))
                   : ldy;
        } else if (ax > 0) {
          dy = ldy;
          dz = ldz;
          const std::int64_t num =
              static_cast<std::int64_t>(ny_t) * dy + static_cast<std::int64_t>(nz_t) * dz;
          dx = num != 0
                   ? ldx + static_cast<std::int32_t>(
                               (-3 * num) / (4 * static_cast<std::int64_t>(nx_t)))
                   : ldx;
        } else {
          dx = ldx;
          dy = ldy;
          dz = ldz;
        }
      } else {
        const std::int32_t k_cnt = s.sc_adj_cnt[iu];
        if (k_cnt == 1) {
          const std::int32_t u0 = s.sc_adj_v[iu * 8u];
          px = s.sc_gx[static_cast<std::size_t>(u0)];
          py = s.sc_gy[static_cast<std::size_t>(u0)];
          pz = s.sc_gz[static_cast<std::size_t>(u0)];
        } else if (k_cnt > 1) {
          std::int32_t sum_x = 0, sum_y = 0, sum_z = 0;
          const std::size_t base = iu * 8u;
          for (std::int32_t k = 0; k < k_cnt; k++) {
            const std::int32_t u0 = s.sc_adj_v[base + static_cast<std::size_t>(k)];
            sum_x += s.sc_gx[static_cast<std::size_t>(u0)];
            sum_y += s.sc_gy[static_cast<std::size_t>(u0)];
            sum_z += s.sc_gz[static_cast<std::size_t>(u0)];
          }
          px = vmz8_round_div_exact(sum_x, k_cnt);
          py = vmz8_round_div_exact(sum_y, k_cnt);
          pz = vmz8_round_div_exact(sum_z, k_cnt);
        } else if (i > 0) {
          px = s.sc_gx[static_cast<std::size_t>(i - 1)];
          py = s.sc_gy[static_cast<std::size_t>(i - 1)];
          pz = s.sc_gz[static_cast<std::size_t>(i - 1)];
        }
        std::int32_t sym = vmz8_wire_u8(wire, dxo_pos, s.stream_end[8]);
        ++dxo_pos;
        std::int32_t u = sym < 192 ? sym : vmz8_read_exp192_slow(s, wire, sym);
        dx = vmz8_zigzag(u);
        sym = vmz8_wire_u8(wire, dyo_pos, s.stream_end[9]);
        ++dyo_pos;
        u = sym < 192 ? sym : vmz8_read_exp192_slow(s, wire, sym);
        dy = vmz8_zigzag(u);
        sym = vmz8_wire_u8(wire, dzo_pos, s.stream_end[10]);
        ++dzo_pos;
        u = sym < 192 ? sym : vmz8_read_exp192_slow(s, wire, sym);
        dz = vmz8_zigzag(u);
      }
      gx = px + dx;
      gy = py + dy;
      gz = pz + dz;
    }

    if (gx < 0 || gx > pos_max || gy < 0 || gy > pos_max || gz < 0 || gz > pos_max)
      throw std::runtime_error("vmz8 page decode: decoded position out of range");

    s.sc_gx[iu] = gx;
    s.sc_gy[iu] = gy;
    s.sc_gz[iu] = gz;
    if (gx < min_x)
      min_x = gx;
    if (gx > max_x)
      max_x = gx;
    if (gy < min_y)
      min_y = gy;
    if (gy > max_y)
      max_y = gy;
    if (gz < min_z)
      min_z = gz;
    if (gz > max_z)
      max_z = gz;

    const std::int32_t sid = bnd ? (zipped ? hit_sid
                                           : vmz8_find_or_insert_seam_vert(s, gx, gy, gz))
                                 : -1;
    s.cl_seam_tmp[iu] = sid;

    if (sid >= 0 && s.sv_has_attr[static_cast<std::size_t>(sid)] != 0) {
      const std::uint8_t attr = vmz8_wire_u8(wire, sa_pos, s.stream_end[3]);
      ++sa_pos;
      if (attr == 0) {
        s.sc_cav[iu] = s.sv_cav[static_cast<std::size_t>(sid)];
      } else {
        const std::int32_t cs = vmz8_wire_u8(wire, cav_pos, s.stream_end[15]);
        ++cav_pos;
        s.sc_cav[iu] = static_cast<std::uint8_t>(
            (static_cast<std::int32_t>(s.sv_cav[static_cast<std::size_t>(sid)]) + vmz8_zigzag(cs)) &
            0x3f);
      }
    } else {
      std::int32_t pcav = 32;
      if (n_par == 1) {
        const std::size_t base = iu * 4u;
        pcav = (static_cast<std::int32_t>(s.sc_cav[static_cast<std::size_t>(s.sc_par_a[base])]) +
                static_cast<std::int32_t>(s.sc_cav[static_cast<std::size_t>(s.sc_par_b[base])]) +
                1) >>
               1;
      } else if (n_par > 1) {
        std::int32_t sum_cav = 0;
        const std::size_t base = iu * 4u;
        for (std::int32_t k = 0; k < n_par; k++)
          sum_cav += static_cast<std::int32_t>(
                         s.sc_cav[static_cast<std::size_t>(s.sc_par_a[base + static_cast<std::size_t>(k)])]) +
                     static_cast<std::int32_t>(
                         s.sc_cav[static_cast<std::size_t>(s.sc_par_b[base + static_cast<std::size_t>(k)])]);
        pcav = (sum_cav + n_par) / (n_par << 1);
      } else {
        const std::int32_t k_cnt = s.sc_adj_cnt[iu];
        if (k_cnt == 1)
          pcav = s.sc_cav[static_cast<std::size_t>(s.sc_adj_v[iu * 8u])];
        else if (k_cnt > 1) {
          std::int32_t sum_cav = 0;
          const std::size_t base = iu * 8u;
          for (std::int32_t k = 0; k < k_cnt; k++) {
            const std::int32_t u0 = s.sc_adj_v[base + static_cast<std::size_t>(k)];
            sum_cav += s.sc_cav[static_cast<std::size_t>(u0)];
          }
          pcav = vmz8_round_div_exact(sum_cav, k_cnt);
        } else if (i > 0)
          pcav = s.sc_cav[iu - 1u];
      }
      const std::int32_t cs = vmz8_wire_u8(wire, cav_pos, s.stream_end[15]);
      ++cav_pos;
      const std::int32_t cv = (pcav + vmz8_zigzag(cs)) & 0x3f;
      s.sc_cav[iu] = static_cast<std::uint8_t>(cv);
      if (sid >= 0) {
        s.sv_cav[static_cast<std::size_t>(sid)] = static_cast<std::uint8_t>(cv);
        s.sv_has_attr[static_cast<std::size_t>(sid)] = 1;
      }
    }
  }

  s.zip_pos = zip_pos;
  s.seam_attr_pos = sa_pos;
  s.dxp_pos = dxp_pos;
  s.dyp_pos = dyp_pos;
  s.dzp_pos = dzp_pos;
  s.dxo_pos = dxo_pos;
  s.dyo_pos = dyo_pos;
  s.dzo_pos = dzo_pos;
  s.cav_pos = cav_pos;
  s.st_min_x = min_x;
  s.st_max_x = max_x;
  s.st_min_y = min_y;
  s.st_max_y = max_y;
  s.st_min_z = min_z;
  s.st_max_z = max_z;
}

inline void vmz8_pass1_uv(vmz8_scratch& s, std::span<std::uint8_t const> wire,
                          std::int32_t nv, std::int32_t pos_max, bool has_prior_seams,
                          std::int32_t prev_cl_x0, std::int32_t prev_cl_y0,
                          std::int32_t prev_cl_z0, std::int32_t prev_cl_u0,
                          std::int32_t prev_cl_v0) {
  std::size_t zip_pos = s.zip_pos;
  std::size_t sa_pos = s.seam_attr_pos;
  std::size_t dxp_pos = s.dxp_pos;
  std::size_t dyp_pos = s.dyp_pos;
  std::size_t dzp_pos = s.dzp_pos;
  std::size_t dxo_pos = s.dxo_pos;
  std::size_t dyo_pos = s.dyo_pos;
  std::size_t dzo_pos = s.dzo_pos;
  std::size_t uv_u_pos = s.uv_u_pos;
  std::size_t uv_v_pos = s.uv_v_pos;
  std::int32_t min_x = pos_max, min_y = pos_max, min_z = pos_max;
  std::int32_t max_x = 0, max_y = 0, max_z = 0;
  std::int32_t min_u = 65535, max_u = 0, min_v = 65535, max_v = 0;

  for (std::int32_t i = 0; i < nv; i++) {
    const std::size_t iu = static_cast<std::size_t>(i);
    const bool bnd = s.sc_is_bnd[iu] != 0;
    const std::int32_t n_par = s.sc_par_cnt[iu];
    const std::size_t base_par = iu * 4u;
    const std::int32_t ref_a = n_par > 0 ? s.sc_par_a[base_par] : -1;
    const std::int32_t ref_b = n_par > 0 ? s.sc_par_b[base_par] : -1;
    const std::int32_t ref_c = n_par > 0 ? s.sc_par_c[base_par] : -1;
    std::int32_t gx = 0, gy = 0, gz = 0;
    bool zipped = false;
    std::int32_t hit_sid = -1;
    std::int32_t e1x = 0, e1y = 0, e1z = 0, e2x = 0, e2y = 0, e2z = 0;
    bool has_edges = false;

    if (has_prior_seams && ((s.bnd_from_cnt[iu] | s.bnd_to_cnt[iu]) != 0)) {
      const std::int32_t c_cnt = vmz8_gather_zip_cands(s, i);
      if (c_cnt > 0) {
        const std::uint8_t z = vmz8_wire_u8(wire, zip_pos, s.stream_end[2]);
        ++zip_pos;
        if (z > 0) {
          const std::int32_t cand = static_cast<std::int32_t>(z) - 1;
          if (cand >= c_cnt)
            throw std::runtime_error("vmz8 page decode: zip candidate index out of range");
          hit_sid = s.cand_tmp[static_cast<std::size_t>(cand)];
          gx = s.sv_gx[static_cast<std::size_t>(hit_sid)];
          gy = s.sv_gy[static_cast<std::size_t>(hit_sid)];
          gz = s.sv_gz[static_cast<std::size_t>(hit_sid)];
          zipped = true;
        }
      }
    }

    if (!zipped) {
      std::int32_t px = prev_cl_x0, py = prev_cl_y0, pz = prev_cl_z0;
      std::int32_t dx = 0, dy = 0, dz = 0;
      if (n_par > 0) {
        if (n_par == 1) {
          px = s.sc_gx[static_cast<std::size_t>(ref_a)] +
               s.sc_gx[static_cast<std::size_t>(ref_b)] -
               s.sc_gx[static_cast<std::size_t>(ref_c)];
          py = s.sc_gy[static_cast<std::size_t>(ref_a)] +
               s.sc_gy[static_cast<std::size_t>(ref_b)] -
               s.sc_gy[static_cast<std::size_t>(ref_c)];
          pz = s.sc_gz[static_cast<std::size_t>(ref_a)] +
               s.sc_gz[static_cast<std::size_t>(ref_b)] -
               s.sc_gz[static_cast<std::size_t>(ref_c)];
        } else if (n_par == 2) {
          const std::int32_t a1 = s.sc_par_a[base_par + 1u];
          const std::int32_t b1 = s.sc_par_b[base_par + 1u];
          const std::int32_t c1 = s.sc_par_c[base_par + 1u];
          const std::int32_t sx2 =
              s.sc_gx[static_cast<std::size_t>(ref_a)] +
              s.sc_gx[static_cast<std::size_t>(ref_b)] -
              s.sc_gx[static_cast<std::size_t>(ref_c)] +
              s.sc_gx[static_cast<std::size_t>(a1)] + s.sc_gx[static_cast<std::size_t>(b1)] -
              s.sc_gx[static_cast<std::size_t>(c1)];
          const std::int32_t sy2 =
              s.sc_gy[static_cast<std::size_t>(ref_a)] +
              s.sc_gy[static_cast<std::size_t>(ref_b)] -
              s.sc_gy[static_cast<std::size_t>(ref_c)] +
              s.sc_gy[static_cast<std::size_t>(a1)] + s.sc_gy[static_cast<std::size_t>(b1)] -
              s.sc_gy[static_cast<std::size_t>(c1)];
          const std::int32_t sz2 =
              s.sc_gz[static_cast<std::size_t>(ref_a)] +
              s.sc_gz[static_cast<std::size_t>(ref_b)] -
              s.sc_gz[static_cast<std::size_t>(ref_c)] +
              s.sc_gz[static_cast<std::size_t>(a1)] + s.sc_gz[static_cast<std::size_t>(b1)] -
              s.sc_gz[static_cast<std::size_t>(c1)];
          px = sx2 >= 0 ? (sx2 + 1) / 2 : -((1 - sx2) / 2);
          py = sy2 >= 0 ? (sy2 + 1) / 2 : -((1 - sy2) / 2);
          pz = sz2 >= 0 ? (sz2 + 1) / 2 : -((1 - sz2) / 2);
        } else {
          std::int32_t sum_x = 0, sum_y = 0, sum_z = 0;
          for (std::int32_t k = 0; k < n_par; k++) {
            const std::int32_t a = s.sc_par_a[base_par + static_cast<std::size_t>(k)];
            const std::int32_t b = s.sc_par_b[base_par + static_cast<std::size_t>(k)];
            const std::int32_t c0 = s.sc_par_c[base_par + static_cast<std::size_t>(k)];
            sum_x += s.sc_gx[static_cast<std::size_t>(a)] +
                     s.sc_gx[static_cast<std::size_t>(b)] - s.sc_gx[static_cast<std::size_t>(c0)];
            sum_y += s.sc_gy[static_cast<std::size_t>(a)] +
                     s.sc_gy[static_cast<std::size_t>(b)] - s.sc_gy[static_cast<std::size_t>(c0)];
            sum_z += s.sc_gz[static_cast<std::size_t>(a)] +
                     s.sc_gz[static_cast<std::size_t>(b)] - s.sc_gz[static_cast<std::size_t>(c0)];
          }
          px = vmz8_round_div_exact(sum_x, n_par);
          py = vmz8_round_div_exact(sum_y, n_par);
          pz = vmz8_round_div_exact(sum_z, n_par);
        }
        std::int32_t sym = vmz8_wire_u8(wire, dxp_pos, s.stream_end[5]);
        ++dxp_pos;
        std::int32_t u = sym < 192 ? sym : vmz8_read_exp192_slow(s, wire, sym);
        const std::int32_t ldx = vmz8_zigzag(u);
        sym = vmz8_wire_u8(wire, dyp_pos, s.stream_end[6]);
        ++dyp_pos;
        u = sym < 192 ? sym : vmz8_read_exp192_slow(s, wire, sym);
        const std::int32_t ldy = vmz8_zigzag(u);
        sym = vmz8_wire_u8(wire, dzp_pos, s.stream_end[7]);
        ++dzp_pos;
        u = sym < 192 ? sym : vmz8_read_exp192_slow(s, wire, sym);
        const std::int32_t ldz = vmz8_zigzag(u);

        e1x = s.sc_gx[static_cast<std::size_t>(ref_a)] -
              s.sc_gx[static_cast<std::size_t>(ref_c)];
        e1y = s.sc_gy[static_cast<std::size_t>(ref_a)] -
              s.sc_gy[static_cast<std::size_t>(ref_c)];
        e1z = s.sc_gz[static_cast<std::size_t>(ref_a)] -
              s.sc_gz[static_cast<std::size_t>(ref_c)];
        e2x = s.sc_gx[static_cast<std::size_t>(ref_b)] -
              s.sc_gx[static_cast<std::size_t>(ref_c)];
        e2y = s.sc_gy[static_cast<std::size_t>(ref_b)] -
              s.sc_gy[static_cast<std::size_t>(ref_c)];
        e2z = s.sc_gz[static_cast<std::size_t>(ref_b)] -
              s.sc_gz[static_cast<std::size_t>(ref_c)];
        has_edges = true;
        const std::int32_t nx_t = e1y * e2z - e1z * e2y;
        const std::int32_t ny_t = e1z * e2x - e1x * e2z;
        const std::int32_t nz_t = e1x * e2y - e1y * e2x;
        const std::int32_t ax = nx_t < 0 ? -nx_t : nx_t;
        const std::int32_t ay = ny_t < 0 ? -ny_t : ny_t;
        const std::int32_t az = nz_t < 0 ? -nz_t : nz_t;
        if (az >= ax && az >= ay && az > 0) {
          dx = ldx;
          dy = ldy;
          const std::int64_t num =
              static_cast<std::int64_t>(nx_t) * dx + static_cast<std::int64_t>(ny_t) * dy;
          dz = num != 0
                   ? ldz + static_cast<std::int32_t>(
                               (-3 * num) / (4 * static_cast<std::int64_t>(nz_t)))
                   : ldz;
        } else if (ay >= ax && ay > 0) {
          dx = ldx;
          dz = ldz;
          const std::int64_t num =
              static_cast<std::int64_t>(nx_t) * dx + static_cast<std::int64_t>(nz_t) * dz;
          dy = num != 0
                   ? ldy + static_cast<std::int32_t>(
                               (-3 * num) / (4 * static_cast<std::int64_t>(ny_t)))
                   : ldy;
        } else if (ax > 0) {
          dy = ldy;
          dz = ldz;
          const std::int64_t num =
              static_cast<std::int64_t>(ny_t) * dy + static_cast<std::int64_t>(nz_t) * dz;
          dx = num != 0
                   ? ldx + static_cast<std::int32_t>(
                               (-3 * num) / (4 * static_cast<std::int64_t>(nx_t)))
                   : ldx;
        } else {
          dx = ldx;
          dy = ldy;
          dz = ldz;
        }
      } else {
        const std::int32_t k_cnt = s.sc_adj_cnt[iu];
        if (k_cnt == 1) {
          const std::int32_t u0 = s.sc_adj_v[iu * 8u];
          px = s.sc_gx[static_cast<std::size_t>(u0)];
          py = s.sc_gy[static_cast<std::size_t>(u0)];
          pz = s.sc_gz[static_cast<std::size_t>(u0)];
        } else if (k_cnt > 1) {
          std::int32_t sum_x = 0, sum_y = 0, sum_z = 0;
          const std::size_t base = iu * 8u;
          for (std::int32_t k = 0; k < k_cnt; k++) {
            const std::int32_t u0 = s.sc_adj_v[base + static_cast<std::size_t>(k)];
            sum_x += s.sc_gx[static_cast<std::size_t>(u0)];
            sum_y += s.sc_gy[static_cast<std::size_t>(u0)];
            sum_z += s.sc_gz[static_cast<std::size_t>(u0)];
          }
          px = vmz8_round_div_exact(sum_x, k_cnt);
          py = vmz8_round_div_exact(sum_y, k_cnt);
          pz = vmz8_round_div_exact(sum_z, k_cnt);
        } else if (i > 0) {
          px = s.sc_gx[iu - 1u];
          py = s.sc_gy[iu - 1u];
          pz = s.sc_gz[iu - 1u];
        }
        std::int32_t sym = vmz8_wire_u8(wire, dxo_pos, s.stream_end[8]);
        ++dxo_pos;
        std::int32_t u = sym < 192 ? sym : vmz8_read_exp192_slow(s, wire, sym);
        dx = vmz8_zigzag(u);
        sym = vmz8_wire_u8(wire, dyo_pos, s.stream_end[9]);
        ++dyo_pos;
        u = sym < 192 ? sym : vmz8_read_exp192_slow(s, wire, sym);
        dy = vmz8_zigzag(u);
        sym = vmz8_wire_u8(wire, dzo_pos, s.stream_end[10]);
        ++dzo_pos;
        u = sym < 192 ? sym : vmz8_read_exp192_slow(s, wire, sym);
        dz = vmz8_zigzag(u);
      }
      gx = px + dx;
      gy = py + dy;
      gz = pz + dz;
    }

    if (gx < 0 || gx > pos_max || gy < 0 || gy > pos_max || gz < 0 || gz > pos_max)
      throw std::runtime_error("vmz8 page decode: decoded position out of range");

    s.sc_gx[iu] = gx;
    s.sc_gy[iu] = gy;
    s.sc_gz[iu] = gz;
    if (gx < min_x)
      min_x = gx;
    if (gx > max_x)
      max_x = gx;
    if (gy < min_y)
      min_y = gy;
    if (gy > max_y)
      max_y = gy;
    if (gz < min_z)
      min_z = gz;
    if (gz > max_z)
      max_z = gz;

    const std::int32_t sid = bnd ? (zipped ? hit_sid
                                           : vmz8_find_or_insert_seam_vert(s, gx, gy, gz))
                                 : -1;
    s.cl_seam_tmp[iu] = sid;

    std::int32_t qu = 0, qv = 0;
    bool uv_copied = false;
    if (sid >= 0 && s.sv_has_attr[static_cast<std::size_t>(sid)] != 0) {
      const std::uint8_t attr = vmz8_wire_u8(wire, sa_pos, s.stream_end[3]);
      ++sa_pos;
      if (attr == 0) {
        qu = static_cast<std::int32_t>(s.sv_u[static_cast<std::size_t>(sid)]);
        qv = static_cast<std::int32_t>(s.sv_v[static_cast<std::size_t>(sid)]);
        uv_copied = true;
      }
    }
    if (!uv_copied) {
      std::int32_t pu = prev_cl_u0, pv = prev_cl_v0;
      if (n_par > 0) {
        if (!has_edges) {
          e1x = s.sc_gx[static_cast<std::size_t>(ref_a)] -
                s.sc_gx[static_cast<std::size_t>(ref_c)];
          e1y = s.sc_gy[static_cast<std::size_t>(ref_a)] -
                s.sc_gy[static_cast<std::size_t>(ref_c)];
          e1z = s.sc_gz[static_cast<std::size_t>(ref_a)] -
                s.sc_gz[static_cast<std::size_t>(ref_c)];
          e2x = s.sc_gx[static_cast<std::size_t>(ref_b)] -
                s.sc_gx[static_cast<std::size_t>(ref_c)];
          e2y = s.sc_gy[static_cast<std::size_t>(ref_b)] -
                s.sc_gy[static_cast<std::size_t>(ref_c)];
          e2z = s.sc_gz[static_cast<std::size_t>(ref_b)] -
                s.sc_gz[static_cast<std::size_t>(ref_c)];
        }
        const std::int32_t dpx = gx - s.sc_gx[static_cast<std::size_t>(ref_c)];
        const std::int32_t dpy = gy - s.sc_gy[static_cast<std::size_t>(ref_c)];
        const std::int32_t dpz = gz - s.sc_gz[static_cast<std::size_t>(ref_c)];
        const std::int32_t mx = (std::abs(e1x) | std::abs(e1y) | std::abs(e1z) |
                                 std::abs(e2x) | std::abs(e2y) | std::abs(e2z) |
                                 std::abs(dpx) | std::abs(dpy) | std::abs(dpz));
        const std::int32_t sh =
            mx > 255 ? 24 - std::countl_zero<std::uint32_t>(static_cast<std::uint32_t>(mx)) : 0;
        const std::int32_t a1x = e1x >> sh, a1y = e1y >> sh, a1z = e1z >> sh;
        const std::int32_t a2x = e2x >> sh, a2y = e2y >> sh, a2z = e2z >> sh;
        const std::int32_t bpx = dpx >> sh, bpy = dpy >> sh, bpz = dpz >> sh;
        const std::int64_t d11 =
            static_cast<std::int64_t>(a1x) * a1x + static_cast<std::int64_t>(a1y) * a1y +
            static_cast<std::int64_t>(a1z) * a1z;
        const std::int64_t d12 =
            static_cast<std::int64_t>(a1x) * a2x + static_cast<std::int64_t>(a1y) * a2y +
            static_cast<std::int64_t>(a1z) * a2z;
        const std::int64_t d22 =
            static_cast<std::int64_t>(a2x) * a2x + static_cast<std::int64_t>(a2y) * a2y +
            static_cast<std::int64_t>(a2z) * a2z;
        const std::int64_t det = d11 * d22 - d12 * d12;
        bool bary_ok = false;
        if (det > 0) {
          const std::int64_t r1 =
              static_cast<std::int64_t>(bpx) * a1x + static_cast<std::int64_t>(bpy) * a1y +
              static_cast<std::int64_t>(bpz) * a1z;
          const std::int64_t r2 =
              static_cast<std::int64_t>(bpx) * a2x + static_cast<std::int64_t>(bpy) * a2y +
              static_cast<std::int64_t>(bpz) * a2z;
          const std::int32_t al_q = vmz8_div_trunc_i32((r1 * d22 - r2 * d12) * 256, det);
          const std::int32_t be_q2 = vmz8_div_trunc_i32((d11 * r2 - d12 * r1) * 256, det);
          if (al_q > -1024 && al_q < 1024 && be_q2 > -1024 && be_q2 < 1024) {
            const std::int32_t uc = s.sc_u16[static_cast<std::size_t>(ref_c)];
            const std::int32_t vc = s.sc_v16[static_cast<std::size_t>(ref_c)];
            const std::int32_t du_a =
                ((s.sc_u16[static_cast<std::size_t>(ref_a)] - uc + 32768) & 0xffff) - 32768;
            const std::int32_t du_b =
                ((s.sc_u16[static_cast<std::size_t>(ref_b)] - uc + 32768) & 0xffff) - 32768;
            const std::int32_t dv_a =
                ((s.sc_v16[static_cast<std::size_t>(ref_a)] - vc + 32768) & 0xffff) - 32768;
            const std::int32_t dv_b =
                ((s.sc_v16[static_cast<std::size_t>(ref_b)] - vc + 32768) & 0xffff) - 32768;
            const std::int32_t su = al_q * du_a + be_q2 * du_b;
            const std::int32_t sv = al_q * dv_a + be_q2 * dv_b;
            pu = (uc + (su >= 0 ? su >> 8 : -((-su) >> 8))) & 0xffff;
            pv = (vc + (sv >= 0 ? sv >> 8 : -((-sv) >> 8))) & 0xffff;
            bary_ok = true;
          }
        }
        if (!bary_ok) {
          if (n_par == 1) {
            pu = s.sc_u16[static_cast<std::size_t>(ref_a)] +
                 s.sc_u16[static_cast<std::size_t>(ref_b)] -
                 s.sc_u16[static_cast<std::size_t>(ref_c)];
            pv = s.sc_v16[static_cast<std::size_t>(ref_a)] +
                 s.sc_v16[static_cast<std::size_t>(ref_b)] -
                 s.sc_v16[static_cast<std::size_t>(ref_c)];
          } else if (n_par == 2) {
            const std::int32_t a1 = s.sc_par_a[base_par + 1u];
            const std::int32_t b1 = s.sc_par_b[base_par + 1u];
            const std::int32_t c1 = s.sc_par_c[base_par + 1u];
            const std::int32_t su2 =
                s.sc_u16[static_cast<std::size_t>(ref_a)] +
                s.sc_u16[static_cast<std::size_t>(ref_b)] -
                s.sc_u16[static_cast<std::size_t>(ref_c)] +
                s.sc_u16[static_cast<std::size_t>(a1)] +
                s.sc_u16[static_cast<std::size_t>(b1)] -
                s.sc_u16[static_cast<std::size_t>(c1)];
            const std::int32_t sv2 =
                s.sc_v16[static_cast<std::size_t>(ref_a)] +
                s.sc_v16[static_cast<std::size_t>(ref_b)] -
                s.sc_v16[static_cast<std::size_t>(ref_c)] +
                s.sc_v16[static_cast<std::size_t>(a1)] +
                s.sc_v16[static_cast<std::size_t>(b1)] -
                s.sc_v16[static_cast<std::size_t>(c1)];
            pu = su2 >= 0 ? (su2 + 1) / 2 : -((1 - su2) / 2);
            pv = sv2 >= 0 ? (sv2 + 1) / 2 : -((1 - sv2) / 2);
          } else {
            std::int32_t sum_u = 0, sum_v = 0;
            for (std::int32_t k = 0; k < n_par; k++) {
              const std::int32_t a = s.sc_par_a[base_par + static_cast<std::size_t>(k)];
              const std::int32_t b = s.sc_par_b[base_par + static_cast<std::size_t>(k)];
              const std::int32_t c0 = s.sc_par_c[base_par + static_cast<std::size_t>(k)];
              sum_u += s.sc_u16[static_cast<std::size_t>(a)] +
                       s.sc_u16[static_cast<std::size_t>(b)] -
                       s.sc_u16[static_cast<std::size_t>(c0)];
              sum_v += s.sc_v16[static_cast<std::size_t>(a)] +
                       s.sc_v16[static_cast<std::size_t>(b)] -
                       s.sc_v16[static_cast<std::size_t>(c0)];
            }
            pu = vmz8_round_div_exact(sum_u, n_par);
            pv = vmz8_round_div_exact(sum_v, n_par);
          }
        }
      } else {
        const std::int32_t k_cnt = s.sc_adj_cnt[iu];
        if (k_cnt == 1) {
          const std::int32_t u0 = s.sc_adj_v[iu * 8u];
          pu = s.sc_u16[static_cast<std::size_t>(u0)];
          pv = s.sc_v16[static_cast<std::size_t>(u0)];
        } else if (k_cnt > 1) {
          std::int32_t sum_u = 0, sum_v = 0;
          const std::size_t base = iu * 8u;
          for (std::int32_t k = 0; k < k_cnt; k++) {
            const std::int32_t u0 = s.sc_adj_v[base + static_cast<std::size_t>(k)];
            sum_u += s.sc_u16[static_cast<std::size_t>(u0)];
            sum_v += s.sc_v16[static_cast<std::size_t>(u0)];
          }
          pu = vmz8_round_div_exact(sum_u, k_cnt);
          pv = vmz8_round_div_exact(sum_v, k_cnt);
        } else if (i > 0) {
          pu = s.sc_u16[iu - 1u];
          pv = s.sc_v16[iu - 1u];
        }
      }
      std::int32_t sym = vmz8_wire_u8(wire, uv_u_pos, s.stream_end[16]);
      ++uv_u_pos;
      std::int32_t u = sym < 192 ? sym : vmz8_read_exp192_slow(s, wire, sym);
      qu = (pu + vmz8_zigzag(u)) & 0xffff;
      sym = vmz8_wire_u8(wire, uv_v_pos, s.stream_end[17]);
      ++uv_v_pos;
      u = sym < 192 ? sym : vmz8_read_exp192_slow(s, wire, sym);
      qv = (pv + vmz8_zigzag(u)) & 0xffff;
      if (sid >= 0 && s.sv_has_attr[static_cast<std::size_t>(sid)] == 0) {
        s.sv_u[static_cast<std::size_t>(sid)] = static_cast<std::uint16_t>(qu);
        s.sv_v[static_cast<std::size_t>(sid)] = static_cast<std::uint16_t>(qv);
        s.sv_has_attr[static_cast<std::size_t>(sid)] = 1;
      }
    }

    s.sc_u16[iu] = qu;
    s.sc_v16[iu] = qv;
    if (qu < min_u)
      min_u = qu;
    if (qu > max_u)
      max_u = qu;
    if (qv < min_v)
      min_v = qv;
    if (qv > max_v)
      max_v = qv;
  }

  s.zip_pos = zip_pos;
  s.seam_attr_pos = sa_pos;
  s.dxp_pos = dxp_pos;
  s.dyp_pos = dyp_pos;
  s.dzp_pos = dzp_pos;
  s.dxo_pos = dxo_pos;
  s.dyo_pos = dyo_pos;
  s.dzo_pos = dzo_pos;
  s.uv_u_pos = uv_u_pos;
  s.uv_v_pos = uv_v_pos;
  s.st_min_x = min_x;
  s.st_max_x = max_x;
  s.st_min_y = min_y;
  s.st_max_y = max_y;
  s.st_min_z = min_z;
  s.st_max_z = max_z;
  s.st_min_u = min_u;
  s.st_max_u = max_u;
  s.st_min_v = min_v;
  s.st_max_v = max_v;
}

inline void vmz8_commit_cluster_and_geo_n(vmz8_scratch& s, std::int32_t v_off,
                                          std::int32_t t_off, std::int32_t nv, std::int32_t nt,
                                          bool has_uv, double sx, double sy, double sz) {
  for (std::int32_t i = 0; i < nv; i++) {
    const std::size_t iu = static_cast<std::size_t>(i);
    const std::size_t vi = static_cast<std::size_t>(v_off) + iu;
    s.v_gx[vi] = s.sc_gx[iu];
    s.v_gy[vi] = s.sc_gy[iu];
    s.v_gz[vi] = s.sc_gz[iu];
    s.v_gnx[vi] = 0.0;
    s.v_gny[vi] = 0.0;
    s.v_gnz[vi] = 0.0;
    const bool bnd = s.sc_is_bnd[iu] != 0;
    s.v_is_bnd[vi] = s.sc_is_bnd[iu];
    s.v_seam_id[vi] = s.cl_seam_tmp[iu];
    if (bnd) {
      const std::int32_t k_cnt = s.sc_adj_cnt[iu];
      s.v_adj_cnt[vi] = s.sc_adj_cnt[iu];
      const std::size_t dst_b = vi * 8u;
      const std::size_t src_b = iu * 8u;
      for (std::int32_t k = 0; k < k_cnt; k++)
        s.v_adj_v[dst_b + static_cast<std::size_t>(k)] =
            s.sc_adj_v[src_b + static_cast<std::size_t>(k)];
    }
    if (!has_uv) {
      s.v_cav[vi] = s.sc_cav[iu];
    } else {
      s.v_u16[vi] = static_cast<std::uint16_t>(s.sc_u16[iu]);
      s.v_v16[vi] = static_cast<std::uint16_t>(s.sc_v16[iu]);
    }
  }
  const std::size_t nt3 = static_cast<std::size_t>(nt) * 3u;
  const std::size_t t_off3 = static_cast<std::size_t>(t_off) * 3u;
  for (std::size_t t3 = 0; t3 < nt3; t3 += 3u) {
    const std::int32_t n0 = s.sc_idx[t3];
    const std::int32_t n1 = s.sc_idx[t3 + 1u];
    const std::int32_t n2 = s.sc_idx[t3 + 2u];
    const double e1x = static_cast<double>(s.sc_gx[static_cast<std::size_t>(n1)] -
                                           s.sc_gx[static_cast<std::size_t>(n0)]) *
                       sx;
    const double e1y = static_cast<double>(s.sc_gy[static_cast<std::size_t>(n1)] -
                                           s.sc_gy[static_cast<std::size_t>(n0)]) *
                       sy;
    const double e1z = static_cast<double>(s.sc_gz[static_cast<std::size_t>(n1)] -
                                           s.sc_gz[static_cast<std::size_t>(n0)]) *
                       sz;
    const double e2x = static_cast<double>(s.sc_gx[static_cast<std::size_t>(n2)] -
                                           s.sc_gx[static_cast<std::size_t>(n0)]) *
                       sx;
    const double e2y = static_cast<double>(s.sc_gy[static_cast<std::size_t>(n2)] -
                                           s.sc_gy[static_cast<std::size_t>(n0)]) *
                       sy;
    const double e2z = static_cast<double>(s.sc_gz[static_cast<std::size_t>(n2)] -
                                           s.sc_gz[static_cast<std::size_t>(n0)]) *
                       sz;
    const double cx = e1y * e2z - e1z * e2y;
    const double cy = e1z * e2x - e1x * e2z;
    const double cz = e1x * e2y - e1y * e2x;
    const std::size_t v0 = static_cast<std::size_t>(v_off) + static_cast<std::size_t>(n0);
    const std::size_t v1 = static_cast<std::size_t>(v_off) + static_cast<std::size_t>(n1);
    const std::size_t v2 = static_cast<std::size_t>(v_off) + static_cast<std::size_t>(n2);
    s.v_gnx[v0] += cx;
    s.v_gny[v0] += cy;
    s.v_gnz[v0] += cz;
    s.v_gnx[v1] += cx;
    s.v_gny[v1] += cy;
    s.v_gnz[v1] += cz;
    s.v_gnx[v2] += cx;
    s.v_gny[v2] += cy;
    s.v_gnz[v2] += cz;
    s.v_rot_idx[t_off3 + t3] = s.sc_rot_idx[t3];
    s.v_rot_idx[t_off3 + t3 + 1u] = s.sc_rot_idx[t3 + 1u];
    s.v_rot_idx[t_off3 + t3 + 2u] = s.sc_rot_idx[t3 + 2u];
  }
  for (std::int32_t i = 0; i < nv; i++) {
    const std::int32_t sid = s.cl_seam_tmp[static_cast<std::size_t>(i)];
    if (sid >= 0) {
      const std::size_t su = static_cast<std::size_t>(sid);
      const std::size_t vi = static_cast<std::size_t>(v_off) + static_cast<std::size_t>(i);
      s.sv_geo_x[su] += s.v_gnx[vi];
      s.sv_geo_y[su] += s.v_gny[vi];
      s.sv_geo_z[su] += s.v_gnz[vi];
      s.sv_geo_cnt[su]++;
    }
  }
}

inline void vmz8_pass2_pack_no_uv(vmz8_scratch& s, std::span<std::uint32_t> out_u32,
                                  std::size_t w_start, std::int32_t v_off, std::int32_t t_off,
                                  std::int32_t nv, std::int32_t nt, std::int32_t bx,
                                  std::int32_t by, std::int32_t bz, std::int32_t idx_bits,
                                  std::int32_t tri_delta_bits, std::int32_t tri_bits,
                                  std::int32_t min_x, std::int32_t min_y, std::int32_t min_z,
                                  std::span<std::uint8_t const> wire) {
  std::size_t sn_pos = s.seam_nor_pos;
  std::size_t nx_int_pos = s.nx_int_pos;
  std::size_t ny_int_pos = s.ny_int_pos;
  std::size_t nx_bnd_pos = s.nx_bnd_pos;
  std::size_t ny_bnd_pos = s.ny_bnd_pos;
  std::size_t w_pos = w_start;
  std::uint32_t w_acc = 0;
  std::int32_t w_bits = 0;
  const std::int32_t bx_mask = (1 << bx) - 1;
  const std::int32_t by_mask = (1 << by) - 1;
  const std::int32_t bz_mask = (1 << bz) - 1;
  const std::int32_t bxy = bx + by;
  const std::int32_t bxyz = bxy + bz;
  const bool fuse_pos = bxyz <= 31;
  const std::int32_t idx_mask = (1 << idx_bits) - 1;
  const std::int32_t d_mask = (1 << tri_delta_bits) - 1;

  for (std::int32_t i = 0; i < nv; i++) {
    const std::size_t vi = static_cast<std::size_t>(v_off) + static_cast<std::size_t>(i);
    const std::size_t iu = static_cast<std::size_t>(i);
    std::int32_t nx = 0, ny = 0;
    const bool bnd = s.v_is_bnd[vi] != 0;
    bool need_oct = true;
    double gnx = 0.0, gny = 0.0, gnz = 0.0;
    std::int32_t sid = -1;
    if (!bnd) {
      gnx = s.v_gnx[vi];
      gny = s.v_gny[vi];
      gnz = s.v_gnz[vi];
    } else {
      sid = s.v_seam_id[vi];
      const std::size_t su = static_cast<std::size_t>(sid);
      if (s.sv_has_nor[su] != 0) {
        need_oct = false;
        const std::uint8_t sn = vmz8_wire_u8(wire, sn_pos, s.stream_end[4]);
        ++sn_pos;
        if (sn == 0) {
          nx = s.sv_nx[su];
          ny = s.sv_ny[su];
        } else {
          const std::int32_t s_nx = vmz8_wire_u8(wire, nx_bnd_pos, s.stream_end[13]);
          ++nx_bnd_pos;
          const std::int32_t s_ny = vmz8_wire_u8(wire, ny_bnd_pos, s.stream_end[14]);
          ++ny_bnd_pos;
          nx = (static_cast<std::int32_t>(s.sv_nx[su]) + vmz8_zigzag(s_nx)) & 0xff;
          ny = (static_cast<std::int32_t>(s.sv_ny[su]) + vmz8_zigzag(s_ny)) & 0xff;
        }
        s.sc_dnx[iu] = 0;
        s.sc_dny[iu] = 0;
      } else {
        gnx = s.sv_geo_x[su];
        gny = s.sv_geo_y[su];
        gnz = s.sv_geo_z[su];
      }
    }
    if (need_oct) {
      const double n_len = std::sqrt(gnx * gnx + gny * gny + gnz * gnz);
      if (n_len > 1e-12) {
        gnx /= n_len;
        gny /= n_len;
        gnz /= n_len;
      } else {
        gnx = 0.0;
        gny = 1.0;
        gnz = 0.0;
      }
      const double l1 = std::abs(gnx) + std::abs(gny) + std::abs(gnz);
      double ox = l1 > 1e-12 ? gnx / l1 : 0.0;
      double oy = l1 > 1e-12 ? gny / l1 : 0.0;
      if (gnz < 0.0) {
        const double tx = (1.0 - std::abs(oy)) * (ox >= 0.0 ? 1.0 : -1.0);
        oy = (1.0 - std::abs(ox)) * (oy >= 0.0 ? 1.0 : -1.0);
        ox = tx;
      }
      std::int32_t ix = static_cast<std::int32_t>(std::floor(ox * 127.0 + 0.5));
      if (ix < -127)
        ix = -127;
      else if (ix > 127)
        ix = 127;
      std::int32_t iy = static_cast<std::int32_t>(std::floor(oy * 127.0 + 0.5));
      if (iy < -127)
        iy = -127;
      else if (iy > 127)
        iy = 127;
      std::int32_t dnx = 0, dny = 0;
      if (!bnd || s.sv_geo_cnt[static_cast<std::size_t>(sid)] >= 2) {
        const std::int32_t s_nx = vmz8_wire_u8(wire, nx_int_pos, s.stream_end[11]);
        ++nx_int_pos;
        const std::int32_t s_ny = vmz8_wire_u8(wire, ny_int_pos, s.stream_end[12]);
        ++ny_int_pos;
        dnx = vmz8_zigzag(s_nx);
        dny = vmz8_zigzag(s_ny);
      } else {
        std::int32_t sx_r = 0, sy_r = 0, k_r = 0;
        const std::int32_t k_cnt = s.v_adj_cnt[vi];
        const std::size_t base = vi * 8u;
        for (std::int32_t k = 0; k < k_cnt; k++) {
          const std::int32_t u0 = s.v_adj_v[base + static_cast<std::size_t>(k)];
          if (s.v_is_bnd[static_cast<std::size_t>(v_off) + static_cast<std::size_t>(u0)] != 0) {
            sx_r += s.sc_dnx[static_cast<std::size_t>(u0)];
            sy_r += s.sc_dny[static_cast<std::size_t>(u0)];
            k_r++;
          }
        }
        const std::int32_t p_rx = k_r > 0 ? (sx_r / (k_r << 1)) : 0;
        const std::int32_t p_ry = k_r > 0 ? (sy_r / (k_r << 1)) : 0;
        const std::int32_t s_nx = vmz8_wire_u8(wire, nx_bnd_pos, s.stream_end[13]);
        ++nx_bnd_pos;
        const std::int32_t s_ny = vmz8_wire_u8(wire, ny_bnd_pos, s.stream_end[14]);
        ++ny_bnd_pos;
        dnx = (p_rx + vmz8_zigzag(s_nx)) & 0xff;
        if (dnx >= 128)
          dnx -= 256;
        dny = (p_ry + vmz8_zigzag(s_ny)) & 0xff;
        if (dny >= 128)
          dny -= 256;
      }
      s.sc_dnx[iu] = dnx;
      s.sc_dny[iu] = dny;
      nx = (((ix + 128) & 0xff) + dnx) & 0xff;
      ny = (((iy + 128) & 0xff) + dny) & 0xff;
      if (bnd) {
        s.sv_nx[static_cast<std::size_t>(sid)] = static_cast<std::uint8_t>(nx);
        s.sv_ny[static_cast<std::size_t>(sid)] = static_cast<std::uint8_t>(ny);
        s.sv_has_nor[static_cast<std::size_t>(sid)] = 1;
      }
    }

    if (fuse_pos) {
      if (bxyz > 0) {
        const std::int32_t v =
            ((s.v_gx[vi] - min_x) & bx_mask) |
            (((s.v_gy[vi] - min_y) & by_mask) << bx) |
            (((s.v_gz[vi] - min_z) & bz_mask) << bxy);
        w_acc |= static_cast<std::uint32_t>(v) << w_bits;
        w_bits += bxyz;
        if (w_bits >= 32) {
          out_u32[w_pos++] = w_acc;
          w_bits -= 32;
          w_acc = w_bits > 0 ? (static_cast<std::uint32_t>(v) >> (bxyz - w_bits)) : 0u;
        }
      }
    } else {
      if (bx > 0) {
        const std::int32_t v = (s.v_gx[vi] - min_x) & bx_mask;
        w_acc |= static_cast<std::uint32_t>(v) << w_bits;
        w_bits += bx;
        if (w_bits >= 32) {
          out_u32[w_pos++] = w_acc;
          w_bits -= 32;
          w_acc = w_bits > 0 ? (static_cast<std::uint32_t>(v) >> (bx - w_bits)) : 0u;
        }
      }
      if (by > 0) {
        const std::int32_t v = (s.v_gy[vi] - min_y) & by_mask;
        w_acc |= static_cast<std::uint32_t>(v) << w_bits;
        w_bits += by;
        if (w_bits >= 32) {
          out_u32[w_pos++] = w_acc;
          w_bits -= 32;
          w_acc = w_bits > 0 ? (static_cast<std::uint32_t>(v) >> (by - w_bits)) : 0u;
        }
      }
      if (bz > 0) {
        const std::int32_t v = (s.v_gz[vi] - min_z) & bz_mask;
        w_acc |= static_cast<std::uint32_t>(v) << w_bits;
        w_bits += bz;
        if (w_bits >= 32) {
          out_u32[w_pos++] = w_acc;
          w_bits -= 32;
          w_acc = w_bits > 0 ? (static_cast<std::uint32_t>(v) >> (bz - w_bits)) : 0u;
        }
      }
    }
    {
      const std::int32_t v =
          nx | (ny << 8) | ((static_cast<std::int32_t>(s.v_cav[vi]) & 0x3f) << 16);
      w_acc |= static_cast<std::uint32_t>(v) << w_bits;
      w_bits += 22;
      if (w_bits >= 32) {
        out_u32[w_pos++] = w_acc;
        w_bits -= 32;
        w_acc = w_bits > 0 ? (static_cast<std::uint32_t>(v) >> (22 - w_bits)) : 0u;
      }
    }
  }

  const std::int32_t d2_shift = idx_bits + tri_delta_bits;
  const std::size_t end3 =
      (static_cast<std::size_t>(t_off) + static_cast<std::size_t>(nt)) * 3u;
  for (std::size_t t3 = static_cast<std::size_t>(t_off) * 3u; t3 < end3; t3 += 3u) {
    const std::int32_t v0 = s.v_rot_idx[t3];
    const std::int32_t v1 = s.v_rot_idx[t3 + 1u];
    const std::int32_t v2 = s.v_rot_idx[t3 + 2u];
    const std::int32_t packed_tri = (v0 & idx_mask) |
                                    (((v1 - v0) & d_mask) << idx_bits) |
                                    (((v2 - v0) & d_mask) << d2_shift);
    w_acc |= static_cast<std::uint32_t>(packed_tri) << w_bits;
    w_bits += tri_bits;
    if (w_bits >= 32) {
      out_u32[w_pos++] = w_acc;
      w_bits -= 32;
      w_acc = w_bits > 0 ? (static_cast<std::uint32_t>(packed_tri) >> (tri_bits - w_bits)) : 0u;
    }
  }
  if (w_bits > 0)
    out_u32[w_pos] = w_acc;

  s.seam_nor_pos = sn_pos;
  s.nx_int_pos = nx_int_pos;
  s.ny_int_pos = ny_int_pos;
  s.nx_bnd_pos = nx_bnd_pos;
  s.ny_bnd_pos = ny_bnd_pos;
}

inline void vmz8_pass2_pack_uv(vmz8_scratch& s, std::span<std::uint32_t> out_u32,
                               std::size_t w_start, std::int32_t v_off, std::int32_t t_off,
                               std::int32_t nv, std::int32_t nt, std::int32_t bx,
                               std::int32_t by, std::int32_t bz, std::int32_t bu,
                               std::int32_t bv, std::int32_t idx_bits,
                               std::int32_t tri_delta_bits, std::int32_t tri_bits,
                               std::int32_t min_x, std::int32_t min_y, std::int32_t min_z,
                               std::int32_t min_u, std::int32_t min_v,
                               std::span<std::uint8_t const> wire) {
  std::size_t sn_pos = s.seam_nor_pos;
  std::size_t nx_int_pos = s.nx_int_pos;
  std::size_t ny_int_pos = s.ny_int_pos;
  std::size_t nx_bnd_pos = s.nx_bnd_pos;
  std::size_t ny_bnd_pos = s.ny_bnd_pos;
  std::size_t w_pos = w_start;
  std::uint32_t w_acc = 0;
  std::int32_t w_bits = 0;
  const std::int32_t bx_mask = (1 << bx) - 1;
  const std::int32_t by_mask = (1 << by) - 1;
  const std::int32_t bz_mask = (1 << bz) - 1;
  const std::int32_t bu_mask = (1 << bu) - 1;
  const std::int32_t bv_mask = (1 << bv) - 1;
  const std::int32_t bxy = bx + by;
  const std::int32_t bxyz = bxy + bz;
  const bool fuse_pos = bxyz <= 31;
  const std::int32_t buv = bu + bv;
  const bool fuse_uv = buv <= 31;
  const std::int32_t idx_mask = (1 << idx_bits) - 1;
  const std::int32_t d_mask = (1 << tri_delta_bits) - 1;

  for (std::int32_t i = 0; i < nv; i++) {
    const std::size_t vi = static_cast<std::size_t>(v_off) + static_cast<std::size_t>(i);
    const std::size_t iu = static_cast<std::size_t>(i);
    std::int32_t nx = 0, ny = 0;
    const bool bnd = s.v_is_bnd[vi] != 0;
    bool need_oct = true;
    double gnx = 0.0, gny = 0.0, gnz = 0.0;
    std::int32_t sid = -1;
    if (!bnd) {
      gnx = s.v_gnx[vi];
      gny = s.v_gny[vi];
      gnz = s.v_gnz[vi];
    } else {
      sid = s.v_seam_id[vi];
      const std::size_t su = static_cast<std::size_t>(sid);
      if (s.sv_has_nor[su] != 0) {
        need_oct = false;
        const std::uint8_t sn = vmz8_wire_u8(wire, sn_pos, s.stream_end[4]);
        ++sn_pos;
        if (sn == 0) {
          nx = s.sv_nx[su];
          ny = s.sv_ny[su];
        } else {
          const std::int32_t s_nx = vmz8_wire_u8(wire, nx_bnd_pos, s.stream_end[13]);
          ++nx_bnd_pos;
          const std::int32_t s_ny = vmz8_wire_u8(wire, ny_bnd_pos, s.stream_end[14]);
          ++ny_bnd_pos;
          nx = (static_cast<std::int32_t>(s.sv_nx[su]) + vmz8_zigzag(s_nx)) & 0xff;
          ny = (static_cast<std::int32_t>(s.sv_ny[su]) + vmz8_zigzag(s_ny)) & 0xff;
        }
        s.sc_dnx[iu] = 0;
        s.sc_dny[iu] = 0;
      } else {
        gnx = s.sv_geo_x[su];
        gny = s.sv_geo_y[su];
        gnz = s.sv_geo_z[su];
      }
    }
    if (need_oct) {
      const double n_len = std::sqrt(gnx * gnx + gny * gny + gnz * gnz);
      if (n_len > 1e-12) {
        gnx /= n_len;
        gny /= n_len;
        gnz /= n_len;
      } else {
        gnx = 0.0;
        gny = 1.0;
        gnz = 0.0;
      }
      const double l1 = std::abs(gnx) + std::abs(gny) + std::abs(gnz);
      double ox = l1 > 1e-12 ? gnx / l1 : 0.0;
      double oy = l1 > 1e-12 ? gny / l1 : 0.0;
      if (gnz < 0.0) {
        const double tx = (1.0 - std::abs(oy)) * (ox >= 0.0 ? 1.0 : -1.0);
        oy = (1.0 - std::abs(ox)) * (oy >= 0.0 ? 1.0 : -1.0);
        ox = tx;
      }
      std::int32_t ix = static_cast<std::int32_t>(std::floor(ox * 127.0 + 0.5));
      if (ix < -127)
        ix = -127;
      else if (ix > 127)
        ix = 127;
      std::int32_t iy = static_cast<std::int32_t>(std::floor(oy * 127.0 + 0.5));
      if (iy < -127)
        iy = -127;
      else if (iy > 127)
        iy = 127;
      std::int32_t dnx = 0, dny = 0;
      if (!bnd || s.sv_geo_cnt[static_cast<std::size_t>(sid)] >= 2) {
        const std::int32_t s_nx = vmz8_wire_u8(wire, nx_int_pos, s.stream_end[11]);
        ++nx_int_pos;
        const std::int32_t s_ny = vmz8_wire_u8(wire, ny_int_pos, s.stream_end[12]);
        ++ny_int_pos;
        dnx = vmz8_zigzag(s_nx);
        dny = vmz8_zigzag(s_ny);
      } else {
        std::int32_t sx_r = 0, sy_r = 0, k_r = 0;
        const std::int32_t k_cnt = s.v_adj_cnt[vi];
        const std::size_t base = vi * 8u;
        for (std::int32_t k = 0; k < k_cnt; k++) {
          const std::int32_t u0 = s.v_adj_v[base + static_cast<std::size_t>(k)];
          if (s.v_is_bnd[static_cast<std::size_t>(v_off) + static_cast<std::size_t>(u0)] != 0) {
            sx_r += s.sc_dnx[static_cast<std::size_t>(u0)];
            sy_r += s.sc_dny[static_cast<std::size_t>(u0)];
            k_r++;
          }
        }
        const std::int32_t p_rx = k_r > 0 ? (sx_r / (k_r << 1)) : 0;
        const std::int32_t p_ry = k_r > 0 ? (sy_r / (k_r << 1)) : 0;
        const std::int32_t s_nx = vmz8_wire_u8(wire, nx_bnd_pos, s.stream_end[13]);
        ++nx_bnd_pos;
        const std::int32_t s_ny = vmz8_wire_u8(wire, ny_bnd_pos, s.stream_end[14]);
        ++ny_bnd_pos;
        dnx = (p_rx + vmz8_zigzag(s_nx)) & 0xff;
        if (dnx >= 128)
          dnx -= 256;
        dny = (p_ry + vmz8_zigzag(s_ny)) & 0xff;
        if (dny >= 128)
          dny -= 256;
      }
      s.sc_dnx[iu] = dnx;
      s.sc_dny[iu] = dny;
      nx = (((ix + 128) & 0xff) + dnx) & 0xff;
      ny = (((iy + 128) & 0xff) + dny) & 0xff;
      if (bnd) {
        s.sv_nx[static_cast<std::size_t>(sid)] = static_cast<std::uint8_t>(nx);
        s.sv_ny[static_cast<std::size_t>(sid)] = static_cast<std::uint8_t>(ny);
        s.sv_has_nor[static_cast<std::size_t>(sid)] = 1;
      }
    }

    if (fuse_pos) {
      if (bxyz > 0) {
        const std::int32_t v =
            ((s.v_gx[vi] - min_x) & bx_mask) |
            (((s.v_gy[vi] - min_y) & by_mask) << bx) |
            (((s.v_gz[vi] - min_z) & bz_mask) << bxy);
        w_acc |= static_cast<std::uint32_t>(v) << w_bits;
        w_bits += bxyz;
        if (w_bits >= 32) {
          out_u32[w_pos++] = w_acc;
          w_bits -= 32;
          w_acc = w_bits > 0 ? (static_cast<std::uint32_t>(v) >> (bxyz - w_bits)) : 0u;
        }
      }
    } else {
      if (bx > 0) {
        const std::int32_t v = (s.v_gx[vi] - min_x) & bx_mask;
        w_acc |= static_cast<std::uint32_t>(v) << w_bits;
        w_bits += bx;
        if (w_bits >= 32) {
          out_u32[w_pos++] = w_acc;
          w_bits -= 32;
          w_acc = w_bits > 0 ? (static_cast<std::uint32_t>(v) >> (bx - w_bits)) : 0u;
        }
      }
      if (by > 0) {
        const std::int32_t v = (s.v_gy[vi] - min_y) & by_mask;
        w_acc |= static_cast<std::uint32_t>(v) << w_bits;
        w_bits += by;
        if (w_bits >= 32) {
          out_u32[w_pos++] = w_acc;
          w_bits -= 32;
          w_acc = w_bits > 0 ? (static_cast<std::uint32_t>(v) >> (by - w_bits)) : 0u;
        }
      }
      if (bz > 0) {
        const std::int32_t v = (s.v_gz[vi] - min_z) & bz_mask;
        w_acc |= static_cast<std::uint32_t>(v) << w_bits;
        w_bits += bz;
        if (w_bits >= 32) {
          out_u32[w_pos++] = w_acc;
          w_bits -= 32;
          w_acc = w_bits > 0 ? (static_cast<std::uint32_t>(v) >> (bz - w_bits)) : 0u;
        }
      }
    }
    {
      const std::int32_t v = nx | (ny << 8);
      w_acc |= static_cast<std::uint32_t>(v) << w_bits;
      w_bits += 16;
      if (w_bits >= 32) {
        out_u32[w_pos++] = w_acc;
        w_bits -= 32;
        w_acc = w_bits > 0 ? (static_cast<std::uint32_t>(v) >> (16 - w_bits)) : 0u;
      }
    }
    if (fuse_uv) {
      if (buv > 0) {
        const std::int32_t uq =
            (static_cast<std::int32_t>(s.v_u16[vi]) - min_u) & bu_mask;
        const std::int32_t vq =
            (static_cast<std::int32_t>(s.v_v16[vi]) - min_v) & bv_mask;
        const std::int32_t v = uq | (vq << bu);
        w_acc |= static_cast<std::uint32_t>(v) << w_bits;
        w_bits += buv;
        if (w_bits >= 32) {
          out_u32[w_pos++] = w_acc;
          w_bits -= 32;
          w_acc = w_bits > 0 ? (static_cast<std::uint32_t>(v) >> (buv - w_bits)) : 0u;
        }
      }
    } else {
      if (bu > 0) {
        const std::int32_t v =
            (static_cast<std::int32_t>(s.v_u16[vi]) - min_u) & bu_mask;
        w_acc |= static_cast<std::uint32_t>(v) << w_bits;
        w_bits += bu;
        if (w_bits >= 32) {
          out_u32[w_pos++] = w_acc;
          w_bits -= 32;
          w_acc = w_bits > 0 ? (static_cast<std::uint32_t>(v) >> (bu - w_bits)) : 0u;
        }
      }
      if (bv > 0) {
        const std::int32_t v =
            (static_cast<std::int32_t>(s.v_v16[vi]) - min_v) & bv_mask;
        w_acc |= static_cast<std::uint32_t>(v) << w_bits;
        w_bits += bv;
        if (w_bits >= 32) {
          out_u32[w_pos++] = w_acc;
          w_bits -= 32;
          w_acc = w_bits > 0 ? (static_cast<std::uint32_t>(v) >> (bv - w_bits)) : 0u;
        }
      }
    }
  }

  const std::int32_t d2_shift = idx_bits + tri_delta_bits;
  const std::size_t end3 =
      (static_cast<std::size_t>(t_off) + static_cast<std::size_t>(nt)) * 3u;
  for (std::size_t t3 = static_cast<std::size_t>(t_off) * 3u; t3 < end3; t3 += 3u) {
    const std::int32_t v0 = s.v_rot_idx[t3];
    const std::int32_t v1 = s.v_rot_idx[t3 + 1u];
    const std::int32_t v2 = s.v_rot_idx[t3 + 2u];
    const std::int32_t packed_tri = (v0 & idx_mask) |
                                    (((v1 - v0) & d_mask) << idx_bits) |
                                    (((v2 - v0) & d_mask) << d2_shift);
    w_acc |= static_cast<std::uint32_t>(packed_tri) << w_bits;
    w_bits += tri_bits;
    if (w_bits >= 32) {
      out_u32[w_pos++] = w_acc;
      w_bits -= 32;
      w_acc = w_bits > 0
                  ? (static_cast<std::uint32_t>(packed_tri) >> (tri_bits - w_bits))
                  : 0u;
    }
  }
  if (w_bits > 0)
    out_u32[w_pos] = w_acc;

  s.seam_nor_pos = sn_pos;
  s.nx_int_pos = nx_int_pos;
  s.ny_int_pos = ny_int_pos;
  s.nx_bnd_pos = nx_bnd_pos;
  s.ny_bnd_pos = ny_bnd_pos;
}

}

inline std::vector<std::uint8_t> decode_vmz8_page(VgmAsset const& asset, std::size_t page_id) {
  if (page_id >= asset.pages.size())
    throw std::runtime_error("vmz8 page decode: page id out of range");
  VgmPageEntry const& page = asset.pages[page_id];
  if (page.byte_offset > asset.bytes.size() ||
      page.byte_size > asset.bytes.size() - static_cast<std::size_t>(page.byte_offset))
    throw std::runtime_error("vmz8 page decode: wire range beyond asset bytes");
  std::span<std::uint8_t const> wire{asset.bytes.data() + page.byte_offset, page.byte_size};

  auto wire_u32 = [&](std::size_t off) -> std::uint32_t {
    if (off > wire.size() || wire.size() - off < 4u)
      throw std::runtime_error("vmz8 page decode: header read beyond wire end");
    std::uint8_t const* p = wire.data() + off;
    return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) | (std::uint32_t(p[2]) << 16) |
        (std::uint32_t(p[3]) << 24);
  };

  if (wire_u32(0u) != vmz8_magic)
    throw std::runtime_error("vmz8 page decode: bad magic");
  const std::uint32_t decoded_byte_size = wire_u32(4u);
  const std::uint32_t cl_count = wire_u32(8u);
  const std::uint32_t wire_flags = wire_u32(12u);
  if (decoded_byte_size == 0u)
    throw std::runtime_error("vmz8 page decode: zero decoded byte size");
  if (decoded_byte_size != page.decoded_byte_size)
    throw std::runtime_error("vmz8 page decode: decoded byte size mismatch");
  if (decoded_byte_size % 4u != 0u)
    throw std::runtime_error("vmz8 page decode: decoded byte size not 4-byte aligned");
  if (cl_count == 0u)
    throw std::runtime_error("vmz8 page decode: zero cluster count");
  if (cl_count != page.cluster_count)
    throw std::runtime_error("vmz8 page decode: cluster count mismatch");
  if ((wire_flags & ~vmz8_flags_known) != 0u)
    throw std::runtime_error("vmz8 page decode: unknown vmz8 flags");
  if (wire_flags != page.vmz8_flags)
    throw std::runtime_error("vmz8 page decode: flags mismatch");
  const bool has_uv = (wire_flags & 1u) != 0u;
  const bool is_pos15 = (wire_flags & 2u) != 0u;
  const std::uint32_t quant_bits = (asset.header.flags >> 8) & 0x1Fu;
  if (is_pos15 != (quant_bits == 15u))
    throw std::runtime_error("vmz8 page decode: pos15 flag inconsistent with asset header");
  const std::int32_t pos_max = is_pos15 ? 32767 : 16383;

  const std::size_t cl_hdr_base = vmz8_header_bytes;
  if (cl_hdr_base + static_cast<std::size_t>(cl_count) * 2u > wire.size())
    throw std::runtime_error("vmz8 page decode: cluster table beyond wire end");
  std::size_t stream_off = cl_hdr_base + static_cast<std::size_t>(cl_count) * 2u;
  std::size_t stream_start[19];
  std::size_t stream_end[19];
  for (std::size_t i = 0; i < 19u; ++i) {
    const std::uint32_t len = wire_u32(vmz8_stream_lengths_offset + 4u * i);
    if (len > wire.size() || stream_off > wire.size() - len)
      throw std::runtime_error("vmz8 page decode: stream range beyond wire end");
    stream_start[i] = stream_off;
    stream_end[i] = stream_off + len;
    stream_off += len;
  }
  if (stream_end[18] != wire.size())
    throw std::runtime_error("vmz8 page decode: stream lengths do not reach wire end");

  std::size_t tot_v = 0;
  std::size_t tot_t = 0;
  for (std::uint32_t c = 0; c < cl_count; ++c) {
    const std::size_t h_off = cl_hdr_base + static_cast<std::size_t>(c) * 2u;
    if (h_off + 2u > wire.size())
      throw std::runtime_error("vmz8 page decode: cluster header beyond wire end");
    const std::uint8_t wire_nv = wire[h_off];
    const std::uint8_t wire_nt = wire[h_off + 1u];
    if (wire_nv < 3u)
      throw std::runtime_error("vmz8 page decode: cluster vertex count below minimum");
    if (wire_nt < 1u ||
        static_cast<std::int32_t>(wire_nt) > static_cast<std::int32_t>(max_cluster_tris))
      throw std::runtime_error("vmz8 page decode: cluster triangle count out of range");
    tot_v += wire_nv;
    tot_t += wire_nt;
  }
  if (tot_v > static_cast<std::size_t>((std::numeric_limits<std::int32_t>::max)()) ||
      tot_t > static_cast<std::size_t>((std::numeric_limits<std::int32_t>::max)()))
    throw std::runtime_error("vmz8 page decode: cluster totals exceed int32 range");

  std::vector<std::uint8_t> payload(decoded_byte_size);
  std::span<std::uint32_t> out_u32{reinterpret_cast<std::uint32_t*>(payload.data()),
                                   decoded_byte_size / 4u};

  vmz8_detail::vmz8_scratch scratch;
  vmz8_detail::vmz8_scratch_init(scratch, cl_count, tot_v, tot_t);
  for (std::size_t i = 0; i < 19u; ++i)
    scratch.stream_end[i] = stream_end[i];
  scratch.eb_pos = stream_start[0];
  scratch.ex_pos = stream_start[1];
  scratch.zip_pos = stream_start[2];
  scratch.seam_attr_pos = stream_start[3];
  scratch.seam_nor_pos = stream_start[4];
  scratch.dxp_pos = stream_start[5];
  scratch.dyp_pos = stream_start[6];
  scratch.dzp_pos = stream_start[7];
  scratch.dxo_pos = stream_start[8];
  scratch.dyo_pos = stream_start[9];
  scratch.dzo_pos = stream_start[10];
  scratch.nx_int_pos = stream_start[11];
  scratch.ny_int_pos = stream_start[12];
  scratch.nx_bnd_pos = stream_start[13];
  scratch.ny_bnd_pos = stream_start[14];
  scratch.cav_pos = stream_start[15];
  scratch.uv_u_pos = stream_start[16];
  scratch.uv_v_pos = stream_start[17];
  scratch.rb_pos = stream_start[18];

  for (std::size_t i = 0; i < 3u; ++i)
    if (!std::isfinite(asset.header.aabb_min[i]) || !std::isfinite(asset.header.aabb_max[i]))
      throw std::runtime_error("vmz8 page decode: non-finite aabb");

  const double pos_scale = static_cast<double>(pos_max);
  const double sx =
      static_cast<double>(
          std::max(asset.header.aabb_max[0] - asset.header.aabb_min[0], 1e-5f)) /
      pos_scale;
  const double sy =
      static_cast<double>(
          std::max(asset.header.aabb_max[1] - asset.header.aabb_min[1], 1e-5f)) /
      pos_scale;
  const double sz =
      static_cast<double>(
          std::max(asset.header.aabb_max[2] - asset.header.aabb_min[2], 1e-5f)) /
      pos_scale;

  std::int32_t prev_cl_x0 = 0, prev_cl_y0 = 0, prev_cl_z0 = 0;
  std::int32_t prev_cl_u0 = 32768, prev_cl_v0 = 32768;
  std::int32_t v_cursor = 0, t_cursor = 0;

  for (std::uint32_t c = 0; c < cl_count; ++c) {
    const std::size_t h_off = cl_hdr_base + static_cast<std::size_t>(c) * 2u;
    const std::int32_t nv = static_cast<std::int32_t>(wire[h_off]);
    const std::int32_t nt = static_cast<std::int32_t>(wire[h_off + 1u]);

    const std::int32_t max_tri_delta =
        vmz8_detail::vmz8_decode_edgebreaker(scratch, wire, nv, nt);
    vmz8_detail::vmz8_build_topology(scratch, nv, nt);

    const bool has_prior_seams = scratch.num_sv > 0;
    if (has_uv) {
      vmz8_detail::vmz8_pass1_uv(scratch, wire, nv, pos_max, has_prior_seams, prev_cl_x0,
                                 prev_cl_y0, prev_cl_z0, prev_cl_u0, prev_cl_v0);
    } else {
      vmz8_detail::vmz8_pass1_no_uv(scratch, wire, nv, pos_max, has_prior_seams, prev_cl_x0,
                                    prev_cl_y0, prev_cl_z0);
    }
    if (nv > 0) {
      prev_cl_x0 = scratch.sc_gx[0];
      prev_cl_y0 = scratch.sc_gy[0];
      prev_cl_z0 = scratch.sc_gz[0];
      if (has_uv) {
        prev_cl_u0 = scratch.sc_u16[0];
        prev_cl_v0 = scratch.sc_v16[0];
      }
    }

    const std::int32_t v_off = v_cursor;
    const std::int32_t t_off = t_cursor;
    scratch.cl_nv[c] = nv;
    scratch.cl_nt[c] = nt;
    scratch.cl_max_tri_delta[c] = max_tri_delta;
    scratch.cl_v_off[c] = v_off;
    scratch.cl_t_off[c] = t_off;
    scratch.cl_min_x[c] = scratch.st_min_x;
    scratch.cl_max_x[c] = scratch.st_max_x;
    scratch.cl_min_y[c] = scratch.st_min_y;
    scratch.cl_max_y[c] = scratch.st_max_y;
    scratch.cl_min_z[c] = scratch.st_min_z;
    scratch.cl_max_z[c] = scratch.st_max_z;
    if (has_uv) {
      scratch.cl_min_u[c] = scratch.st_min_u;
      scratch.cl_max_u[c] = scratch.st_max_u;
      scratch.cl_min_v[c] = scratch.st_min_v;
      scratch.cl_max_v[c] = scratch.st_max_v;
    }

    vmz8_detail::vmz8_commit_cluster_and_geo_n(scratch, v_off, t_off, nv, nt, has_uv, sx, sy,
                                               sz);
    vmz8_detail::vmz8_insert_cluster_boundary_edges(scratch);
    v_cursor += nv;
    t_cursor += nt;
  }

  constexpr std::int32_t nor_bits = 8;
  const std::int32_t cav_bits = has_uv ? 0 : 6;
  const std::size_t hdr_words = has_uv ? 5u : 3u;
  const std::uint32_t pos15_flag = is_pos15 ? 0x80000000u : 0u;
  std::size_t word_cursor = 0;
  for (std::uint32_t c = 0; c < cl_count; ++c) {
    const std::int32_t nv = scratch.cl_nv[c];
    const std::int32_t nt = scratch.cl_nt[c];
    const std::int32_t min_x = scratch.cl_min_x[c];
    const std::int32_t min_y = scratch.cl_min_y[c];
    const std::int32_t min_z = scratch.cl_min_z[c];
    const std::int32_t bx = vmz8_detail::vmz8_ceil_log2(scratch.cl_max_x[c] - min_x + 1);
    const std::int32_t by = vmz8_detail::vmz8_ceil_log2(scratch.cl_max_y[c] - min_y + 1);
    const std::int32_t bz = vmz8_detail::vmz8_ceil_log2(scratch.cl_max_z[c] - min_z + 1);
    const std::int32_t min_u = has_uv ? scratch.cl_min_u[c] : 0;
    const std::int32_t min_v = has_uv ? scratch.cl_min_v[c] : 0;
    const std::int32_t bu =
        has_uv ? vmz8_detail::vmz8_ceil_log2(scratch.cl_max_u[c] - min_u + 1) : 0;
    const std::int32_t bv =
        has_uv ? vmz8_detail::vmz8_ceil_log2(scratch.cl_max_v[c] - min_v + 1) : 0;
    const std::int32_t idx_bits = std::max(1, vmz8_detail::vmz8_ceil_log2(nv));
    const std::int32_t tri_delta_bits =
        std::max(1, vmz8_detail::vmz8_ceil_log2(scratch.cl_max_tri_delta[c] + 1));
    const std::int32_t vert_bits = bx + by + bz + 2 * nor_bits + cav_bits + bu + bv;
    const std::int32_t tri_bit_off = nv * vert_bits;
    const std::int32_t tri_bits = idx_bits + 2 * tri_delta_bits;
    const std::size_t data_words =
        (static_cast<std::size_t>(tri_bit_off) +
         static_cast<std::size_t>(nt) * static_cast<std::size_t>(tri_bits) + 31u) >>
        5;

    const std::size_t data_off = word_cursor;
    word_cursor += hdr_words + data_words;
    if (data_off + hdr_words + data_words > out_u32.size())
      throw std::runtime_error("vmz8 page decode: packed output overflow");

    out_u32[data_off] = (static_cast<std::uint32_t>(min_x & 0xffff)) |
                        ((static_cast<std::uint32_t>(min_y & 0xffff)) << 16);
    out_u32[data_off + 1u] = (static_cast<std::uint32_t>(min_z & 0xffff)) |
                             ((static_cast<std::uint32_t>(bx & 31)) << 16) |
                             ((static_cast<std::uint32_t>(by & 31)) << 21) |
                             ((static_cast<std::uint32_t>(bz & 31)) << 26) | pos15_flag;
    out_u32[data_off + 2u] = (static_cast<std::uint32_t>(idx_bits & 15)) |
                             ((static_cast<std::uint32_t>(tri_delta_bits & 15)) << 4) |
                             ((static_cast<std::uint32_t>(nor_bits & 15)) << 8) |
                             ((static_cast<std::uint32_t>(cav_bits & 15)) << 12) |
                             ((static_cast<std::uint32_t>(tri_bit_off & 0xffff)) << 16);
    if (has_uv) {
      out_u32[data_off + 3u] = (static_cast<std::uint32_t>(min_u & 0xffff)) |
                               ((static_cast<std::uint32_t>(min_v & 0xffff)) << 16);
      out_u32[data_off + 4u] =
          (static_cast<std::uint32_t>(bu & 31)) | ((static_cast<std::uint32_t>(bv & 31)) << 5);
    }

    if (has_uv) {
      vmz8_detail::vmz8_pass2_pack_uv(scratch, out_u32, data_off + hdr_words,
                                      scratch.cl_v_off[c], scratch.cl_t_off[c], nv, nt, bx, by,
                                      bz, bu, bv, idx_bits, tri_delta_bits, tri_bits, min_x,
                                      min_y, min_z, min_u, min_v, wire);
    } else {
      vmz8_detail::vmz8_pass2_pack_no_uv(scratch, out_u32, data_off + hdr_words,
                                         scratch.cl_v_off[c], scratch.cl_t_off[c], nv, nt, bx,
                                         by, bz, idx_bits, tri_delta_bits, tri_bits, min_x,
                                         min_y, min_z, wire);
    }
  }

  if (word_cursor + 1u != decoded_byte_size / 4u)
    throw std::runtime_error(
        "vmz8 page decode: packed word count does not match decoded byte size");

  return payload;
}

}
