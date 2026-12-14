#pragma once

#include <softgl/softgl.hpp>

namespace virtual_mesh {

struct vm_grid_pos {
  unsigned x;
  unsigned y;
  unsigned z;
};

struct vm_decoded_vertex {
  unsigned gx;
  unsigned gy;
  unsigned gz;
  ::gl::vec3 normal;
  float cavity;
  float u;
  float v;
};

struct vm_cluster_words {
  unsigned min_x;
  unsigned min_y;
  unsigned min_z;
  unsigned bx;
  unsigned by;
  unsigned bz;
  unsigned idx_bits;
  unsigned tri_delta_bits;
  unsigned tri_bit_off;
  unsigned vert_bits;
};

inline unsigned vm_read_pool_u32(unsigned const* pool, unsigned base_word, unsigned bit_pos) {
  unsigned const w_idx = base_word + (bit_pos >> 5);
  unsigned const bit_off = bit_pos & 31u;
  unsigned const w0 = pool[w_idx];
  unsigned const w1 = pool[w_idx + 1u];
  return (w0 >> bit_off) | (bit_off != 0u ? w1 << ((32u - bit_off) & 31u) : 0u);
}

inline unsigned vm_read_narrow(unsigned const* pool, unsigned base_word, unsigned bit_pos,
                               unsigned nbits) {
  if (nbits == 0u || nbits > 32u)
    return 0u;
  unsigned const w_idx = base_word + (bit_pos >> 5);
  unsigned const off = bit_pos & 31u;
  unsigned const w0 = pool[w_idx];
  unsigned const lo = off != 0u ? (w0 >> off) : w0;
  if (off + nbits <= 32u)
    return nbits == 32u ? lo : lo & ((1u << nbits) - 1u);
  unsigned const w1 = pool[w_idx + 1u];
  unsigned const v = lo | (w1 << (32u - off));
  return nbits == 32u ? v : v & ((1u << nbits) - 1u);
}

inline void vm_decode_tri_indices(unsigned t_raw, unsigned idx_bits, unsigned tri_delta_bits,
                                  unsigned& i0, unsigned& i1, unsigned& i2) {
  unsigned const base = t_raw & ((1u << idx_bits) - 1u);
  unsigned const d_mask = (1u << tri_delta_bits) - 1u;
  i0 = base;
  i1 = base + ((t_raw >> idx_bits) & d_mask);
  i2 = base + ((t_raw >> (idx_bits + tri_delta_bits)) & d_mask);
}

inline unsigned vm_burst_window(unsigned q0, unsigned q1, unsigned q2, unsigned bit_off) {
  unsigned const hi = bit_off >= 32u;
  unsigned const sh = hi ? bit_off - 32u : bit_off;
  unsigned const base = hi ? q1 : q0;
  unsigned const next = hi ? q2 : q1;
  return (base >> sh) | (sh != 0u ? next << ((32u - sh) & 31u) : 0u);
}

inline vm_grid_pos vm_grid_pos_from_q(unsigned q0, unsigned q1, unsigned bx, unsigned by,
                                      unsigned bz, unsigned min_x, unsigned min_y,
                                      unsigned min_z) {
  unsigned const bxy = bx + by;
  unsigned const pos_bits = bxy + bz;
  unsigned const gz_raw = (q0 >> bxy) |
      ((pos_bits > 32u) ? q1 << ((32u - bxy) & 31u) : 0u);
  vm_grid_pos p;
  p.x = min_x + (q0 & ((1u << bx) - 1u));
  p.y = min_y + ((q0 >> bx) & ((1u << by) - 1u));
  p.z = min_z + (gz_raw & ((1u << bz) - 1u));
  return p;
}

inline vm_grid_pos vm_decode_grid_pos(unsigned const* pool, unsigned data_base_word,
                                      unsigned local_vert, unsigned vert_bits,
                                      vm_cluster_words const& cw) {
  unsigned const v_bit_pos = local_vert * vert_bits;
  unsigned const p_w_idx = data_base_word + (v_bit_pos >> 5);
  unsigned const p_bit_off = v_bit_pos & 31u;
  unsigned const w0 = pool[p_w_idx];
  unsigned const w1 = pool[p_w_idx + 1u];
  unsigned const r_shift = (32u - p_bit_off) & 31u;
  unsigned const q0 = (w0 >> p_bit_off) |
      (p_bit_off != 0u ? w1 << r_shift : 0u);
  unsigned const pos_bits = cw.bx + cw.by + cw.bz;
  unsigned const q1 = (w1 >> p_bit_off) |
      ((p_bit_off + pos_bits > 64u) ? pool[p_w_idx + 2u] << r_shift : 0u);
  return vm_grid_pos_from_q(q0, q1, cw.bx, cw.by, cw.bz, cw.min_x, cw.min_y, cw.min_z);
}

inline ::gl::vec3 vm_decode_oct_normal(float ox, float oy) {
  ::gl::vec3 n(ox, oy, 1.0f - ::std::abs(ox) - ::std::abs(oy));
  float const t = ::std::max(-n.z, 0.0f);
  n.x += (n.x >= 0.0f) ? -t : t;
  n.y += (n.y >= 0.0f) ? -t : t;
  return ::gl::normalize(n);
}

inline vm_decoded_vertex vm_decode_vertex(unsigned const* pool, unsigned data_base_word,
                                          unsigned local_vert, unsigned vert_bits,
                                          vm_cluster_words const& cw, unsigned has_uv,
                                          unsigned min_u, unsigned min_v, unsigned bu,
                                          unsigned bv) {
  unsigned const v_bit_pos = local_vert * vert_bits;
  unsigned const p_w_idx = data_base_word + (v_bit_pos >> 5);
  unsigned const p_bit_off = v_bit_pos & 31u;
  unsigned const w0 = pool[p_w_idx];
  unsigned const w1 = pool[p_w_idx + 1u];
  unsigned const w2 = (p_bit_off + vert_bits > 64u) ? pool[p_w_idx + 2u] : 0u;
  unsigned const w3 = (p_bit_off + vert_bits > 96u) ? pool[p_w_idx + 3u] : 0u;
  unsigned const r_shift = (32u - p_bit_off) & 31u;
  unsigned const nz_off = p_bit_off != 0u;
  unsigned const q0 = (w0 >> p_bit_off) | (nz_off ? w1 << r_shift : 0u);
  unsigned const q1 = (w1 >> p_bit_off) | (nz_off ? w2 << r_shift : 0u);
  unsigned const q2 = (w2 >> p_bit_off) | (nz_off ? w3 << r_shift : 0u);

  vm_decoded_vertex out;
  vm_grid_pos gp = vm_grid_pos_from_q(q0, q1, cw.bx, cw.by, cw.bz, cw.min_x, cw.min_y,
                                      cw.min_z);
  out.gx = gp.x;
  out.gy = gp.y;
  out.gz = gp.z;

  unsigned const pos_bits = cw.bx + cw.by + cw.bz;
  unsigned const nc_raw = vm_burst_window(q0, q1, q2, pos_bits);
  unsigned const nx_q = nc_raw & 0xFFu;
  unsigned const ny_q = (nc_raw >> 8u) & 0xFFu;
  out.normal = vm_decode_oct_normal(float(nx_q) * (1.0f / 127.0f) - (128.0f / 127.0f),
                                    float(ny_q) * (1.0f / 127.0f) - (128.0f / 127.0f));
  out.cavity = (has_uv != 0u) ? 1.0f
                              : float((nc_raw >> 16u) & 63u) * (1.0f / 63.0f);

  unsigned const uv_off = pos_bits + 16u;
  int const u_q = (has_uv != 0u)
      ? int(min_u + vm_read_narrow(pool, data_base_word, v_bit_pos + uv_off, bu)) - 32768
      : -32768;
  int const v_q = (has_uv != 0u)
      ? int(min_v + vm_read_narrow(pool, data_base_word, v_bit_pos + uv_off + bu, bv)) - 32768
      : -32768;
  out.u = (has_uv != 0u) ? float(u_q) * (1.0f / 2048.0f) : 0.0f;
  out.v = (has_uv != 0u) ? float(v_q) * (1.0f / 2048.0f) : 0.0f;
  return out;
}

inline vm_cluster_words vm_parse_cluster_words(unsigned h0, unsigned h1, unsigned h2_packed) {
  vm_cluster_words w;
  w.min_x = h0 & 0xFFFFu;
  w.min_y = h0 >> 16u;
  w.min_z = h1 & 0xFFFFu;
  w.bx = (h1 >> 16u) & 31u;
  w.by = (h1 >> 21u) & 31u;
  w.bz = (h1 >> 26u) & 31u;
  w.idx_bits = h2_packed & 15u;
  w.tri_delta_bits = (h2_packed >> 4u) & 15u;
  w.tri_bit_off = h2_packed >> 16u;
  w.vert_bits = (h2_packed >> 8u) & 255u;
  return w;
}

}
