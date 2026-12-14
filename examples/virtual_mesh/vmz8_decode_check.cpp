#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "vgm_asset.hpp"
#include "vmz8_decoder.hpp"

namespace {

std::vector<std::uint8_t> read_file(std::string const& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file)
    throw std::runtime_error("cannot open file: " + path);
  file.seekg(0, std::ios::end);
  std::streamoff const length = file.tellg();
  file.seekg(0, std::ios::beg);
  if (length < 0)
    throw std::runtime_error("cannot determine file size: " + path);
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(length));
  if (length != 0) {
    file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(length));
    if (static_cast<std::size_t>(file.gcount()) != bytes.size())
      throw std::runtime_error("file read truncated: " + path);
  }
  return bytes;
}

std::uint32_t asset_u32(virtual_mesh::VgmAsset const& asset, std::size_t off) {
  std::uint8_t const* p = asset.bytes.data() + off;
  return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) | (std::uint32_t(p[2]) << 16) |
      (std::uint32_t(p[3]) << 24);
}

void set_asset_u32(virtual_mesh::VgmAsset& asset, std::size_t off, std::uint32_t value) {
  std::uint8_t* p = asset.bytes.data() + off;
  p[0] = static_cast<std::uint8_t>(value);
  p[1] = static_cast<std::uint8_t>(value >> 8);
  p[2] = static_cast<std::uint8_t>(value >> 16);
  p[3] = static_cast<std::uint8_t>(value >> 24);
}

template <typename Fn>
bool mutation_rejected(virtual_mesh::VgmAsset const& base, Fn mutate) {
  virtual_mesh::VgmAsset copy = base;
  mutate(copy);
  try {
    (void)virtual_mesh::decode_vmz8_page(copy, 0);
    return false;
  } catch (std::runtime_error const&) {
    return true;
  } catch (...) {
    return false;
  }
}

int run_self_check(std::string const& asset_path) {
  virtual_mesh::VgmAsset base;
  try {
    base = virtual_mesh::load_vgm_asset(asset_path);
  } catch (std::exception const& e) {
    std::fprintf(stderr, "vmz8_decode_check: %s\n", e.what());
    return 2;
  }
  if (base.pages.empty()) {
    std::fprintf(stderr, "vmz8_decode_check: asset has no pages: %s\n", asset_path.c_str());
    return 2;
  }
  int failures = 0;
  auto report = [&](char const* name, bool ok) {
    std::printf("vmz8_decode_check self-check %s: %s\n", name, ok ? "PASS" : "FAIL");
    if (!ok)
      ++failures;
  };
  std::size_t const w = static_cast<std::size_t>(base.pages[0].byte_offset);
  std::uint32_t const cl_count = asset_u32(base, w + 8u);

  {
    bool ok = true;
    try {
      (void)virtual_mesh::decode_vmz8_page(base, 0);
    } catch (...) {
      ok = false;
    }
    report("baseline page0 decode", ok);
  }
  {
    bool ok = false;
    try {
      (void)virtual_mesh::decode_vmz8_page(base, base.pages.size());
    } catch (std::runtime_error const&) {
      ok = true;
    } catch (...) {
    }
    report("invalid page id rejection", ok);
  }
  report("uv flag rejection",
         mutation_rejected(base, [&](virtual_mesh::VgmAsset& a) {
           a.pages[0].vmz8_flags = 17u;
           set_asset_u32(a, w + 12u, 17u);
         }));
  report("pos15 flag rejection",
         mutation_rejected(base, [&](virtual_mesh::VgmAsset& a) {
           a.pages[0].vmz8_flags = 18u;
           set_asset_u32(a, w + 12u, 18u);
         }));
  report("unknown flag rejection",
         mutation_rejected(base, [&](virtual_mesh::VgmAsset& a) {
           a.pages[0].vmz8_flags = 16u | 0x80u;
           set_asset_u32(a, w + 12u, 16u | 0x80u);
         }));
  report("stream length boundary rejection",
         mutation_rejected(base, [&](virtual_mesh::VgmAsset& a) {
           set_asset_u32(a, w + 16u, asset_u32(a, w + 16u) - 1u);
           set_asset_u32(a, w + 20u, asset_u32(a, w + 20u) + 1u);
         }));
  report("edgebreaker code rejection",
         mutation_rejected(base, [&](virtual_mesh::VgmAsset& a) {
           a.bytes[w + virtual_mesh::vmz8_header_bytes +
                   2u * static_cast<std::size_t>(cl_count)] =
               0xff;
         }));
  report("decoded size mismatch rejection",
         mutation_rejected(base, [&](virtual_mesh::VgmAsset& a) {
           a.pages[0].decoded_byte_size += 4u;
           set_asset_u32(a, w + 4u, asset_u32(a, w + 4u) + 4u);
         }));
  return failures == 0 ? 0 : 1;
}

}

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "--self-check")
    return run_self_check(argv[2]);
  if (argc < 4 || ((argc - 2) % 2) != 0) {
    std::fprintf(stderr,
                 "usage: vmz8_decode_check <asset.vgm> <pageId> <expectedDecoded.bin> "
                 "[pageId expectedDecoded.bin ...]\n"
                 "       vmz8_decode_check --self-check <asset.vgm>\n");
    return 2;
  }
  std::string const asset_path = argv[1];
  virtual_mesh::VgmAsset asset;
  try {
    asset = virtual_mesh::load_vgm_asset(asset_path);
  } catch (std::exception const& e) {
    std::fprintf(stderr, "vmz8_decode_check: %s\n", e.what());
    return 2;
  }
  int failures = 0;
  for (int a = 2; a < argc; a += 2) {
    std::string const expected_path = argv[a + 1];
    std::size_t page_id = 0;
    try {
      page_id = static_cast<std::size_t>(std::stoul(argv[a]));
    } catch (std::exception const&) {
      std::fprintf(stderr, "vmz8_decode_check: invalid page id: %s\n", argv[a]);
      ++failures;
      continue;
    }
    try {
      std::vector<std::uint8_t> const golden = read_file(expected_path);
      std::vector<std::uint8_t> const decoded = virtual_mesh::decode_vmz8_page(asset, page_id);
      if (decoded.size() != golden.size()) {
        std::fprintf(stderr,
                     "vmz8_decode_check: FAIL %s page %zu %s: decoded size %zu, "
                     "expected size %zu\n",
                     asset_path.c_str(), page_id, expected_path.c_str(), decoded.size(),
                     golden.size());
        ++failures;
        continue;
      }
      std::size_t diff = 0;
      while (diff < decoded.size() && decoded[diff] == golden[diff])
        ++diff;
      if (diff == decoded.size()) {
        std::printf("vmz8_decode_check: PASS %s page %zu %s: %zu bytes\n",
                    asset_path.c_str(), page_id, expected_path.c_str(), decoded.size());
      } else {
        std::fprintf(stderr,
                     "vmz8_decode_check: FAIL %s page %zu %s: first difference at byte "
                     "%zu: decoded %u, expected %u (sizes %zu vs %zu)\n",
                     asset_path.c_str(), page_id, expected_path.c_str(), diff,
                     static_cast<unsigned>(decoded[diff]),
                     static_cast<unsigned>(golden[diff]), decoded.size(), golden.size());
        ++failures;
      }
    } catch (std::exception const& e) {
      std::fprintf(stderr, "vmz8_decode_check: FAIL %s page %zu %s: %s\n",
                   asset_path.c_str(), page_id, expected_path.c_str(), e.what());
      ++failures;
    }
  }
  return failures == 0 ? 0 : 1;
}
