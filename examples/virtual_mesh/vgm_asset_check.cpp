#include "vgm_asset.hpp"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using virtual_mesh::VgmAsset;
using virtual_mesh::VgmHeader;

void put_u32(std::vector<std::uint8_t>& bytes, std::size_t offset, std::uint32_t value) {
  bytes[offset] = static_cast<std::uint8_t>(value);
  bytes[offset + 1] = static_cast<std::uint8_t>(value >> 8);
  bytes[offset + 2] = static_cast<std::uint8_t>(value >> 16);
  bytes[offset + 3] = static_cast<std::uint8_t>(value >> 24);
}

void put_u64(std::vector<std::uint8_t>& bytes, std::size_t offset, std::uint64_t value) {
  put_u32(bytes, offset, static_cast<std::uint32_t>(value));
  put_u32(bytes, offset + 4, static_cast<std::uint32_t>(value >> 32));
}

std::vector<std::uint8_t> make_minimal_asset(bool with_self_dep) {
  std::uint64_t const page_data = with_self_dep ? 272u : 256u;
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(page_data + 94u), 0u);
  put_u32(bytes, 0, virtual_mesh::vgm_magic);
  put_u32(bytes, 4, virtual_mesh::vgm_version);
  put_u32(bytes, 8, virtual_mesh::vgm_flag_bitpacked);
  put_u32(bytes, 12, 1);
  put_u32(bytes, 16, 1);
  put_u32(bytes, 20, 1);
  put_u32(bytes, 24, 0);
  put_u32(bytes, 28, 1);
  put_u32(bytes, 32, 3);
  put_u32(bytes, 36, 1);
  put_u32(bytes, 40, 16384);
  put_u32(bytes, 44, 1);
  put_u64(bytes, 80, 128);
  put_u64(bytes, 88, 208);
  put_u64(bytes, 96, 240);
  put_u64(bytes, 104, 256);
  put_u64(bytes, 112, page_data);
  put_u32(bytes, 120, with_self_dep ? 1u : 0u);
  put_u32(bytes, 124, 0);
  put_u32(bytes, 188, 0xFFFF0000u);
  put_u32(bytes, 192, 0xFFFFFFFFu);
  put_u32(bytes, 196, 0);
  put_u32(bytes, 200, 3u | (1u << 16));
  put_u32(bytes, 204, 0);
  put_u64(bytes, 208, page_data);
  put_u32(bytes, 216, 94);
  put_u32(bytes, 220, 12);
  put_u32(bytes, 224, 0);
  put_u32(bytes, 228, 1);
  put_u32(bytes, 232, 1);
  put_u32(bytes, 236, 0);
  put_u32(bytes, 240, 0);
  put_u32(bytes, 244, 0);
  put_u32(bytes, 248, with_self_dep ? 1u : 0u);
  put_u32(bytes, 252, 0);
  if (with_self_dep)
    put_u32(bytes, 256, 0);
  std::size_t const w = static_cast<std::size_t>(page_data);
  put_u32(bytes, w, virtual_mesh::vmz8_magic);
  put_u32(bytes, w + 4, 12);
  put_u32(bytes, w + 8, 1);
  put_u32(bytes, w + 12, 16);
  bytes[w + 92] = 3;
  bytes[w + 93] = 1;
  return bytes;
}

std::vector<std::uint8_t> make_two_page_asset() {
  std::vector<std::uint8_t> bytes(474, 0);
  put_u32(bytes, 0, virtual_mesh::vgm_magic);
  put_u32(bytes, 4, virtual_mesh::vgm_version);
  put_u32(bytes, 8, virtual_mesh::vgm_flag_bitpacked);
  put_u32(bytes, 12, 1);
  put_u32(bytes, 16, 2);
  put_u32(bytes, 20, 1);
  put_u32(bytes, 24, 0);
  put_u32(bytes, 28, 1);
  put_u32(bytes, 32, 3);
  put_u32(bytes, 36, 1);
  put_u32(bytes, 40, 16384);
  put_u32(bytes, 44, 1);
  put_u64(bytes, 80, 128);
  put_u64(bytes, 88, 208);
  put_u64(bytes, 96, 272);
  put_u64(bytes, 104, 288);
  put_u64(bytes, 112, 288);
  put_u32(bytes, 120, 0);
  put_u32(bytes, 124, 0);
  put_u32(bytes, 188, 0xFFFF0001u);
  put_u32(bytes, 192, 0xFFFFFFFFu);
  put_u32(bytes, 196, 0);
  put_u32(bytes, 200, 3u | (1u << 16));
  put_u32(bytes, 204, 0);
  put_u64(bytes, 208, 288);
  put_u32(bytes, 216, 92);
  put_u32(bytes, 220, 12);
  put_u32(bytes, 224, 0);
  put_u32(bytes, 228, 0);
  put_u32(bytes, 232, 0);
  put_u32(bytes, 236, 0);
  put_u64(bytes, 240, 380);
  put_u32(bytes, 248, 94);
  put_u32(bytes, 252, 12);
  put_u32(bytes, 256, 0);
  put_u32(bytes, 260, 1);
  put_u32(bytes, 264, 1);
  put_u32(bytes, 268, 0);
  put_u32(bytes, 272, 1);
  put_u32(bytes, 276, 0);
  put_u32(bytes, 280, 0);
  put_u32(bytes, 284, 0);
  put_u32(bytes, 288, virtual_mesh::vmz8_magic);
  put_u32(bytes, 292, 12);
  put_u32(bytes, 296, 0);
  put_u32(bytes, 300, 16);
  put_u32(bytes, 380, virtual_mesh::vmz8_magic);
  put_u32(bytes, 384, 12);
  put_u32(bytes, 388, 1);
  put_u32(bytes, 392, 16);
  bytes[472] = 3;
  bytes[473] = 1;
  return bytes;
}

struct SelfCheckCase {
  char const* name;
  std::vector<std::uint8_t> bytes;
  bool expect_valid;
};

int run_self_check() {
  std::vector<std::uint8_t> const valid = make_minimal_asset(false);
  std::vector<SelfCheckCase> cases;
  cases.push_back({"valid minimal asset", valid, true});
  cases.push_back({"empty buffer", {}, false});
  {
    std::vector<std::uint8_t> bad = valid;
    put_u32(bad, 0, 0x12345678u);
    cases.push_back({"bad magic", std::move(bad), false});
  }
  {
    std::vector<std::uint8_t> bad = valid;
    put_u32(bad, 4, 4u);
    cases.push_back({"bad version", std::move(bad), false});
  }
  {
    std::vector<std::uint8_t> bad = valid;
    put_u32(bad, 8, 0u);
    cases.push_back({"bit-packed flag missing", std::move(bad), false});
  }
  {
    std::vector<std::uint8_t> bad = valid;
    put_u32(bad, 12, 0u);
    cases.push_back({"zero cluster count", std::move(bad), false});
  }
  {
    std::vector<std::uint8_t> bad = valid;
    put_u64(bad, 80, 127u);
    cases.push_back({"cluster meta offset overlap", std::move(bad), false});
  }
  {
    std::vector<std::uint8_t> bad = valid;
    bad.resize(bad.size() - 10);
    cases.push_back({"truncated wire data", std::move(bad), false});
  }
  {
    std::vector<std::uint8_t> bad = valid;
    put_u32(bad, 256, 0u);
    cases.push_back({"vmz8 magic corrupted", std::move(bad), false});
  }
  {
    std::vector<std::uint8_t> bad = valid;
    put_u32(bad, 188, 5u | (0xFFFFu << 16));
    cases.push_back({"cluster page id out of range", std::move(bad), false});
  }
  {
    std::vector<std::uint8_t> bad = valid;
    put_u32(bad, 272, 100u);
    cases.push_back({"vmz8 stream length breaks wire size", std::move(bad), false});
  }
  cases.push_back({"group self dependency", make_minimal_asset(true), false});
  cases.push_back({"valid two-page asset", make_two_page_asset(), true});
  {
    std::vector<std::uint8_t> bad = make_two_page_asset();
    put_u32(bad, 188, 0xFFFF0000u);
    cases.push_back({"cluster page id does not match owning page", std::move(bad), false});
  }
  {
    std::vector<std::uint8_t> bad = valid;
    put_u32(bad, 200, 4u | (1u << 16));
    cases.push_back({"cluster counts do not match wire cluster header", std::move(bad), false});
  }
  {
    std::vector<std::uint8_t> bad = valid;
    put_u32(bad, 232, 2u);
    cases.push_back({"page group count does not match distinct groups", std::move(bad), false});
  }
  {
    std::vector<std::uint8_t> bad = valid;
    put_u32(bad, 240, 0xFFFFu);
    cases.push_back({"group page id does not match cluster page id", std::move(bad), false});
  }
  {
    std::vector<std::uint8_t> bad = valid;
    put_u32(bad, 196, 1u);
    cases.push_back({"cluster header does not fit in page", std::move(bad), false});
  }

  int failures = 0;
  for (SelfCheckCase const& c : cases) {
    bool const parsed = [&] {
      try {
        virtual_mesh::parse_vgm_asset(
            std::span<std::uint8_t const>(c.bytes.data(), c.bytes.size()));
        return true;
      } catch (std::exception const&) {
        return false;
      }
    }();
    bool const ok = parsed == c.expect_valid;
    if (!ok)
      ++failures;
    std::printf("%-40s %s\n", c.name, ok ? "ok" : "FAILED");
  }
  if (failures != 0) {
    std::printf("self-check: %d of %zu cases failed\n", failures, cases.size());
    return 1;
  }
  std::printf("self-check: %zu cases passed\n", cases.size());
  return 0;
}

int run_files(int argc, char** argv) {
  bool ok = true;
  for (int i = 1; i < argc; ++i) {
    try {
      VgmAsset const asset = virtual_mesh::load_vgm_asset(argv[i]);
      VgmHeader const& header = asset.header;
      std::printf("%s: bytes=%zu clusters=%u pages=%u groups=%u "
                  "total_dag_triangles=%u max_lod=%u\n",
          argv[i], asset.bytes.size(),
          static_cast<unsigned>(header.total_clusters),
          static_cast<unsigned>(header.total_pages),
          static_cast<unsigned>(header.total_groups),
          static_cast<unsigned>(header.total_dag_triangles),
          static_cast<unsigned>(header.max_lod_level));
    } catch (std::exception const& e) {
      std::fprintf(stderr, "%s: %s\n", argv[i], e.what());
      ok = false;
    }
  }
  return ok ? 0 : 1;
}

}

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--self-check")
    return run_self_check();
  if (argc < 2) {
    std::fprintf(stderr,
        "usage: virtual_mesh_asset_check <asset.vgm> [...] | --self-check\n");
    return 1;
  }
  return run_files(argc, argv);
}
