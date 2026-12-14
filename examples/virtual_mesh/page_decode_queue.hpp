#pragma once

#include "vmz8_decoder.hpp"

#include <softgl/softgl.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace virtual_mesh {

class vm_page_decode_queue {
public:
  struct result {
    unsigned asset_index = 0;
    unsigned page_id = 0;
    std::vector<std::uint8_t> payload;
    bool failed = false;
  };

  vm_page_decode_queue() = default;

  vm_page_decode_queue(vm_page_decode_queue const&) = delete;
  vm_page_decode_queue& operator=(vm_page_decode_queue const&) = delete;

  ~vm_page_decode_queue() {
    wait_idle();
  }

  void init(std::size_t total_pages) {
    slots = ::std::make_unique<slot[]>(total_pages);
    slot_count_ = total_pages;
    for (std::size_t i = 0; i < total_pages; ++i)
      slots[i].ready.store(0, ::std::memory_order_relaxed);
  }

  bool submit(VgmAsset const& asset, unsigned asset_index, unsigned page_id) {
    job_data* d = nullptr;
    try {
      d = new job_data{&asset, asset_index, page_id, this};
    } catch (...) {
      return false;
    }
    ++inflight_;
    try {
      ::gl::job_system().submit(::gl::JobSystem::Task{&entry, d});
      return true;
    } catch (...) {
      delete d;
      --inflight_;
      return false;
    }
  }

  std::vector<result> drain() {
    std::vector<result> out;
    std::size_t ready_count = 0;
    for (std::size_t i = 0; i < slot_count_; ++i)
      if (slots[i].ready.load(::std::memory_order_acquire) != 0)
        ++ready_count;
    out.reserve(ready_count);
    std::size_t taken = 0;
    for (std::size_t i = 0; i < slot_count_; ++i) {
      if (taken == ready_count)
        break;
      unsigned const was = slots[i].ready.exchange(0, ::std::memory_order_acquire);
      if (was == 1) {
        result r;
        r.asset_index = slots[i].asset_index;
        r.page_id = slots[i].page_id;
        r.payload = ::std::move(slots[i].payload);
        r.failed = false;
        out.push_back(::std::move(r));
        ++taken;
      } else if (was == 2) {
        result r;
        r.asset_index = slots[i].asset_index;
        r.page_id = slots[i].page_id;
        r.failed = true;
        out.push_back(::std::move(r));
        ++taken;
      }
    }
    return out;
  }

  void wait_idle() {
    if (inflight_.load(::std::memory_order_acquire) == 0)
      return;
    ::gl::job_system().wait_until(
        [this] { return inflight_.load(::std::memory_order_acquire) == 0; });
  }

private:
  struct slot {
    std::atomic<unsigned> ready{0};
    unsigned asset_index = 0;
    unsigned page_id = 0;
    std::vector<std::uint8_t> payload;
  };

  struct job_data {
    VgmAsset const* asset;
    unsigned asset_index;
    unsigned page_id;
    vm_page_decode_queue* queue;
  };

  static void entry(void* data) {
    ::std::unique_ptr<job_data> guard{static_cast<job_data*>(data)};
    job_data& d = *guard;
    slot& s = d.queue->slots[d.page_id];
    s.asset_index = d.asset_index;
    s.page_id = d.page_id;
    try {
      s.payload = decode_vmz8_page(*d.asset, d.page_id);
      s.ready.store(1, ::std::memory_order_release);
    } catch (...) {
      s.ready.store(2, ::std::memory_order_release);
    }
    d.queue->inflight_.fetch_sub(1, ::std::memory_order_release);
  }

  ::std::unique_ptr<slot[]> slots;
  std::size_t slot_count_ = 0;
  ::std::atomic<unsigned> inflight_{0};
};

}
