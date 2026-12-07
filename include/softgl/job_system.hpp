#ifndef SOFTGL_JOB_SYSTEM_HPP
#define SOFTGL_JOB_SYSTEM_HPP

// Work-stealing thread pool. parallel_for() runs index ranges on all worker
// threads and falls back to a serial loop when the range is small or when the
// system has no worker threads.

#include "detail/work_stealing_dequeue.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define SOFTGL_JOB_PAUSE() _mm_pause()
#else
#define SOFTGL_JOB_PAUSE() ::std::this_thread::yield()
#endif

namespace gl {

class JobSystem {
public:
  static constexpr ::std::size_t max_jobs = 1 << 14;
  static constexpr ::std::size_t max_threads = 32;

  explicit JobSystem(::std::size_t threads = 0)
    : stop_(false), queued_(0), mutex_(), wake_(), done_() {
    if (threads == 0) {
      threads = ::std::thread::hardware_concurrency();
      // The calling thread runs range work too, so leave one core for it.
      if (threads > 1)
        --threads;
    }
    if (threads == 0)
      threads = 1;
    if (char const* s = ::std::getenv("SOFTGL_THREADS")) {
      unsigned v = ::std::strtoul(s, nullptr, 10);
      if (v >= 1)
        threads = v;
    }
    if (threads > max_threads)
      threads = max_threads;

    submit_ = ::std::make_unique<Worker>();

    workers_.reserve(threads);
    for (::std::size_t i=0; i<threads; ++i)
      workers_.push_back(::std::make_unique<Worker>());
    for (::std::size_t i=0; i<threads; ++i)
      workers_[i]->thread = ::std::thread([this, i] { loop(i); });
  }

  ~JobSystem() {
    {
      ::std::lock_guard lock(mutex_);
      stop_ = true;
    }
    wake_.notify_all();
    for (auto& worker : workers_)
      worker->thread.join();
  }

  JobSystem(JobSystem const&) = delete;
  JobSystem& operator=(JobSystem const&) = delete;

  ::std::size_t
  threads() const {
    return workers_.size();
  }

  template<typename F>
  void
  parallel_for(::std::size_t count, F const& f, ::std::size_t chunk = 1) {
    if (count == 0)
      return;
    if (chunk == 0)
      chunk = 1;

    ::std::size_t const slices = (count + chunk - 1) / chunk;
    ::std::size_t const helpers = slices > 1
      ? ::std::min<::std::size_t>(slices - 1, workers_.size())
      : 0;

    if (helpers == 0) {
      for (::std::size_t i=0; i<count; ++i)
        f(i);
      return;
    }

    ForData<F> data {f, count, chunk, helpers, *this};
    ::std::array<Job, max_threads> jobs;

    {
      ::std::lock_guard lock(mutex_);
      for (::std::size_t i=0; i<helpers; ++i) {
        jobs[i] = Job {&ForData<F>::entry, &data};
        queued_.fetch_add(1, ::std::memory_order_relaxed);
        submit_->queue.push(&jobs[i]);
      }
    }
    wake_.notify_all();

    data.run();
    data.wait();
  }

private:
  struct Job {
    void (*function)(void*);
    void* data;
  };

  struct alignas(64) Worker {
    detail::WorkStealingDequeue<Job*, max_jobs> queue;
    ::std::uint32_t seed = 1;
    ::std::thread thread;
  };

  template<typename F>
  struct ForData {
    F const& f;
    ::std::size_t const count;
    ::std::size_t const chunk;
    ::std::atomic<::std::size_t> next {0};
    ::std::atomic<::std::size_t> remaining;
    JobSystem& system;

    ForData(F const& f, ::std::size_t count, ::std::size_t chunk, ::std::size_t helpers, JobSystem& system)
      : f(f), count(count), chunk(chunk), remaining(helpers), system(system) {
    }

    void
    run() {
      ::std::size_t offset;
      while ((offset = next.fetch_add(chunk, ::std::memory_order_relaxed)) < count) {
        ::std::size_t const end = ::std::min(count, offset + chunk);
        for (::std::size_t i=offset; i<end; ++i)
          f(i);
      }
    }

    void
    wait() {
      // Stay on the CPU for a short while: waking through the condition
      // variable costs hundreds of microseconds on some systems.
      for (int spin=0; spin<2000; ++spin) {
        if (remaining.load(::std::memory_order_acquire) == 0)
          return;
        SOFTGL_JOB_PAUSE();
      }

      ::std::unique_lock lock(system.mutex_);
      system.done_.wait(lock, [this] {
        return remaining.load(::std::memory_order_acquire) == 0;
      });
    }

    void
    finish() {
      JobSystem* const js = &system;
      if (remaining.fetch_sub(1, ::std::memory_order_acq_rel) == 1) {
        ::std::lock_guard lock(js->mutex_);
        js->done_.notify_all();
      }
    }

    static void
    entry(void* p) {
      auto& self = *static_cast<ForData*>(p);
      self.run();
      self.finish();
    }
  };

  Job*
  take(::std::size_t index) {
    Job* job = workers_[index]->queue.pop();
    if (job)
      queued_.fetch_sub(1, ::std::memory_order_relaxed);
    return job;
  }

  Job*
  steal(::std::size_t index) {
    Job* job = submit_->queue.steal();
    if (job) {
      queued_.fetch_sub(1, ::std::memory_order_relaxed);
      return job;
    }

    ::std::size_t const n = workers_.size();
    if (n < 2)
      return nullptr;

    Worker& self = *workers_[index];
    self.seed = self.seed * 1664525u + 1013904223u;
    ::std::size_t victim = self.seed % n;
    if (victim == index)
      victim = (victim + 1) % n;

    job = workers_[victim]->queue.steal();
    if (job)
      queued_.fetch_sub(1, ::std::memory_order_relaxed);
    return job;
  }

  void
  loop(::std::size_t index) {
    for (;;) {
      Job* job = take(index);
      if (!job)
        job = steal(index);
      if (job) {
        job->function(job->data);
        continue;
      }

      // Spin briefly before blocking so consecutive parallel_for calls do not
      // pay a scheduler wake-up for every phase.
      bool ready = false;
      for (int spin=0; spin<2000; ++spin) {
        if (queued_.load(::std::memory_order_acquire) > 0) {
          ready = true;
          break;
        }
        SOFTGL_JOB_PAUSE();
      }
      if (ready)
        continue;

      ::std::unique_lock lock(mutex_);
      wake_.wait(lock, [this] {
        return stop_ || queued_.load(::std::memory_order_acquire) > 0;
      });
      if (stop_)
        return;
    }
  }

  ::std::vector<::std::unique_ptr<Worker>> workers_;
  ::std::unique_ptr<Worker> submit_;
  ::std::atomic<bool> stop_;
  ::std::atomic<::std::size_t> queued_;
  ::std::mutex mutex_;
  ::std::condition_variable wake_;
  ::std::condition_variable done_;
};

inline JobSystem&
job_system() {
  static JobSystem system;
  return system;
}

}

#endif // SOFTGL_JOB_SYSTEM_HPP
