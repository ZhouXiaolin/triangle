#ifndef SOFTGL_JOB_SYSTEM_HPP
#define SOFTGL_JOB_SYSTEM_HPP

#include "detail/work_stealing_dequeue.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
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
  static constexpr ::std::size_t max_tasks = 1 << 16;
  static constexpr ::std::size_t max_threads = 32;

  struct Task {
    void (*run)(void *) = nullptr;
    void *data = nullptr;

    explicit operator bool() const noexcept { return run != nullptr; }
  };

  explicit JobSystem(::std::size_t threads = 0)
    : stop_(false), queued_(0) {
    if (threads == 0) {
      threads = ::std::thread::hardware_concurrency();
      if (threads > 1)
        --threads;
    }
    if (threads == 0)
      threads = 1;
    if (char const *s = ::std::getenv("SOFTGL_THREADS")) {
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
    stop_.store(true, ::std::memory_order_release);
    queued_.fetch_add(1, ::std::memory_order_relaxed);
    queued_.notify_all();

    for (auto &worker : workers_)
      worker->thread.join();
  }

  JobSystem(JobSystem const &) = delete;
  JobSystem &operator=(JobSystem const &) = delete;

  ::std::size_t
  threads() const {
    return workers_.size();
  }

  template<typename F>
  void
  parallel_for(::std::size_t count, F const &f, ::std::size_t chunk = 1) {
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

    ForData<F> data {f, count, chunk, helpers};

    ::std::size_t submitted = 0;
    try {
      for (::std::size_t i=0; i<helpers; ++i) {
        submit(Task {&ForData<F>::entry, &data});
        ++submitted;
      }
    } catch (...) {
      data.remaining.fetch_sub(helpers - submitted,
                               ::std::memory_order_acq_rel);
      data.record_error();
    }

    try {
      data.run();
    } catch (...) {
      data.record_error();
    }

    wait_until([&data] {
      return data.remaining.load(::std::memory_order_acquire) == 0;
    });

    if (data.error)
      ::std::rethrow_exception(data.error);
  }

  void
  submit(Task task) {
    if (!task.run)
      return;

    queued_.fetch_add(1, ::std::memory_order_relaxed);

    try {
      int index = worker_system == this ? worker_index : -1;
      bool pushed;
      if (index < 0) {
        ::std::lock_guard lock(submit_mutex_);
        pushed = submit_->queue.try_push(task);
      } else {
        pushed = workers_[::std::size_t(index)]->queue.try_push(task);
      }
      if (!pushed)
        spill_.push(task);
    } catch (...) {
      queued_.fetch_sub(1, ::std::memory_order_relaxed);
      throw;
    }

    queued_.notify_one();
  }

  template<typename Pred>
  void
  wait_until(Pred pred) {
    ::std::size_t spins = 0;

    while (!pred()) {
      Task task = take_for_wait();

      if (task.run) {
        task.run(task.data);
        spins = 0;
        continue;
      }

      if (++spins < 2000)
        SOFTGL_JOB_PAUSE();
      else
        ::std::this_thread::yield();
    }
  }

private:
  struct Spill {
    ::std::mutex mutex;
    ::std::vector<Task> tasks;
    ::std::atomic<::std::size_t> count {0};

    void
    push(Task task) {
      ::std::lock_guard lock(mutex);
      tasks.push_back(task);
      count.fetch_add(1, ::std::memory_order_relaxed);
    }

    Task
    pop() {
      if (count.load(::std::memory_order_acquire) == 0)
        return {};

      ::std::lock_guard lock(mutex);
      if (tasks.empty())
        return {};

      Task task = tasks.back();
      tasks.pop_back();
      count.fetch_sub(1, ::std::memory_order_relaxed);
      return task;
    }
  };

  struct alignas(64) Worker {
    detail::WorkStealingDequeue<Task, max_tasks> queue;
    ::std::uint32_t seed = 1;
    ::std::thread thread;
  };

  template<typename F>
  struct ForData {
    F const &f;
    ::std::size_t const count;
    ::std::size_t const chunk;
    ::std::atomic<::std::size_t> next {0};
    ::std::atomic<::std::size_t> remaining;
    ::std::mutex error_mutex;
    ::std::exception_ptr error;

    ForData(F const &f, ::std::size_t count, ::std::size_t chunk,
            ::std::size_t helpers)
      : f(f), count(count), chunk(chunk), remaining(helpers) {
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
    record_error() noexcept {
      ::std::lock_guard lock(error_mutex);
      if (!error)
        error = ::std::current_exception();
    }

    void
    finish() {
      remaining.fetch_sub(1, ::std::memory_order_acq_rel);
    }

    static void
    entry(void *p) {
      auto &self = *static_cast<ForData *>(p);
      try {
        self.run();
      } catch (...) {
        self.record_error();
      }
      self.finish();
    }
  };

  static inline thread_local JobSystem *worker_system = nullptr;
  static inline thread_local int worker_index = -1;

  Task
  take(::std::size_t index) {
    Task task = workers_[index]->queue.pop();
    if (task.run)
      queued_.fetch_sub(1, ::std::memory_order_relaxed);
    return task;
  }

  Task
  steal(::std::size_t index) {
    Task task = spill_.pop();
    if (task.run) {
      queued_.fetch_sub(1, ::std::memory_order_relaxed);
      return task;
    }

    task = submit_->queue.steal();
    if (task.run) {
      queued_.fetch_sub(1, ::std::memory_order_relaxed);
      return task;
    }

    ::std::size_t const n = workers_.size();
    if (n < 2)
      return {};

    Worker &self = *workers_[index];
    self.seed = self.seed * 1664525u + 1013904223u;
    ::std::size_t victim = self.seed % n;
    if (victim == index)
      victim = (victim + 1) % n;

    task = workers_[victim]->queue.steal();
    if (task.run)
      queued_.fetch_sub(1, ::std::memory_order_relaxed);
    return task;
  }

  Task
  take_for_wait() {
    int index = worker_system == this ? worker_index : -1;

    if (index >= 0) {
      Task task = workers_[::std::size_t(index)]->queue.pop();
      if (task.run) {
        queued_.fetch_sub(1, ::std::memory_order_relaxed);
        return task;
      }
    } else {
      ::std::lock_guard lock(submit_mutex_);
      Task task = submit_->queue.pop();
      if (task.run) {
        queued_.fetch_sub(1, ::std::memory_order_relaxed);
        return task;
      }
    }

    Task task = spill_.pop();
    if (task.run) {
      queued_.fetch_sub(1, ::std::memory_order_relaxed);
      return task;
    }

    task = submit_->queue.steal();
    if (task.run) {
      queued_.fetch_sub(1, ::std::memory_order_relaxed);
      return task;
    }

    for (::std::size_t i=0; i<workers_.size(); ++i) {
      if (int(i) == index)
        continue;

      task = workers_[i]->queue.steal();
      if (task.run) {
        queued_.fetch_sub(1, ::std::memory_order_relaxed);
        return task;
      }
    }

    return {};
  }

  void
  loop(::std::size_t index) {
    worker_system = this;
    worker_index = int(index);

    for (;;) {
      Task task = take(index);
      if (!task.run)
        task = steal(index);

      if (task.run) {
        task.run(task.data);
        continue;
      }

      if (stop_.load(::std::memory_order_acquire))
        return;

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

      queued_.wait(0);
    }
  }

  ::std::vector<::std::unique_ptr<Worker>> workers_;
  ::std::unique_ptr<Worker> submit_;
  ::std::mutex submit_mutex_;
  Spill spill_;
  ::std::atomic<bool> stop_;
  ::std::atomic<::std::size_t> queued_;
};

inline JobSystem &
job_system() {
  static JobSystem system;
  return system;
}

}

#endif
