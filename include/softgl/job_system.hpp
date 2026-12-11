#ifndef SOFTGL_JOB_SYSTEM_HPP
#define SOFTGL_JOB_SYSTEM_HPP

// Persistent work-stealing scheduler.
//
// Every worker owns a deque. A worker runs its own work first and steals from
// other workers when its deque is empty. The calling thread also helps. Two
// task shapes use the same pool:
//
//   parallel_for()  independent index ranges
//   Task            one callable with an opaque argument
//
// Contracts:
//   - Task::run must not throw: an exception escaping a worker calls
//     std::terminate, like std::thread. parallel_for wraps f and delivers
//     its exceptions to the waiting caller.
//   - parallel_for records the first exception, lets every published helper
//     exit, then rethrows. A throwing helper abandons its current chunk, so
//     work may be only partially done.
//   - submit publishes nothing when it throws; the queued count rolls back.
//   - ~JobSystem drains queued work. Submitting during destruction is not
//     supported.
//   - Wake: submit raises queued_ before publishing and notifies after;
//     workers sleep on queued_.wait(0), which rechecks before blocking, so
//     no notification is lost. The destructor's sentinel is a count no pop
//     consumes; the idle path checks stop_ before spinning.
//   - record_error locks a mutex on failing paths only. If that lock fails,
//     the pool is not supported and may terminate.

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
      // The calling thread helps too, so leave one core for it.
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
    // Sentinel: wakes workers that have not blocked yet at wait(0)'s entry
    // check; notify_all covers the blocked ones. No pop consumes it.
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

    // `submitted` counts helpers that were published. A failing submit
    // publishes nothing, so the unpublished remainder is subtracted once.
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

    // The caller's share: record a throw instead of unwinding past helpers
    // that may still reference `data`.
    try {
      data.run();
    } catch (...) {
      data.record_error();
    }

    // Every published helper decrements remaining exactly once, and
    // finish() is its last access to `data`.
    wait_until([&data] {
      return data.remaining.load(::std::memory_order_acquire) == 0;
    });

    // The acq_rel finishes pair with these acquire loads, so every
    // record_error() that preceded a finish() is visible here.
    if (data.error)
      ::std::rethrow_exception(data.error);
  }

  void
  submit(Task task) {
    if (!task.run)
      return;

    // The count lands before the task becomes visible.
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
      // Nothing was published: roll the count back.
      queued_.fetch_sub(1, ::std::memory_order_relaxed);
      throw;
    }

    // The task is visible; wake a worker.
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
  // A worker deque is fixed size. A rare full deque pushes here instead of
  // overwriting a task.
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
    // First exception wins. Only failing paths touch these.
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
      // Fail fast: throwing from here could unwind past helpers that still
      // reference the ForData.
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
        // Record and keep going: remaining must still reach zero.
        self.record_error();
      }
      // finish() is the last access to the ForData.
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

      // Idle path: check stop_ before spinning, so the destructor's
      // sentinel cannot trap a worker in a ready spin.
      if (stop_.load(::std::memory_order_acquire))
        return;

      // Spin briefly. Consecutive stages usually submit work again before
      // the worker pays an atomic wait.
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

      // Sleep until work is published or the pool stops; wait(0) rechecks
      // the value before blocking.
      queued_.wait(0);
    }
  }

  ::std::vector<::std::unique_ptr<Worker>> workers_;
  ::std::unique_ptr<Worker> submit_;
  // Multiple callers can build or dispatch on the same pool.
  ::std::mutex submit_mutex_;
  Spill spill_;
  ::std::atomic<bool> stop_;
  // Work count and sleep word. Raised before publish, lowered on pop;
  // the destructor's sentinel is never consumed.
  ::std::atomic<::std::size_t> queued_;
};

inline JobSystem &
job_system() {
  static JobSystem system;
  return system;
}

}

#endif // SOFTGL_JOB_SYSTEM_HPP
