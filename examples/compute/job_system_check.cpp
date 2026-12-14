#include <softgl/job_system.hpp>

#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/resource.h>
#endif

namespace {

void
check(bool condition, char const* message) {
  if (!condition)
    throw std::runtime_error(message);
}

void set_threads(char const* value) {
#ifdef _WIN32
  _putenv_s("SOFTGL_THREADS", value);
#else
  ::setenv("SOFTGL_THREADS", value, 1);
#endif
}

void clear_threads() {
#ifdef _WIN32
  _putenv_s("SOFTGL_THREADS", "");
#else
  ::unsetenv("SOFTGL_THREADS");
#endif
}

template<typename Pred>
bool
wait_bounded(Pred pred, int seconds) {
  auto const deadline =
    std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
  while (!pred()) {
    if (std::chrono::steady_clock::now() >= deadline)
      return false;
    std::this_thread::yield();
  }
  return true;
}

template<typename Pred>
void
wait_for(Pred pred, char const* what, int seconds = 30) {
  if (!wait_bounded(pred, seconds))
    throw std::runtime_error(std::string("timeout waiting for ") + what);
}

struct Boom {};

#ifdef _WIN32
double
process_cpu_ms() {
  FILETIME created, exited, kernel, user;
  if (!::GetProcessTimes(::GetCurrentProcess(), &created, &exited,
                         &kernel, &user))
    throw std::runtime_error("GetProcessTimes failed");
  auto const ms = [](FILETIME const& t) {
    return (double(t.dwHighDateTime) * 4294967296.0
            + double(t.dwLowDateTime)) / 10000.0;
  };
  return ms(kernel) + ms(user);
}
#else
double
process_cpu_ms() {
  ::rusage usage{};
  if (::getrusage(RUSAGE_SELF, &usage) != 0)
    throw std::runtime_error("getrusage failed");
  return usage.ru_utime.tv_sec * 1000.0 + usage.ru_utime.tv_usec / 1000.0
       + usage.ru_stime.tv_sec * 1000.0 + usage.ru_stime.tv_usec / 1000.0;
}
#endif

void
bump_atomic(void* p) {
  static_cast<std::atomic<unsigned>*>(p)
    ->fetch_add(1, std::memory_order_release);
}

struct Inc {
  std::atomic<unsigned>* slot;
  std::atomic<unsigned>* total;
};

void
inc_run(void* p) {
  auto* x = static_cast<Inc*>(p);
  x->slot->fetch_add(1, std::memory_order_relaxed);
  x->total->fetch_add(1, std::memory_order_release);
}

void
check_slots(std::atomic<unsigned> const* slots, std::size_t n,
            char const* what, std::size_t allowed_zeros = 0) {
  std::size_t zeros = 0;
  for (std::size_t i = 0; i < n; ++i) {
    unsigned const v = slots[i].load(std::memory_order_relaxed);
    if (v == 0) {
      ++zeros;
      continue;
    }
    if (v != 1)
      throw std::runtime_error(std::string(what) + ": slot "
                               + std::to_string(i) + " ran "
                               + std::to_string(v) + " times");
  }
  if (zeros != allowed_zeros)
    throw std::runtime_error(std::string(what) + ": expected "
                             + std::to_string(allowed_zeros)
                             + " abandoned slot(s), got "
                             + std::to_string(zeros));
}

void
pool_usable(gl::JobSystem& pool) {
  std::vector<std::atomic<unsigned>> visits(512);
  pool.parallel_for(512, [&](std::size_t i) {
    visits[i].fetch_add(1, std::memory_order_relaxed);
  });
  check_slots(visits.data(), 512, "pool stays usable: each element once");
  std::atomic<unsigned> done{0};
  pool.submit(gl::JobSystem::Task{&bump_atomic, &done});
  wait_for([&] { return done.load(std::memory_order_acquire) >= 1; },
           "raw submit on a usable pool", 10);
  check(done.load(std::memory_order_acquire) == 1, "raw submit result");
}

struct Gate {
  std::atomic<unsigned> arrived{0};
  std::atomic<unsigned> ran{0};
  std::atomic<bool> open{false};
};

void
gate_run(void* p) {
  auto* g = static_cast<Gate*>(p);
  g->arrived.fetch_add(1, std::memory_order_release);
  while (!g->open.load(std::memory_order_acquire))
    std::this_thread::yield();
  g->ran.fetch_add(1, std::memory_order_release);
}

struct ReleaseOnUnwind {
  std::atomic<bool>* open;
  ~ReleaseOnUnwind() { open->store(true, std::memory_order_release); }
};

}

std::atomic<bool> g_fail_allocations{false};

void*
operator new(std::size_t size) {
  if (g_fail_allocations.load(std::memory_order_relaxed))
    throw std::bad_alloc{};
  void* p = std::malloc(size == 0 ? 1 : size);
  if (!p)
    throw std::bad_alloc{};
  return p;
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

void
constructor_env() {
  clear_threads();
  {
    gl::JobSystem pool;
    std::printf("  default pool: %zu threads (hardware_concurrency=%u)\n",
                pool.threads(), std::thread::hardware_concurrency());
    check(pool.threads() >= 1, "default pool has at least one worker");
  }
  {
    gl::JobSystem pool(2);
    check(pool.threads() == 2, "explicit thread count without env");
  }
  struct Case { char const* env; std::size_t expected; };
  for (Case const& c : {Case{"1", 1}, Case{"3", 3}}) {
    set_threads(c.env);
    gl::JobSystem pool;
    check(pool.threads() == c.expected, "SOFTGL_THREADS override");
  }
  set_threads("999");
  {
    gl::JobSystem pool;
    std::printf("  clamped pool: %zu threads\n", pool.threads());
    check(pool.threads() == gl::JobSystem::max_threads,
          "worker count clamps to max_threads");
  }
  set_threads("not_a_number");
  {
    gl::JobSystem pool;
    check(pool.threads() >= 1, "garbage env falls back to default");
  }
}

void
each_element_once() {
  std::atomic<unsigned> ran{0};
  gl::JobSystem pool;
  std::printf("  workers: %zu\n", pool.threads());
  auto counts = [&](std::size_t n, std::size_t chunk) {
    std::vector<std::atomic<unsigned>> visits(n);
    pool.parallel_for(n, [&](std::size_t i) {
      visits[i].fetch_add(1, std::memory_order_relaxed);
    }, chunk);
    check_slots(visits.data(), n,
                "parallel_for visits each element exactly once");
  };
  counts(0, 1);
  counts(1, 1);
  counts(1, 64);
  counts(1000, 0);
  counts(1000, 1);
  counts(5000, 7);
  counts(4096, 256);
  pool.submit(gl::JobSystem::Task{});
  pool.submit(gl::JobSystem::Task{&bump_atomic, &ran});
  wait_for([&] { return ran.load(std::memory_order_acquire) >= 1; },
           "task after an empty submit");
  check(ran.load(std::memory_order_acquire) == 1,
        "empty submit consumed nothing");
}

void
single_worker() {
  set_threads("1");
  gl::JobSystem pool;
  check(pool.threads() == 1, "single-worker pool");
  std::printf("  workers: %zu (requested 1)\n", pool.threads());
  std::vector<std::atomic<unsigned>> visits(200);
  pool.parallel_for(200, [&](std::size_t i) {
    visits[i].fetch_add(1, std::memory_order_relaxed);
  });
  check_slots(visits.data(), 200, "single worker: each element once");
  for (int round = 0; round < 10; ++round) {
    std::vector<std::atomic<unsigned>> inner(4 * 8);
    pool.parallel_for(4, [&](std::size_t o) {
      pool.parallel_for(8, [&](std::size_t j) {
        inner[o * 8 + j].fetch_add(1, std::memory_order_relaxed);
      });
    });
    check_slots(inner.data(), 32,
                "single worker: nested elements exactly once");
  }
}

void
caller_helping() {
  set_threads("1");
  Gate gate;
  gl::JobSystem pool;
  ReleaseOnUnwind release{&gate.open};
  check(pool.threads() == 1, "single-worker pool");
  std::printf("  workers: %zu (requested 1)\n", pool.threads());
  pool.submit(gl::JobSystem::Task{&gate_run, &gate});
  wait_for([&] {
    return gate.arrived.load(std::memory_order_acquire) == 1;
  }, "worker to park on the gate", 10);

  std::atomic<unsigned> done{0};
  pool.submit(gl::JobSystem::Task{&bump_atomic, &done});
  pool.wait_until([&] {
    return done.load(std::memory_order_acquire) == 1;
  });
  check(done.load(std::memory_order_acquire) == 1,
        "wait_until ran the task with the worker parked");

  std::thread::id const caller = std::this_thread::get_id();
  std::atomic<unsigned> caller_runs{0};
  std::vector<std::atomic<unsigned>> visits(2000);
  pool.parallel_for(2000, [&](std::size_t i) {
    if (std::this_thread::get_id() == caller)
      caller_runs.fetch_add(1, std::memory_order_relaxed);
    visits[i].fetch_add(1, std::memory_order_relaxed);
  }, 3);
  check(caller_runs.load(std::memory_order_relaxed) == 2000,
        "caller ran every element while the worker was parked");
  check_slots(visits.data(), 2000, "helping: each element once");

  gate.open.store(true, std::memory_order_release);
  wait_for([&] { return gate.ran.load(std::memory_order_acquire) == 1; },
           "parked worker to finish", 10);
  pool_usable(pool);
}

void
nested_parallel_for() {
  constexpr std::size_t outer = 64, inner = 16;
  std::vector<std::atomic<unsigned>> o_visits(outer);
  std::vector<std::atomic<unsigned>> i_visits(outer * inner);
  std::vector<std::atomic<unsigned>> d_visits(outer * 8 * 4);
  gl::JobSystem pool;
  std::printf("  workers: %zu\n", pool.threads());
  auto reset = [](auto& v) {
    for (auto& x : v)
      x.store(0, std::memory_order_relaxed);
  };
  for (int round = 0; round < 10; ++round) {
    reset(o_visits);
    reset(i_visits);
    reset(d_visits);
    pool.parallel_for(outer, [&](std::size_t o) {
      o_visits[o].fetch_add(1, std::memory_order_relaxed);
      pool.parallel_for(inner, [&](std::size_t j) {
        i_visits[o * inner + j].fetch_add(1, std::memory_order_relaxed);
      });
      pool.parallel_for(8, [&](std::size_t j) {
        pool.parallel_for(4, [&](std::size_t k) {
          d_visits[(o * 8 + j) * 4 + k]
            .fetch_add(1, std::memory_order_relaxed);
        });
      });
    });
    check_slots(o_visits.data(), outer, "nested: outer once");
    check_slots(i_visits.data(), outer * inner, "nested: inner once");
    check_slots(d_visits.data(), outer * 8 * 4,
                "nested: depth three once");
  }
}

void
multiple_external_submitters() {
  constexpr int submitters = 4, rounds = 8;
  constexpr std::size_t per_pf = 300, per_task = 50;
  constexpr std::size_t total_tasks =
    std::size_t(submitters) * rounds * per_task;
  std::vector<std::atomic<unsigned>> pf_visits(
    std::size_t(submitters) * rounds * per_pf);
  std::vector<std::atomic<unsigned>> task_slots(total_tasks);
  std::atomic<unsigned> tasks_done{0};
  std::vector<Inc> incs(total_tasks);
  gl::JobSystem pool;
  std::printf("  workers: %zu\n", pool.threads());

  std::barrier start(submitters);
  std::vector<std::thread> threads;
  threads.reserve(submitters);
  for (int t = 0; t < submitters; ++t) {
    threads.emplace_back([&, t] {
      start.arrive_and_wait();
      for (int r = 0; r < rounds; ++r) {
        std::size_t const base_pf = std::size_t(t * rounds + r) * per_pf;
        pool.parallel_for(per_pf, [&](std::size_t i) {
          pf_visits[base_pf + i].fetch_add(1, std::memory_order_relaxed);
        }, 5);
        std::size_t const base_task =
          std::size_t(t * rounds + r) * per_task;
        for (std::size_t k = 0; k < per_task; ++k) {
          incs[base_task + k] = Inc{&task_slots[base_task + k], &tasks_done};
          pool.submit(gl::JobSystem::Task{&inc_run, &incs[base_task + k]});
        }
      }
    });
  }
  for (auto& th : threads)
    th.join();

  wait_for([&] {
    return tasks_done.load(std::memory_order_acquire) >= total_tasks;
  }, "raw submits from multiple submitters", 60);
  check_slots(task_slots.data(), total_tasks,
              "multi-submitter: every task ran exactly once");
  check_slots(pf_visits.data(), pf_visits.size(),
              "multi-submitter: every element once");
}

void
idle_wake_loop() {
  set_threads("4");
  std::mutex m;
  std::condition_variable cv;
  std::atomic<unsigned> done{0};
  struct Wake {
    std::atomic<unsigned>* done;
    std::mutex* m;
    std::condition_variable* cv;
  };
  auto wake_run = [](void* p) {
    auto* w = static_cast<Wake*>(p);
    std::lock_guard lock(*w->m);
    w->done->fetch_add(1, std::memory_order_release);
    w->cv->notify_all();
  };
  Wake w{&done, &m, &cv};
  gl::JobSystem pool;
  check(pool.threads() == 4, "idle-wake pool");
  std::printf("  workers: %zu (requested 4)\n", pool.threads());

  constexpr unsigned iterations = 300;
  for (unsigned iter = 0; iter < iterations; ++iter) {
    pool.submit(gl::JobSystem::Task{wake_run, &w});
    if (iter % 2 == 0)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    unsigned const expected = iter + 1;
    std::unique_lock lock(m);
    bool const ok = cv.wait_for(lock, std::chrono::seconds(10), [&] {
      return done.load(std::memory_order_acquire) >= expected;
    });
    if (!ok)
      throw std::runtime_error(
        std::string("idle-to-wake: raw submit never ran (iteration ")
        + std::to_string(iter) + ")");
  }
  std::vector<std::atomic<unsigned>> visits(1000);
  pool.parallel_for(1000, [&](std::size_t i) {
    visits[i].fetch_add(1, std::memory_order_relaxed);
  });
  check_slots(visits.data(), 1000, "idle-wake: pool usable after loop");
}

void
exception_paths() {
  set_threads("1");
  std::thread::id const caller = std::this_thread::get_id();
  std::atomic<unsigned> booms{0};
  std::atomic<unsigned> helper_started{0};
  std::atomic<bool> caller_threw{false};
  std::vector<std::atomic<unsigned>> visits(4096);
  gl::JobSystem pool;
  check(pool.threads() == 1, "single-worker pool");
  std::printf("  workers: %zu (requested 1)\n", pool.threads());
  constexpr std::size_t count = 4096;
  auto thrower = [](std::size_t) { throw Boom{}; };
  bool threw = false;

  try {
    pool.parallel_for(1, thrower);
  } catch (Boom const&) {
    threw = true;
  }
  check(threw, "single-element parallel_for rethrows");
  threw = false;
  try {
    pool.parallel_for(64, thrower, 64);
  } catch (Boom const&) {
    threw = true;
  }
  check(threw, "chunk >= count rethrows");

  bool spun = false;
  threw = false;
  try {
    pool.parallel_for(count, [&](std::size_t i) {
      if (std::this_thread::get_id() != caller) {
        booms.fetch_add(1, std::memory_order_release);
        throw Boom{};
      }
      if (!spun) {
        spun = true;
        wait_bounded(
          [&] { return booms.load(std::memory_order_acquire) >= 1; }, 10);
      }
      visits[i].fetch_add(1, std::memory_order_relaxed);
    });
  } catch (Boom const&) {
    threw = true;
  }
  check(threw, "worker-side exception is rethrown");
  check_slots(visits.data(), count,
              "worker exception: one index abandoned", 1);
  pool_usable(pool);
  for (auto& v : visits)
    v.store(0, std::memory_order_relaxed);

  threw = false;
  try {
    pool.parallel_for(count, [&](std::size_t i) {
      if (std::this_thread::get_id() != caller) {
        helper_started.fetch_add(1, std::memory_order_release);
        wait_bounded(
          [&] { return caller_threw.load(std::memory_order_acquire); }, 10);
        visits[i].fetch_add(1, std::memory_order_relaxed);
        return;
      }
      wait_bounded(
        [&] { return helper_started.load(std::memory_order_acquire) >= 1; },
        10);
      caller_threw.store(true, std::memory_order_release);
      throw Boom{};
    });
  } catch (Boom const&) {
    threw = true;
  }
  check(threw, "caller-side throw rethrows");
  check(helper_started.load(std::memory_order_acquire) >= 1,
        "helper was alive when the caller threw");
  check_slots(visits.data(), count,
              "caller exception: one index abandoned", 1);

  threw = false;
  try {
    pool.parallel_for(64, [&](std::size_t) {
      pool.parallel_for(32, [](std::size_t) { throw Boom{}; });
    });
  } catch (Boom const&) {
    threw = true;
  }
  check(threw, "nested exception propagates through the outer call");
  pool_usable(pool);

  for (int run = 0; run < 3; ++run) {
    threw = false;
    try {
      pool.parallel_for(count, thrower);
    } catch (Boom const&) {
      threw = true;
    }
    check(threw, "throwing parallel_for always rethrows");
    pool_usable(pool);
  }
}

struct Gated {
  Gate* g;
  std::atomic<unsigned>* slot;
  std::atomic<unsigned>* total;
};

void
gated_run(void* p) {
  auto* x = static_cast<Gated*>(p);
  while (!x->g->open.load(std::memory_order_acquire))
    std::this_thread::yield();
  x->slot->fetch_add(1, std::memory_order_relaxed);
  x->total->fetch_add(1, std::memory_order_release);
}

void
submit_failure_rollback() {
  set_threads("4");
  Gate gate;
  std::atomic<unsigned> total{0};
  constexpr std::size_t limit = gl::JobSystem::max_tasks + 4096;
  std::vector<std::atomic<unsigned>> slots(limit);
  std::vector<Gated> gated;
  gated.reserve(limit);
  gl::JobSystem pool;
  ReleaseOnUnwind release{&gate.open};
  check(pool.threads() == 4, "four-worker pool");
  std::printf("  workers: %zu (requested 4)\n", pool.threads());
  std::this_thread::sleep_for(std::chrono::milliseconds(200));

  std::size_t submitted_ok = 0;
  bool threw = false;
  g_fail_allocations.store(true, std::memory_order_relaxed);
  try {
    for (std::size_t i = 0; i < limit; ++i) {
      gated.push_back(Gated{&gate, &slots[i], &total});
      pool.submit(gl::JobSystem::Task{&gated_run, &gated[i]});
      ++submitted_ok;
    }
  } catch (std::bad_alloc const&) {
    threw = true;
  }
  g_fail_allocations.store(false, std::memory_order_relaxed);

  check(threw, "spill growth must throw while allocations are armed");
  check(submitted_ok >= gl::JobSystem::max_tasks,
        "the deque fills before the spill failure");
  check(submitted_ok < limit, "the burst stops at the failing submit");

  gate.open.store(true, std::memory_order_release);
  wait_for([&] {
    return total.load(std::memory_order_acquire) >= submitted_ok;
  }, "gated tasks after the failing submit", 60);
  check_slots(slots.data(), submitted_ok,
              "each accepted task ran exactly once");

  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  double const cpu_begin = process_cpu_ms();
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  double const cpu_delta = process_cpu_ms() - cpu_begin;
  check(cpu_delta < 500.0,
        "idle pool must not hot-spin (phantom queued count)");
  pool_usable(pool);
}

void
parallel_for_partial_failure() {
  set_threads("2");
  Gate gate;
  std::atomic<unsigned> noop_total{0};
  constexpr std::size_t prefill = gl::JobSystem::max_tasks - 1;
  std::vector<std::atomic<unsigned>> noops(prefill);
  std::vector<Inc> incs(prefill);
  std::vector<std::atomic<unsigned>> visits(1000);
  gl::JobSystem pool;
  ReleaseOnUnwind release{&gate.open};
  check(pool.threads() == 2, "two-worker pool");
  std::printf("  workers: %zu (requested 2)\n", pool.threads());
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  pool.submit(gl::JobSystem::Task{&gate_run, &gate});
  pool.submit(gl::JobSystem::Task{&gate_run, &gate});
  wait_for([&] {
    return gate.arrived.load(std::memory_order_acquire) == 2;
  }, "both workers to park", 10);

  for (std::size_t i = 0; i < prefill; ++i) {
    incs[i] = Inc{&noops[i], &noop_total};
    pool.submit(gl::JobSystem::Task{&inc_run, &incs[i]});
  }

  g_fail_allocations.store(true, std::memory_order_relaxed);
  bool threw = false;
  try {
    pool.parallel_for(1000, [&](std::size_t i) {
      visits[i].fetch_add(1, std::memory_order_relaxed);
    });
  } catch (std::bad_alloc const&) {
    threw = true;
  }
  g_fail_allocations.store(false, std::memory_order_relaxed);

  check(threw, "partial helper publish must rethrow bad_alloc");
  check_slots(visits.data(), 1000, "partial failure: every element once");

  gate.open.store(true, std::memory_order_release);
  wait_for([&] { return gate.ran.load(std::memory_order_acquire) == 2; },
           "parked workers to finish", 10);
  wait_for([&] {
    return noop_total.load(std::memory_order_acquire) >= prefill;
  }, "prefilled tasks after the failure", 120);
  check_slots(noops.data(), prefill,
              "partial failure: prefilled tasks once");
  pool_usable(pool);
}

void
burst_exactly_once() {
  constexpr std::size_t n = 200000;
  std::vector<std::atomic<unsigned>> slots(n);
  std::atomic<unsigned> total{0};
  std::vector<Inc> incs(n);
  gl::JobSystem pool;
  std::printf("  workers: %zu\n", pool.threads());
  for (std::size_t i = 0; i < n; ++i) {
    incs[i] = Inc{&slots[i], &total};
    pool.submit(gl::JobSystem::Task{&inc_run, &incs[i]});
  }
  wait_for([&] {
    return total.load(std::memory_order_acquire) >= n;
  }, "burst of raw tasks", 120);
  check_slots(slots.data(), n, "burst: every task ran exactly once");
}

void
destructor_drains() {
  set_threads("1");
  std::atomic<unsigned> total{0};
  {
    gl::JobSystem pool;
    std::printf("  workers: %zu (requested 1)\n", pool.threads());
    std::atomic<unsigned> done{0};
    pool.submit(gl::JobSystem::Task{&bump_atomic, &done});
    wait_for([&] {
      return done.load(std::memory_order_acquire) >= 1;
    }, "warmup task", 10);
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    constexpr unsigned n = 1000;
    for (unsigned i = 0; i < n; ++i)
      pool.submit(gl::JobSystem::Task{&bump_atomic, &total});
  }
  check(total.load(std::memory_order_acquire) == 1000,
        "destructor drains queued tasks");
}

struct Entry {
  char const* name;
  void (*fn)();
};

Entry const entries[] = {
  {"constructor_env", constructor_env},
  {"each_element_once", each_element_once},
  {"single_worker", single_worker},
  {"caller_helping", caller_helping},
  {"nested_parallel_for", nested_parallel_for},
  {"multiple_external_submitters", multiple_external_submitters},
  {"idle_wake_loop", idle_wake_loop},
  {"exception_paths", exception_paths},
  {"submit_failure_rollback", submit_failure_rollback},
  {"parallel_for_partial_failure", parallel_for_partial_failure},
  {"burst_exactly_once", burst_exactly_once},
  {"destructor_drains", destructor_drains},
};

}

int
main() {
  char const* ambient_env = std::getenv("SOFTGL_THREADS");
  std::string const ambient = ambient_env ? ambient_env : "";
  std::printf("job_system_check: ambient SOFTGL_THREADS=%s\n",
              ambient.empty() ? "(unset)" : ambient.c_str());
  int failures = 0;
  for (Entry const& e : entries) {
    if (!ambient.empty())
      set_threads(ambient.c_str());
    else
      clear_threads();
    try {
      e.fn();
      std::printf("[ok] %s\n", e.name);
    } catch (std::exception const& x) {
      ++failures;
      std::fprintf(stderr, "[FAIL] %s: %s\n", e.name, x.what());
    } catch (...) {
      ++failures;
      std::fprintf(stderr, "[FAIL] %s: non-standard exception\n", e.name);
    }
  }
  if (failures != 0) {
    std::printf("job_system_check: %d scenario(s) failed\n", failures);
    return 1;
  }
  std::puts("job system checks passed");
  return 0;
}
