// SPDX-License-Identifier: MIT
/**
 * @file
 * The thread pool behind parallel_for.
 */

#include "base/thread_pool.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <pthread.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>

#include "base/error.hpp"

namespace pyst {

namespace {

int detect_performance_cores() {
    int cores = 0;
    std::size_t size = sizeof(cores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &cores, &size, nullptr, 0) != 0 || cores < 1) {
        unsigned hardware = std::thread::hardware_concurrency();
        cores = hardware == 0 ? 1 : static_cast<int>(hardware);
    }
    return cores;
}

int initial_threads(int limit) {
    const char* text = std::getenv("PYSTAT_NUM_THREADS");
    if (text == nullptr) {
        return limit;
    }
    char* end = nullptr;
    long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < 1) {
        return limit;
    }
    return static_cast<int>(std::min<long>(value, limit));
}

const int kMaxThreads = detect_performance_cores();
std::atomic<int> g_num_threads{initial_threads(kMaxThreads)};

thread_local bool t_in_parallel = false;

/** Resets the nesting flag of the current thread when a scope ends. */
struct ParallelScope {
    ParallelScope() { t_in_parallel = true; }
    ~ParallelScope() { t_in_parallel = false; }
    ParallelScope(const ParallelScope&) = delete;
    ParallelScope& operator=(const ParallelScope&) = delete;
};

/** State of one parallel loop, shared by its participants. */
struct Job {
    const BlockBody* body = nullptr;
    std::int64_t n_blocks = 0;
    int workers = 0; ///< Workers taking part, not counting the calling thread.
    std::atomic<std::int64_t> next{0};
    std::atomic<bool> failed{false};
    std::mutex error_mutex;
    std::exception_ptr error;

    void run() {
        while (!failed.load(std::memory_order_relaxed)) {
            std::int64_t block = next.fetch_add(1, std::memory_order_relaxed);
            if (block >= n_blocks) {
                return;
            }
            try {
                (*body)(block);
            } catch (...) {
                std::lock_guard<std::mutex> lock(error_mutex);
                if (!error) {
                    error = std::current_exception();
                }
                failed.store(true, std::memory_order_relaxed);
            }
        }
    }
};

/**
 * The workers. After a loop a worker spins for a short while before it sleeps, so loops that
 * follow each other closely (one Python call after another) do not pay a wake-up each. A loop is
 * handed over without a lock: workers that spin see it in one atomic ticket, and only the wake-up
 * of sleeping workers and of a sleeping caller goes through the mutex.
 */
class Pool {
public:
    explicit Pool(int workers) {
        threads_.reserve(static_cast<std::size_t>(workers));
        for (int i = 0; i < workers; ++i) {
            threads_.emplace_back([this, i] { work(i); });
        }
    }

    ~Pool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_.store(true);
        }
        wake_.notify_all();
        for (std::thread& t : threads_) {
            t.join();
        }
    }

    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    void run(Job& job) {
        // Jobs from different Python threads queue here; one loop uses the pool at a time.
        std::lock_guard<std::mutex> submit(submit_mutex_);
        job_.store(&job, std::memory_order_relaxed);
        remaining_.store(job.workers, std::memory_order_relaxed);
        // The ticket publishes the job and how many workers take part. A worker that takes part
        // holds the loop open until it is done, so the job it reads after the ticket is this one.
        const std::uint64_t generation =
            (ticket_.load(std::memory_order_relaxed) >> kWorkerBits) + 1;
        ticket_.store(generation << kWorkerBits | static_cast<std::uint64_t>(job.workers));
        if (sleepers_.load() > 0) {
            std::lock_guard<std::mutex> lock(mutex_);
            wake_.notify_all();
        }
        {
            ParallelScope scope;
            job.run();
        }
        if (!spin_until([this] { return remaining_.load() == 0; })) {
            std::unique_lock<std::mutex> lock(mutex_);
            waiting_.store(true);
            done_.wait(lock, [this] { return remaining_.load() == 0; });
            waiting_.store(false);
        }
    }

private:
    /** Low bits of the ticket that hold the number of workers taking part. */
    static constexpr int kWorkerBits = 16;

    /** Spin until `ready()` or the spin time runs out; true when ready. */
    template <class F>
    static bool spin_until(F ready) {
        constexpr auto kSpin = std::chrono::microseconds(50);
        auto start = std::chrono::steady_clock::now();
        for (int i = 0;; ++i) {
            if (ready()) {
                return true;
            }
            if ((i & 63) == 63 && std::chrono::steady_clock::now() - start > kSpin) {
                return ready();
            }
        }
    }

    void work(int index) {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        std::uint64_t seen = 0;
        while (true) {
            auto fresh = [&] {
                return stopping_.load() || ticket_.load() != seen;
            };
            if (!spin_until(fresh)) {
                std::unique_lock<std::mutex> lock(mutex_);
                sleepers_.fetch_add(1);
                wake_.wait(lock, fresh);
                sleepers_.fetch_sub(1);
            }
            if (stopping_.load()) {
                return;
            }
            seen = ticket_.load();
            // A worker that does not take part only records the ticket; the loop may be over.
            const auto workers = static_cast<int>(seen & ((std::uint64_t{1} << kWorkerBits) - 1));
            if (index >= workers) {
                continue;
            }
            {
                ParallelScope scope;
                job_.load(std::memory_order_relaxed)->run();
            }
            if (remaining_.fetch_sub(1) == 1 && waiting_.load()) {
                std::lock_guard<std::mutex> lock(mutex_);
                done_.notify_one();
            }
        }
    }

    std::vector<std::thread> threads_;
    std::mutex submit_mutex_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::condition_variable done_;
    // Sequentially consistent atomics: a worker that is about to sleep and a caller that
    // publishes a job see each other (sleepers_ against ticket_), and so do the last worker and
    // a caller that is about to sleep (waiting_ against remaining_).
    std::atomic<Job*> job_{nullptr};
    std::atomic<std::uint64_t> ticket_{0}; ///< Generation, then kWorkerBits of worker count.
    std::atomic<int> remaining_{0};
    std::atomic<int> sleepers_{0};
    std::atomic<bool> waiting_{false};
    std::atomic<bool> stopping_{false};
};

Pool& pool() {
    static Pool instance(kMaxThreads - 1);
    return instance;
}

} // namespace

int num_threads() {
    return g_num_threads.load(std::memory_order_relaxed);
}

int max_threads() {
    return kMaxThreads;
}

void set_num_threads(int n) {
    if (n < 1 || n > kMaxThreads) {
        throw ValueError("set_num_threads: n must be between 1 and " + std::to_string(kMaxThreads) +
                         ", got " + std::to_string(n) + "; pass n from 1 to " +
                         std::to_string(kMaxThreads));
    }
    g_num_threads.store(n, std::memory_order_relaxed);
}

void parallel_for(std::int64_t n_blocks, BlockBody body) {
    if (n_blocks <= 0) {
        return;
    }
    int threads = num_threads();
    if (n_blocks == 1 || threads == 1 || t_in_parallel) {
        for (std::int64_t block = 0; block < n_blocks; ++block) {
            body(block);
        }
        return;
    }
    Job job;
    job.body = &body;
    job.n_blocks = n_blocks;
    job.workers = static_cast<int>(std::min<std::int64_t>(threads, n_blocks)) - 1;
    pool().run(job);
    if (job.error) {
        std::rethrow_exception(job.error);
    }
}

} // namespace pyst
