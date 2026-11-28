// SPDX-License-Identifier: MIT
/**
 * @file
 * The process-wide thread pool and deterministic parallel loops.
 */

#pragma once

#include <cstdint>
#include <memory>
#include <type_traits>

namespace pyst {

/**
 * Number of threads that take part in parallel loops (the calling thread included).
 *
 * The initial value is the number of performance cores, or PYSTAT_NUM_THREADS when set.
 */
int num_threads();

/**
 * Set the number of participating threads.
 *
 * @param n  Between 1 and the number of performance cores.
 * @throws ValueError when n is out of range.
 */
void set_num_threads(int n);

/** The number of performance cores, the largest allowed thread count. */
int max_threads();

/**
 * A reference to a callable that takes a block index. It does not own or copy the callable,
 * so making one costs no allocation; it is valid while the callable lives, which for an argument
 * of parallel_for is the whole loop.
 */
class BlockBody {
public:
    template <class F>
        requires(!std::is_same_v<std::remove_cvref_t<F>, BlockBody> &&
                 std::is_invocable_v<F&, std::int64_t>)
    BlockBody(F&& f) noexcept
        : object_(const_cast<void*>(static_cast<const void*>(std::addressof(f)))),
          call_([](void* object, std::int64_t block) {
              (*static_cast<std::remove_reference_t<F>*>(object))(block);
          }) {}

    void operator()(std::int64_t block) const { call_(object_, block); }

private:
    void* object_;
    void (*call_)(void*, std::int64_t);
};

/**
 * Run `body(block)` for every block in [0, n_blocks).
 *
 * Blocks are taken dynamically by the participating threads, so the assignment of blocks to
 * threads varies from run to run. Callers keep results deterministic by making each block's work
 * depend only on its index and by combining per-block results in index order afterwards.
 *
 * Runs serially when only one block exists, when one thread is configured, or when called from
 * inside another parallel loop. The first exception thrown by a block is rethrown here after all
 * running blocks have finished; blocks not yet started are skipped.
 */
void parallel_for(std::int64_t n_blocks, BlockBody body);

} // namespace pyst
