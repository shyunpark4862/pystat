// SPDX-License-Identifier: MIT
/**
 * @file
 * The process-wide thread pool and deterministic parallel loops.
 */

#pragma once

#include <algorithm>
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

/** Elements per block of the cheapest loops. Blocks depend on the data, never on threads. */
inline constexpr std::int64_t kBlockElements = std::int64_t{1} << 16;

/**
 * Elements below which a loop of cheap elements runs on the calling thread: waking the pool costs
 * about 10 microseconds, the time of some 10^4 to 10^5 such elements.
 */
inline constexpr std::int64_t kSerialElements = std::int64_t{1} << 15;

/**
 * Run `f(b, begin, end)` for the consecutive blocks b of `per` indices that cover [0, count): in
 * order on the calling thread when count is below `serial`, through parallel_for otherwise. The
 * blocks depend on count and per only.
 */
template <class F>
void parallel_blocks(std::int64_t count, std::int64_t per, F&& f,
                     std::int64_t serial = kSerialElements) {
    if (count <= 0) {
        return;
    }
    const std::int64_t blocks = (count + per - 1) / per;
    auto run = [&](std::int64_t b) {
        const std::int64_t begin = b * per;
        f(b, begin, std::min(count, begin + per));
    };
    if (count < serial) {
        for (std::int64_t b = 0; b < blocks; ++b) {
            run(b);
        }
        return;
    }
    parallel_for(blocks, run);
}

/**
 * Run `f(i)` for each of `count` independent lines whose work adds up to about `work` units
 * (one per line comes on top): on the calling thread below `serial` units in all, otherwise in
 * parallel blocks of consecutive lines of about `block` units. Every line is computed by the same
 * code either way, so results do not depend on the split.
 */
template <class F>
void parallel_lines(std::int64_t count, std::int64_t work, F&& f,
                    std::int64_t serial = kSerialElements, std::int64_t block = kBlockElements) {
    if (count == 0) {
        return;
    }
    const std::int64_t total = work + count;
    if (total < serial) {
        for (std::int64_t i = 0; i < count; ++i) {
            f(i);
        }
        return;
    }
    const std::int64_t per = std::max<std::int64_t>(1, block * count / total);
    parallel_for((count + per - 1) / per, [&](std::int64_t b) {
        const std::int64_t last = std::min(count, (b + 1) * per);
        for (std::int64_t i = b * per; i < last; ++i) {
            f(i);
        }
    });
}

/**
 * A block count that keeps every participating thread busy: `per_thread` blocks for each, so that
 * blocks handed out dynamically even out their unequal costs.
 *
 * Only independent work may size its blocks by it (conventions section 8): each block writes its
 * own results, or results that combine exactly (integer counts, bit masks), so the split changes
 * the speed and never a result. Work whose blocks give floating-point results that are combined
 * sizes its blocks by the data alone.
 */
inline std::int64_t independent_blocks(std::int64_t per_thread) {
    return per_thread * num_threads();
}

} // namespace pyst
