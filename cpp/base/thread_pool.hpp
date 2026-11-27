// SPDX-License-Identifier: MIT
/**
 * @file
 * The process-wide thread pool and deterministic parallel loops.
 */

#pragma once

#include <cstdint>
#include <functional>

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
void parallel_for(std::int64_t n_blocks, const std::function<void(std::int64_t)>& body);

} // namespace pyst
