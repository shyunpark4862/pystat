// SPDX-License-Identifier: MIT
/**
 * @file
 * Strided iteration over several operands of the same shape, in deterministic blocks.
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

#include "array/ndarray.hpp"
#include "base/thread_pool.hpp"

namespace pyst {

/**
 * Work of one block, in units of the cheapest element operation (an addition). A loop whose
 * elements cost `cost` units each gets blocks of kBlockWork / cost elements.
 */
inline constexpr std::int64_t kBlockWork = kBlockElements;

/**
 * Below this much work strided_loop runs its blocks on the calling thread: waking the pool costs
 * about 10 microseconds on the target machine, the time of some 50 000 additions in cache. The
 * threshold depends on the work only, not on the rank or the row length.
 */
inline constexpr std::int64_t kSerialWork = std::int64_t{1} << 17;

/** The fewest elements of a block, however expensive the elements are. */
inline constexpr std::int64_t kMinBlockElements = std::int64_t{1} << 10;

/**
 * Below this much work strided_loop runs its blocks on the calling thread. Handing blocks to the
 * pool and waiting for them adds about a microsecond on the target machine (one extra block of a
 * single element after 2^16 additions), the time of some 8 000 additions in cache; a loop of
 * 2^15 units split as plan_blocks splits it gains more than that.
 */
inline constexpr std::int64_t kLoopSerialWork = std::int64_t{1} << 15;

/**
 * A loop with a stated cost and less work than kSplitBlocks full blocks is cut into kSplitBlocks
 * blocks of at least kMinSplitElements elements, so that loops of 10^4 to 10^5 elements, which
 * fit in the caches of a few cores, use more than one or two of them.
 */
inline constexpr std::int64_t kSplitBlocks = 8;
inline constexpr std::int64_t kMinSplitElements = std::int64_t{1} << 13;

/** Elements per block of a loop whose elements cost `cost` units each. */
constexpr std::int64_t block_elements(std::int64_t cost) {
    return std::clamp(kBlockWork / std::max<std::int64_t>(cost, 1), kMinBlockElements,
                      kBlockElements);
}

/** Geometry of a loop over N operands after merging dimensions that are contiguous together. */
template <int N>
struct LoopGeometry {
    int nd = 0;
    // Only the first nd entries are set and read; leaving the rest unset saves clearing some
    // kilobytes on every call.
    std::array<std::int64_t, kMaxDims> shape;
    std::array<std::array<std::int64_t, kMaxDims>, N> strides;
};

/**
 * Merge adjacent dimensions that every operand traverses as one, and drop extents of 1. The
 * innermost dimension of the result is the longest run the inner loop sees.
 */
template <int N>
LoopGeometry<N> coalesce(const Shape& shape, const std::array<Shape, N>& strides) {
    LoopGeometry<N> g;
    for (std::size_t d = 0; d < shape.size(); ++d) {
        if (shape[d] == 1) {
            continue;
        }
        const auto last = static_cast<std::size_t>(g.nd - 1);
        bool merge = g.nd > 0;
        for (std::size_t k = 0; merge && k < N; ++k) {
            merge = g.strides[k][last] == strides[k][d] * shape[d];
        }
        if (merge) {
            g.shape[last] *= shape[d];
            for (std::size_t k = 0; k < N; ++k) {
                g.strides[k][last] = strides[k][d];
            }
        } else {
            const auto next = static_cast<std::size_t>(g.nd++);
            g.shape[next] = shape[d];
            for (std::size_t k = 0; k < N; ++k) {
                g.strides[k][next] = strides[k][d];
            }
        }
    }
    if (g.nd == 0) {
        g.nd = 1;
        g.shape[0] = 1;
        for (std::size_t k = 0; k < N; ++k) {
            g.strides[k][0] = 0;
        }
    }
    return g;
}

/** How the blocks of a loop divide its rows (the runs of its innermost dimension). */
struct BlockPlan {
    std::int64_t rows_per_block; ///< Whole rows per block, when rows are short.
    std::int64_t segments;       ///< Blocks per row, when rows are long (then rows_per_block is 1).
    std::int64_t per_block;      ///< Elements per block (the segment length of long rows).
    std::int64_t n_blocks;
};

/**
 * Blocks for `rows` rows of `n` elements costing `cost` units each. Rows shorter than a block are
 * grouped whole; longer rows are cut into segments of one block each, so a one-dimensional loop
 * runs in parallel too. A stated cost cuts a loop of a few blocks finer (kSplitBlocks). The plan
 * depends on the data and the cost only.
 */
constexpr BlockPlan plan_blocks(std::int64_t rows, std::int64_t n, std::int64_t cost) {
    std::int64_t per_block = block_elements(cost);
    if (cost > 0) {
        per_block = std::min(
            per_block, std::max(kMinSplitElements, (rows * n + kSplitBlocks - 1) / kSplitBlocks));
    }
    if (n >= per_block) {
        const std::int64_t segments = (n + per_block - 1) / per_block;
        return {1, segments, per_block, rows * segments};
    }
    const std::int64_t rows_per_block = std::max<std::int64_t>(1, per_block / n);
    return {rows_per_block, 1, per_block, (rows + rows_per_block - 1) / rows_per_block};
}

/** True when strided_loop runs the blocks of `plan` (for `rows` by `n` elements) in order on the
 * calling thread. */
constexpr bool runs_serially(const BlockPlan& plan, std::int64_t rows, std::int64_t n,
                             std::int64_t cost) {
    return plan.n_blocks == 1 || (cost > 0 && rows * n * cost < kLoopSerialWork);
}

/** Kinds of inner runs an operand can present to a typed loop. */
enum class Layout : std::uint8_t {
    Contiguous, ///< Unit stride: a typed pointer walks it.
    Scalar,     ///< Stride 0: one element repeated (broadcast).
    Strided,    ///< Anything else: elements are read through byte steps.
};

/**
 * The layout of a run that advances `step` bytes per element of `itemsize` bytes. Every array is
 * item-aligned (NDArray::view_of), so a unit stride is all a typed pointer needs.
 */
inline Layout classify(std::int64_t step, std::int64_t itemsize) {
    if (step == 0) {
        return Layout::Scalar;
    }
    return step == itemsize ? Layout::Contiguous : Layout::Strided;
}

/**
 * Call `inner(block, pointers, steps, n)` over runs of the innermost dimension, covering every
 * element once. `block` is the index of the deterministic block the run belongs to; per-block
 * results (sums, warning counts) indexed by it can be combined in order afterwards.
 *
 * @param cost  Work per element in units of one addition: it sets the block size (block_elements)
 *              and, with kLoopSerialWork, whether the blocks run in parallel. The default 0 stands
 *              for a cost not stated: blocks of kBlockElements, parallel whenever there are two.
 * @return The number of blocks used.
 */
template <int N, class Inner>
std::int64_t strided_loop(const Shape& shape, const std::array<char*, N>& base,
                          const std::array<Shape, N>& strides, Inner&& inner,
                          std::int64_t cost = 0) {
    const LoopGeometry<N> g = coalesce<N>(shape, strides);
    const auto nd = static_cast<std::size_t>(g.nd);
    const std::int64_t n = g.shape[nd - 1];
    std::int64_t rows = 1;
    for (std::size_t d = 0; d + 1 < nd; ++d) {
        rows *= g.shape[d];
    }
    if (rows == 0 || n == 0) {
        return 0;
    }
    std::array<std::int64_t, N> steps{};
    for (std::size_t k = 0; k < N; ++k) {
        steps[k] = g.strides[k][nd - 1];
    }
    const BlockPlan plan = plan_blocks(rows, n, cost);
    auto pointers = [&](const std::array<std::int64_t, kMaxDims>& index, std::int64_t start) {
        std::array<char*, N> p;
        for (std::size_t k = 0; k < N; ++k) {
            char* q = base[k] + start * steps[k];
            for (std::size_t d = 0; d + 1 < nd; ++d) {
                q += index[d] * g.strides[k][d];
            }
            p[k] = q;
        }
        return p;
    };
    auto run_block = [&](std::int64_t block) {
        const std::int64_t first = block / plan.segments * plan.rows_per_block;
        const std::int64_t last = std::min(rows, first + plan.rows_per_block);
        const std::int64_t start = block % plan.segments * plan.per_block;
        const std::int64_t length = plan.segments == 1 ? n : std::min(plan.per_block, n - start);
        // Multi-index of row `first` over the outer dimensions (the first nd - 1 entries).
        std::array<std::int64_t, kMaxDims> index;
        std::int64_t rest = first;
        for (std::size_t d = nd - 1; d-- > 0;) {
            index[d] = rest % g.shape[d];
            rest /= g.shape[d];
        }
        for (std::int64_t row = first; row < last; ++row) {
            inner(block, pointers(index, start), steps, length);
            for (std::size_t d = nd - 1; d-- > 0;) {
                if (++index[d] < g.shape[d]) {
                    break;
                }
                index[d] = 0;
            }
        }
    };
    if (runs_serially(plan, rows, n, cost)) {
        // The same blocks, in order on this thread: per-block results do not change.
        for (std::int64_t block = 0; block < plan.n_blocks; ++block) {
            run_block(block);
        }
    } else {
        parallel_for(plan.n_blocks, run_block);
    }
    return plan.n_blocks;
}

/**
 * Rows and columns of the tiles of tiled_loop: eight rows read a whole line of a transposed
 * float64 operand, and 256 columns keep the runs of the others long.
 */
inline constexpr std::int64_t kTileRows = 8;
inline constexpr std::int64_t kTileCols = 256;

/**
 * strided_loop, except that a two-dimensional loop in which some operand runs across its rows (a
 * transposed operand: its step along the outer dimension is nonzero and shorter than along the
 * inner one, which exceeds 16 bytes) is walked in tiles of kTileRows by kTileCols, so that the
 * lines of that operand read for one row of a tile serve its next rows too. The edges left over
 * are walked as strided_loop would. `inner` is called as by strided_loop, without a block index.
 */
template <int N, class Inner>
void tiled_loop(const Shape& shape, const std::array<char*, N>& base,
                const std::array<Shape, N>& strides, Inner&& inner, std::int64_t cost = 0) {
    const LoopGeometry<N> g = coalesce<N>(shape, strides);
    bool across = false;
    if (g.nd == 2 && g.shape[0] >= 2 * kTileRows && g.shape[1] >= 2 * kTileCols) {
        for (std::size_t k = 0; k < N; ++k) {
            const std::int64_t outer = g.strides[k][0] < 0 ? -g.strides[k][0] : g.strides[k][0];
            const std::int64_t run = g.strides[k][1] < 0 ? -g.strides[k][1] : g.strides[k][1];
            across = across || (outer != 0 && outer < run && run > 16);
        }
    }
    auto call = [&](std::int64_t, const std::array<char*, N>& p,
                    const std::array<std::int64_t, N>& s, std::int64_t n) {
        inner(p, s, n);
    };
    if (!across) {
        strided_loop<N>(shape, base, strides, call, cost);
        return;
    }
    const std::int64_t rows = g.shape[0], cols = g.shape[1];
    const std::int64_t whole_rows = rows - rows % kTileRows, whole_cols = cols - cols % kTileCols;
    std::array<Shape, N> tile_strides, edge_strides;
    std::array<char*, N> right, bottom;
    for (std::size_t k = 0; k < N; ++k) {
        const std::int64_t s0 = g.strides[k][0], s1 = g.strides[k][1];
        tile_strides[k] = Shape{kTileRows * s0, kTileCols * s1, s0, s1};
        edge_strides[k] = Shape{s0, s1};
        right[k] = base[k] + whole_cols * s1;
        bottom[k] = base[k] + whole_rows * s0;
    }
    strided_loop<N>(Shape{whole_rows / kTileRows, whole_cols / kTileCols, kTileRows, kTileCols},
                    base, tile_strides, call, cost);
    if (whole_cols < cols) {
        strided_loop<N>(Shape{whole_rows, cols - whole_cols}, right, edge_strides, call, cost);
    }
    if (whole_rows < rows) {
        strided_loop<N>(Shape{rows - whole_rows, cols}, bottom, edge_strides, call, cost);
    }
}

/**
 * Run `body(row)` for each of `rows` rows of `cols` elements, in parallel blocks of whole rows of
 * about kSerialElements elements; the blocks depend on the sizes only.
 */
template <class Body>
void for_rows(std::int64_t rows, std::int64_t cols, Body&& body) {
    const std::int64_t per =
        std::max<std::int64_t>(1, kSerialElements / std::max<std::int64_t>(1, cols));
    parallel_blocks(
        rows, per,
        [&](std::int64_t, std::int64_t begin, std::int64_t end) {
            for (std::int64_t row = begin; row < end; ++row) {
                body(row);
            }
        },
        0);
}

/**
 * Number of blocks strided_loop uses at most for `shape` and `cost` (to size per-block result
 * arrays).
 */
inline std::int64_t loop_blocks_upper_bound(const Shape& shape, std::int64_t cost = 0) {
    std::int64_t total = 1;
    for (std::int64_t e : shape) {
        total *= e;
    }
    // Every block except the last of each row holds at least half of the elements plan_blocks
    // gives a block, which depend on the total only.
    if (total == 0) {
        return 2;
    }
    return 2 * total / plan_blocks(1, total, cost).per_block + 2;
}

} // namespace pyst
