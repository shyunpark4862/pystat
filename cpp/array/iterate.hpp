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

/** Elements per parallel block. Blocks depend on the data size only, never on thread counts. */
inline constexpr std::int64_t kBlockElements = std::int64_t{1} << 16;

/** Below this many elements a loop runs on the calling thread alone. */
inline constexpr std::int64_t kSerialElements = std::int64_t{1} << 15;

/** Geometry of a loop over N operands after merging dimensions that are contiguous together. */
template <int N>
struct LoopGeometry {
    Shape shape;
    std::array<Shape, N> strides;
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
        bool merge = !g.shape.empty();
        for (int k = 0; merge && k < N; ++k) {
            merge = g.strides[static_cast<std::size_t>(k)].back() ==
                    strides[static_cast<std::size_t>(k)][d] * shape[d];
        }
        if (merge) {
            g.shape.back() *= shape[d];
            for (int k = 0; k < N; ++k) {
                g.strides[static_cast<std::size_t>(k)].back() =
                    strides[static_cast<std::size_t>(k)][d];
            }
        } else {
            g.shape.push_back(shape[d]);
            for (int k = 0; k < N; ++k) {
                g.strides[static_cast<std::size_t>(k)].push_back(
                    strides[static_cast<std::size_t>(k)][d]);
            }
        }
    }
    if (g.shape.empty()) {
        g.shape.push_back(1);
        for (int k = 0; k < N; ++k) {
            g.strides[static_cast<std::size_t>(k)].push_back(0);
        }
    }
    return g;
}

/**
 * Call `inner(block, pointers, steps, n)` over runs of the innermost dimension, covering every
 * element once. `block` is the index of the deterministic block the run belongs to; per-block
 * results (sums, warning counts) indexed by it can be combined in order afterwards.
 *
 * @return The number of blocks used.
 */
template <int N, class Inner>
std::int64_t strided_loop(const Shape& shape, const std::array<char*, N>& base,
                          const std::array<Shape, N>& strides, Inner&& inner) {
    LoopGeometry<N> g = coalesce<N>(shape, strides);
    const std::size_t nd = g.shape.size();
    const std::int64_t n = g.shape.back();
    std::int64_t rows = 1;
    for (std::size_t d = 0; d + 1 < nd; ++d) {
        rows *= g.shape[d];
    }
    if (rows == 0 || n == 0) {
        return 0;
    }
    const std::int64_t total = rows * n;
    std::array<std::int64_t, N> steps{};
    for (int k = 0; k < N; ++k) {
        steps[static_cast<std::size_t>(k)] = g.strides[static_cast<std::size_t>(k)].back();
    }
    if (total >= kSerialElements && n >= kBlockElements) {
        // Long rows: each row is split into segments of kBlockElements, one block per segment,
        // so that a one-dimensional loop also runs in parallel.
        const std::int64_t segments = (n + kBlockElements - 1) / kBlockElements;
        parallel_for(rows * segments, [&](std::int64_t block) {
            std::int64_t row = block / segments;
            std::int64_t start = (block % segments) * kBlockElements;
            std::array<char*, N> p;
            for (int k = 0; k < N; ++k) {
                char* q = base[static_cast<std::size_t>(k)];
                std::int64_t rest = row;
                for (std::size_t d = nd - 1; d-- > 0;) {
                    q += (rest % g.shape[d]) * g.strides[static_cast<std::size_t>(k)][d];
                    rest /= g.shape[d];
                }
                p[static_cast<std::size_t>(k)] = q + start * steps[static_cast<std::size_t>(k)];
            }
            inner(block, p, steps, std::min(kBlockElements, n - start));
        });
        return rows * segments;
    }
    const std::int64_t rows_per_block =
        total < kSerialElements ? rows : std::max<std::int64_t>(1, kBlockElements / n);
    const std::int64_t n_blocks = (rows + rows_per_block - 1) / rows_per_block;
    parallel_for(n_blocks, [&](std::int64_t block) {
        std::int64_t first = block * rows_per_block;
        std::int64_t last = std::min(rows, first + rows_per_block);
        // Multi-index of row `first` over the outer dimensions.
        Shape index(nd > 1 ? nd - 1 : 0, 0);
        std::int64_t rest = first;
        for (std::size_t d = nd - 1; d-- > 0;) {
            index[d] = rest % g.shape[d];
            rest /= g.shape[d];
        }
        for (std::int64_t row = first; row < last; ++row) {
            std::array<char*, N> p;
            for (int k = 0; k < N; ++k) {
                char* q = base[static_cast<std::size_t>(k)];
                for (std::size_t d = 0; d + 1 < nd; ++d) {
                    q += index[d] * g.strides[static_cast<std::size_t>(k)][d];
                }
                p[static_cast<std::size_t>(k)] = q;
            }
            inner(block, p, steps, n);
            for (std::size_t d = nd - 1; d-- > 0;) {
                if (++index[d] < g.shape[d]) {
                    break;
                }
                index[d] = 0;
            }
        }
    });
    return n_blocks;
}

/** Number of blocks strided_loop will use for `shape` (to size per-block result arrays). */
inline std::int64_t loop_blocks_upper_bound(const Shape& shape) {
    std::int64_t total = 1;
    for (std::int64_t e : shape) {
        total *= e;
    }
    // Every block except the last holds at least half of kBlockElements elements.
    return 2 * total / kBlockElements + 2;
}

} // namespace pyst
