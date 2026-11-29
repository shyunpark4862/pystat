// SPDX-License-Identifier: MIT
/**
 * @file
 * The inner product and norm of the Krylov methods: the iterative solvers of pystat.sparse and
 * the partial decompositions of pystat.linalg. Sums run over fixed blocks combined in order, so
 * the results do not depend on the thread count.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "base/thread_pool.hpp"
#include "linalg/element.hpp"

namespace pyst::linalg::detail {

/** Entries per block of a Krylov inner product. */
inline constexpr std::int64_t kDotBlock = std::int64_t{1} << 14;

/**
 * The sum over i of conj(x_i) y_i for n entries. Each block of kDotBlock entries accumulates in
 * eight interleaved partial sums combined as a balanced tree; the block sums are added in block
 * order. Blocks run in parallel from 16 blocks on.
 */
template <class T>
T dot(const T* x, const T* y, std::int64_t n) {
    std::int64_t blocks = (n + kDotBlock - 1) / kDotBlock;
    std::vector<T> part(u(std::max<std::int64_t>(blocks, 1)), T{});
    auto block = [&](std::int64_t b) {
        std::int64_t lo = b * kDotBlock, hi = std::min(n, lo + kDotBlock);
        T acc[8] = {};
        std::int64_t i = lo;
        for (; i + 8 <= hi; i += 8) {
            for (int l = 0; l < 8; ++l) {
                acc[l] += conj_of(x[i + l]) * y[i + l];
            }
        }
        for (; i < hi; ++i) {
            acc[0] += conj_of(x[i]) * y[i];
        }
        part[u(b)] =
            ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    };
    if (blocks >= 16) {
        parallel_for(blocks, block);
    } else {
        for (std::int64_t b = 0; b < blocks; ++b) {
            block(b);
        }
    }
    T s{};
    for (const T& v : part) {
        s += v;
    }
    return s;
}

/**
 * The Euclidean norm of n entries: the square root of dot(x, x), or, when that over- or
 * underflows, the largest magnitude times the norm of x divided by it. nan propagates.
 */
template <class T>
Real<T> norm2(const T* x, std::int64_t n) {
    using R = Real<T>;
    R direct = std::sqrt(std::real(dot(x, x, n)));
    if (std::isfinite(direct) &&
        direct > std::sqrt(std::numeric_limits<R>::min()) / std::numeric_limits<R>::epsilon()) {
        return direct;
    }
    R scale = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        auto m = static_cast<R>(std::abs(x[i]));
        if (std::isnan(m)) {
            return m;
        }
        scale = std::max(scale, m);
    }
    if (scale == 0 || !std::isfinite(scale)) {
        return scale;
    }
    std::vector<T> y(u(n));
    for (std::int64_t i = 0; i < n; ++i) {
        y[u(i)] = x[i] / scale;
    }
    return scale * std::sqrt(std::real(dot(y.data(), y.data(), n)));
}

} // namespace pyst::linalg::detail
