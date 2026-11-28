// SPDX-License-Identifier: MIT
/**
 * @file
 * The axis driver shared by the transforms: rows along one axis, parallel blocks of rows, norm
 * factors (docs/design/fft.md section 1). Internal to cpp/fft.
 */

#pragma once

#include <algorithm>
#include <cstdint>

#include "array/iterate.hpp"
#include "array/ndarray.hpp"
#include "base/thread_pool.hpp"
#include "fft/fft.hpp"

namespace pyst::fft::detail {

inline bool is_single(DType d) {
    return d == DType::Float32 || d == DType::Complex64;
}

inline bool is_complex(DType d) {
    return d == DType::Complex64 || d == DType::Complex128;
}

/** x with `axis` moved last, as a C-contiguous array of dtype d whose last axis has length n:
 * truncated, or padded with zeros. */
NDArray rows_along(const NDArray& x, int axis, std::int64_t n, DType d);

/** rows_along(x, axis, n, d), or x itself when it already has that layout: for reading only. */
NDArray rows_view(const NDArray& x, int axis, std::int64_t n, DType d);

/** The full transform (fft, or ifft for `inverse`) of length n of the real rows of `rows`, by
 * the real plan and conjugate symmetry, scaled by `factor`: complex of the matching precision. */
NDArray real_to_complex(const NDArray& rows, std::int64_t n, bool inverse, double factor);

/** The inverse of rows_along's axis move (a contiguous copy unless `axis` is last). */
NDArray restore(const NDArray& rows, int axis);

/** The shape of x with `axis` moved last and its length set to n. */
Shape moved_shape(const NDArray& x, int axis, std::int64_t n);

/** The factor that a transform of length n in direction `inverse` multiplies by under `norm`. */
double norm_factor(Norm norm, std::int64_t n, bool inverse);

/** Run f(row index) for every one of `count` rows, in parallel blocks of rows. Rows are
 * transformed independently, so the blocks may follow the thread count: about four per thread,
 * of at most kBlockElements values. */
template <class F>
void each_row(std::int64_t count, std::int64_t n, F f) {
    if (count == 0 || n == 0) {
        return;
    }
    std::int64_t threads = num_threads();
    std::int64_t per = std::max<std::int64_t>(
        1, std::min((count + 4 * threads - 1) / (4 * threads), kBlockElements / n));
    std::int64_t blocks = (count + per - 1) / per;
    parallel_for(blocks, [&](std::int64_t b) {
        for (std::int64_t r = b * per; r < std::min(count, (b + 1) * per); ++r) {
            f(r);
        }
    });
}

/** The transform length along spec.axes[i]: spec.n[i], or the length of that axis of x. */
inline std::int64_t length_for(const AxesSpec& spec, std::size_t i, const NDArray& x) {
    std::int64_t n = spec.n[i];
    return n < 0 ? x.shape()[static_cast<std::size_t>(spec.axes[i])] : n;
}

} // namespace pyst::fft::detail
