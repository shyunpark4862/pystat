// SPDX-License-Identifier: MIT
/**
 * @file
 * The axis driver and the complex, real and trigonometric transforms on arrays
 * (docs/design/fft.md sections 1 and 3 to 5).
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <numeric>
#include <string>
#include <vector>

#include "array/cast.hpp"
#include "array/iterate.hpp"
#include "base/error.hpp"
#include "base/thread_pool.hpp"
#include "fft/common.hpp"
#include "fft/fft.hpp"
#include "fft/plan.hpp"

namespace pyst::fft {

namespace detail {

/** x with `axis` moved last, as a C-contiguous array of dtype d whose last axis has length n:
 * truncated, or padded with zeros. */
NDArray rows_along(const NDArray& x, int axis, std::int64_t n, DType d) {
    int nd = x.ndim();
    std::vector<int> order;
    for (int i = 0; i < nd; ++i) {
        if (i != axis) {
            order.push_back(i);
        }
    }
    order.push_back(axis);
    NDArray moved = x.transposed(order);
    Shape shape = moved.shape();
    std::int64_t have = shape.back();
    Shape target = shape;
    target.back() = n;
    WarningFlags ignored;
    if (have == n) {
        NDArray out = NDArray::allocate(d, target);
        cast_into(moved, out, ignored);
        return out;
    }
    NDArray out = NDArray::allocate(d, target, true);
    std::int64_t keep = std::min(have, n);
    Shape part = shape;
    part.back() = keep;
    NDArray src = moved.with_geometry(moved.offset(), part, moved.strides());
    NDArray dst = out.with_geometry(out.offset(), part, out.strides());
    cast_into(src, dst, ignored);
    return out;
}

/** The inverse of rows_along's axis move (a contiguous copy). */
NDArray restore(const NDArray& rows, int axis) {
    int nd = rows.ndim();
    if (axis == nd - 1) {
        return rows;
    }
    std::vector<int> back(static_cast<std::size_t>(nd));
    // rows has the other axes in order, then `axis`.
    for (int i = 0, k = 0; i < nd; ++i) {
        if (i == axis) {
            back[static_cast<std::size_t>(i)] = nd - 1;
        } else {
            back[static_cast<std::size_t>(i)] = k++;
        }
    }
    return rows.transposed(back).copy();
}

/** The factor that a transform of length n in direction `inverse` multiplies by under `norm`. */
double norm_factor(Norm norm, std::int64_t n, bool inverse) {
    if (n == 0) {
        return 1.0;
    }
    switch (norm) {
    case Norm::Ortho:
        return 1.0 / std::sqrt(static_cast<double>(n));
    case Norm::Forward:
        return inverse ? 1.0 : 1.0 / static_cast<double>(n);
    default:
        return inverse ? 1.0 / static_cast<double>(n) : 1.0;
    }
}

NDArray rows_view(const NDArray& x, int axis, std::int64_t n, DType d) {
    if (axis == x.ndim() - 1 && x.dtype() == d && x.c_contiguous() && x.shape().back() == n) {
        return x;
    }
    return rows_along(x, axis, n, d);
}

Shape moved_shape(const NDArray& x, int axis, std::int64_t n) {
    Shape shape;
    for (int i = 0; i < x.ndim(); ++i) {
        if (i != axis) {
            shape.push_back(x.shape()[static_cast<std::size_t>(i)]);
        }
    }
    shape.push_back(n);
    return shape;
}

} // namespace detail

namespace {

using namespace detail;

/** Transform the rows of `src` (contiguous (..., n), complex of precision T) into `dst`, which
 * may be the same array, scaled by `factor`. */
template <class T>
void complex_rows(const NDArray& src, const NDArray& dst, std::int64_t n, bool inverse,
                  double factor) {
    using C = std::complex<T>;
    auto p = plan<T>(n);
    auto f = static_cast<T>(factor);
    const C* in = reinterpret_cast<const C*>(src.data());
    C* out = reinterpret_cast<C*>(dst.data());
    each_row(n == 0 ? 0 : dst.size() / n, n, [&](std::int64_t r) {
        thread_local std::vector<C> work;
        if (static_cast<std::int64_t>(work.size()) < p->work_size()) {
            work.resize(static_cast<std::size_t>(p->work_size()));
        }
        C* row = out + r * n;
        p->execute(in + r * n, row, inverse, work.data());
        if (f != T(1)) {
            for (std::int64_t i = 0; i < n; ++i) {
                row[i] *= f;
            }
        }
    });
}

} // namespace

Norm parse_norm(const std::string& name, const char* function) {
    if (name == "backward") {
        return Norm::Backward;
    }
    if (name == "ortho") {
        return Norm::Ortho;
    }
    if (name == "forward") {
        return Norm::Forward;
    }
    throw ValueError(std::string(function) +
                     ": norm must be \"backward\", \"ortho\" or \"forward\"");
}

NDArray fft(const NDArray& x_in, const AxesSpec& spec, Norm norm, bool inverse) {
    DType out = is_single(x_in.dtype()) ? DType::Complex64 : DType::Complex128;
    NDArray x = x_in;
    for (std::size_t i = 0; i < spec.axes.size(); ++i) {
        int axis = spec.axes[i];
        std::int64_t n = length_for(spec, i, x);
        double factor = norm_factor(norm, n, inverse);
        if (!is_complex(x.dtype())) {
            // Real input takes the real plan along the first axis.
            DType real = out == DType::Complex64 ? DType::Float32 : DType::Float64;
            x = restore(real_to_complex(rows_view(x, axis, n, real), n, inverse, factor), axis);
            continue;
        }
        // The input is read in place when it already has the row layout; otherwise its copy is
        // transformed in place.
        NDArray src = rows_view(x, axis, n, out);
        NDArray dst = src.data() == x.data() ? NDArray::allocate(out, src.shape()) : src;
        if (out == DType::Complex64) {
            complex_rows<float>(src, dst, n, inverse, factor);
        } else {
            complex_rows<double>(src, dst, n, inverse, factor);
        }
        x = restore(dst, axis);
    }
    if (spec.axes.empty()) {
        WarningFlags ignored;
        return cast(x, out, ignored);
    }
    return x;
}

NDArray frequencies(std::int64_t n, double spacing, DType d, bool real) {
    std::int64_t count = real ? n / 2 + 1 : n;
    NDArray out = NDArray::allocate(d, {count});
    double scale = static_cast<double>(n) * spacing;
    std::int64_t positive = (n - 1) / 2 + 1; // 0 .. ceil(n/2) - 1, then -floor(n/2) .. -1
    for (std::int64_t k = 0; k < count; ++k) {
        std::int64_t j = real || k < positive ? k : k - n;
        double v = static_cast<double>(j) / scale;
        if (d == DType::Float32) {
            reinterpret_cast<float*>(out.data())[k] = static_cast<float>(v);
        } else {
            reinterpret_cast<double*>(out.data())[k] = v;
        }
    }
    return out;
}

NDArray shift(const NDArray& x, const std::vector<int>& axes, bool inverse) {
    NDArray out = NDArray::allocate(x.dtype(), x.shape());
    // Each axis splits into two blocks: out[s:] = x[:n-s] and out[:s] = x[n-s:], with s = n/2 for
    // fftshift and n - n/2 for ifftshift; every combination of blocks is one strided copy.
    std::size_t k = axes.size();
    WarningFlags ignored;
    for (std::uint64_t mask = 0; mask < (std::uint64_t{1} << k); ++mask) {
        std::int64_t src_offset = x.offset();
        std::int64_t dst_offset = out.offset();
        Shape shape = x.shape();
        bool empty = false;
        for (std::size_t i = 0; i < k; ++i) {
            auto a = static_cast<std::size_t>(axes[i]);
            std::int64_t n = x.shape()[a];
            std::int64_t s = inverse ? n - n / 2 : n / 2;
            bool second = (mask >> i) & 1U;
            std::int64_t from = second ? n - s : 0;
            std::int64_t to = second ? 0 : s;
            shape[a] = second ? s : n - s;
            empty = empty || shape[a] == 0;
            src_offset += from * x.strides()[a];
            dst_offset += to * out.strides()[a];
        }
        if (empty) {
            continue;
        }
        NDArray src = x.with_geometry(src_offset, shape, x.strides());
        NDArray dst = out.with_geometry(dst_offset, shape, out.strides());
        cast_into(src, dst, ignored);
    }
    return out;
}

std::int64_t next_fast_len(std::int64_t n, bool real) {
    if (n <= 1) {
        return 1;
    }
    for (std::int64_t m = n;; ++m) {
        std::int64_t r = m;
        for (std::int64_t p : {2, 3, 5, 7}) {
            while (r % p == 0) {
                r /= p;
            }
        }
        if (r == 1 && (!real || m % 2 == 0)) {
            return m;
        }
    }
}

} // namespace pyst::fft
