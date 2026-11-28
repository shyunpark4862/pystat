// SPDX-License-Identifier: MIT
/**
 * @file
 * The axis driver and the complex, real and trigonometric transforms on arrays
 * (docs/design/fft.md sections 1 and 3 to 5).
 */

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <limits>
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

NDArray last_rows(const NDArray& x, std::int64_t n, DType d) {
    Shape shape = x.shape();
    std::int64_t have = shape.back();
    if (have == n && x.dtype() == d && x.c_contiguous()) {
        return x;
    }
    Shape target = shape;
    target.back() = n;
    WarningFlags ignored;
    if (have == n) {
        NDArray out = NDArray::allocate(d, target);
        cast_into(x, out, ignored);
        return out;
    }
    NDArray out = NDArray::allocate(d, target, true);
    Shape part = shape;
    part.back() = std::min(have, n);
    NDArray src = x.with_geometry(x.offset(), part, x.strides());
    NDArray dst = out.with_geometry(out.offset(), part, out.strides());
    cast_into(src, dst, ignored);
    return out;
}

NDArray contiguous_as(const NDArray& x, DType d) {
    if (x.dtype() == d && x.c_contiguous()) {
        return x;
    }
    NDArray out = NDArray::allocate(d, x.shape());
    WarningFlags ignored;
    cast_into(x, out, ignored);
    return out;
}

Shape with_length(const NDArray& x, int axis, std::int64_t n) {
    Shape shape = x.shape();
    shape[static_cast<std::size_t>(axis)] = n;
    return shape;
}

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
        C* row = out + r * n;
        p->execute(in + r * n, row, inverse, scratch<C, 0>(p->work_size()));
        if (f != T(1)) {
            for (std::int64_t i = 0; i < n; ++i) {
                row[i] *= f;
            }
        }
    });
}

/** Transform `src` (C-contiguous, complex of precision T) along an axis other than the last
 * into `dst` (C-contiguous, that axis of length n), scaled by `factor`: blocks of neighbouring
 * lines are interleaved into a buffer and transformed together. */
template <class T>
void complex_lines(const NDArray& src, int axis, const NDArray& dst, std::int64_t n, bool inverse,
                   double factor) {
    using C = std::complex<T>;
    Lines g = lines_of(src.shape(), axis);
    std::int64_t have = g.length;
    auto p = plan<T>(n);
    auto f = static_cast<T>(factor);
    const C* in = reinterpret_cast<const C*>(src.data());
    C* out = reinterpret_cast<C*>(dst.data());
    std::int64_t width = line_width(g, n, sizeof(C));
    each_line_block(g, width, n, [&](const LineBlock& b) {
        std::int64_t w = b.width;
        if (have >= n && g.inner > 1) {
            // The first and last stages read and write the arrays directly.
            C* to = out + b.start(g, n);
            p->execute_strided(in + b.start(g, have), g.inner, to, g.inner, w, inverse,
                               scratch<C, 0>(p->strided_work_size() * width));
            if (f != T(1)) {
                for (std::int64_t k = 0; k < n; ++k) {
                    for (std::int64_t l = k * g.inner; l < k * g.inner + w; ++l) {
                        to[l] *= f;
                    }
                }
            }
            return;
        }
        C* x = scratch<C, 1>(n * width);
        C* y = scratch<C, 2>(n * width);
        gather(in, g, have, b, n, x);
        p->execute(x, y, inverse, scratch<C, 0>(p->work_size() * width), w);
        scatter_scaled(y, out, g, n, b, f);
    });
}

} // namespace

namespace detail {

NDArray complex_axes(const NDArray& x_in, const AxesSpec& spec, Norm norm, bool inverse,
                     bool owned) {
    DType out = is_single(x_in.dtype()) ? DType::Complex64 : DType::Complex128;
    NDArray x = x_in;
    for (std::size_t i = 0; i < spec.axes.size(); ++i) {
        int axis = spec.axes[i];
        std::int64_t n = length_for(spec, i, x);
        double factor = norm_factor(norm, n, inverse);
        if (!is_complex(x.dtype())) {
            // Real input takes the real plan along the first axis.
            DType real = out == DType::Complex64 ? DType::Float32 : DType::Float64;
            x = real_to_complex(x, axis, n, inverse, factor, real);
            owned = true;
            continue;
        }
        // A temporary of this call, or a copy made here, is transformed in place when the
        // length stays; the caller's array is only read.
        NDArray src = axis == x.ndim() - 1 ? last_rows(x, n, out) : contiguous_as(x, out);
        bool in_place =
            (owned || src.data() != x.data()) && src.shape()[static_cast<std::size_t>(axis)] == n;
        NDArray dst = in_place ? src : NDArray::allocate(out, with_length(x, axis, n));
        if (axis != x.ndim() - 1) {
            if (out == DType::Complex64) {
                complex_lines<float>(src, axis, dst, n, inverse, factor);
            } else {
                complex_lines<double>(src, axis, dst, n, inverse, factor);
            }
        } else if (out == DType::Complex64) {
            complex_rows<float>(src, dst, n, inverse, factor);
        } else {
            complex_rows<double>(src, dst, n, inverse, factor);
        }
        x = dst;
        owned = true;
    }
    if (spec.axes.empty()) {
        WarningFlags ignored;
        return cast(x, out, ignored);
    }
    return x;
}

} // namespace detail

NDArray fft(const NDArray& x, const AxesSpec& spec, Norm norm, bool inverse) {
    return complex_axes(x, spec, norm, inverse, false);
}

namespace {

/** The sign of j - (c + h)(p + e), exact: every product is split by a fused multiply-add into
 * two doubles and the seven terms are summed as a nonoverlapping expansion (Shewchuk, Adaptive
 * Precision Floating-Point Arithmetic, 1997, Grow-Expansion). */
int residual_sign(double j, double c, double h, double p, double e) {
    double terms[7];
    double cp = c * p;
    double ce = c * e;
    terms[0] = j;
    terms[1] = -cp;
    terms[2] = -std::fma(c, p, -cp);
    terms[3] = -ce;
    terms[4] = -std::fma(c, e, -ce);
    terms[5] = -h * p; // h is zero or a power of two: exact
    terms[6] = -h * e;
    double expansion[7];
    int size = 0;
    for (double t : terms) {
        double q = t;
        int kept = 0;
        for (int i = 0; i < size; ++i) {
            double sum = q + expansion[i];
            double v = sum - q;
            double err = (q - (sum - v)) + (expansion[i] - v);
            q = sum;
            if (err != 0) {
                expansion[kept++] = err;
            }
        }
        if (q != 0) {
            expansion[kept++] = q;
        }
        size = kept;
    }
    return size == 0 ? 0 : (expansion[size - 1] > 0 ? 1 : -1);
}

/** The value of `rounded` (one of x and its neighbours) closest to the exact j / (p + e), with
 * ties to even, deciding at the midpoints below and above x by residual_sign. `lo` and `hi` are
 * the neighbours of x in the target precision, as doubles. */
double nearest(double j, double p, double e, double x, double lo, double hi, bool even_x) {
    // Midpoints in double-double: x + h with h half the gap (a power of two).
    int above = residual_sign(j, x, (hi - x) / 2, p, e);
    if (above > 0 || (above == 0 && !even_x)) {
        return hi;
    }
    int below = residual_sign(j, x, (lo - x) / 2, p, e);
    if (below < 0 || (below == 0 && !even_x)) {
        return lo;
    }
    return x;
}

} // namespace

NDArray frequencies(std::int64_t n, double spacing, DType d, bool real) {
    std::int64_t count = real ? n / 2 + 1 : n;
    NDArray out = NDArray::allocate(d, {count});
    // k / (n spacing), correctly rounded: n spacing = p + e exactly, the quotient is corrected by
    // its exact remainder k - q p and then checked against the midpoints next to it.
    auto nd = static_cast<double>(n);
    double p = nd * spacing;
    double e = std::fma(nd, spacing, -p);
    bool exact =
        std::isnormal(p) && std::isfinite(e) && std::abs(p) < 0x1p1000 && std::abs(p) > 0x1p-900;
    std::int64_t positive = (n - 1) / 2 + 1; // 0 .. ceil(n/2) - 1, then -floor(n/2) .. -1
    for (std::int64_t k = 0; k < count; ++k) {
        std::int64_t i = real || k < positive ? k : k - n;
        // The positive value; negative frequencies are its negation, rounded the same way.
        auto j = static_cast<double>(i < 0 ? -i : i);
        double v = j / p;
        if (exact && j != 0) {
            // v + r / p is the quotient to about 2^-105 relative; its rounding is in doubt only
            // when that sum lies next to a midpoint, which the exact residual sign settles.
            double r = std::fma(-v, p, j) - v * e;
            double c = r / p;
            double sum = v + c;
            double t = c - (sum - v); // the rounding error of the sum (|c| < |v|)
            v = sum;
            double up = std::nextafter(v, INFINITY);
            double down = std::nextafter(v, 0.0);
            double gap = up - v;
            if (d == DType::Float64) {
                double side = t >= 0 ? gap : v - down;
                if (std::abs(std::abs(t) - side / 2) < side * 0x1p-40) {
                    std::uint64_t bits = std::bit_cast<std::uint64_t>(v);
                    v = nearest(j, p, e, v, down, up, bits % 2 == 0);
                }
            } else {
                auto f = static_cast<float>(v);
                float f_up = std::nextafter(f, INFINITY);
                float f_down = std::nextafter(f, 0.0F);
                auto fd = static_cast<double>(f);
                double half = (static_cast<double>(v >= fd ? f_up : f_down) - fd) / 2;
                if (std::isfinite(f_up) &&
                    std::abs(std::abs(v + t - fd) - std::abs(half)) < gap * 4) {
                    std::uint32_t bits = std::bit_cast<std::uint32_t>(f);
                    v = nearest(j, p, e, fd, static_cast<double>(f_down), static_cast<double>(f_up),
                                bits % 2 == 0);
                } else {
                    v = fd;
                }
            }
        }
        v = i < 0 ? -v : v;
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

namespace {

/** The smallest 2^a 3^b 5^c 7^d >= n (with a >= 1 for `real`) that is at most `limit`, or -1.
 * Every product 3^b 5^c 7^d up to the limit (about 4000 of them below 2^63) is raised to the
 * least sufficient power of two, so the search takes microseconds for any n. */
std::int64_t smooth_at_least(std::int64_t n, bool real, std::int64_t limit) {
    using U = unsigned __int128;
    U best = 0;
    U target = static_cast<U>(n);
    U top = static_cast<U>(limit);
    for (U p7 = 1; p7 <= top; p7 *= 7) {
        for (U p5 = p7; p5 <= top; p5 *= 5) {
            for (U p3 = p5; p3 <= top; p3 *= 3) {
                U v = real ? 2 * p3 : p3;
                while (v < target) {
                    v *= 2;
                }
                if (v <= top && (best == 0 || v < best)) {
                    best = v;
                }
            }
        }
    }
    return best == 0 ? -1 : static_cast<std::int64_t>(best);
}

} // namespace

std::int64_t next_fast_len(std::int64_t n, bool real) {
    if (n <= 1) {
        return 1;
    }
    return smooth_at_least(n, real, std::numeric_limits<std::int64_t>::max());
}

std::int64_t largest_fast_len(bool real) {
    using U = unsigned __int128;
    U top = static_cast<U>(std::numeric_limits<std::int64_t>::max());
    U best = 0;
    for (U p7 = 1; p7 <= top; p7 *= 7) {
        for (U p5 = p7; p5 <= top; p5 *= 5) {
            for (U p3 = p5; p3 <= top; p3 *= 3) {
                U v = real ? 2 * p3 : p3;
                if (v > top) {
                    continue;
                }
                while (2 * v <= top) {
                    v *= 2;
                }
                best = std::max(best, v);
            }
        }
    }
    return static_cast<std::int64_t>(best);
}

} // namespace pyst::fft
