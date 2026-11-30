// SPDX-License-Identifier: MIT
/**
 * @file
 * Real-input transforms: rfft, irfft and the real path of fft (docs/design/fft.md section 3).
 */

#include <complex>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "fft/common.hpp"
#include "fft/fft.hpp"
#include "fft/plan.hpp"

namespace pyst::fft {

namespace {

using namespace detail;

/** The three real-transform shapes: real to half spectrum, real to full spectrum (fft and ifft
 * of real input), half spectrum to real. */
enum class RealKind { Half, Full, Inverse };

/** The value written at position k of a full-spectrum line from the half spectrum `half`
 * (values k < n/2 + 1, `stride` apart): conjugate symmetry fills the rest, the inverse of real
 * input is the conjugate, and the result is scaled by f. */
template <class C, class T>
inline C full_value(const C* half, std::int64_t stride, std::int64_t k, std::int64_t n,
                    bool inverse, T f) {
    std::int64_t h = n / 2 + 1;
    C v = k < h ? half[k * stride] : std::conj(half[(n - k) * stride]);
    v = inverse ? std::conj(v) : v;
    return f != T(1) ? v * f : v;
}

/** One real transform of length n along the last axis: rows of src (contiguous, length n for
 * Half and Full, n/2 + 1 for Inverse) to rows of dst, scaled by `factor`. */
template <class T>
void real_rows(RealKind kind, const NDArray& src, const NDArray& dst, std::int64_t n, bool inverse,
               double factor) {
    using C = std::complex<T>;
    if (dst.size() == 0) {
        return;
    }
    auto p = real_plan<T>(n);
    auto f = static_cast<T>(factor);
    std::int64_t half = n / 2 + 1;
    std::int64_t width = kind == RealKind::Half ? half : n;
    std::int64_t rows = dst.size() / width;
    std::int64_t group = kind == RealKind::Half ? p->row_group() : 0;
    if (group > 0 && rows >= group) {
        // Groups of rows at once, each row with the bits of its own transform; the last few
        // rows one at a time.
        const T* in = reinterpret_cast<const T*>(src.data());
        C* out = reinterpret_cast<C*>(dst.data());
        std::int64_t groups = rows / group;
        each_row(groups + rows % group, n * group, [&](std::int64_t g) {
            if (g < groups) {
                p->forward_rows(in + g * group * n, n, out + g * group * half, half, f);
                return;
            }
            std::int64_t r = groups * group + (g - groups);
            auto work = workspace<C, kFftSlots + 0>(p->work_size());
            p->forward(in + r * n, out + r * half, work, 1, f);
        });
        return;
    }
    each_row(rows, n, [&](std::int64_t r) {
        auto work = workspace<C, kFftSlots + 0>(p->work_size());
        if (kind == RealKind::Inverse) {
            const C* in = reinterpret_cast<const C*>(src.data()) + r * half;
            T* row = reinterpret_cast<T*>(dst.data()) + r * n;
            p->inverse(in, row, work, 1, f);
            return;
        }
        const T* in = reinterpret_cast<const T*>(src.data()) + r * n;
        C* row = reinterpret_cast<C*>(dst.data()) + r * width;
        if (kind == RealKind::Half) {
            p->forward(in, row, work, 1, f);
            return;
        }
        p->forward(in, row, work);
        // The other half from the first, which is rewritten after it has been read; the scale
        // is applied as the values are written.
        each_range(n - half, [&](std::int64_t lo, std::int64_t hi) {
            for (std::int64_t k = half + lo; k < half + hi; ++k) {
                row[k] = full_value(row, 1, k, n, inverse, f);
            }
        });
        each_range(half, [&](std::int64_t lo, std::int64_t hi) {
            for (std::int64_t k = lo; k < hi; ++k) {
                row[k] = full_value(row, 1, k, n, inverse, f);
            }
        });
    });
}

/** The same transform along an axis other than the last, by blocks of interleaved lines: src
 * and dst are C-contiguous, src of dtype T (C for Inverse) with any length along the axis (cut
 * or padded to the transform's input length), dst with the output length. */
template <class T>
void real_lines(RealKind kind, const NDArray& src, int axis, const NDArray& dst, std::int64_t n,
                bool inverse, double factor) {
    using C = std::complex<T>;
    if (dst.size() == 0) {
        return;
    }
    Lines g = lines_of(src.shape(), axis);
    std::int64_t have = g.length;
    auto p = real_plan<T>(n);
    auto f = static_cast<T>(factor);
    std::int64_t half = n / 2 + 1;
    std::int64_t width = line_width(g, n, sizeof(C));
    each_line_block(g, width, n, [&](const LineBlock& b) {
        std::int64_t w = b.width;
        auto work = workspace<C, kFftSlots + 0>(p->work_size() * width);
        auto spectrum = workspace<C, kFftSlots + 1>(half * width);
        if (kind == RealKind::Inverse) {
            auto y = workspace<T, kFftSlots + 2>(n * width);
            gather(reinterpret_cast<const C*>(src.data()), g, have, b, half, spectrum.data());
            p->inverse(spectrum, y, work, w, f);
            scatter(y.data(), reinterpret_cast<T*>(dst.data()), g, n, b);
            return;
        }
        auto x = workspace<T, kFftSlots + 2>(n * width);
        gather(reinterpret_cast<const T*>(src.data()), g, have, b, n, x.data());
        C* out = reinterpret_cast<C*>(dst.data());
        if (kind == RealKind::Half) {
            p->forward(x, spectrum, work, w, f);
            scatter(spectrum.data(), out, g, half, b);
            return;
        }
        p->forward(x, spectrum, work, w);
        // The full spectrum, written line by line from the half spectrum.
        C* base = out + b.start(g, n);
        std::int64_t step = LineBlock::step(g, n);
        for (std::int64_t k = 0; k < n; ++k) {
            C* to = base + k * g.inner;
            for (std::int64_t l = 0; l < w; ++l) {
                to[l * step] = full_value(spectrum + l, w, k, n, inverse, f);
            }
        }
    });
}

/** The real transform `kind` of x along `axis`: input length n (n/2 + 1 for Inverse), output
 * dtype `out` with the output length along the axis. */
NDArray real_axis(RealKind kind, const NDArray& x, int axis, std::int64_t n, bool inverse,
                  double factor, DType in, DType out) {
    std::int64_t rows_in = kind == RealKind::Inverse ? n / 2 + 1 : n;
    std::int64_t rows_out = kind == RealKind::Half ? (n == 0 ? 0 : n / 2 + 1) : n;
    NDArray dst = NDArray::allocate(out, with_length(x, axis, rows_out));
    bool single = is_single(in);
    if (axis == x.ndim() - 1) {
        NDArray src = last_rows(x, rows_in, in);
        if (single) {
            real_rows<float>(kind, src, dst, n, inverse, factor);
        } else {
            real_rows<double>(kind, src, dst, n, inverse, factor);
        }
        return dst;
    }
    NDArray src = contiguous_as(x, in);
    if (single) {
        real_lines<float>(kind, src, axis, dst, n, inverse, factor);
    } else {
        real_lines<double>(kind, src, axis, dst, n, inverse, factor);
    }
    return dst;
}

/** spec without its last axis. */
AxesSpec leading(const AxesSpec& spec) {
    AxesSpec rest;
    rest.axes.assign(spec.axes.begin(), spec.axes.end() - 1);
    rest.n.assign(spec.n.begin(), spec.n.end() - 1);
    return rest;
}

} // namespace

namespace detail {

NDArray real_to_complex(const NDArray& x, int axis, std::int64_t n, bool inverse, double factor,
                        DType real) {
    DType out = real == DType::Float32 ? DType::Complex64 : DType::Complex128;
    return real_axis(RealKind::Full, x, axis, n, inverse, factor, real, out);
}

} // namespace detail

NDArray rfft(const NDArray& x, const AxesSpec& spec, Norm norm) {
    if (is_complex(x.dtype())) {
        throw TypeError("rfft: the input must be real, got " + std::string(info(x.dtype()).name) +
                        "; use fft for complex input");
    }
    if (spec.axes.empty()) {
        throw ValueError("rfft: axis must not be empty; give at least one axis");
    }
    bool single = is_single(x.dtype());
    int axis = spec.axes.back();
    std::int64_t n = length_for(spec, spec.axes.size() - 1, x);
    NDArray out = real_axis(RealKind::Half, x, axis, n, false, norm_factor(norm, n, false),
                            single ? DType::Float32 : DType::Float64,
                            single ? DType::Complex64 : DType::Complex128);
    if (spec.axes.size() > 1) {
        out = complex_axes(out, leading(spec), norm, false, true);
    }
    return out;
}

NDArray irfft(const NDArray& x_in, const AxesSpec& spec, Norm norm) {
    if (spec.axes.empty()) {
        throw ValueError("irfft: axis must not be empty; give at least one axis");
    }
    NDArray x = x_in;
    if (spec.axes.size() > 1) {
        x = fft(x, leading(spec), norm, true);
    }
    bool single = is_single(x.dtype());
    int axis = spec.axes.back();
    std::int64_t n = spec.n.back();
    if (n < 0) {
        std::int64_t m = x.shape()[static_cast<std::size_t>(axis)];
        n = 2 * (m - 1);
        if (n < 1) {
            throw ValueError("irfft: the output length 2 (m - 1) is not positive for an input of "
                             "length " +
                             std::to_string(m) + " along the axis; give n");
        }
    }
    return real_axis(RealKind::Inverse, x, axis, n, true, norm_factor(norm, n, true),
                     single ? DType::Complex64 : DType::Complex128,
                     single ? DType::Float32 : DType::Float64);
}

} // namespace pyst::fft
