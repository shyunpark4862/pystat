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

template <class T>
std::vector<std::complex<T>>& work_for(std::int64_t size) {
    thread_local std::vector<std::complex<T>> work;
    if (static_cast<std::int64_t>(work.size()) < size) {
        work.resize(static_cast<std::size_t>(size));
    }
    return work;
}

/** Each real row of length n to its n/2 + 1 spectrum values, scaled by `factor`. */
template <class T>
void forward_rows(const NDArray& src, const NDArray& dst, std::int64_t n, double factor) {
    using C = std::complex<T>;
    auto p = real_plan<T>(n);
    auto f = static_cast<T>(factor);
    std::int64_t half = n / 2 + 1;
    const T* in = reinterpret_cast<const T*>(src.data());
    C* out = reinterpret_cast<C*>(dst.data());
    each_row(dst.size() / half, n, [&](std::int64_t r) {
        C* row = out + r * half;
        p->forward(in + r * n, row, work_for<T>(p->work_size()).data());
        if (f != T(1)) {
            for (std::int64_t k = 0; k < half; ++k) {
                row[k] *= f;
            }
        }
    });
}

template <class T>
void full_rows(const NDArray& src, const NDArray& dst, std::int64_t n, bool inverse,
               double factor) {
    using C = std::complex<T>;
    auto p = real_plan<T>(n);
    auto f = static_cast<T>(factor);
    std::int64_t half = n / 2 + 1;
    const T* in = reinterpret_cast<const T*>(src.data());
    C* out = reinterpret_cast<C*>(dst.data());
    each_row(dst.size() / n, n, [&](std::int64_t r) {
        C* row = out + r * n;
        p->forward(in + r * n, row, work_for<T>(p->work_size()).data());
        // The other half by conjugate symmetry; the inverse of real input is the conjugate.
        for (std::int64_t k = half; k < n; ++k) {
            row[k] = std::conj(row[n - k]);
        }
        for (std::int64_t k = 0; k < n; ++k) {
            C v = inverse ? std::conj(row[k]) : row[k];
            row[k] = f != T(1) ? v * f : v;
        }
    });
}

template <class T>
void inverse_rows(const NDArray& src, const NDArray& dst, std::int64_t n, double factor) {
    using C = std::complex<T>;
    auto p = real_plan<T>(n);
    auto f = static_cast<T>(factor);
    std::int64_t half = n / 2 + 1;
    const C* in = reinterpret_cast<const C*>(src.data());
    T* out = reinterpret_cast<T*>(dst.data());
    each_row(dst.size() / n, n, [&](std::int64_t r) {
        T* row = out + r * n;
        p->inverse(in + r * half, row, work_for<T>(p->work_size()).data());
        if (f != T(1)) {
            for (std::int64_t j = 0; j < n; ++j) {
                row[j] *= f;
            }
        }
    });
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

NDArray real_to_complex(const NDArray& rows, std::int64_t n, bool inverse, double factor) {
    bool single = rows.dtype() == DType::Float32;
    NDArray out = NDArray::allocate(single ? DType::Complex64 : DType::Complex128, rows.shape());
    if (single) {
        full_rows<float>(rows, out, n, inverse, factor);
    } else {
        full_rows<double>(rows, out, n, inverse, factor);
    }
    return out;
}

} // namespace detail

NDArray rfft(const NDArray& x, const AxesSpec& spec, Norm norm) {
    if (is_complex(x.dtype())) {
        throw TypeError("rfft: the input must be real, got " + std::string(info(x.dtype()).name) +
                        "; use fft for complex input");
    }
    if (spec.axes.empty()) {
        throw ValueError("rfft: axes must not be empty");
    }
    bool single = is_single(x.dtype());
    int axis = spec.axes.back();
    std::int64_t n = length_for(spec, spec.axes.size() - 1, x);
    NDArray src = rows_view(x, axis, n, single ? DType::Float32 : DType::Float64);
    NDArray dst = NDArray::allocate(single ? DType::Complex64 : DType::Complex128,
                                    moved_shape(x, axis, n / 2 + 1));
    double factor = norm_factor(norm, n, false);
    if (single) {
        forward_rows<float>(src, dst, n, factor);
    } else {
        forward_rows<double>(src, dst, n, factor);
    }
    NDArray out = restore(dst, axis);
    if (spec.axes.size() > 1) {
        out = fft(out, leading(spec), norm, false);
    }
    return out;
}

NDArray irfft(const NDArray& x_in, const AxesSpec& spec, Norm norm) {
    if (spec.axes.empty()) {
        throw ValueError("irfft: axes must not be empty");
    }
    NDArray x = x_in;
    if (spec.axes.size() > 1) {
        x = fft(x, leading(spec), norm, true);
    }
    bool single = is_single(x.dtype());
    int axis = spec.axes.back();
    std::int64_t n = spec.n.back();
    if (n < 0) {
        n = 2 * (x.shape()[static_cast<std::size_t>(axis)] - 1);
        if (n < 1) {
            throw ValueError("irfft: the output length 2 (m - 1) is not positive for an input of "
                             "length 1 along the axis; give n");
        }
    }
    NDArray src = rows_view(x, axis, n / 2 + 1, single ? DType::Complex64 : DType::Complex128);
    NDArray dst =
        NDArray::allocate(single ? DType::Float32 : DType::Float64, moved_shape(x, axis, n));
    double factor = norm_factor(norm, n, true);
    if (single) {
        inverse_rows<float>(src, dst, n, factor);
    } else {
        inverse_rows<double>(src, dst, n, factor);
    }
    return restore(dst, axis);
}

} // namespace pyst::fft
