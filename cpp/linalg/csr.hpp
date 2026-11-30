// SPDX-License-Identifier: MIT
/**
 * @file
 * The CSR matrix-vector product shared by sparse matrix products (sparse/product.cpp) and the
 * CSR maps of the Krylov methods (operator.cpp). Values are accumulated in double precision
 * (complex double for complex values, wrapping 64-bit integers for integers) and rounded once
 * (docs/design/sparse.md section 6).
 */

#pragma once

#include <algorithm>
#include <complex>
#include <cstdint>
#include <type_traits>

#include "array/iterate.hpp"
#include "base/thread_pool.hpp"
#include "linalg/element.hpp"

namespace pyst::linalg::detail {

/** The accumulator of a product with values of type T. */
template <class T>
using Accumulator =
    std::conditional_t<is_complex_v<T>, std::complex<double>,
                       std::conditional_t<std::is_floating_point_v<T>, double, std::int64_t>>;

/** acc + a b, wrapping for the 64-bit integer accumulator. */
template <class C>
inline C madd(C acc, C a, C b) {
    if constexpr (std::is_same_v<C, std::int64_t>) {
        return static_cast<std::int64_t>(static_cast<std::uint64_t>(acc) +
                                         static_cast<std::uint64_t>(a) *
                                             static_cast<std::uint64_t>(b));
    } else if constexpr (std::is_same_v<C, std::complex<double>>) {
        // The textbook product, as the dense matmul uses: std::complex's operator* calls a
        // runtime routine that recovers infinities from nan results, which costs more than the
        // product itself.
        return {acc.real() + (a.real() * b.real() - a.imag() * b.imag()),
                acc.imag() + (a.real() * b.imag() + a.imag() * b.real())};
    } else {
        return acc + a * b;
    }
}

/** A matrix-vector product runs serially below this many stored values plus rows, and in
 * parallel blocks of about kCsrBlock: smaller blocks than other line loops, because Krylov
 * methods call it on matrices of only 10⁴ to 10⁵ entries (measured with GMRES and BiCGSTAB). */
inline constexpr std::int64_t kCsrSerial = std::int64_t{1} << 16;
inline constexpr std::int64_t kCsrBlock = std::int64_t{1} << 15;

/**
 * y = a x (conj(a) x with `Conj`) for the CSR matrix with `rows` rows, row pointers p, column
 * indices ix and values v: each row is a dot product summed in stored order in Accumulator<T>
 * and rounded once to T.
 */
template <bool Conj = false, class T>
void csr_matvec(std::int64_t rows, const std::int64_t* p, const std::int32_t* ix, const T* v,
                const T* x, T* y) {
    using C = Accumulator<T>;
    parallel_lines(
        rows, p[rows],
        [&](std::int64_t i) {
            C s{};
            for (std::int64_t t = p[i]; t < p[i + 1]; ++t) {
                T w = Conj ? conj_of(v[t]) : v[t];
                s = madd(s, static_cast<C>(w), static_cast<C>(x[ix[t]]));
            }
            y[i] = static_cast<T>(s);
        },
        kCsrSerial, kCsrBlock);
}

} // namespace pyst::linalg::detail
