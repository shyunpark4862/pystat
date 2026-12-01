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
#include <utility>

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

/** a + b, wrapping for the 64-bit integer accumulator. */
template <class C>
inline C plus(C a, C b) {
    if constexpr (std::is_same_v<C, std::int64_t>) {
        return static_cast<std::int64_t>(static_cast<std::uint64_t>(a) +
                                         static_cast<std::uint64_t>(b));
    } else {
        return a + b;
    }
}

/** A matrix-vector product runs serially below this many stored values plus rows, and in
 * parallel blocks of about kCsrBlock: smaller blocks than other line loops, because Krylov
 * methods call it on matrices of only 10⁴ to 10⁵ entries (measured with GMRES and BiCGSTAB). */
inline constexpr std::int64_t kCsrSerial = std::int64_t{1} << 16;
inline constexpr std::int64_t kCsrBlock = std::int64_t{1} << 15;

/** Partial sums per row of csr_matvec: real rows use four, complex rows two (each of them four
 * real sums). */
template <class T>
inline constexpr int kCsrSums = is_complex_v<T> ? 2 : 4;

/** For each q < Q, f(q) when t + q < last: the end of a row, unrolled so that the partial sums
 * stay in registers. */
template <int Q, class F>
inline void csr_tail(std::int64_t t, std::int64_t last, F&& f) {
    [&]<int... K>(std::integer_sequence<int, K...>) {
        ((t + K < last ? (f(K, t + K), 0) : 0), ...);
    }(std::make_integer_sequence<int, Q>{});
}

/** The rows [begin, end) of csr_matvec, in one loop so that consecutive rows overlap. */
template <bool Conj, class T>
void csr_rows(std::int64_t begin, std::int64_t end, const std::int64_t* p, const std::int32_t* ix,
              const T* v, const T* x, T* y) {
    using C = Accumulator<T>;
    constexpr int kSums = kCsrSums<T>;
    if constexpr (is_complex_v<T>) {
        // re(a) x and im(a) x are summed apart, each as a pair of real sums, so that an entry
        // costs two multiply-adds on the loaded pair x[j]; the parts combine at the row's end.
        for (std::int64_t i = begin; i < end; ++i) {
            double pr[kSums] = {}, pi[kSums] = {}, qr[kSums] = {}, qi[kSums] = {};
            auto add = [&](int q, std::int64_t t) {
                auto ar = static_cast<double>(v[t].real()), ai = static_cast<double>(v[t].imag());
                auto br = static_cast<double>(x[ix[t]].real());
                auto bi = static_cast<double>(x[ix[t]].imag());
                pr[q] += ar * br;
                pi[q] += ar * bi;
                qr[q] += ai * br;
                qi[q] += ai * bi;
            };
            std::int64_t t = p[i], last = p[i + 1];
            for (; t + kSums <= last; t += kSums) {
                for (int q = 0; q < kSums; ++q) {
                    add(q, t + q);
                }
            }
            csr_tail<kSums - 1>(t, last, add);
            double sr = pr[0] + pr[1], si = pi[0] + pi[1], tr = qr[0] + qr[1], ti = qi[0] + qi[1];
            // (re a ± i im a)(re x + i im x), the sign of im a flipped for conj(a).
            y[i] = static_cast<T>(Conj ? C(sr + ti, si - tr) : C(sr - ti, si + tr));
        }
    } else {
        for (std::int64_t i = begin; i < end; ++i) {
            C s[kSums] = {};
            auto add = [&](int q, std::int64_t t) {
                s[q] = madd(s[q], static_cast<C>(v[t]), static_cast<C>(x[ix[t]]));
            };
            std::int64_t t = p[i], last = p[i + 1];
            for (; t + kSums <= last; t += kSums) {
                for (int q = 0; q < kSums; ++q) {
                    add(q, t + q);
                }
            }
            csr_tail<kSums - 1>(t, last, add);
            y[i] = static_cast<T>(plus(plus(s[0], s[1]), plus(s[2], s[3])));
        }
    }
}

/**
 * y = a x (conj(a) x with `Conj`) for the CSR matrix with `rows` rows, row pointers p, column
 * indices ix and values v: each row is a dot product in Accumulator<T>, rounded once to T.
 *
 * The row's entries go round-robin into kCsrSums<T> partial sums (entry k of the row into sum
 * k mod kCsrSums<T>, each in stored order), added pairwise at the row's end; a complex row keeps
 * the products with the real and the imaginary part of a apart in each partial sum and combines
 * them last. The shape depends on the row's length only, never on the thread count, so the bits
 * do not either; independent chains of multiply-adds replace one chain of the row's length.
 */
template <bool Conj = false, class T>
void csr_matvec(std::int64_t rows, const std::int64_t* p, const std::int32_t* ix, const T* v,
                const T* x, T* y) {
    std::int64_t total = p[rows] + rows;
    if (total < kCsrSerial) {
        csr_rows<Conj>(0, rows, p, ix, v, x, y);
        return;
    }
    std::int64_t per = std::max<std::int64_t>(1, kCsrBlock * rows / total);
    parallel_for((rows + per - 1) / per, [&](std::int64_t b) {
        csr_rows<Conj>(b * per, std::min(rows, (b + 1) * per), p, ix, v, x, y);
    });
}

} // namespace pyst::linalg::detail
