// SPDX-License-Identifier: MIT
/**
 * @file
 * Loops of the batched kernels over contiguous float64 runs, with the domain count fused in.
 * Included by the kernel files only, so that the scalar kernel of each loop can be inlined.
 */

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <tuple>

#include "special/domains.hpp"
#include "special/special.hpp"

namespace pyst::special::detail {

/**
 * y[i] = f(x[0][i], ..., x[N - 1][i]) for i < n, counting the elements outside `domain` (an array
 * of boxes or a BoxIndex). The arguments of an element are read before its result is written, so
 * y may alias an argument.
 */
template <std::size_t N, class Domain, class F>
inline void batch(const Domain& domain, F f, const std::array<const double*, N>& x, double* y,
                  std::int64_t n, DomainCount& count) {
    std::int64_t outside = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        std::array<double, N> a;
        for (std::size_t k = 0; k < N; ++k) {
            a[k] = x[k][i];
        }
        double v = std::apply(f, a);
        y[i] = v;
        outside += counts_outside(domain, a, v) ? 1 : 0;
    }
    count.outside += outside;
}

/** The same for a complex kernel; the domain holds boxes over (real part, imaginary part). */
template <std::size_t M, class F>
inline void batch_complex(const std::array<Box<2>, M>& domain, F f, const Complex* z, Complex* w,
                          std::int64_t n, DomainCount& count) {
    std::int64_t outside = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        Complex a = z[i];
        Complex v = f(a);
        w[i] = v;
        // A nan in either part marks the outside of the mathematical domain.
        double result = std::isnan(v.real()) ? v.real() : v.imag();
        outside += counts_outside(domain, {a.real(), a.imag()}, result) ? 1 : 0;
    }
    count.outside += outside;
}

} // namespace pyst::special::detail
