// SPDX-License-Identifier: MIT
/**
 * @file
 * Piecewise polynomials in the form that tools/approx.py generates for the kernels of every module.
 */

#pragma once

#include <array>
#include <cmath>
#include <cstddef>

namespace pyst {

/**
 * The polynomial with coefficients c (constant term first) at s by Estrin's scheme: adjacent
 * coefficients are paired into polynomials in s^2, recursively. The dependency chain is log2(N)
 * fused multiply-adds long instead of N for Horner's rule, which lets vectorized loops overlap
 * their elements; the rounding errors are comparable when the terms decrease.
 */
template <std::size_t N>
[[nodiscard]] inline double estrin(const std::array<double, N>& c, double s) {
    if constexpr (N == 1) {
        return c[0];
    } else {
        std::array<double, (N + 1) / 2> d{};
        for (std::size_t i = 0; i < N / 2; ++i) {
            d[i] = std::fma(c[2 * i + 1], s, c[2 * i]);
        }
        if constexpr (N % 2 == 1) {
            d[N / 2] = c[N - 1];
        }
        return estrin(d, s * s);
    }
}

/** A polynomial in s = (t - mid) * scale, coefficients from the constant term up. */
template <std::size_t N>
struct Polynomial {
    double mid;
    double scale;
    std::array<double, N> c;

    [[nodiscard]] double operator()(double t) const {
        double s = (t - mid) * scale;
        double r = c[N - 1];
        for (std::size_t i = N - 1; i-- > 0;) {
            r = std::fma(r, s, c[i]);
        }
        return r;
    }

    /** The value at t by Estrin's scheme (see estrin). */
    [[nodiscard]] double estrin(double t) const { return pyst::estrin(c, (t - mid) * scale); }
};

/** Polynomials on the K consecutive intervals [breaks[k], breaks[k + 1]). */
template <std::size_t K, std::size_t N>
struct Piecewise {
    std::array<double, K + 1> breaks;
    std::array<Polynomial<N>, K> pieces;

    /** The value at t, which must lie in [breaks[0], breaks[K]]. */
    [[nodiscard]] double operator()(double t) const {
        std::size_t k = 0;
        while (k + 1 < K && t >= breaks[k + 1]) {
            ++k;
        }
        return pieces[k](t);
    }
};

/**
 * Taylor polynomials of an analytic function on the NX x NY square cells of side `step` whose
 * lower left corner is x0 + i y0. Cell i NY + j (i along the real axis) holds the real parts of
 * the T coefficients, then their imaginary parts, of the polynomial in
 * s = (z - centre) * 2 / step.
 */
template <int NX, int NY, int T>
struct TaylorGrid {
    double x0;
    double y0;
    double step;
    std::array<std::array<double, 2 * T>, static_cast<std::size_t>(NX) * NY> cells;
};

} // namespace pyst
