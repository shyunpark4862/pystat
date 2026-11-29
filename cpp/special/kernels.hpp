// SPDX-License-Identifier: MIT
/**
 * @file
 * Inline float64 building blocks of the kernels: branch-free evaluation of the piecewise
 * polynomials of approx.inc and a sine and cosine that inline into the element loops.
 */

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "special/approx.hpp"

namespace pyst::special::detail {

/**
 * The piecewise polynomial f at t in [breaks[0], breaks[K]], with the piece chosen by counting
 * break points instead of a loop that exits on a comparison: the inputs of a vector of arguments
 * fall into pieces at random, and the mispredicted exits cost more than the polynomial. Horner
 * rule evaluates it: its rounding error is about half that of Estrin's scheme on these fits.
 */
template <std::size_t K, std::size_t N>
[[nodiscard]] inline double piecewise(const Piecewise<K, N>& f, double t) {
    std::size_t k = 0;
    for (std::size_t i = 1; i < K; ++i) {
        k += t >= f.breaks[i] ? 1U : 0U;
    }
    return f.pieces[k](t);
}

/** sincos_shifted for large |x|, out of line to keep the reduced path short. */
[[gnu::noinline]] inline void sincos_shifted_large(double x, int m, double& s, double& c) {
    double sx = 0;
    double cx = 0;
    __sincos(x, &sx, &cx);
    double sm = 0;
    double cm = 0;
    __sincospi(0.25 * m, &sm, &cm);
    s = sx * cm - cx * sm;
    c = cx * cm + sx * sm;
}

/**
 * sin(x - m pi/4) and cos(x - m pi/4) for finite x and a small integer m, within about one ULP
 * (for |x| >= pi/2 when m is odd). Below 2^18 pi the argument is reduced by Cody and Waite's
 * method to x - m pi/4 = k pi/2 + r, r = x - (2k + m) pi/4 with |r| <= pi/4 kept as a
 * double-double (pi/4 in three parts from kPiDd, the first two short enough that 2k + m times
 * them is exact); then sin r = r + r^3 P(r^2) and cos r = 1 + r^2 Q(r^2) with the low part of r
 * applied to first order and the small parts summed before the leading term, and the quadrant
 * of k. The shift is part of the reduction, so it never rounds. Larger arguments use the
 * library's sincos of x and the angle-difference formulas.
 */
inline void sincos_shifted(double x, int m, double& s, double& c) {
    constexpr double kFourOverPi = 0x1.45f306dc9c883p0;
    // pi/4 = kPio4a + kPio4b + kPio4c: 33 bits, the remaining 20 bits of kPiDd.hi / 4, and
    // kPiDd.lo / 4.
    constexpr double kPio4a = 0x1.921fb544p-1;
    constexpr double kPio4b = kPiDd.hi * 0.25 - kPio4a;
    constexpr double kPio4c = kPiDd.lo * 0.25;
    if (!(std::fabs(x) < 0x1.921fb54442d18p19)) {
        sincos_shifted_large(x, m, s, c);
        return;
    }
    auto shift = static_cast<double>(m);
    double k = std::nearbyint((x * kFourOverPi - shift) * 0.5);
    double j = 2.0 * k + shift;
    double r1 = x - j * kPio4a;
    double b = -j * kPio4b;
    double h0 = r1 + b;
    double v = h0 - r1;
    double e = ((r1 - (h0 - v)) + (b - v)) - j * kPio4c;
    // j kPio4c reaches 1e-11: renormalize so that the low part is below half an ULP of h.
    double h = h0 + e;
    double l = e - (h - h0);
    double h2 = h * h;
    double sr = h + std::fma(h * h2, kSinTail.pieces[0].estrin(h2), std::fma(-0.5 * h2, l, l));
    double cr = 1.0 + std::fma(h2, kCosTail.pieces[0].estrin(h2), -h * l);
    auto q = static_cast<std::int64_t>(k) & 3;
    double s0 = (q & 1) != 0 ? cr : sr;
    double c0 = (q & 1) != 0 ? sr : cr;
    s = (q & 2) != 0 ? -s0 : s0;
    c = ((q + 1) & 2) != 0 ? -c0 : c0;
}

/** sin x and cos x for finite x, within about one ULP (sincos_shifted with m = 0). */
inline void sincos(double x, double& s, double& c) {
    sincos_shifted(x, 0, s, c);
}

} // namespace pyst::special::detail
