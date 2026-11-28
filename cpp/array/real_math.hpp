// SPDX-License-Identifier: MIT
/**
 * @file
 * Real float64 functions whose platform versions miss the accuracy contract of
 * contracts/array.toml: tan.
 */

#pragma once

#include <cmath>
#include <cstdint>

#include "base/polynomial.hpp"

namespace pyst::detail {

#include "array/approx.inc"

/** 2 / pi rounded to float64. */
inline constexpr double kTwoOverPi = 0x1.45f306dc9c883p-1;
/** pi / 2 = kHalfPiHi + kHalfPiMid + kHalfPiLo to a relative 2^-161: each part is the float64
 * nearest to what the parts before it leave of pi / 2 (computed with mpmath at 400 bits). */
inline constexpr double kHalfPiHi = 0x1.921fb54442d18p+0;
inline constexpr double kHalfPiMid = 0x1.1a62633145c07p-54;
inline constexpr double kHalfPiLo = -0x1.f1976b7ed8fbcp-110;
/** Below this magnitude tan reduces its argument itself; k = round(x 2 / pi) < 2^30. */
inline constexpr double kTanReduceLimit = 0x1p30;

/**
 * tan(x) for float64 and |x| < kTanReduceLimit, within 1.5 ulp (1 ulp of the rounded reference
 * over the sweep of contracts/array.toml).
 *
 * The argument is reduced to x = k pi / 2 + r, |r| <= pi / 4, with r as a double-double: k pi / 2
 * is taken from three float64 parts of pi / 2, the first product exactly (fma) and subtracted
 * exactly (Sterbenz), and the other parts and rounding errors are gathered by error-free sums
 * (Cody and Waite, Software Manual for the Elementary Functions, 1980, chapter 8, with the parts
 * extended to 160 bits). For |k| < 2^30 the absolute error of r is below 2^-129, and no float64
 * lies closer than about 2^-61 to a multiple of pi / 2 (Muller, Elementary Functions, 3rd ed.
 * 2016, chapter 11), so r keeps a relative accuracy of about 2^-68.
 *
 * tan(r) = r + r^3 P(r^2) with P from tools/approx.py (kTanTail); the low part of r enters through
 * tan'(r) = 1 + tan(r)^2. The tail r^3 P is at most 0.28 |tan r|, so its roundings add about 0.2
 * ulp to the final rounding. For odd k, tan x = -1 / tan r: the reciprocal of the double-double
 * tan r is corrected by one Newton step, which leaves only its own rounding.
 *
 * Requires |x| < kTanReduceLimit; other arguments go to tan_f64_large.
 */
inline double tan_f64_reduced(double x) {
    double k = std::nearbyint(x * kTwoOverPi);
    double ph = k * kHalfPiHi;
    double pl = std::fma(k, kHalfPiHi, -ph);
    double qh = k * kHalfPiMid;
    double ql = std::fma(k, kHalfPiMid, -qh);
    // r = (x - ph) - (pl + qh) - (ql + k kHalfPiLo); x - ph is exact.
    double a = x - ph;
    double th = pl + qh;
    double tv = th - pl;
    double tl = (pl - (th - tv)) + (qh - tv);
    double rh = a - th;
    double rv = rh - a;
    double re = (a - (rh - rv)) - (th + rv);
    double lo = re - tl - std::fma(k, kHalfPiLo, ql);
    double r = rh + lo;
    double rl = lo - (r - rh);
    double z = r * r;
    double v = r * z * kTanTail.pieces[0].estrin(z);
    double t0 = r + v;
    double w = std::fma(rl, std::fma(t0, t0, 1.0), v);
    double hi = r + w;
    double low = w - (hi - r);
    // For odd k: q = -1 / hi, e = 1 + q (hi + low) = fma(q, hi, 1) + q low, -1 / (hi + low) =
    // q (1 + e) to second order.
    double q = -1.0 / hi;
    double e = std::fma(q, hi, 1.0) + q * low;
    double odd = std::fma(q, e, q);
    // The parity of k in floating point: the vectorized loop also passes the large, infinite and
    // nan arguments that tan_f64_large replaces, and converting those to an integer is undefined.
    double half = k * 0.5;
    double result = half != std::trunc(half) ? odd : hi;
    // A zero keeps its sign: the reduction would give +0 for -0.
    return x == 0.0 ? x : result;
}

/** True when tan_f64 needs tan_f64_large: large arguments, infinities and nan. */
inline bool tan_f64_is_large(double x) {
    return !(std::fabs(x) < kTanReduceLimit);
}

/**
 * tan(x) for |x| >= kTanReduceLimit, infinities and nan, rare in practice: sin(x) / cos(x) of the
 * platform library, whose argument reduction is exact for every float64 (largest error 2 ulp over
 * the contract's sweep).
 */
inline double tan_f64_large(double x) {
    return std::sin(x) / std::cos(x);
}

/** tan(x) for float64. */
inline double tan_f64(double x) {
    return tan_f64_is_large(x) ? tan_f64_large(x) : tan_f64_reduced(x);
}

} // namespace pyst::detail
