// SPDX-License-Identifier: MIT
/**
 * @file
 * Real functions whose platform versions miss the accuracy contract of contracts/array.toml (tan
 * of float64) or are slower than a vectorized evaluation in float64 (sin, cos and tanh of float32,
 * tanh of float64).
 */

#pragma once

#include <bit>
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

// ---------------------------------------------------------------------------------------------
// float32 sin, cos and tanh, evaluated in float64 and rounded once.
//
// The float64 value is within about 3e-9 relative of the true one, so the float32 result is
// within 0.55 ulp. The fast paths are free of branches and of integer conversions of arguments
// they do not handle, so that the loops vectorize them; the rare arguments are replaced
// afterwards (loops::HasRareCases).

/** pi / 2 = kF32HalfPi1 + kF32HalfPi2 + kF32HalfPi3: the first two parts have 33 bits, so that
 * k times either is exact for k < 2^20 (computed with mpmath at 300 bits). */
inline constexpr double kF32HalfPi1 = 0x1.921fb54400000p+0;
inline constexpr double kF32HalfPi2 = 0x1.0b4611a600000p-34;
inline constexpr double kF32HalfPi3 = 0x1.3198a2e037073p-69;

/** Below this magnitude the float32 sine and cosine reduce their argument themselves. */
inline constexpr double kF32TrigLimit = 0x1p19;

/**
 * sin (Odd) or cos of x for |x| < kF32TrigLimit: x - k pi / 2 by Cody and Waite's reduction
 * (Cody and Waite, Software Manual for the Elementary Functions, 1980, chapter 8), exact in the
 * first two steps, then the Taylor polynomials of sin and cos on [-pi / 4, pi / 4] (the sine to
 * r^9, error below r^11 / 11!; the cosine to r^10, error below r^12 / 12!) chosen by the
 * quadrant k mod 4.
 */
template <bool Sine>
inline double trig_f32_reduced(double x) {
    const double k = std::nearbyint(x * kTwoOverPi);
    double r = std::fma(-k, kF32HalfPi1, x);
    r = std::fma(-k, kF32HalfPi2, r);
    r = std::fma(-k, kF32HalfPi3, r);
    const double z = r * r;
    const double s =
        std::fma(r * z,
                 std::fma(z, std::fma(z, std::fma(z, 1.0 / 362880.0, -1.0 / 5040.0), 1.0 / 120.0),
                          -1.0 / 6.0),
                 r);
    const double c = std::fma(
        z,
        std::fma(z,
                 std::fma(z,
                          std::fma(z, std::fma(z, -1.0 / 3628800.0, 1.0 / 40320.0), -1.0 / 720.0),
                          1.0 / 24.0),
                 -0.5),
        1.0);
    // The quadrant in floating point: k - 4 floor(k / 4) is exact for these k.
    const double q = (Sine ? k : k + 1.0) - 4.0 * std::floor((Sine ? k : k + 1.0) * 0.25);
    const double v = (q == 1.0 || q == 3.0) ? c : s;
    const double result = q >= 2.0 ? -v : v;
    // A zero keeps its sign: the reduction gives +0 for -0.
    return x == 0.0 ? (Sine ? x : 1.0) : result;
}

struct SinF32 {
    float operator()(float v) const { return rare(v) ? slow(v) : fast(v); }
    float fast(float v) const {
        const double x = static_cast<double>(v);
        // Arguments outside the reduction's range take the value of 0 here and are replaced.
        const double a = std::fabs(x) < kF32TrigLimit ? x : 0.0;
        return static_cast<float>(trig_f32_reduced<true>(a));
    }
    bool rare(float v) const { return !(std::fabs(static_cast<double>(v)) < kF32TrigLimit); }
    float slow(float v) const { return static_cast<float>(std::sin(static_cast<double>(v))); }
};

struct CosF32 {
    float operator()(float v) const { return rare(v) ? slow(v) : fast(v); }
    float fast(float v) const {
        const double x = static_cast<double>(v);
        const double a = std::fabs(x) < kF32TrigLimit ? x : 0.0;
        return static_cast<float>(trig_f32_reduced<false>(a));
    }
    bool rare(float v) const { return !(std::fabs(static_cast<double>(v)) < kF32TrigLimit); }
    float slow(float v) const { return static_cast<float>(std::cos(static_cast<double>(v))); }
};

/** ln 2 = kLn2Hi + kLn2Lo (mpmath at 300 bits); kLn2Hi has 35 bits, so that m kLn2Hi is exact
 * for |m| < 2^18. */
inline constexpr double kLn2Hi = 0x1.62e42fefa0000p-1;
inline constexpr double kLn2Lo = 0x1.cf79abc9e3b3ap-40;

/** From this magnitude on, tanh rounds to 1 in float32. */
inline constexpr double kF32TanhLimit = 9.1;

/**
 * tanh(x) for float32 arguments with |x| < kF32TanhLimit: E / (E + 2) with E = expm1(2 |x|) =
 * 2^m expm1(t) + (2^m - 1), where t = 2 |x| - m ln 2 lies in [-ln 2 / 2, ln 2 / 2] and expm1(t)
 * is its Taylor polynomial to t^8 (error below 3e-10 relative). Both terms of E are of one sign
 * for m >= 1 up to a factor of 2.5, so the sum loses at most two bits.
 */
inline double tanh_f32_reduced(double x) {
    const double y = 2.0 * std::fabs(x);
    const double m = std::nearbyint(y * 0x1.71547652b82fep0);
    const double t = std::fma(-m, kLn2Lo, std::fma(-m, kLn2Hi, y));
    double p = 1.0 / 40320.0;
    p = std::fma(p, t, 1.0 / 5040.0);
    p = std::fma(p, t, 1.0 / 720.0);
    p = std::fma(p, t, 1.0 / 120.0);
    p = std::fma(p, t, 1.0 / 24.0);
    p = std::fma(p, t, 1.0 / 6.0);
    p = std::fma(p, t, 0.5);
    const double em1 = std::fma(p * t, t, t);
    // 2^m from its bits; m is at most 27 here.
    const auto bits = static_cast<std::uint64_t>(static_cast<std::int64_t>(m) + 1023) << 52;
    const double scale = std::bit_cast<double>(bits);
    const double e = std::fma(scale, em1, scale - 1.0);
    return std::copysign(e / (e + 2.0), x);
}

struct TanhF32 {
    float operator()(float v) const { return rare(v) ? slow(v) : fast(v); }
    float fast(float v) const {
        const double x = static_cast<double>(v);
        const double a = std::fabs(x) < kF32TanhLimit ? x : 0.0;
        return static_cast<float>(tanh_f32_reduced(a));
    }
    bool rare(float v) const { return !(std::fabs(static_cast<double>(v)) < kF32TanhLimit); }
    float slow(float v) const { return std::isnan(v) ? v : std::copysign(1.0F, v); }
};

// ---------------------------------------------------------------------------------------------
// float64 tanh, free of branches for the vectorized loops.

/** From this magnitude on, tanh(x) is +-1 in float64 (1 - tanh x < 2^-54 from 19.07 on). */
inline constexpr double kF64TanhLimit = 20.0;

/** 1 / ln 2 rounded to float64. */
inline constexpr double kInvLn2 = 0x1.71547652b82fep0;

/**
 * tanh(x) for float64 |x| < kF64TanhLimit: E / (E + 2) with E = expm1(2 |x|) (positive, so the
 * quotient cancels nothing).
 *
 * y = 2 |x| = m ln 2 + r with m = round(y / ln 2) and |r| <= ln 2 / 2: y - m kLn2Hi is exact (m
 * kLn2Hi has at most 41 bits), and m kLn2Lo is subtracted with one rounding. expm1(r) = r + r^2
 * P(r) with P from tools/approx.py (kExpm1Tail), and E = 2^m expm1(r) + (2^m - 1) by one fma
 * (2^m - 1 is exact for m <= 53 and within 2^-58 relative beyond). The quotient E / Dh, Dh = E + 2,
 * is corrected once by its residual (fma), with the rounding error Dl of Dh from an error-free sum,
 * so that the division and E + 2 add no error. What remains are the roundings of r, expm1(r) and
 * E: within 1 ulp over the sweeps of contracts/array.toml.
 */
inline double tanh_f64_reduced(double x) {
    const double a = std::fabs(x);
    const double y = a + a;
    const double m = std::nearbyint(y * kInvLn2);
    const double r = std::fma(-m, kLn2Lo, std::fma(-m, kLn2Hi, y));
    const auto& piece = kExpm1Tail.pieces[0];
    const double s = std::fma(r, piece.scale, -piece.mid * piece.scale);
    const double h = r * Polynomial<12>{0.0, 1.0, piece.c}(s);
    const double em = std::fma(r, h, r);
    const auto bits = static_cast<std::uint64_t>(static_cast<std::int64_t>(m) + 1023) << 52;
    const double scale = std::bit_cast<double>(bits);
    const double e = std::fma(scale, em, scale - 1.0);
    const double dh = e + 2.0;
    const double dl = (std::fmax(e, 2.0) - dh) + std::fmin(e, 2.0);
    const double inverse = 1.0 / dh;
    const double q0 = e * inverse;
    const double residual = std::fma(-q0, dl, std::fma(-q0, dh, e));
    return std::copysign(std::fma(residual, inverse, q0), x);
}

struct TanhF64 {
    double operator()(double v) const { return rare(v) ? slow(v) : fast(v); }
    double fast(double v) const {
        // Arguments outside the kernel's range take the value of 0 here and are replaced.
        return tanh_f64_reduced(std::fabs(v) < kF64TanhLimit ? v : 0.0);
    }
    bool rare(double v) const { return !(std::fabs(v) < kF64TanhLimit); }
    double slow(double v) const { return std::isnan(v) ? v : std::copysign(1.0, v); }
};

} // namespace pyst::detail
