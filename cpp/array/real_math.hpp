// SPDX-License-Identifier: MIT
/**
 * @file
 * Real functions whose platform versions miss the accuracy contract of contracts/array.toml (tan
 * of float64) or are slower than a vectorized evaluation in float64 (sin, cos and tanh of float32,
 * tanh of float64).
 */

#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <tuple>

#include <arm_neon.h>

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

/** 1 / ln 2 rounded to float64. */
inline constexpr double kInvLn2 = 0x1.71547652b82fep0;

/** 1.5 2^52 + 1023: fma(y, kInvLn2, kExpShift) rounds y / ln 2 to an integer m, whose bits m +
 * 1023 then fill the low mantissa bits, so that shifting them by 52 gives the bits of 2^m. */
inline constexpr double kExpShift = 0x1.8p52 + 1023.0;

/** |x| limited to `limit` for the branch-free tanh kernels: infinities become `limit`, where tanh
 * already rounds to 1, and nan stays nan, so that no lane needs a separate pass. */
inline double tanh_argument(double x, double limit) {
    const double a = std::fabs(x);
    return a > limit ? limit : a;
}

/** 2^m for the integer m = sh - kExpShift, from the bits of sh (no integer conversion, so that
 * nan lanes are harmless). */
inline double exp2_from_shift(double sh) {
    return std::bit_cast<double>(std::bit_cast<std::uint64_t>(sh) << 52);
}

/** 1.5 2^23 + 127: as kExpShift for float32, the bits of 2^m after a shift by 23. */
inline constexpr float kExpShiftF32 = 0x1.8p23F + 127.0F;

/** ln 2 = kLn2HiF32 + kLn2LoF32; kLn2HiF32 has 16 bits, so that m kLn2HiF32 is exact for m <
 * 2^8 (mpmath at 100 bits). */
inline constexpr float kLn2HiF32 = 0x1.62e4p-1F;
inline constexpr float kLn2LoF32 = 0x1.7f7d1cp-20F;

/** The coefficients of kExpm1TailF32 rounded to float32. */
inline constexpr auto kExpm1TailF32Coefficients = [] {
    std::array<float, kExpm1TailF32.pieces[0].c.size()> c{};
    for (std::size_t i = 0; i < c.size(); ++i) {
        c[i] = static_cast<float>(kExpm1TailF32.pieces[0].c[i]);
    }
    return c;
}();
inline constexpr float kExpm1TailF32Scale = static_cast<float>(kExpm1TailF32.pieces[0].scale);
inline constexpr float kExpm1TailF32Offset =
    static_cast<float>(-kExpm1TailF32.pieces[0].mid * kExpm1TailF32.pieces[0].scale);

/**
 * tanh(x) for float32 in float32 arithmetic: E / (E + 2) with E = expm1(2 |x|) = 2^m expm1(r) +
 * (2^m - 1), where r = 2 |x| - m ln 2 lies in [-ln 2 / 2, ln 2 / 2] (2 |x| - m kLn2HiF32 is exact)
 * and expm1(r) = r + r^2 P(r) with P from tools/approx.py (kExpm1TailF32). Both terms of E are of
 * one sign for m >= 1 up to a factor of 2.5, so the sum loses at most two bits; |x| is limited to
 * kF32TanhLimit (infinities give 1, nan stays nan), so that no lane needs a separate pass. The
 * roundings of r, expm1(r), E, E + 2 and the quotient stay within 2 float32 ulps (1.38 over the
 * sweeps of contracts/array.toml).
 */
inline float tanh_f32(float x) {
    const float limit = static_cast<float>(kF32TanhLimit);
    const float a = std::fabs(x) > limit ? limit : std::fabs(x);
    const float y = a + a;
    const float sh = std::fma(y, static_cast<float>(kInvLn2), kExpShiftF32);
    const float m = sh - kExpShiftF32;
    const float r = std::fma(-m, kLn2LoF32, std::fma(-m, kLn2HiF32, y));
    const auto& c = kExpm1TailF32Coefficients;
    const float t = std::fma(r, kExpm1TailF32Scale, kExpm1TailF32Offset);
    float p = c.back();
    for (std::size_t i = c.size() - 1; i-- > 0;) {
        p = std::fma(p, t, c[i]);
    }
    const float em = std::fma(r, r * p, r);
    const float scale = std::bit_cast<float>(std::bit_cast<std::uint32_t>(sh) << 23);
    const float e = std::fma(scale, em, scale - 1.0F);
    const float dh = e + 2.0F;
    const float dl = (std::fmax(e, 2.0F) - dh) + std::fmin(e, 2.0F);
    const float inverse = 1.0F / dh;
    const float q0 = e * inverse;
    const float residual = std::fma(-q0, dl, std::fma(-q0, dh, e));
    return std::copysign(std::fma(residual, inverse, q0), x);
}

/** tanh_f32 of four lanes, with the same operations in the same order. */
inline float32x4_t tanh_f32(float32x4_t x) {
    const float32x4_t limit = vdupq_n_f32(static_cast<float>(kF32TanhLimit));
    const float32x4_t shift = vdupq_n_f32(kExpShiftF32);
    const float32x4_t one = vdupq_n_f32(1.0F);
    const auto& c = kExpm1TailF32Coefficients;
    float32x4_t a = vabsq_f32(x);
    a = vbslq_f32(vcgtq_f32(a, limit), limit, a);
    const float32x4_t y = vaddq_f32(a, a);
    const float32x4_t sh = vfmaq_f32(shift, y, vdupq_n_f32(static_cast<float>(kInvLn2)));
    const float32x4_t m = vsubq_f32(sh, shift);
    float32x4_t r = vfmsq_f32(y, m, vdupq_n_f32(kLn2HiF32));
    r = vfmsq_f32(r, m, vdupq_n_f32(kLn2LoF32));
    const float32x4_t t =
        vfmaq_f32(vdupq_n_f32(kExpm1TailF32Offset), r, vdupq_n_f32(kExpm1TailF32Scale));
    float32x4_t p = vdupq_n_f32(c.back());
    for (std::size_t i = c.size() - 1; i-- > 0;) {
        p = vfmaq_f32(vdupq_n_f32(c[i]), p, t);
    }
    const float32x4_t em = vfmaq_f32(r, r, vmulq_f32(r, p));
    const float32x4_t scale = vreinterpretq_f32_u32(vshlq_n_u32(vreinterpretq_u32_f32(sh), 23));
    const float32x4_t e = vfmaq_f32(vsubq_f32(scale, one), scale, em);
    const float32x4_t two = vdupq_n_f32(2.0F);
    const float32x4_t dh = vaddq_f32(e, two);
    const float32x4_t dl = vaddq_f32(vsubq_f32(vmaxnmq_f32(e, two), dh), vminnmq_f32(e, two));
    const float32x4_t inverse = vdivq_f32(one, dh);
    const float32x4_t q0 = vmulq_f32(e, inverse);
    const float32x4_t residual = vfmsq_f32(vfmsq_f32(e, q0, dh), q0, dl);
    return vbslq_f32(vdupq_n_u32(0x80000000U), x, vfmaq_f32(q0, residual, inverse));
}

struct TanhF32 {
    float operator()(float v) const { return tanh_f32(v); }
    void block(const float* x, float* out, std::int64_t n) const {
        std::int64_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const float32x4_t v0 = vld1q_f32(x + i);
            const float32x4_t v1 = vld1q_f32(x + i + 4);
            vst1q_f32(out + i, tanh_f32(v0));
            vst1q_f32(out + i + 4, tanh_f32(v1));
        }
        for (; i < n; ++i) {
            out[i] = tanh_f32(x[i]);
        }
    }
};

// ---------------------------------------------------------------------------------------------
// float64 tanh, free of branches for the vectorized loops.

/** From this magnitude on, tanh(x) is +-1 in float64 (1 - tanh x < 2^-54 from 19.07 on). */
inline constexpr double kF64TanhLimit = 20.0;

/**
 * tanh(x) for float64, with |x| limited to kF64TanhLimit (tanh_argument): E / (E + 2) with E =
 * expm1(2 |x|) (positive, so the quotient cancels nothing).
 *
 * y = 2 |x| = m ln 2 + r with m = round(y / ln 2) and |r| <= ln 2 / 2: y - m kLn2Hi is exact (m
 * kLn2Hi has at most 41 bits), and m kLn2Lo is subtracted with one rounding. expm1(r) = r + r^2
 * P(r) with P from tools/approx.py (kExpm1Tail), and E = 2^m expm1(r) + (2^m - 1) by one fma
 * (2^m - 1 is exact for m <= 53 and within 2^-58 relative beyond). The quotient E / Dh, Dh = E + 2,
 * is corrected once by its residual (fma), with the rounding error Dl of Dh from an error-free sum,
 * so that the division and E + 2 add no error. What remains are the roundings of r, expm1(r) and
 * E: within 1 ulp over the sweeps of contracts/array.toml.
 */
inline double tanh_f64(double x) {
    const double y = 2.0 * tanh_argument(x, kF64TanhLimit);
    const double sh = std::fma(y, kInvLn2, kExpShift);
    const double m = sh - kExpShift;
    const double r = std::fma(-m, kLn2Lo, std::fma(-m, kLn2Hi, y));
    constexpr const auto& piece = kExpm1Tail.pieces[0];
    const double s = std::fma(r, piece.scale, -piece.mid * piece.scale);
    const double h = r * Polynomial<piece.c.size()>{0.0, 1.0, piece.c}(s);
    const double em = std::fma(r, h, r);
    const double scale = exp2_from_shift(sh);
    const double e = std::fma(scale, em, scale - 1.0);
    const double dh = e + 2.0;
    const double dl = (std::fmax(e, 2.0) - dh) + std::fmin(e, 2.0);
    const double inverse = 1.0 / dh;
    const double q0 = e * inverse;
    const double residual = std::fma(-q0, dl, std::fma(-q0, dh, e));
    return std::copysign(std::fma(residual, inverse, q0), x);
}

/** tanh_f64 of two lanes, with the same operations in the same order. */
inline float64x2_t tanh_f64(float64x2_t x) {
    const float64x2_t limit = vdupq_n_f64(kF64TanhLimit);
    const float64x2_t shift = vdupq_n_f64(kExpShift);
    const float64x2_t one = vdupq_n_f64(1.0);
    const float64x2_t two = vdupq_n_f64(2.0);
    constexpr const auto& piece = kExpm1Tail.pieces[0];
    float64x2_t a = vabsq_f64(x);
    a = vbslq_f64(vcgtq_f64(a, limit), limit, a);
    const float64x2_t y = vmulq_f64(two, a);
    const float64x2_t sh = vfmaq_f64(shift, y, vdupq_n_f64(kInvLn2));
    const float64x2_t m = vsubq_f64(sh, shift);
    float64x2_t r = vfmsq_f64(y, m, vdupq_n_f64(kLn2Hi));
    r = vfmsq_f64(r, m, vdupq_n_f64(kLn2Lo));
    const float64x2_t s =
        vfmaq_f64(vdupq_n_f64(-piece.mid * piece.scale), r, vdupq_n_f64(piece.scale));
    float64x2_t p = vdupq_n_f64(piece.c.back());
    for (std::size_t i = piece.c.size() - 1; i-- > 0;) {
        p = vfmaq_f64(vdupq_n_f64(piece.c[i]), p, s);
    }
    const float64x2_t em = vfmaq_f64(r, r, vmulq_f64(r, p));
    const float64x2_t scale = vreinterpretq_f64_u64(vshlq_n_u64(vreinterpretq_u64_f64(sh), 52));
    const float64x2_t e = vfmaq_f64(vsubq_f64(scale, one), scale, em);
    const float64x2_t dh = vaddq_f64(e, two);
    const float64x2_t dl = vaddq_f64(vsubq_f64(vmaxnmq_f64(e, two), dh), vminnmq_f64(e, two));
    const float64x2_t inverse = vdivq_f64(one, dh);
    const float64x2_t q0 = vmulq_f64(e, inverse);
    const float64x2_t residual = vfmsq_f64(vfmsq_f64(e, q0, dh), q0, dl);
    return vbslq_f64(vdupq_n_u64(0x8000000000000000), x, vfmaq_f64(q0, residual, inverse));
}

struct TanhF64 {
    double operator()(double v) const { return tanh_f64(v); }
    void block(const double* x, double* out, std::int64_t n) const {
        std::int64_t i = 0;
        for (; i + 4 <= n; i += 4) {
            const float64x2_t v0 = vld1q_f64(x + i);
            const float64x2_t v1 = vld1q_f64(x + i + 2);
            vst1q_f64(out + i, tanh_f64(v0));
            vst1q_f64(out + i + 2, tanh_f64(v1));
        }
        for (; i < n; ++i) {
            out[i] = tanh_f64(x[i]);
        }
    }
};

// ---------------------------------------------------------------------------------------------
// float64 sine, cosine and hyperbolic sine and cosine in NEON lanes, for the complex functions.

/** sin and cos, or sinh and cosh, of two lanes. */
struct SinCos2 {
    float64x2_t sin;
    float64x2_t cos;
};

/** Below this magnitude sincos_lanes reduces its argument itself (as tan_f64_reduced). */
inline constexpr double kSinCosReduceLimit = 0x1p30;

/** Estrin's scheme (pyst::estrin) on coefficients that are already two-lane values. */
template <std::size_t N>
float64x2_t estrin_lanes(const std::array<float64x2_t, N>& c, float64x2_t s) {
    if constexpr (N == 1) {
        return c[0];
    } else {
        std::array<float64x2_t, (N + 1) / 2> d{};
        for (std::size_t i = 0; i < N / 2; ++i) {
            d[i] = vfmaq_f64(c[2 * i], c[2 * i + 1], s);
        }
        if constexpr (N % 2 == 1) {
            d[N / 2] = c[N - 1];
        }
        return estrin_lanes(d, vmulq_f64(s, s));
    }
}

/** The polynomial of a tools/approx.py piece at t in two lanes, by Estrin's scheme: its chains
 * are short, and only the first level adds constants (a register copy each, since the fused
 * multiply-add overwrites its addend). */
template <class Piece>
float64x2_t piece_lanes(const Piece& piece, float64x2_t t) {
    const float64x2_t s =
        vfmaq_f64(vdupq_n_f64(-piece.mid * piece.scale), t, vdupq_n_f64(piece.scale));
    std::array<float64x2_t, std::tuple_size_v<decltype(piece.c)>> c{};
    for (std::size_t i = 0; i < c.size(); ++i) {
        c[i] = vdupq_n_f64(piece.c[i]);
    }
    return estrin_lanes(c, s);
}

/**
 * sin y and cos y for |y| < kSinCosReduceLimit, within about 0.52 ulp each: y = k pi / 2 + r with
 * r as the double-double rh + rl of tan_f64_reduced's reduction, then sin r = rh + (rh^3 P(rh^2) +
 * rl (1 - rh^2 / 2)) and cos r = w + (e + rh^4 Q(rh^2) - rh rl), where w = 1 - rh^2 / 2 rounded,
 * e collects the rounding errors of w and of rh^2, and P, Q come from tools/approx.py (kSinTail,
 * kCosTail); both tails are below a third of the value, so that the final sum carries about one
 * rounding. The quadrant k mod 4 exchanges and negates the two. A zero keeps its sign in sin.
 */
inline SinCos2 sincos_lanes(float64x2_t y) {
    using F2 = float64x2_t;
    const F2 k = vrndnq_f64(vmulq_f64(y, vdupq_n_f64(kTwoOverPi)));
    const F2 ph = vmulq_f64(k, vdupq_n_f64(kHalfPiHi));
    const F2 pl = vfmaq_f64(vnegq_f64(ph), k, vdupq_n_f64(kHalfPiHi));
    const F2 qh = vmulq_f64(k, vdupq_n_f64(kHalfPiMid));
    const F2 ql = vfmaq_f64(vnegq_f64(qh), k, vdupq_n_f64(kHalfPiMid));
    // r = (y - ph) - (pl + qh) - (ql + k kHalfPiLo) by error-free sums; y - ph is exact.
    const F2 a = vsubq_f64(y, ph);
    const F2 th = vaddq_f64(pl, qh);
    const F2 tv = vsubq_f64(th, pl);
    const F2 tl = vaddq_f64(vsubq_f64(pl, vsubq_f64(th, tv)), vsubq_f64(qh, tv));
    const F2 r0 = vsubq_f64(a, th);
    const F2 rv = vsubq_f64(r0, a);
    const F2 re = vsubq_f64(vsubq_f64(a, vsubq_f64(r0, rv)), vaddq_f64(th, rv));
    const F2 lo = vsubq_f64(vsubq_f64(re, tl), vfmaq_f64(ql, k, vdupq_n_f64(kHalfPiLo)));
    const F2 rh = vaddq_f64(r0, lo);
    const F2 rl = vsubq_f64(lo, vsubq_f64(rh, r0));
    const F2 z = vmulq_f64(rh, rh);
    const F2 half_z = vmulq_f64(vdupq_n_f64(0.5), z);
    const F2 sin_tail =
        vfmaq_f64(vfmsq_f64(rl, half_z, rl), vmulq_f64(rh, z), piece_lanes(kSinTail.pieces[0], z));
    const F2 sin_r = vaddq_f64(rh, sin_tail);
    const F2 one = vdupq_n_f64(1.0);
    const F2 w = vsubq_f64(one, half_z);
    const F2 e = vsubq_f64(vsubq_f64(one, w), half_z);
    const F2 ez = vfmaq_f64(vnegq_f64(z), rh, rh);
    const F2 cos_tail = vfmaq_f64(vsubq_f64(e, vfmaq_f64(vmulq_f64(rh, rl), vdupq_n_f64(0.5), ez)),
                                  vmulq_f64(z, z), piece_lanes(kCosTail.pieces[0], z));
    const F2 cos_r = vaddq_f64(w, cos_tail);
    // The quadrant: odd k exchanges sin and cos, k mod 4 in {2, 3} negates sin and {1, 2} cos.
    const int64x2_t ki = vcvtq_s64_f64(k);
    const uint64x2_t swap = vtstq_s64(ki, vdupq_n_s64(1));
    const uint64x2_t sign_bit = vdupq_n_u64(0x8000000000000000);
    const uint64x2_t sin_sign = vandq_u64(vtstq_s64(ki, vdupq_n_s64(2)), sign_bit);
    const uint64x2_t cos_sign =
        vandq_u64(vtstq_s64(vaddq_s64(ki, vdupq_n_s64(1)), vdupq_n_s64(2)), sign_bit);
    F2 s = vbslq_f64(swap, cos_r, sin_r);
    F2 c = vbslq_f64(swap, sin_r, cos_r);
    s = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(s), sin_sign));
    c = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(c), cos_sign));
    return {vbslq_f64(vceqzq_f64(y), y, s), c};
}

/** Above this magnitude sinh_cosh_lanes does not apply (e^22 < 2^32 keeps 2^m - 1 exact). */
inline constexpr double kSinhCoshLimit = 22.0;

/**
 * sinh x and cosh x for |x| <= kSinhCoshLimit, within about 0.51 ulp each: E = expm1(|x|) as
 * the double-double Eh + El (the reduction and polynomial of tanh_f64 with the rounding errors of
 * r, of expm1(r) and of E kept; 2^m eh is exact and the sum with 2^m - 1 error-free), then
 * D = E + 1 and G = 1 / D as double-doubles (an error-free sum, and the reciprocal corrected by
 * its residual), sinh |x| = (E + E G) / 2 and cosh x = (D + G) / 2, each from an error-free sum
 * of its leading parts and rounded once.
 */
inline SinCos2 sinh_cosh_lanes(float64x2_t x) {
    using F2 = float64x2_t;
    constexpr const auto& piece = kExpm1Tail.pieces[0];
    const F2 one = vdupq_n_f64(1.0);
    const F2 a = vabsq_f64(x);
    const F2 shift = vdupq_n_f64(kExpShift);
    const F2 sh = vfmaq_f64(shift, a, vdupq_n_f64(kInvLn2));
    const F2 m = vsubq_f64(sh, shift);
    const F2 r1 = vfmsq_f64(a, m, vdupq_n_f64(kLn2Hi));
    const F2 rh = vfmsq_f64(r1, m, vdupq_n_f64(kLn2Lo));
    const F2 rl = vfmsq_f64(vsubq_f64(r1, rh), m, vdupq_n_f64(kLn2Lo));
    const F2 h = vmulq_f64(rh, piece_lanes(piece, rh));
    const F2 tail = vfmaq_f64(rl, rh, h);
    const F2 eh = vaddq_f64(rh, tail);
    const F2 el = vsubq_f64(tail, vsubq_f64(eh, rh));
    const F2 scale = vreinterpretq_f64_u64(vshlq_n_u64(vreinterpretq_u64_f64(sh), 52));
    const F2 s1 = vsubq_f64(scale, one);
    const F2 t = vmulq_f64(scale, eh);
    const F2 big_e = vaddq_f64(s1, t);
    const F2 small_e = vfmaq_f64(vsubq_f64(t, vsubq_f64(big_e, s1)), scale, el);
    const F2 dh = vaddq_f64(big_e, one);
    const F2 dl = vaddq_f64(
        vaddq_f64(vsubq_f64(vmaxnmq_f64(big_e, one), dh), vminnmq_f64(big_e, one)), small_e);
    const F2 g0 = vdivq_f64(one, dh);
    const F2 gl = vmulq_f64(g0, vfmsq_f64(vfmsq_f64(one, g0, dh), g0, dl));
    const F2 fh = vmulq_f64(big_e, g0);
    const F2 fl = vaddq_f64(vfmaq_f64(vnegq_f64(fh), big_e, g0),
                            vfmaq_f64(vmulq_f64(big_e, gl), small_e, g0));
    const F2 half = vdupq_n_f64(0.5);
    const F2 s_hi = vaddq_f64(big_e, fh);
    const F2 s_lo = vaddq_f64(vaddq_f64(vsubq_f64(big_e, s_hi), fh), vaddq_f64(small_e, fl));
    const F2 c_hi = vaddq_f64(dh, g0);
    const F2 c_lo = vaddq_f64(vaddq_f64(vsubq_f64(dh, c_hi), g0), vaddq_f64(dl, gl));
    const F2 sinh_a = vmulq_f64(half, vaddq_f64(s_hi, s_lo));
    return {vbslq_f64(vdupq_n_u64(0x8000000000000000), x, sinh_a),
            vmulq_f64(half, vaddq_f64(c_hi, c_lo))};
}

} // namespace pyst::detail
