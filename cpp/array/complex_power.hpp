// SPDX-License-Identifier: MIT
/**
 * @file
 * The complex power z^w of complex<double> and complex<float> (the operator **), within about
 * half an ulp of the modulus in each part, where the C++ standard library loses accuracy in
 * proportion to |w log z|.
 *
 * Two elements are evaluated at once in the float64 lanes of NEON registers. Integer exponents up
 * to 64 in magnitude take a compensated binary power (integer_kernel), every other exponent
 * exp(w log z) with log|z|, arg z, the real and imaginary parts of w log z and the final exp, cos
 * and sin all carried in double-double arithmetic (kernel). Special values and w = 1/2 go to
 * scalar code (power_rare). One element alone goes through the same kernels in both lanes, so the
 * value of an element depends neither on the layout of the arrays nor on its neighbours.
 * complex<float> is evaluated on its promoted parts and rounded once.
 */

#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <type_traits>

#include <arm_neon.h>

#include "array/complex_elementary.hpp"
#include "array/real_math.hpp"

namespace pyst::detail {

namespace complex_power {

#include "array/power_table.inc"

/** log 2 = kLn2Hi + kLn2Lo to a relative 2^-107 (mpmath at 200 bits). */
inline constexpr double kLn2Hi = 0x1.62e42fefa39efp-1;
inline constexpr double kLn2Lo = 0x1.abc9e3b39803fp-56;
/** Integer exponents up to this magnitude take integer_kernel. */
inline constexpr double kIntegerLimit = 64.0;

using F2 = float64x2_t;
using M2 = uint64x2_t;

/** A double-double hi + lo per lane. */
struct Pair2 {
    F2 hi;
    F2 lo;
};

inline F2 splat(double value) {
    return vdupq_n_f64(value);
}

/** a b + c with one rounding. */
inline F2 fma2(F2 a, F2 b, F2 c) {
    return vfmaq_f64(c, a, b);
}

/** a b exactly as hi + lo (fma). */
inline Pair2 two_product2(F2 a, F2 b) {
    F2 p = vmulq_f64(a, b);
    return {p, vfmaq_f64(vnegq_f64(p), a, b)};
}

/** a + b exactly as hi + lo (Knuth). */
inline Pair2 two_sum2(F2 a, F2 b) {
    F2 s = vaddq_f64(a, b);
    F2 v = vsubq_f64(s, a);
    return {s, vaddq_f64(vsubq_f64(a, vsubq_f64(s, v)), vsubq_f64(b, v))};
}

/** a + b exactly as hi + lo when a = 0 or the exponent of a is at least that of b (Dekker). */
inline Pair2 fast_two_sum2(F2 a, F2 b) {
    F2 s = vaddq_f64(a, b);
    return {s, vsubq_f64(b, vsubq_f64(s, a))};
}

/** x with its sign flipped in the lanes where `mask` has the sign bit set. */
inline F2 flip_sign(F2 x, M2 mask) {
    return vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(x), mask));
}

inline M2 lanes_not(M2 mask) {
    return vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(mask)));
}

/** True when either lane of the mask is set. */
inline bool any(M2 mask) {
    return vmaxvq_u32(vreinterpretq_u32_u64(mask)) != 0;
}

/** True when both lanes of the mask are set. */
inline bool all(M2 mask) {
    return vminvq_u32(vreinterpretq_u32_u64(mask)) != 0;
}

/** The first and the second double of rows p0 and p1, lane by lane. */
inline void gather_pairs(const double* p0, const double* p1, F2& first, F2& second) {
    F2 a = vld1q_f64(p0);
    F2 b = vld1q_f64(p1);
    first = vzip1q_f64(a, b);
    second = vzip2q_f64(a, b);
}

/** p0[0] and p1[0] in the two lanes. */
inline F2 gather(const double* p0, const double* p1) {
    return vcombine_f64(vld1_f64(p0), vld1_f64(p1));
}

/** 2^e for integer lanes -1022 <= e <= 1023, from the exponent bits. */
inline F2 power_of_two(int64x2_t e) {
    return vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(e, vdupq_n_s64(1023)), 52));
}

/**
 * log(x^2 + y^2) + offset log 2 for finite ax = |x|, ay = |y| with max(ax, ay) in
 * [2^-450, 2^450], as a double-double with an absolute error of about 2^-80 and a relative error
 * of about 2^-75 where |x^2 + y^2 - 1| < 2^-9.
 *
 * s = x^2 + y^2 is a double-double from exact squares (fma) and an error-free sum. s_hi = 2^k z
 * with z in [0.7057, 1.4114) by subtracting the bits of the table's offset; the table entry of z
 * gives c, with |z c - 1| <= 2^-9, and -log(c) as a double-double (tools/power_table.py). Then
 * log s = k log 2 - log c + log1p(r) with r = z c - 1 + c s_lo 2^-k: z c - 1 is exact as
 * (z c - 1) + fma error, since z c is within 2^-9 of 1 (Sterbenz). log1p(r) = r - r^2 / 2 + r^3
 * P(r) with the Taylor polynomial P to r^9 (truncation below 2^-93); r - r^2 / 2 is formed exactly,
 * and the low part r_lo of r enters through log1p'(r) = 1 / (1 + r) = 1 - r + r^2 to within
 * 2^-79. The entry around z = 1 has c = 1 exactly, so log s keeps its relative accuracy there,
 * where |log s| can be small (Tang, Table-driven implementation of the logarithm function in IEEE
 * floating-point arithmetic, ACM TOMS 16, 1990, with a double-double result).
 */
inline Pair2 log_norm2(F2 ax, F2 ay, F2 offset) {
    Pair2 xx = two_product2(ax, ax);
    Pair2 yy = two_product2(ay, ay);
    Pair2 s = two_sum2(xx.hi, yy.hi);
    F2 s_lo = s.lo + (xx.lo + yy.lo);
    M2 bits = vreinterpretq_u64_f64(s.hi);
    M2 t = vsubq_u64(bits, vdupq_n_u64(kLogOffset));
    M2 index = vandq_u64(vshrq_n_u64(t, 52 - kLogTableBits),
                         vdupq_n_u64((std::uint64_t{1} << kLogTableBits) - 1));
    int64x2_t k = vshrq_n_s64(vreinterpretq_s64_u64(t), 52);
    F2 z = vreinterpretq_f64_u64(
        vsubq_u64(bits, vandq_u64(t, vdupq_n_u64(std::uint64_t{0xfff} << 52))));
    const double* e0 = kLogTable[vgetq_lane_u64(index, 0)];
    const double* e1 = kLogTable[vgetq_lane_u64(index, 1)];
    F2 c, log_hi;
    gather_pairs(e0, e1, c, log_hi);
    F2 log_lo = gather(e0 + 2, e1 + 2);
    Pair2 p = two_product2(z, c);
    F2 rh = p.hi - splat(1.0);
    F2 rl = fma2(s_lo * power_of_two(vnegq_s64(k)), c, p.lo);
    Pair2 h = two_product2(splat(0.5) * rh, rh);
    Pair2 a = fast_two_sum2(rh, -h.hi);
    // 1/3 - r/4 + r^2/5 - r^3/6 + r^4/7 - r^5/8 + r^6/9 by Estrin's scheme.
    F2 r2 = rh * rh;
    F2 r4 = r2 * r2;
    F2 q0 = fma2(rh, splat(-1.0 / 4), splat(1.0 / 3));
    F2 q1 = fma2(rh, splat(-1.0 / 6), splat(1.0 / 5));
    F2 q2 = fma2(rh, splat(-1.0 / 8), splat(1.0 / 7));
    F2 poly = fma2(r4, fma2(r2, splat(1.0 / 9), q2), fma2(r2, q1, q0));
    F2 tail = r2 * rh * poly;
    F2 low = ((a.lo - h.lo) + tail) + rl * fma2(rh, rh - splat(1.0), splat(1.0));
    F2 kk = vcvtq_f64_s64(k) + offset;
    Pair2 kl = two_product2(kk, splat(kLn2Hi));
    // |k log 2| >= 0.69 > |log c| when k != 0, and |log c| > |r| beside the entry with c = 1.
    Pair2 b = fast_two_sum2(kl.hi, log_hi);
    Pair2 d = fast_two_sum2(b.hi, a.hi);
    F2 rest = ((b.lo + d.lo) + (kl.lo + fma2(kk, splat(kLn2Lo), log_lo))) + low;
    return fast_two_sum2(d.hi, rest);
}

/**
 * arg(x + iy) = atan2(y, x) for finite x, y, not both zero, with ax = |x| and ay = |y|, as a
 * double-double with an absolute error of about 2^-80 and a relative error of about 2^-75 where
 * it is small.
 *
 * With p = min(ax, ay) and q = max(ax, ay), atan(p / q) = atan(c) + atan(r) for the table point
 * c = j / 128 nearest to p / q (taken to about 2^-16) and r = (p - c q) / (q + c p), so that
 * |r| <= 2^-8 (1 + 2^-8); p - c q is exact up to the fma error of c q (Sterbenz), q + c p a
 * double-double, and r their quotient corrected once. atan(r) = r + r^3 Q(r^2) with the Taylor
 * polynomial Q to r^9 (truncation below 2^-91), and
 * atan(c) is a double-double (tools/power_table.py). The octant is restored from pi / 2 and pi as
 * double-doubles and the sign of y, so that a zero y keeps the sign rules of atan2.
 */
inline Pair2 arg2(F2 x, F2 y, F2 ax, F2 ay) {
    M2 swap = vcgtq_f64(ay, ax);
    F2 p = vbslq_f64(swap, ax, ay);
    F2 q = vbslq_f64(swap, ay, ax);
    // The table point needs p / q only to about 2^-16: a reciprocal estimate and one Newton step.
    F2 rq = vrecpeq_f64(q);
    rq = rq * vrecpsq_f64(q, rq);
    int64x2_t j = vcvtq_s64_f64(fma2(p * rq, splat(128.0), splat(0.5)));
    F2 c = vcvtq_f64_s64(j) * splat(0x1p-7);
    Pair2 cq = two_product2(c, q);
    F2 nh = p - cq.hi;
    Pair2 cp = two_product2(c, p);
    Pair2 d = fast_two_sum2(q, cp.hi);
    F2 dl = d.lo + cp.lo;
    F2 inverse = splat(1.0) / d.hi;
    F2 rh = nh * inverse;
    F2 rl = ((fma2(-rh, d.hi, nh) - cq.lo) - rh * dl) * inverse;
    F2 r2 = rh * rh;
    F2 r4 = r2 * r2;
    F2 poly = fma2(r4, fma2(r2, splat(1.0 / 9), splat(-1.0 / 7)),
                   fma2(r2, splat(1.0 / 5), splat(-1.0 / 3)));
    F2 tail = rh * r2 * poly;
    F2 atan_hi, atan_lo;
    gather_pairs(kAtanTable[vgetq_lane_s64(j, 0)], kAtanTable[vgetq_lane_s64(j, 1)], atan_hi,
                 atan_lo);
    // atan(c) >= 2^-7 > |r| unless c = 0.
    Pair2 e = fast_two_sum2(atan_hi, rh);
    Pair2 t = fast_two_sum2(e.hi, e.lo + ((atan_lo + rl) + tail));
    // arg = base + sign t with (base, sign) = (0, 1), (pi / 2, -1), (pi, -1), (pi / 2, 1) for
    // x >= 0 or x < 0 (including -0) and |y| <= |x| or |y| > |x|; t <= pi / 4 < base.
    M2 sign = vdupq_n_u64(std::uint64_t{1} << 63);
    M2 negative_x = vcltzq_s64(vreinterpretq_s64_f64(x));
    F2 base_hi = vbslq_f64(swap, splat(kHalfPiHi),
                           vbslq_f64(negative_x, splat(2.0 * kHalfPiHi), splat(0.0)));
    F2 base_lo = vbslq_f64(swap, splat(kHalfPiMid),
                           vbslq_f64(negative_x, splat(2.0 * kHalfPiMid), splat(0.0)));
    M2 flip = vandq_u64(veorq_u64(negative_x, swap), sign);
    Pair2 b = fast_two_sum2(base_hi, flip_sign(t.hi, flip));
    Pair2 result = fast_two_sum2(b.hi, b.lo + (base_lo + flip_sign(t.lo, flip)));
    M2 y_sign = vandq_u64(vreinterpretq_u64_f64(y), sign);
    return {flip_sign(result.hi, y_sign), flip_sign(result.lo, y_sign)};
}

/**
 * x and y of the lanes of `extreme` scaled by 2^-e, e the exponent of max(|x|, |y|), and 2 e in
 * offset: log|z| = e log 2 + log|z 2^-e| and arg z = arg(z 2^-e), with exact scaling.
 */
[[gnu::noinline]] inline void scale_extreme(F2& x, F2& y, F2& offset, M2 extreme) {
    double xs[2], ys[2], es[2] = {0.0, 0.0};
    vst1q_f64(xs, x);
    vst1q_f64(ys, y);
    bool scaled[2] = {vgetq_lane_u64(extreme, 0) != 0, vgetq_lane_u64(extreme, 1) != 0};
    for (int k = 0; k < 2; ++k) {
        if (scaled[k]) {
            int e = std::ilogb(std::fmax(std::fabs(xs[k]), std::fabs(ys[k])));
            xs[k] = std::scalbn(xs[k], -e);
            ys[k] = std::scalbn(ys[k], -e);
            es[k] = 2.0 * e;
        }
    }
    x = vld1q_f64(xs);
    y = vld1q_f64(ys);
    offset = vld1q_f64(es);
}

/**
 * exp(R) = 2^e (e_hi + e_lo) for a double-double R with |R| clamped to 1600 (rh is the clamped
 * high part): R = (128 e + j) log(2) / 128 + x with |x| <= 2^-8.5, the product with log(2) / 128
 * exact, e_hi the table value 2^(j / 128) and e_lo its low part plus e_hi (exp(x) - 1), exp(x) - 1
 * a Taylor polynomial to x^6 (truncation below 2^-66) (Tang, Table-driven implementation of the
 * exponential function in IEEE floating-point arithmetic, ACM TOMS 15, 1989).
 */
[[gnu::always_inline]] inline void exp_parts(Pair2 r, F2& rh, F2& e_hi, F2& e_lo, int64x2_t& e) {
    constexpr double kL1 = kLn2Hi / 128, kL2 = kLn2Lo / 128;
    rh = vminq_f64(vmaxq_f64(r.hi, splat(-1600.0)), splat(1600.0));
    F2 kf = vrndnq_f64(rh * splat(128.0 / kLn2Hi));
    Pair2 pk = two_product2(kf, splat(kL1));
    // rh - pk.hi is exact (Sterbenz); the low part, up to ulp(R) / 2, joins it before the
    // polynomial, so that only the product of exp(x) - 1 with a rounding error is dropped.
    Pair2 xs = two_sum2(rh - pk.hi, (r.lo - pk.lo) - kf * splat(kL2));
    F2 xh = xs.hi;
    F2 x2 = xh * xh;
    // 1/2 + x/6 + x^2/24 + x^3/120 + x^4/720 by Estrin's scheme.
    F2 exp_poly = fma2(x2, fma2(x2, splat(1.0 / 720), fma2(xh, splat(1.0 / 120), splat(1.0 / 24))),
                       fma2(xh, splat(1.0 / 6), splat(0.5)));
    F2 q = fma2(x2, exp_poly, xh) + xs.lo;
    int64x2_t ki = vcvtq_s64_f64(kf);
    M2 jx = vandq_u64(vreinterpretq_u64_s64(ki), vdupq_n_u64(127));
    F2 e_tab;
    gather_pairs(kExpTable[vgetq_lane_u64(jx, 0)], kExpTable[vgetq_lane_u64(jx, 1)], e_hi, e_tab);
    e_lo = fma2(e_hi, q, e_tab);
    e = vshrq_n_s64(ki, 7);
}

/**
 * re 2^e and im 2^e: one exact scaling (or one rounding of a subnormal part) while |e| <= 1022,
 * that is |rh| <= 708, and four otherwise, 2^q 2^q 2^q 2^(e - 3q) with q = floor(e / 4), whose
 * factors are normal and whose products are exact until a part overflows or turns subnormal.
 */
[[gnu::always_inline]] inline void scale_parts(F2 rh, int64x2_t e, F2& re, F2& im) {
    if (any(vcgtq_f64(vabsq_f64(rh), splat(708.0)))) [[unlikely]] {
        int64x2_t quarter = vshrq_n_s64(e, 2);
        F2 scale = power_of_two(quarter);
        F2 last = power_of_two(vsubq_s64(vsubq_s64(e, quarter), vshlq_n_s64(quarter, 1)));
        re = (((re * scale) * scale) * scale) * last;
        im = (((im * scale) * scale) * scale) * last;
    } else {
        F2 scale = power_of_two(e);
        re = re * scale;
        im = im * scale;
    }
}

/**
 * z^w = exp(R) (cos I + i sin I) for both lanes, with R = Re(w log z) = u log|z| - v arg z and
 * I = Im(w log z) = u arg z + v log|z|. Returns the lanes that are rare: a non-finite part of z
 * or w, z = 0, and R = nan; their lanes of re and im are not meaningful.
 *
 * log|z| and arg z come from log_norm2 and arg2 (after scaling z by a power of two where
 * max(|x|, |y|) lies outside [2^-450, 2^450]), and R and I are formed from exact products and
 * error-free sums. Their absolute errors become the relative error of the result; they stay near
 * 2^-75 (|u| + |v|) |log z| + 2^-100 (|R| + |I|).
 *
 * I is reduced modulo pi / 64 with pi / 64 in three float64 parts, the first product exact (fma)
 * and its subtraction exact (Sterbenz): I = n pi / 64 + t with |t| <= pi / 128 as a
 * double-double, with the absolute accuracy of I while |I| < 2^40 (Cody and Waite, Software
 * Manual for the Elementary Functions, 1980, chapter 8). sin and cos of t are Taylor polynomials
 * to t^7 and t^8 (truncation below 2^-66 and 2^-75 relative to the result), and those of
 * n pi / 64 come from a table of double-doubles (tools/power_table.py): sin(I) =
 * S + (S (cos t - 1) + C sin t) and cos(I) = C + (C (cos t - 1) - S sin t), whose corrections
 * are below 2^-6 and accurate to 2^-59.
 *
 * exp(R) comes from exp_parts. Each part of the result is one double-double product of the table
 * values and corrections, rounded once and scaled by scale_parts, so that a part overflows to
 * infinity or turns subnormal with a single rounding, and a part whose factor cos(I) or sin(I) is
 * small stays finite where it is (Muller, Elementary Functions, 3rd ed. 2016, chapter 6). Each part
 * is then within about half an ulp of the modulus plus the errors of R and I. Beyond |R| = 1600,
 * where every nonzero part overflows or vanishes, the result is the infinity or zero of exp(R)
 * times cos(I) and sin(I), with a zero part where the factor is zero.
 */
[[gnu::always_inline]] inline M2 kernel(F2 x, F2 y, F2 u, F2 v, F2& re, F2& im) {
    F2 ax = vabsq_f64(x), ay = vabsq_f64(y);
    F2 m = vmaxq_f64(ax, ay);
    F2 big = splat(0x1.fffffffffffffp+1023);
    M2 finite = vandq_u64(vandq_u64(vcleq_f64(m, big), vcgtzq_f64(m)),
                          vandq_u64(vcleq_f64(vabsq_f64(u), big), vcleq_f64(vabsq_f64(v), big)));
    F2 offset = splat(0.0);
    M2 extreme = vandq_u64(
        finite, lanes_not(vandq_u64(vcgeq_f64(m, splat(0x1p-450)), vcleq_f64(m, splat(0x1p450)))));
    if (any(extreme)) [[unlikely]] {
        scale_extreme(x, y, offset, extreme);
        ax = vabsq_f64(x);
        ay = vabsq_f64(y);
    }
    Pair2 l = log_norm2(ax, ay, offset);
    F2 a_hi = splat(0.5) * l.hi, a_lo = splat(0.5) * l.lo;
    Pair2 b = arg2(x, y, ax, ay);
    Pair2 ua = two_product2(u, a_hi);
    Pair2 vb = two_product2(v, b.hi);
    Pair2 ub = two_product2(u, b.hi);
    Pair2 va = two_product2(v, a_hi);
    Pair2 rs = two_sum2(ua.hi, -vb.hi);
    Pair2 is = two_sum2(ub.hi, va.hi);
    F2 rl = rs.lo + ((ua.lo - vb.lo) + fma2(u, a_lo, -(v * b.lo)));
    F2 il = is.lo + ((ub.lo + va.lo) + fma2(u, b.lo, v * a_lo));
    Pair2 r = fast_two_sum2(rs.hi, rl);
    Pair2 i = fast_two_sum2(is.hi, il);

    // The angle: I = n pi / 64 + t, and the table row of n mod 128.
    constexpr double kP1 = kHalfPiHi / 32, kP2 = kHalfPiMid / 32, kP3 = kHalfPiLo / 32;
    F2 n = vrndnq_f64(i.hi * splat(32.0 * kTwoOverPi));
    Pair2 pn = two_product2(n, splat(kP1));
    Pair2 angle = two_sum2(i.hi - pn.hi, (i.lo - pn.lo) - fma2(n, splat(kP2), n * splat(kP3)));
    M2 row = vandq_u64(vreinterpretq_u64_s64(vcvtq_s64_f64(n)), vdupq_n_u64(127));
    const double* s0 = kSinCosTable[vgetq_lane_u64(row, 0)];
    const double* s1 = kSinCosTable[vgetq_lane_u64(row, 1)];
    F2 sh, sl, ch, cl;
    gather_pairs(s0, s1, sh, sl);
    gather_pairs(s0 + 2, s1 + 2, ch, cl);
    F2 t = angle.hi, t2 = t * t;
    F2 sin_poly = fma2(t2, fma2(t2, splat(-1.0 / 5040), splat(1.0 / 120)), splat(-1.0 / 6));
    F2 sin_t = t + (angle.lo + t * t2 * sin_poly);
    F2 cos_poly = fma2(t2 * t2, fma2(t2, splat(1.0 / 40320), splat(-1.0 / 720)),
                       fma2(t2, splat(1.0 / 24), splat(-0.5)));
    F2 cos_m1 = fma2(t2, cos_poly, -(t * angle.lo));
    F2 sin_lo = sl + fma2(sh, cos_m1, ch * sin_t);
    F2 cos_lo = cl + fma2(ch, cos_m1, -(sh * sin_t));

    F2 rh, e_hi, e_lo;
    int64x2_t e;
    exp_parts(r, rh, e_hi, e_lo, e);
    Pair2 pr = two_product2(e_hi, ch);
    Pair2 pi = two_product2(e_hi, sh);
    re = pr.hi + (pr.lo + fma2(e_hi, cos_lo, e_lo * (ch + cos_lo)));
    im = pi.hi + (pi.lo + fma2(e_hi, sin_lo, e_lo * (sh + sin_lo)));
    scale_parts(rh, e, re, im);
    M2 huge = vcgtq_f64(vabsq_f64(r.hi), splat(1600.0));
    if (any(huge)) [[unlikely]] {
        F2 limit =
            vbslq_f64(vcgtzq_f64(r.hi), splat(std::numeric_limits<double>::infinity()), splat(0.0));
        F2 cosine = ch + cos_lo, sine = sh + sin_lo;
        F2 huge_re = vbslq_f64(vceqzq_f64(cosine), cosine, limit * cosine);
        F2 huge_im = vbslq_f64(vceqzq_f64(sine), sine, limit * sine);
        re = vbslq_f64(huge, huge_re, re);
        im = vbslq_f64(huge, huge_im, im);
    }
    M2 ok = vandq_u64(finite, vceqq_f64(r.hi, r.hi));
    return lanes_not(ok);
}

/**
 * x^u for positive real bases 2^-450 <= x <= 2^450 and finite real exponents (y and v zero):
 * exp(u log x) with log x and u log x as double-doubles (log_norm2) and exp_parts, rounded once,
 * the imaginary part the zero of sin(u arg z + v log x), u (+-0) + v (+-1). Beyond R = +-1600 the
 * real part is the infinity or zero of exp(R).
 */
[[gnu::always_inline]] inline void real_kernel(F2 x, F2 y, F2 u, F2 v, F2& re, F2& im) {
    Pair2 l = log_norm2(x, splat(0.0), splat(0.0));
    Pair2 ua = two_product2(u, splat(0.5) * l.hi);
    Pair2 r = fast_two_sum2(ua.hi, fma2(u, splat(0.5) * l.lo, ua.lo));
    F2 rh, e_hi, e_lo;
    int64x2_t e;
    exp_parts(r, rh, e_hi, e_lo, e);
    re = e_hi + e_lo;
    F2 unused = splat(0.0);
    scale_parts(rh, e, re, unused);
    M2 huge = vcgtq_f64(vabsq_f64(r.hi), splat(1600.0));
    if (any(huge)) [[unlikely]] {
        F2 limit =
            vbslq_f64(vcgtzq_f64(r.hi), splat(std::numeric_limits<double>::infinity()), splat(0.0));
        re = vbslq_f64(huge, limit, re);
    }
    F2 log_sign = vbslq_f64(vcltq_f64(x, splat(1.0)), splat(-1.0), splat(1.0));
    im = u * y + v * log_sign;
}

/** (p + e) (q + f) to first order in the error terms e and f, with p q formed exactly. */
inline void multiply_compensated(F2 pr, F2 pi, F2 er, F2 ei, F2 qr, F2 qi, F2 fr, F2 fi, F2& rr,
                                 F2& ri, F2& gr, F2& gi) {
    Pair2 a = two_product2(pr, qr);
    Pair2 b = two_product2(pi, qi);
    Pair2 c = two_product2(pr, qi);
    Pair2 d = two_product2(pi, qr);
    Pair2 sr = two_sum2(a.hi, -b.hi);
    Pair2 si = two_sum2(c.hi, d.hi);
    rr = sr.hi;
    ri = si.hi;
    gr = (sr.lo + (a.lo - b.lo)) + fma2(pr, fr, fma2(er, qr, -fma2(pi, fi, ei * qi)));
    gi = (si.lo + (c.lo + d.lo)) + fma2(pr, fi, fma2(er, qi, fma2(pi, fr, ei * qr)));
}

/**
 * z^n for integer exponents |n| <= kIntegerLimit, by binary powering from the right, every square
 * and product carried as a complex value plus a complex error term: the products of the values
 * are formed exactly (fma, error-free sums) and the error terms follow to first order. The result
 * p + e is within a relative n^2 2^-104 or so of z^n before its final rounding: a compensated
 * power (Graillat, Accurate floating-point product and exponentiation, IEEE TC 58, 2009). For
 * n < 0 the reciprocal of p is a quotient corrected once by its exact residual (fma), and
 * 1 / (p + e) = q - q^2 e. Exact for n = 0 and n = 1.
 *
 * With Uniform, both lanes have the exponent `count` (negative when `negative_all`); otherwise
 * each lane has its own |n| in `counts` and sign in `negative`, and a lane whose bit is clear keeps
 * its partial result, so that both lanes run the same steps. Either way a lane gets the same value
 * for the same z and n.
 *
 * Returns the lanes it cannot serve: those whose z^|n| lies outside [2^-960, 2^960] (or
 * [2^-500, 2^500] for n < 0), where error terms could underflow or the reciprocal's squares leave
 * the range, which includes z = 0 and non-finite z.
 */
template <bool Uniform>
[[gnu::always_inline]] inline M2 integer_kernel(F2 x, F2 y, M2 counts, M2 negative,
                                                std::uint64_t count, bool negative_all, F2& re,
                                                F2& im) {
    if constexpr (!Uniform) {
        count = std::max(vgetq_lane_u64(counts, 0), vgetq_lane_u64(counts, 1));
    }
    int steps = std::bit_width(count);
    F2 zero = splat(0.0);
    F2 pr = splat(1.0), pi = zero, er = zero, ei = zero;
    F2 br = x, bi = y, fr = zero, fi = zero;
    // The lowest set bit of n copies the power of z instead of multiplying 1 by it.
    M2 started = vdupq_n_u64(0);
    bool started_all = false;
    for (int k = 0; k < steps; ++k) {
        if constexpr (Uniform) {
            if (((count >> k) & 1U) != 0) {
                if (started_all) {
                    multiply_compensated(pr, pi, er, ei, br, bi, fr, fi, pr, pi, er, ei);
                } else {
                    pr = br;
                    pi = bi;
                    er = fr;
                    ei = fi;
                    started_all = true;
                }
            }
        } else {
            M2 bit = vtstq_u64(counts, vdupq_n_u64(std::uint64_t{1} << k));
            M2 first = vbicq_u64(bit, started);
            M2 again = vandq_u64(bit, started);
            if (any(again)) {
                F2 mr, mi, gr, gi;
                multiply_compensated(pr, pi, er, ei, br, bi, fr, fi, mr, mi, gr, gi);
                pr = vbslq_f64(again, mr, pr);
                pi = vbslq_f64(again, mi, pi);
                er = vbslq_f64(again, gr, er);
                ei = vbslq_f64(again, gi, ei);
            }
            pr = vbslq_f64(first, br, pr);
            pi = vbslq_f64(first, bi, pi);
            er = vbslq_f64(first, fr, er);
            ei = vbslq_f64(first, fi, ei);
            started = vorrq_u64(started, bit);
        }
        if (k + 1 < steps) {
            Pair2 rr = two_product2(br, br);
            Pair2 ii = two_product2(bi, bi);
            Pair2 ri = two_product2(splat(2.0) * br, bi);
            Pair2 real = two_sum2(rr.hi, -ii.hi);
            F2 nfr = (real.lo + (rr.lo - ii.lo)) + splat(2.0) * fma2(br, fr, -(bi * fi));
            F2 nfi = ri.lo + splat(2.0) * fma2(br, fi, bi * fr);
            br = real.hi;
            bi = ri.hi;
            fr = nfr;
            fi = nfi;
        }
    }
    F2 m = vmaxq_f64(vabsq_f64(pr), vabsq_f64(pi));
    if constexpr (Uniform) {
        negative = vdupq_n_u64(negative_all ? ~std::uint64_t{0} : 0);
    }
    F2 low = vbslq_f64(negative, splat(0x1p-500), splat(0x1p-960));
    F2 high = vbslq_f64(negative, splat(0x1p500), splat(0x1p960));
    M2 ok = vandq_u64(vcgeq_f64(m, low), vcleq_f64(m, high));
    re = pr + er;
    im = pi + ei;
    if (Uniform ? negative_all : any(negative)) {
        Pair2 cc = two_product2(pr, pr);
        Pair2 dd = two_product2(pi, pi);
        Pair2 den = two_sum2(cc.hi, dd.hi);
        F2 dl = den.lo + (cc.lo + dd.lo);
        F2 inverse = splat(1.0) / den.hi;
        F2 qr = pr * inverse;
        qr = fma2(fma2(-qr, den.hi, pr) - qr * dl, inverse, qr);
        F2 qi = -pi * inverse;
        qi = fma2(fma2(-qi, den.hi, -pi) - qi * dl, inverse, qi);
        F2 sr = qr * er - qi * ei;
        F2 si = qr * ei + qi * er;
        re = vbslq_f64(negative, qr - (qr * sr - qi * si), re);
        im = vbslq_f64(negative, qi - (qr * si + qi * sr), im);
    }
    return lanes_not(ok);
}

/**
 * integer_kernel for the lanes of `retry` whose z is finite and nonzero but whose power left the
 * kernel's range: z = 2^k z' with 1 <= |z'| < 2 in its larger part, z'^n from integer_kernel
 * (whose range it cannot leave for |n| <= 64), and the parts scaled by 2^(k n) with one rounding.
 * Unlike exp(n log z), this keeps the parts of a result whose modulus overflows or underflows
 * while a part does not. Writes the lanes it serves into re and im and returns them.
 */
inline M2 integer_scaled(F2 x, F2 y, F2 n, M2 counts, M2 retry, F2& re, F2& im) {
    double xs[2], ys[2], rs[2], is[2];
    int shift[2] = {0, 0};
    std::uint64_t served[2] = {0, 0};
    vst1q_f64(xs, x);
    vst1q_f64(ys, y);
    vst1q_f64(rs, re);
    vst1q_f64(is, im);
    double ns[2] = {vgetq_lane_f64(n, 0), vgetq_lane_f64(n, 1)};
    bool use[2] = {vgetq_lane_u64(retry, 0) != 0, vgetq_lane_u64(retry, 1) != 0};
    for (int k = 0; k < 2; ++k) {
        double m = std::fmax(std::fabs(xs[k]), std::fabs(ys[k]));
        if (use[k] && m > 0 && std::isfinite(m)) {
            int e = std::ilogb(m);
            xs[k] = std::scalbn(xs[k], -e);
            ys[k] = std::scalbn(ys[k], -e);
            shift[k] = e * static_cast<int>(ns[k]);
            served[k] = ~std::uint64_t{0};
        }
    }
    F2 sr, si;
    integer_kernel<false>(vld1q_f64(xs), vld1q_f64(ys), counts, vcltzq_f64(n), 0, false, sr, si);
    double srs[2], sis[2];
    vst1q_f64(srs, sr);
    vst1q_f64(sis, si);
    for (int k = 0; k < 2; ++k) {
        if (served[k] != 0) {
            rs[k] = std::ldexp(srs[k], shift[k]);
            is[k] = std::ldexp(sis[k], shift[k]);
        }
    }
    re = vld1q_f64(rs);
    im = vld1q_f64(is);
    return vld1q_u64(served);
}

/**
 * z^w for both lanes: integer_kernel where w is an integer up to kIntegerLimit in magnitude
 * (integer_scaled where its result leaves the kernel's range), real_kernel for other real
 * exponents of positive real bases, kernel elsewhere. Returns the lanes to recompute with
 * power_rare: those that kernel marks, and w = 1/2.
 */
[[gnu::always_inline]] inline M2 evaluate(F2 x, F2 y, F2 u, F2 v, F2& re, F2& im) {
    M2 real_w = vceqzq_f64(v);
    if (!any(real_w)) {
        return kernel(x, y, u, v, re, im);
    }
    M2 integer = vandq_u64(real_w, vandq_u64(vceqq_f64(vrndq_f64(u), u),
                                             vcleq_f64(vabsq_f64(u), splat(kIntegerLimit))));
    M2 half = vandq_u64(real_w, vceqq_f64(u, splat(0.5)));
    M2 positive = vandq_u64(vandq_u64(real_w, vceqzq_f64(y)),
                            vandq_u64(vcgeq_f64(x, splat(0x1p-450)), vcleq_f64(x, splat(0x1p450))));
    positive = vandq_u64(positive, vcleq_f64(vabsq_f64(u), splat(0x1.fffffffffffffp+1023)));
    M2 real = vbicq_u64(vbicq_u64(positive, integer), half);
    if (!any(vorrq_u64(integer, real))) {
        if (all(half)) {
            re = splat(0.0);
            im = splat(0.0);
            return half;
        }
        return vorrq_u64(kernel(x, y, u, v, re, im), half);
    }
    re = splat(0.0);
    im = splat(0.0);
    M2 served = vdupq_n_u64(0);
    if (any(integer)) {
        F2 n = vbslq_f64(integer, u, splat(0.0));
        M2 counts = vreinterpretq_u64_s64(vcvtq_s64_f64(vabsq_f64(n)));
        served = vbicq_u64(integer,
                           integer_kernel<false>(x, y, counts, vcltzq_f64(n), 0, false, re, im));
        M2 retry = vbicq_u64(integer, served);
        if (any(retry)) [[unlikely]] {
            served = vorrq_u64(served, integer_scaled(x, y, n, counts, retry, re, im));
        }
    }
    if (any(real)) {
        F2 rr, ri;
        real_kernel(x, y, u, v, rr, ri);
        re = vbslq_f64(real, rr, re);
        im = vbslq_f64(real, ri, im);
        served = vorrq_u64(served, real);
    }
    if (all(served)) {
        return vdupq_n_u64(0);
    }
    F2 gr, gi;
    M2 rare = vorrq_u64(kernel(x, y, u, v, gr, gi), half);
    re = vbslq_f64(served, re, gr);
    im = vbslq_f64(served, im, gi);
    return vbicq_u64(rare, served);
}

/**
 * z^w for complex<double> where evaluate leaves the element: w = 1/2 by the square root, other
 * special values through the standard library (C99 Annex G).
 */
inline std::complex<double> power_rare(std::complex<double> z, std::complex<double> w) {
    if (w.imag() == 0 && w.real() == 0.5) {
        return complex_sqrt(z);
    }
    return std::pow(z, w);
}

/** z^w for complex<double>: evaluate in both lanes, or power_rare. */
inline std::complex<double> power(std::complex<double> z, std::complex<double> w) {
    F2 re, im;
    M2 rare = evaluate(splat(z.real()), splat(z.imag()), splat(w.real()), splat(w.imag()), re, im);
    if (vgetq_lane_u64(rare, 0) != 0) {
        return power_rare(z, w);
    }
    return {vgetq_lane_f64(re, 0), vgetq_lane_f64(im, 0)};
}

/** power_rare on the promoted parts of complex<float>, rounded once. */
inline std::complex<float> power_rare_float(std::complex<float> z, std::complex<float> w) {
    std::complex<double> r =
        power_rare({static_cast<double>(z.real()), static_cast<double>(z.imag())},
                   {static_cast<double>(w.real()), static_cast<double>(w.imag())});
    return complex_elementary::narrow<float>(r.real(), r.imag());
}

/**
 * z^w for complex<float>: evaluate on the promoted parts, whose errors are far below a float ulp,
 * rounded once; or power_rare_float.
 */
inline std::complex<float> power_float(std::complex<float> z, std::complex<float> w) {
    F2 re, im;
    M2 rare = evaluate(splat(static_cast<double>(z.real())), splat(static_cast<double>(z.imag())),
                       splat(static_cast<double>(w.real())), splat(static_cast<double>(w.imag())),
                       re, im);
    if (vgetq_lane_u64(rare, 0) != 0) {
        return power_rare_float(z, w);
    }
    return {static_cast<float>(vgetq_lane_f64(re, 0)), static_cast<float>(vgetq_lane_f64(im, 0))};
}

/** Two complex values as their real and imaginary parts in float64 lanes. */
template <class P>
float64x2x2_t load_two(const std::complex<P>* p) {
    if constexpr (std::is_same_v<P, double>) {
        return vld2q_f64(reinterpret_cast<const double*>(p));
    } else {
        float32x2x2_t f = vld2_f32(reinterpret_cast<const float*>(p));
        return {{vcvt_f64_f32(f.val[0]), vcvt_f64_f32(f.val[1])}};
    }
}

/** One complex value in both lanes. */
template <class P>
float64x2x2_t load_one(const std::complex<P>* p) {
    return {{splat(static_cast<double>(p->real())), splat(static_cast<double>(p->imag()))}};
}

template <class P>
void store_two(std::complex<P>* p, F2 re, F2 im) {
    if constexpr (std::is_same_v<P, double>) {
        vst2q_f64(reinterpret_cast<double*>(p), (float64x2x2_t{{re, im}}));
    } else {
        vst2_f32(reinterpret_cast<float*>(p),
                 (float32x2x2_t{{vcvt_f32_f64(re), vcvt_f32_f64(im)}}));
    }
}

/**
 * out[i] = a[i a_step]^b[i b_step] for i < n and steps 0 or 1, with the values of power or
 * power_float element by element; out may coincide with a or b.
 */
template <class P>
void power_block(const std::complex<P>* a, std::int64_t a_step, const std::complex<P>* b,
                 std::int64_t b_step, std::complex<P>* out, std::int64_t n) {
    using C = std::complex<P>;
    auto one = [](C z, C w) {
        if constexpr (std::is_same_v<P, double>) {
            return power(z, w);
        } else {
            return power_float(z, w);
        }
    };
    auto rare_one = [](C z, C w) {
        if constexpr (std::is_same_v<P, double>) {
            return power_rare(z, w);
        } else {
            return power_rare_float(z, w);
        }
    };
    auto lane = [](F2 re, F2 im, int k) {
        double r = k == 0 ? vgetq_lane_f64(re, 0) : vgetq_lane_f64(re, 1);
        double i = k == 0 ? vgetq_lane_f64(im, 0) : vgetq_lane_f64(im, 1);
        return C(static_cast<P>(r), static_cast<P>(i));
    };
    // Stores elements i and i + 1, recomputing those marked in `redo` with `fallback` from inputs
    // that are not yet overwritten.
    auto finish = [&](std::int64_t i, M2 redo, F2 re, F2 im, auto fallback) {
        if (any(redo)) [[unlikely]] {
            C r0 = vgetq_lane_u64(redo, 0) != 0 ? fallback(a[i * a_step], b[i * b_step])
                                                : lane(re, im, 0);
            C r1 = vgetq_lane_u64(redo, 1) != 0 ? fallback(a[(i + 1) * a_step], b[(i + 1) * b_step])
                                                : lane(re, im, 1);
            out[i] = r0;
            out[i + 1] = r1;
        } else {
            store_two(out + i, re, im);
        }
    };
    double u = static_cast<double>(b[0].real()), v = static_cast<double>(b[0].imag());
    std::int64_t i = 0;
    if (b_step == 0 && v == 0 && u == 0.5) {
        // Every element is rare; the kernels would only be discarded.
        for (; i < n; ++i) {
            out[i] = rare_one(a[i * a_step], b[0]);
        }
        return;
    }
    if (b_step == 0 && v == 0 && u == std::trunc(u) && std::fabs(u) <= kIntegerLimit) {
        // One integer exponent for all elements: evaluate's integer path without its masks.
        auto count = static_cast<std::uint64_t>(std::fabs(u));
        F2 unused = splat(0.0);
        for (; i + 2 <= n; i += 2) {
            float64x2x2_t z = a_step != 0 ? load_two(a + i) : load_one(a);
            F2 re, im;
            M2 redo = integer_kernel<true>(z.val[0], z.val[1], vreinterpretq_u64_f64(unused),
                                           vreinterpretq_u64_f64(unused), count, u < 0, re, im);
            finish(i, redo, re, im, one);
        }
    } else {
        for (; i + 2 <= n; i += 2) {
            float64x2x2_t z = a_step != 0 ? load_two(a + i) : load_one(a);
            float64x2x2_t w = b_step != 0 ? load_two(b + i) : load_one(b);
            F2 re, im;
            M2 rare = evaluate(z.val[0], z.val[1], w.val[0], w.val[1], re, im);
            finish(i, rare, re, im, rare_one);
        }
    }
    if (i < n) {
        out[i] = one(a[i * a_step], b[i * b_step]);
    }
}

} // namespace complex_power

} // namespace pyst::detail
