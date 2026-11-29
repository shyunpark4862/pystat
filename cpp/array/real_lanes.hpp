// SPDX-License-Identifier: MIT
/**
 * @file
 * float64 power, atan2, asinh and atanh in the float64 lanes of NEON registers, with the tables
 * and the double-double argument of the complex power (cpp/array/complex_power.hpp). Each result
 * is formed as a double-double whose relative error stays near 2^-70 and is rounded once, so
 * that it lies within about half an ulp of the exact value; the measured errors are in
 * contracts/array.toml.
 *
 * Each kernel serves two lanes and returns the lanes it leaves to the platform library (special
 * values and the ends of the range); a lone element runs in both lanes, so the value of an element
 * depends neither on the layout of the arrays nor on its neighbours.
 */

#pragma once

#include <cmath>
#include <cstdint>
#include <limits>

#include <arm_neon.h>

#include "array/complex_power.hpp"
#include "array/real_math.hpp"

namespace pyst::detail {

namespace real_lanes {

using complex_power::F2;
using complex_power::M2;
using complex_power::Pair2;
using complex_power::splat;

/** x with the sign bit of `sign` (x itself has its sign bit clear). */
inline F2 with_sign_of(F2 x, F2 sign) {
    const M2 bit = vandq_u64(vreinterpretq_u64_f64(sign), vdupq_n_u64(std::uint64_t{1} << 63));
    return vreinterpretq_f64_u64(vorrq_u64(vreinterpretq_u64_f64(x), bit));
}

/**
 * log|x| + offset log 2 for normal finite x as an unnormalized double-double hi + lo with
 * |lo| < 2^-50 |hi| and a relative error near 2^-70 (absolute 2^-75 where the result is below
 * 2^-5 in magnitude).
 *
 * The reduction is that of complex_power::log_norm2: |x| = 2^k z, the table entry of z gives c
 * with |z c - 1| <= 2^-9 and -log(c) = lh + ll, and r = z c - 1 = (p - 1) + pl with p + pl = z c
 * exact (fma) and p - 1 exact (Sterbenz). Then log|x| = k ln 2 - log(c) + log1p(r) with ln 2 in
 * two parts (real_math.hpp; k times the first is exact) and log1p(r) = r - r^2 / 2 + r^3 P(r),
 * P the Taylor polynomial to r^5 (truncation below 2^-80). The large terms k ln2_hi - log c, r and
 * -r^2 / 2 are added with their rounding errors kept (Dekker's sums, an exact square by fma); the
 * low parts of ln 2, -log c and r join the remainder, pl through 1 / (1 + r) = 1 - r to within
 * 2^-80.
 */
[[gnu::always_inline]] inline Pair2 log_lanes(F2 ax, F2 offset) {
    namespace cp = complex_power;
    const M2 bits = vreinterpretq_u64_f64(ax);
    const M2 t = vsubq_u64(bits, vdupq_n_u64(cp::kLogOffset));
    const M2 index = vandq_u64(vshrq_n_u64(t, 52 - cp::kLogTableBits),
                               vdupq_n_u64((std::uint64_t{1} << cp::kLogTableBits) - 1));
    const F2 k = vcvtq_f64_s64(vshrq_n_s64(vreinterpretq_s64_u64(t), 52)) + offset;
    const F2 z = vreinterpretq_f64_u64(
        vsubq_u64(bits, vandq_u64(t, vdupq_n_u64(std::uint64_t{0xfff} << 52))));
    const double* e0 = cp::kLogTable[vgetq_lane_u64(index, 0)];
    const double* e1 = cp::kLogTable[vgetq_lane_u64(index, 1)];
    F2 c, lh;
    cp::gather_pairs(e0, e1, c, lh);
    const F2 ll = cp::gather(e0 + 2, e1 + 2);
    const Pair2 zc = cp::two_product2(z, c);
    const F2 r = zc.hi - splat(1.0);
    // |k ln2_hi| >= 0.69 > |log c| when k != 0 (offset is 0 or 1 with k >= 0), |log c| > |r| beside
    // the entry with c = 1, and |r| > r^2 / 2.
    const Pair2 t1 = cp::fast_two_sum2(k * splat(kLn2Hi), lh);
    const Pair2 t2 = cp::fast_two_sum2(t1.hi, r);
    const F2 ar = splat(-0.5) * r;
    const F2 ar2 = r * ar;
    const F2 ar2_lo = cp::fma2(r, ar, vnegq_f64(ar2));
    const Pair2 hi = cp::fast_two_sum2(t2.hi, ar2);
    // 1/3 - r/4 + r^2/5 - r^3/6 + r^4/7 - r^5/8 by Estrin's scheme.
    const F2 r2 = r * r;
    const F2 q0 = cp::fma2(r, splat(-1.0 / 4), splat(1.0 / 3));
    const F2 q1 = cp::fma2(r, splat(-1.0 / 6), splat(1.0 / 5));
    const F2 q2 = cp::fma2(r, splat(-1.0 / 8), splat(1.0 / 7));
    const F2 poly = cp::fma2(r2 * r2, q2, cp::fma2(r2, q1, q0));
    const F2 small = cp::fma2(k, splat(kLn2Lo), ll + t1.lo) + (t2.lo + hi.lo);
    const F2 lo = (small + ar2_lo) + cp::fma2(r2 * r, poly, cp::fma2(vnegq_f64(r), zc.lo, zc.lo));
    return {hi.hi, lo};
}

/** Beyond this |y log|x|| the power leaves the lane: the result is near overflow or below the
 * normal range, where the scaling by 2^e would not be one exact product. */
inline constexpr double kPowerExpLimit = 708.0;

/**
 * x^y for both lanes where |x| is finite and normal, y finite, x > 0 or y an integer, and
 * |y log|x|| <= kPowerExpLimit: |x|^y = exp(y log|x|) with log|x| from log_lanes and the product
 * R = y log|x| formed exactly in its high part, negated for a negative x and an odd y; the
 * exponents 1, 2, 1/2 and -1 take |x|, |x| |x|, sqrt|x| and 1 / |x| instead. Returns the other
 * lanes, whose values are not meaningful.
 *
 * exp(R) = 2^e 2^(j / 128) exp(t) with R = (128 e + j) ln 2 / 128 + t: the high part of ln 2 / 128
 * has 28 bits, so that its product with 128 e + j (at most 2^17 in magnitude) is exact and so is
 * its subtraction (Sterbenz); its low part, with the low part of R, gives the rest of t, whose
 * rounding is below 2^-61. exp(t) - 1 is the Taylor polynomial to t^6 (truncation below 2^-71
 * for |t| <= 2^-8.5), and 2^(j / 128) a double-double (tools/power_table.py) (Tang, Table-driven
 * implementation of the exponential function in IEEE floating-point arithmetic, ACM TOMS 15,
 * 1989). The error of log|x| becomes an absolute error of R near 2^-70 |R| + 2^-75 |y|, the
 * relative error of the result before its one rounding.
 */
[[gnu::always_inline]] inline M2 power(F2 x, F2 y, F2& out) {
    namespace cp = complex_power;
    const F2 ax = vabsq_f64(x);
    // |x| normal and finite: its bits minus those of the smallest normal lie below those of
    // infinity minus the same.
    const M2 normal =
        vcltq_u64(vsubq_u64(vreinterpretq_u64_f64(ax), vdupq_n_u64(0x0010000000000000)),
                  vdupq_n_u64(0x7fe0000000000000));
    const M2 integer = vceqq_f64(vrndq_f64(y), y);
    // An odd integer: half of it is not an integer (for |y| >= 2^53 every float64 is even).
    const F2 half = splat(0.5) * y;
    const M2 odd = vbicq_u64(integer, vceqq_f64(vrndq_f64(half), half));
    const Pair2 l = log_lanes(ax, splat(0.0));
    const Pair2 yl = cp::two_product2(y, l.hi);
    // The bound on R also excludes infinite and nan y (and an R that overflows).
    const M2 ok = vandq_u64(vandq_u64(normal, vcaleq_f64(yl.hi, splat(kPowerExpLimit))),
                            vorrq_u64(vcgtzq_f64(x), integer));
    const F2 rh = vbslq_f64(ok, yl.hi, splat(0.0));
    const F2 rl = vbslq_f64(ok, cp::fma2(y, l.lo, yl.lo), splat(0.0));
    constexpr double kL1 = 0x1.62e42fep-8;
    constexpr double kL2 = 0x1.62e42fefa39efp-8 - kL1 + 0x1.abc9e3b39803fp-63;
    const F2 kf = vrndnq_f64(rh * splat(128.0 / 0x1.62e42fefa39efp-1));
    const F2 t_hi = cp::fma2(kf, splat(-kL1), rh);
    const F2 t = t_hi + cp::fma2(kf, splat(-kL2), rl);
    const F2 t_lo = (t_hi - t) + cp::fma2(kf, splat(-kL2), rl);
    const F2 t2 = t * t;
    // 1/2 + t/6 + t^2/24 + t^3/120 + t^4/720 by Estrin's scheme.
    const F2 poly =
        cp::fma2(t2, cp::fma2(t2, splat(1.0 / 720), cp::fma2(t, splat(1.0 / 120), splat(1.0 / 24))),
                 cp::fma2(t, splat(1.0 / 6), splat(0.5)));
    const F2 q = cp::fma2(t2, poly, t) + t_lo;
    const int64x2_t ki = vcvtq_s64_f64(kf);
    const M2 jx = vandq_u64(vreinterpretq_u64_s64(ki), vdupq_n_u64(127));
    F2 e_hi, e_tab;
    cp::gather_pairs(cp::kExpTable[vgetq_lane_u64(jx, 0)], cp::kExpTable[vgetq_lane_u64(jx, 1)],
                     e_hi, e_tab);
    F2 re = (e_hi + cp::fma2(e_hi, q, e_tab)) * cp::power_of_two(vshrq_n_s64(ki, 7));
    // The exponents whose power is one IEEE operation take it, correctly rounded: 1, 2, 1/2, -1.
    const M2 one = vceqq_f64(y, splat(1.0)), two = vceqq_f64(y, splat(2.0));
    const M2 root = vceqq_f64(y, splat(0.5)), inverse = vceqq_f64(y, splat(-1.0));
    if (cp::any(vorrq_u64(vorrq_u64(one, two), vorrq_u64(root, inverse)))) [[unlikely]] {
        re = vbslq_f64(one, ax, re);
        re = vbslq_f64(two, ax * ax, re);
        re = vbslq_f64(root, vsqrtq_f64(ax), re);
        re = vbslq_f64(inverse, splat(1.0) / ax, re);
    }
    const M2 negate = vandq_u64(vcltzq_f64(x), odd);
    out = vbslq_f64(negate, vnegq_f64(re), re);
    return cp::lanes_not(ok);
}

/**
 * atan2(y, x) for both lanes where max(|x|, |y|) lies in [2^-500, 2^500]: the double-double
 * argument of x + iy (complex_power::arg2, absolute error about 2^-80, relative 2^-75 where it
 * is small), rounded once. Returns the other lanes (zeros, non-finite and extreme values).
 */
[[gnu::always_inline]] inline M2 atan2(F2 y, F2 x, F2& out) {
    const F2 m = vmaxq_f64(vabsq_f64(x), vabsq_f64(y));
    const M2 ok = vandq_u64(vcgeq_f64(m, splat(0x1p-500)), vcleq_f64(m, splat(0x1p500)));
    // The other lanes become 1 + i, which keeps arg2's table index in range.
    const F2 xs = vbslq_f64(ok, x, splat(1.0)), ys = vbslq_f64(ok, y, splat(1.0));
    out = complex_power::arg2(xs, ys, vabsq_f64(xs), vabsq_f64(ys)).hi;
    return complex_power::lanes_not(ok);
}

/**
 * log(hi + lo) + offset log 2 for normal finite hi > 0 and |lo| <= ulp(hi), rounded once:
 * log_lanes of hi, and lo / hi as the first-order term of log1p(lo / hi), from a reciprocal
 * estimate with two Newton steps: a relative 2^-32, so that the term, below 2^-52, is accurate to
 * 2^-84 absolutely, as the results of asinh and atanh down to 2^-20 need.
 */
[[gnu::always_inline]] inline F2 log_rounded(F2 hi, F2 lo, F2 offset) {
    const Pair2 l = log_lanes(hi, offset);
    F2 inverse = vrecpeq_f64(hi);
    inverse = inverse * vrecpsq_f64(hi, inverse);
    inverse = inverse * vrecpsq_f64(hi, inverse);
    return l.hi + complex_power::fma2(lo, inverse, l.lo);
}

/** Below this magnitude asinh and atanh take their odd Taylor polynomials. */
inline constexpr double kSeriesLimit = 0x1p-20;
/** From this magnitude on asinh x = log(2 |x|) to within 2^-58 of the result. */
inline constexpr double kAsinhLarge = 0x1p28;

/**
 * asinh x for both lanes with finite x: below 2^-20 in magnitude x - x^3 / 6 (the next term is
 * below 2^-83 x); up to 2^28 log(|x| + sqrt(x^2 + 1)) with the argument a double-double (exact
 * square, error-free sums and a square root corrected once) and log_rounded; beyond, log|x| +
 * log 2, which leaves out 1 / (4 x^2) < 2^-58. The sign is that of x. Returns the lanes of
 * non-finite x.
 */
[[gnu::always_inline]] inline M2 asinh(F2 x, F2& out) {
    namespace cp = complex_power;
    const F2 a = vabsq_f64(x);
    const M2 ok = vcleq_f64(a, splat(std::numeric_limits<double>::max()));
    const M2 large = vcgeq_f64(a, splat(kAsinhLarge));
    const F2 b = vminq_f64(a, splat(kAsinhLarge));
    const Pair2 bb = cp::two_product2(b, b);
    const Pair2 s = cp::fast_two_sum2(vmaxq_f64(splat(1.0), bb.hi), vminq_f64(splat(1.0), bb.hi));
    const F2 s_lo = s.lo + bb.lo;
    const F2 root = vsqrtq_f64(s.hi);
    const F2 correction = (cp::fma2(vnegq_f64(root), root, s.hi) + s_lo) * (splat(0.5) / root);
    const Pair2 w = cp::two_sum2(b, root);
    const Pair2 v = cp::fast_two_sum2(w.hi, w.lo + correction);
    const F2 l = log_rounded(vbslq_f64(large, a, v.hi), vbslq_f64(large, splat(0.0), v.lo),
                             vbslq_f64(large, splat(1.0), splat(0.0)));
    const F2 series = cp::fma2(a * (a * a), splat(-1.0 / 6), a);
    const F2 r = vbslq_f64(vcltq_f64(a, splat(kSeriesLimit)), series, l);
    out = with_sign_of(r, x);
    return cp::lanes_not(ok);
}

/**
 * atanh x for both lanes with |x| < 1: below 2^-20 in magnitude x + x^3 / 3 (the next term is
 * below 2^-82 x); otherwise log((1 + |x|) / (1 - |x|)) / 2 with the quotient a double-double (the
 * sums are exact, the quotient is corrected once by its residual) and log_rounded. The sign is
 * that of x. Returns the lanes with |x| >= 1 or nan.
 */
[[gnu::always_inline]] inline M2 atanh(F2 x, F2& out) {
    namespace cp = complex_power;
    const F2 a = vabsq_f64(x);
    const M2 ok = vcltq_f64(a, splat(1.0));
    // Outside the domain the quotient is replaced by 1, which keeps the lanes finite.
    const F2 b = vbslq_f64(ok, a, splat(0.0));
    const Pair2 n = cp::fast_two_sum2(splat(1.0), b);
    const Pair2 d = cp::fast_two_sum2(splat(1.0), vnegq_f64(b));
    const F2 q = n.hi / d.hi;
    const F2 residual = (cp::fma2(vnegq_f64(q), d.hi, n.hi) + n.lo) - q * d.lo;
    const F2 l = log_rounded(q, residual / d.hi, splat(0.0));
    const F2 series = cp::fma2(a * (a * a), splat(1.0 / 3), a);
    const F2 r = vbslq_f64(vcltq_f64(a, splat(kSeriesLimit)), series, splat(0.5) * l);
    out = with_sign_of(r, x);
    return cp::lanes_not(ok);
}

/**
 * Apply a two-lane kernel to n elements: out[i] = f(x[i]), with `kernel(lanes, result)` returning
 * the lanes for `rare`, which recomputes them from the inputs (read before out is written, so out
 * may be x). An odd last element runs in both lanes.
 */
template <class Kernel, class Rare>
void unary_block(const double* x, double* out, std::int64_t n, Kernel kernel, Rare rare) {
    std::int64_t i = 0;
    for (; i + 2 <= n; i += 2) {
        const F2 v = vld1q_f64(x + i);
        F2 r;
        const M2 redo = kernel(v, r);
        if (complex_power::any(redo)) [[unlikely]] {
            const double v0 = vgetq_lane_f64(v, 0), v1 = vgetq_lane_f64(v, 1);
            out[i] = vgetq_lane_u64(redo, 0) != 0 ? rare(v0) : vgetq_lane_f64(r, 0);
            out[i + 1] = vgetq_lane_u64(redo, 1) != 0 ? rare(v1) : vgetq_lane_f64(r, 1);
        } else {
            vst1q_f64(out + i, r);
        }
    }
    if (i < n) {
        F2 r;
        const M2 redo = kernel(splat(x[i]), r);
        out[i] = vgetq_lane_u64(redo, 0) != 0 ? rare(x[i]) : vgetq_lane_f64(r, 0);
    }
}

/**
 * Apply a two-lane binary kernel to n elements with steps of 0 or 1 element: out[i] =
 * f(a[i a_step], b[i b_step]); as unary_block.
 */
template <class Kernel, class Rare>
void binary_block(const double* a, std::int64_t a_step, const double* b, std::int64_t b_step,
                  double* out, std::int64_t n, Kernel kernel, Rare rare) {
    auto load = [](const double* p, std::int64_t step, std::int64_t i) {
        return step != 0 ? vld1q_f64(p + i) : splat(p[0]);
    };
    std::int64_t i = 0;
    for (; i + 2 <= n; i += 2) {
        const F2 u = load(a, a_step, i), v = load(b, b_step, i);
        F2 r;
        const M2 redo = kernel(u, v, r);
        if (complex_power::any(redo)) [[unlikely]] {
            const double r0 = vgetq_lane_u64(redo, 0) != 0
                                  ? rare(vgetq_lane_f64(u, 0), vgetq_lane_f64(v, 0))
                                  : vgetq_lane_f64(r, 0);
            const double r1 = vgetq_lane_u64(redo, 1) != 0
                                  ? rare(vgetq_lane_f64(u, 1), vgetq_lane_f64(v, 1))
                                  : vgetq_lane_f64(r, 1);
            out[i] = r0;
            out[i + 1] = r1;
        } else {
            vst1q_f64(out + i, r);
        }
    }
    if (i < n) {
        const double u = a[i * a_step], v = b[i * b_step];
        F2 r;
        const M2 redo = kernel(splat(u), splat(v), r);
        out[i] = vgetq_lane_u64(redo, 0) != 0 ? rare(u, v) : vgetq_lane_f64(r, 0);
    }
}

/** One element of a two-lane unary kernel, in both lanes. */
template <class Kernel, class Rare>
double unary_one(double x, Kernel kernel, Rare rare) {
    F2 r;
    const M2 redo = kernel(splat(x), r);
    return vgetq_lane_u64(redo, 0) != 0 ? rare(x) : vgetq_lane_f64(r, 0);
}

/** One element of a two-lane binary kernel, in both lanes. */
template <class Kernel, class Rare>
double binary_one(double a, double b, Kernel kernel, Rare rare) {
    F2 r;
    const M2 redo = kernel(splat(a), splat(b), r);
    return vgetq_lane_u64(redo, 0) != 0 ? rare(a, b) : vgetq_lane_f64(r, 0);
}

} // namespace real_lanes

} // namespace pyst::detail
