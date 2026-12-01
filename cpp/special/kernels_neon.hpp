// SPDX-License-Identifier: MIT
/**
 * @file
 * The building blocks of kernels.hpp in the two lanes of NEON vectors (with the double-doubles
 * per lane of base/double_double_lanes.hpp): log_ext, log1p_ext, exp_ext and a float64 exponential
 * with the same operations as their scalar forms, so that a kernel can evaluate two independent
 * arguments at once with the scalar bits.
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <arm_neon.h>

#include "base/double_double_lanes.hpp"
#include "special/approx.hpp"
#include "special/double_double.hpp"
#include "special/kernels.hpp"

namespace pyst::special::detail {

/** log_ext for the normal positive numbers of both lanes, in the same operations. */
inline DDPair log_ext_pair(float64x2_t x) {
    uint64x2_t bits = vreinterpretq_u64_f64(x);
    float64x2_t e =
        vcvtq_f64_s64(vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(bits, 52)), vdupq_n_s64(1023)));
    std::uint64_t i0 = (vgetq_lane_u64(bits, 0) >> 45U) & 127U;
    std::uint64_t i1 = (vgetq_lane_u64(bits, 1) >> 45U) & 127U;
    float64x2_t c = {kLogTableC[i0], kLogTableC[i1]};
    float64x2_t table_hi = {kLogTableHi[i0], kLogTableHi[i1]};
    float64x2_t table_lo = {kLogTableLo[i0], kLogTableLo[i1]};
    float64x2_t m = vreinterpretq_f64_u64(vorrq_u64(
        vandq_u64(bits, vdupq_n_u64(0x000fffffffffffffULL)), vdupq_n_u64(0x3ff0000000000000ULL)));
    float64x2_t r = vfmaq_f64(vdupq_n_f64(-1.0), m, c);
    auto step = [&](float64x2_t acc, double k) {
        return vfmaq_f64(vdupq_n_f64(k), r, acc);
    };
    float64x2_t q = step(vdupq_n_f64(1.0 / 9.0), -1.0 / 8.0);
    q = step(q, 1.0 / 7.0);
    q = step(q, -1.0 / 6.0);
    q = step(q, 1.0 / 5.0);
    q = step(q, -1.0 / 4.0);
    q = step(q, 1.0 / 3.0);
    q = step(q, -0.5);
    q = vmulq_f64(q, vmulq_f64(r, r));
    DDPair a = two_prod_pair(e, vdupq_n_f64(kLn2.hi));
    DDPair b = two_sum_pair(a.hi, table_hi);
    DDPair u = two_sum_pair(b.hi, r);
    float64x2_t low =
        vaddq_f64(vaddq_f64(vfmaq_f64(a.lo, e, vdupq_n_f64(kLn2.lo)), vaddq_f64(b.lo, table_lo)),
                  vaddq_f64(u.lo, q));
    return quick_two_sum_pair(u.hi, low);
}

/** log1p_sum in both lanes, in the same operations. */
inline DDPair log1p_sum_pair(float64x2_t s, float64x2_t u, float64x2_t d, uint64x2_t series) {
    uint64x2_t bits = vreinterpretq_u64_f64(s);
    float64x2_t e =
        vcvtq_f64_s64(vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(bits, 52)), vdupq_n_s64(1023)));
    std::uint64_t i0 = (vgetq_lane_u64(bits, 0) >> 45U) & 127U;
    std::uint64_t i1 = (vgetq_lane_u64(bits, 1) >> 45U) & 127U;
    float64x2_t c = {kLogTableC[i0], kLogTableC[i1]};
    float64x2_t table_hi = {kLogTableHi[i0], kLogTableHi[i1]};
    float64x2_t table_lo = {kLogTableLo[i0], kLogTableLo[i1]};
    float64x2_t m = vreinterpretq_f64_u64(vorrq_u64(
        vandq_u64(bits, vdupq_n_u64(0x000fffffffffffffULL)), vdupq_n_u64(0x3ff0000000000000ULL)));
    float64x2_t zero = vdupq_n_f64(0.0);
    float64x2_t r = vbslq_f64(series, u, vfmaq_f64(vdupq_n_f64(-1.0), m, c));
    e = vbslq_f64(series, zero, e);
    table_hi = vbslq_f64(series, zero, table_hi);
    table_lo = vbslq_f64(series, zero, table_lo);
    auto step = [&](float64x2_t acc, double k) {
        return vfmaq_f64(vdupq_n_f64(k), r, acc);
    };
    float64x2_t q = step(vdupq_n_f64(1.0 / 9.0), -1.0 / 8.0);
    q = step(q, 1.0 / 7.0);
    q = step(q, -1.0 / 6.0);
    q = step(q, 1.0 / 5.0);
    q = step(q, -1.0 / 4.0);
    q = step(q, 1.0 / 3.0);
    q = step(q, -0.5);
    q = vmulq_f64(q, vmulq_f64(r, r));
    DDPair a = two_prod_pair(e, vdupq_n_f64(kLn2.hi));
    DDPair b = two_sum_pair(a.hi, table_hi);
    DDPair v = two_sum_pair(b.hi, r);
    float64x2_t low =
        vaddq_f64(vaddq_f64(vfmaq_f64(a.lo, e, vdupq_n_f64(kLn2.lo)), vaddq_f64(b.lo, table_lo)),
                  vaddq_f64(v.lo, q));
    DDPair l = quick_two_sum_pair(v.hi, low);
    return {l.hi, vaddq_f64(l.lo, d)};
}

/** log1p_ext in both lanes, in the same operations. */
inline DDPair log1p_ext_pair(float64x2_t u) {
    DDPair s = two_sum_pair(vdupq_n_f64(1.0), u);
    uint64x2_t series = vcltq_f64(vabsq_f64(u), vdupq_n_f64(kLog1pSeries));
    float64x2_t d = vbslq_f64(series, vdupq_n_f64(0.0), vdivq_f64(s.lo, s.hi));
    return log1p_sum_pair(s.hi, u, d, series);
}

/**
 * exp_ext of both lanes, in the same operations, for exponents with |x.hi| < 700: there the
 * result and 2^n of the reduction are normal numbers, and the product rounds as exp_ext does.
 */
inline float64x2_t exp_ext_pair(DDPair x) {
    float64x2_t kd = vrndnq_f64(vmulq_f64(x.hi, vdupq_n_f64(kInvLn2x64)));
    float64x2_t rh = vfmsq_f64(x.hi, kd, vdupq_n_f64(kLn2Over64A));
    DDPair r = two_sum_pair(rh, vmulq_f64(vnegq_f64(kd), vdupq_n_f64(kLn2Over64B)));
    float64x2_t t = r.hi;
    float64x2_t l = vaddq_f64(r.lo, vfmsq_f64(x.lo, kd, vdupq_n_f64(kLn2Over64C)));
    float64x2_t poly = vfmaq_f64(vdupq_n_f64(1.0 / 720.0), t, vdupq_n_f64(1.0 / 5040.0));
    poly = vfmaq_f64(vdupq_n_f64(1.0 / 120.0), t, poly);
    poly = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), t, poly);
    poly = vfmaq_f64(vdupq_n_f64(1.0 / 6.0), t, poly);
    poly = vfmaq_f64(vdupq_n_f64(0.5), t, poly);
    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t pm =
        vaddq_f64(t, vfmaq_f64(vmulq_f64(l, vaddq_f64(one, t)), vmulq_f64(t, t), poly));
    int64x2_t k = vcvtq_s64_f64(kd);
    int64x2_t j = vandq_s64(k, vdupq_n_s64(63));
    auto j0 = static_cast<std::size_t>(vgetq_lane_s64(j, 0));
    auto j1 = static_cast<std::size_t>(vgetq_lane_s64(j, 1));
    float64x2_t th = {kExp2CoarseHi[j0], kExp2CoarseHi[j1]};
    float64x2_t tl = {kExp2CoarseLo[j0], kExp2CoarseLo[j1]};
    DDPair y = quick_two_sum_pair(th, vfmaq_f64(vmulq_f64(tl, vaddq_f64(one, pm)), th, pm));
    int64x2_t n = vshrq_n_s64(vsubq_s64(k, j), 6);
    float64x2_t scale = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(n, vdupq_n_s64(1023)), 52));
    return vmulq_f64(vaddq_f64(y.hi, y.lo), scale);
}

/** exp(t) for -40 <= t <= 0 in both lanes, within about one ULP: t = k log 2 / 64 + r, 2^(k/64)
 * from the table of exp_dd and e^r by Taylor's series to r^5 (|r| <= log 2 / 128, remainder below
 * 4e-17). */
inline float64x2_t exp_lanes(float64x2_t t) {
    float64x2_t kd = vrndnq_f64(vmulq_n_f64(t, kInvLn2x64));
    float64x2_t r = vfmsq_f64(t, kd, vdupq_n_f64(kLn2Over64A));
    r = vfmsq_f64(r, kd, vdupq_n_f64(kLn2Over64B));
    float64x2_t poly = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), r, vdupq_n_f64(1.0 / 120.0));
    poly = vfmaq_f64(vdupq_n_f64(1.0 / 6.0), r, poly);
    poly = vfmaq_f64(vdupq_n_f64(0.5), r, poly);
    float64x2_t q = vfmaq_f64(r, vmulq_f64(r, r), poly);
    int64x2_t k = vcvtq_s64_f64(kd);
    int64x2_t j = vandq_s64(k, vdupq_n_s64(63));
    int64x2_t n = vshrq_n_s64(k, 6);
    float64x2_t table = {kExp2CoarseHi[static_cast<std::size_t>(vgetq_lane_s64(j, 0))],
                         kExp2CoarseHi[static_cast<std::size_t>(vgetq_lane_s64(j, 1))]};
    float64x2_t scale = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(n, vdupq_n_s64(1023)), 52));
    return vmulq_f64(vfmaq_f64(table, table, q), scale);
}

} // namespace pyst::special::detail
