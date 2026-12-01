// SPDX-License-Identifier: MIT
/**
 * @file
 * The building blocks of kernels.hpp in the two lanes of NEON vectors (with the double-doubles
 * per lane of base/double_double_lanes.hpp): log_ext, log1p_ext, exp_ext, exp_inline_times, the
 * polynomials of approx.hpp and a float64 exponential with the same operations as their scalar
 * forms, so that a kernel can evaluate two independent arguments at once with the scalar bits.
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include <arm_neon.h>

#include "base/double_double_lanes.hpp"
#include "special/approx.hpp"
#include "special/domains.hpp"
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

/** The polynomial p at both lanes of t, in the operations of Polynomial::operator(). */
template <std::size_t N>
inline float64x2_t polynomial_lanes(const Polynomial<N>& p, float64x2_t t) {
    float64x2_t s = vmulq_n_f64(vsubq_f64(t, vdupq_n_f64(p.mid)), p.scale);
    float64x2_t r = vdupq_n_f64(p.c[N - 1]);
    for (std::size_t i = N - 1; i-- > 0;) {
        r = vfmaq_f64(vdupq_n_f64(p.c[i]), r, s);
    }
    return r;
}

/** counts_outside of a one-argument domain for both lanes, as a mask of the lanes that count. */
template <const auto& Domain>
inline uint64x2_t outside_lanes(float64x2_t x, float64x2_t result) {
    uint64x2_t in = vdupq_n_u64(0);
    for (const Box<1>& box : kMergedDomain<Domain>) {
        in = vorrq_u64(in, vandq_u64(vcgeq_f64(x, vdupq_n_f64(box.bounds[0][0])),
                                     vcleq_f64(x, vdupq_n_f64(box.bounds[0][1]))));
    }
    uint64x2_t finite = vcltq_f64(vabsq_f64(x), vdupq_n_f64(kInf));
    return vbicq_u64(vandq_u64(finite, vceqq_f64(result, result)), in);
}

/** pyst::estrin at both lanes of s, in the same operations. */
template <std::size_t N>
inline float64x2_t estrin_lanes(const std::array<float64x2_t, N>& c, float64x2_t s) {
    if constexpr (N == 1) {
        return c[0];
    } else {
        std::array<float64x2_t, (N + 1) / 2> d;
        for (std::size_t i = 0; i < N / 2; ++i) {
            d[i] = vfmaq_f64(c[2 * i], c[2 * i + 1], s);
        }
        if constexpr (N % 2 == 1) {
            d[N / 2] = c[N - 1];
        }
        return estrin_lanes(d, vmulq_f64(s, s));
    }
}

/** piece_index<F> of both lanes of t, with the same grid cell and the same corrections. */
template <const auto& F>
inline uint64x2_t piece_index_lanes(float64x2_t t) {
    static constexpr auto kGrid = piece_grid(F);
    constexpr std::size_t K = F.pieces.size();
    static_assert(kGrid.cells != 0);
    float64x2_t u = vmulq_n_f64(vsubq_f64(t, vdupq_n_f64(F.breaks[0])), kGrid.inv_step);
    u = vminnmq_f64(vmaxnmq_f64(u, vdupq_n_f64(0.0)),
                    vdupq_n_f64(static_cast<double>(kGrid.cells - 1)));
    uint64x2_t cell = vcvtq_u64_f64(u);
    if constexpr (uniform_from_zero(F, kGrid)) {
        return cell;
    } else {
        std::uint64_t k0 = kGrid.piece[vgetq_lane_u64(cell, 0)];
        std::uint64_t k1 = kGrid.piece[vgetq_lane_u64(cell, 1)];
        // breaks[k] and breaks[k + 1] of each lane, loaded as one pair per lane.
        float64x2_t b0 = vld1q_f64(&F.breaks[k0]);
        float64x2_t b1 = vld1q_f64(&F.breaks[k1]);
        float64x2_t lo = vzip1q_f64(b0, b1);
        float64x2_t hi = vzip2q_f64(b0, b1);
        uint64x2_t k = {k0, k1};
        uint64x2_t down = vandq_u64(vcgtzq_s64(vreinterpretq_s64_u64(k)), vcltq_f64(t, lo));
        uint64x2_t up = vandq_u64(vcltq_u64(k, vdupq_n_u64(K - 1)), vcgeq_f64(t, hi));
        // The masks are all ones, -1, where they hold.
        return vsubq_u64(vaddq_u64(k, down), up);
    }
}

/**
 * piecewise_indexed<F> (Horner's rule) at both lanes of t, in the same operations: each lane
 * takes the piece that piece_index gives it, and evaluates it by the scheme S. The coefficients of
 * the two pieces are loaded two at a time and interleaved into the lanes, one load and one
 * permutation per coefficient.
 */
template <const auto& F, Scheme S = Scheme::Horner>
inline float64x2_t piecewise_indexed_lanes(float64x2_t t) {
    uint64x2_t k = piece_index_lanes<F>(t);
    const auto& p0 = F.pieces[vgetq_lane_u64(k, 0)];
    const auto& p1 = F.pieces[vgetq_lane_u64(k, 1)];
    constexpr std::size_t kTerms = std::tuple_size_v<decltype(p0.c)>;
    float64x2_t mid = {p0.mid, p1.mid};
    float64x2_t scale = {p0.scale, p1.scale};
    float64x2_t s = vmulq_f64(vsubq_f64(t, mid), scale);
    std::array<float64x2_t, kTerms> c;
    for (std::size_t i = 0; i + 1 < kTerms; i += 2) {
        float64x2_t a = vld1q_f64(&p0.c[i]);
        float64x2_t b = vld1q_f64(&p1.c[i]);
        c[i] = vzip1q_f64(a, b);
        c[i + 1] = vzip2q_f64(a, b);
    }
    if constexpr (kTerms % 2 == 1) {
        c[kTerms - 1] = float64x2_t{p0.c[kTerms - 1], p1.c[kTerms - 1]};
    }
    if constexpr (S == Scheme::Estrin) {
        return estrin_lanes(c, s);
    } else if constexpr (S == Scheme::Split) {
        constexpr std::size_t kHalf = kTerms / 2;
        static_assert(kHalf >= 1 && (kHalf & (kHalf - 1)) == 0);
        float64x2_t lo = c[kHalf - 1];
        for (std::size_t i = kHalf - 1; i-- > 0;) {
            lo = vfmaq_f64(c[i], lo, s);
        }
        float64x2_t hi = c[kTerms - 1];
        for (std::size_t i = kTerms - 1; i-- > kHalf;) {
            hi = vfmaq_f64(c[i], hi, s);
        }
        float64x2_t power = s;
        for (std::size_t e = 1; e < kHalf; e *= 2) {
            power = vmulq_f64(power, power);
        }
        return vfmaq_f64(lo, hi, power);
    } else {
        float64x2_t r = c[kTerms - 1];
        for (std::size_t i = kTerms - 1; i-- > 0;) {
            r = vfmaq_f64(c[i], r, s);
        }
        return r;
    }
}

/** exp_inline_times(t, f) of both lanes, in the same operations. */
inline float64x2_t exp_inline_times_lanes(float64x2_t t, float64x2_t f) {
    float64x2_t kd = vrndnq_f64(vmulq_n_f64(t, kInvLn2x64));
    float64x2_t r = vfmsq_f64(t, kd, vdupq_n_f64(kLn2Over64A));
    r = vfmsq_f64(r, kd, vdupq_n_f64(kLn2Over64B));
    r = vfmsq_f64(r, kd, vdupq_n_f64(kLn2Over64C));
    float64x2_t poly = vfmaq_f64(vdupq_n_f64(1.0 / 120.0), r, vdupq_n_f64(1.0 / 720.0));
    poly = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), r, poly);
    poly = vfmaq_f64(vdupq_n_f64(1.0 / 6.0), r, poly);
    poly = vfmaq_f64(vdupq_n_f64(0.5), r, poly);
    float64x2_t q = vfmaq_f64(r, vmulq_f64(r, r), poly);
    int64x2_t k = vcvtq_s64_f64(kd);
    int64x2_t j = vandq_s64(k, vdupq_n_s64(63));
    auto j0 = static_cast<std::size_t>(vgetq_lane_s64(j, 0));
    auto j1 = static_cast<std::size_t>(vgetq_lane_s64(j, 1));
    float64x2_t table = {kExp2CoarseHi[j0], kExp2CoarseHi[j1]};
    float64x2_t table_lo = {kExp2CoarseLo[j0], kExp2CoarseLo[j1]};
    float64x2_t m = vaddq_f64(table, vfmaq_f64(table_lo, table, q));
    int64x2_t n = vshrq_n_s64(k, 6);
    // n / 2 rounded toward zero, as the scalar division.
    int64x2_t half = vshrq_n_s64(
        vaddq_s64(n, vreinterpretq_s64_u64(vshrq_n_u64(vreinterpretq_u64_s64(n), 63))), 1);
    auto pow2 = [](int64x2_t e) {
        return vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(e, vdupq_n_s64(1023)), 52));
    };
    return vmulq_f64(vmulq_f64(vmulq_f64(m, f), pow2(half)), pow2(vsubq_s64(n, half)));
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
