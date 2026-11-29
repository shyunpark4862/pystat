// SPDX-License-Identifier: MIT
/**
 * @file
 * Confluent and Gauss hypergeometric functions of real arguments (docs/design/special.md
 * section 14).
 */

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

#include <arm_neon.h>

#include "special/approx.hpp"
#include "special/batch.hpp"
#include "special/double_double.hpp"
#include "special/kernels.hpp"
#include "special/special.hpp"

namespace pyst::special {

namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kMaxTerms = 1e7;
// Beyond this |x| the exponentially small half of Kummer's asymptotic expansion is negligible.
constexpr double kAsymptotic = 750.0;
// Largest |lambda| h of a Taylor step of the hypergeometric equation (continued_2f1).
constexpr double kStiffStep = 24.0;
// The most Taylor steps of continued_2f1 before it gives up.
constexpr int kMaxTaylorSteps = 100000;

// The guaranteed domains hold many boxes; their indices test an element in a fixed number of
// steps instead of box by box.
constexpr auto kIndexHyp1f1 =
    box_index<std::bit_ceil(distinct_bounds(kDomainHyp1f1))>(kDomainHyp1f1);
constexpr auto kIndexHyp2f1 =
    box_index<std::bit_ceil(distinct_bounds(kDomainHyp2f1))>(kDomainHyp2f1);

bool is_nonpositive_integer(double v) {
    return v <= 0 && v == std::nearbyint(v);
}

/** A value m 2^e with m in double-double, rounded once to double. */
double scaled_to_double(DD m, int e) {
    double v = to_double(m);
    if (e >= -1022 && e <= 1023) {
        // 2^e is a normal number, so the product rounds once, as ldexp does.
        return v * std::bit_cast<double>(static_cast<std::uint64_t>(e + 1023) << 52U);
    }
    return std::ldexp(v, e);
}

/** e^z = m 2^e with m within about 70 bits (exp_ext_dd of the reduced argument). */
DD exp_split(DD z, int& e) {
    // Beyond 2^20 the result over- or underflows through m alone; the clamp keeps k an int.
    double k = std::fmin(std::fmax(std::nearbyint(z.hi / kLn2.hi), -0x1p20), 0x1p20);
    e = static_cast<int>(k);
    return detail::exp_ext_dd(z - kLn2 * k);
}

/**
 * Stops a series of decreasing terms once the bound t rho / (1 - rho) of its tail is below
 * kSeriesTail of the sum, rho being the larger of the next ratio and its limit |z|. A float64
 * result is then within 0.5 ULP plus 1e-8 ULP of the series, so the results stay correctly rounded
 * except within 1e-8 ULP of a midpoint.
 */
constexpr double kSeriesTail = 0x1p-64;

/** The tail bound of the series and Taylor steps of continued_2f1: their errors carry over to every
 * later step, up to a few thousand of them. */
constexpr double kTaylorTail = 1e-28;

/** p = i + f + l with i an integer and 0 <= f < 1, so that p + k for integers k is the exact
 * double-double (i + k) + f + l by one fast two-sum. */
struct Shifted {
    float64x2_t i;
    float64x2_t f;
    float64x2_t l;
};

Shifted shifted(DD p) {
    double i = std::floor(p.hi);
    return {vdupq_n_f64(i), vdupq_n_f64(p.hi - i), vdupq_n_f64(p.lo)};
}

/** p + k = h + e in both lanes, with |e| within a few ulp(h). */
inline void shift(const Shifted& p, float64x2_t k, float64x2_t& h, float64x2_t& e) {
    float64x2_t a = vaddq_f64(p.i, k);
    h = vaddq_f64(a, p.f);
    e = vaddq_f64(vsubq_f64(p.f, vsubq_f64(h, a)), p.l);
}

/**
 * The weight below which the remaining terms of a series run in float64: their rounding errors,
 * a few ulp per term and accumulating over the terms, reach the sum only scaled by it.
 */
constexpr double kFloatTail = 0x1p-8;

/**
 * The rest of lite_series in float64, from the lanes k = (j, j + 1) with the ratios r_j, r_(j+1)
 * (hi parts) and the terms t_j, t_(j+1) as hi + lo, until the tail bound is below `room`. The rest
 * of each lane, scaled by the relative error lo / hi of its term, is added to `sl`.
 */
template <bool Q>
void float64_tail(const Shifted& sp, const Shifted& sq, const Shifted& sc, float64x2_t zh,
                  float64x2_t k, float64x2_t rh, float64x2_t th, float64x2_t tl, double room,
                  float64x2_t& sl, float64x2_t& magnitude) {
    float64x2_t pf = vaddq_f64(sp.f, sp.l);
    float64x2_t qf = vaddq_f64(sq.f, sq.l);
    float64x2_t cf = vaddq_f64(sc.f, sc.l);
    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t two = vdupq_n_f64(2.0);
    double az = std::fabs(vgetq_lane_f64(zh, 0));
    float64x2_t sum = vdupq_n_f64(0.0);
    float64x2_t t = th;
    float64x2_t num;
    float64x2_t den;
    // One step: the next pair of ratios (0 where the series has ended, also at a pole of the
    // denominator after its end) and of terms.
    auto step = [&] {
        k = vaddq_f64(k, two);
        num = vmulq_f64(vaddq_f64(vaddq_f64(sp.i, k), pf), zh);
        if constexpr (Q) {
            num = vmulq_f64(num, vaddq_f64(vaddq_f64(sq.i, k), qf));
        }
        den = vmulq_f64(vaddq_f64(vaddq_f64(sc.i, k), cf), vaddq_f64(k, one));
        float64x2_t q = vdivq_f64(num, den);
        uint64x2_t end = vorrq_u64(vceqzq_f64(num), vceqzq_f64(den));
        q = vbslq_f64(end, vdupq_n_f64(0.0), q);
        t = vmulq_f64(t, vmulq_f64(rh, vextq_f64(rh, q, 1)));
        sum = vaddq_f64(sum, t);
        magnitude = vaddq_f64(magnitude, vabsq_f64(t));
        rh = q;
    };
    // Two steps per test of the tail bound.
    for (double n = 0; n < kMaxTerms; n += 4) {
        step();
        step();
        double at = std::fabs(vgetq_lane_f64(t, 1));
        double n1 = std::fabs(vgetq_lane_f64(num, 1));
        bool small = at * n1 <= room * (std::fabs(vgetq_lane_f64(den, 1)) - n1);
        if constexpr (Q) {
            small = small && at * az <= room * (1.0 - az);
        }
        if (small || vmaxvq_f64(vabsq_f64(t)) == 0) {
            break;
        }
    }
    sl = vaddq_f64(sl, vfmaq_f64(sum, sum, vdivq_f64(tl, th)));
}

/** The float64 rest of a 2F1 series (budgeted_tail) and the bound on its rounding errors. */
struct FloatTail {
    float64x2_t sum;
    double error = 0;
};

/**
 * The rest of a non-terminating 2F1 series in float64, from the lanes k = (j, j + 1) past every
 * sign change with the float64 ratios r_j, r_(j+1) and the terms t_j, t_(j+1) as hi + lo, until
 * the tail bound is below `room`. Four lanes in two vectors advance by four terms per step
 * through products of four neighbouring ratios, t_(i+4) = t_i (r_i r_(i+1))(r_(i+2) r_(i+3)),
 * so that the two dependency chains carry one product each per four terms; the ratios are formed
 * from the leading parts of p, q, c and z. A term m places after t_j then carries at most m
 * ratio errors (7 roundings and the dropped low parts) and m products, and the per-lane sums one
 * rounding per addition: `error` bounds both, absolutely. The sum of each lane's rest, scaled by
 * the relative error lo / hi of its first term, is returned in `sum`.
 */
FloatTail budgeted_tail(DD p, DD q, DD c, DD z, float64x2_t k, float64x2_t rh, float64x2_t th,
                        float64x2_t tl, double room) {
    float64x2_t pv = vdupq_n_f64(p.hi);
    float64x2_t qv = vdupq_n_f64(q.hi);
    float64x2_t cv = vdupq_n_f64(c.hi);
    float64x2_t zv = vdupq_n_f64(z.hi);
    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t two = vdupq_n_f64(2.0);
    float64x2_t four = vdupq_n_f64(4.0);
    double az = std::fabs(z.hi);
    float64x2_t num;
    float64x2_t den;
    auto ratio = [&](float64x2_t kk) {
        num = vmulq_f64(vmulq_f64(vaddq_f64(pv, kk), vaddq_f64(qv, kk)), zv);
        den = vmulq_f64(vaddq_f64(cv, kk), vaddq_f64(kk, one));
        return vdivq_f64(num, den);
    };
    auto pair = [](float64x2_t a, float64x2_t b) {
        return vmulq_f64(a, vextq_f64(a, b, 1));
    };
    // With base j: a = (t_j, t_(j+1)) and b = (t_(j+2), t_(j+3)), m0 and m2 the pair products
    // (r_i r_(i+1), r_(i+1) r_(i+2)) at i = j and j + 2, r4 the ratios at j + 4.
    float64x2_t r2 = ratio(vaddq_f64(k, two));
    float64x2_t r4 = ratio(vaddq_f64(k, four));
    float64x2_t m0 = pair(rh, r2);
    float64x2_t m2 = pair(r2, r4);
    float64x2_t a = th;
    float64x2_t b = vmulq_f64(th, m0);
    float64x2_t sum = b;
    float64x2_t magnitude = vabsq_f64(b);
    // Distances of the terms of a and b from t_j.
    float64x2_t da = {4.0, 5.0};
    float64x2_t db = {2.0, 3.0};
    float64x2_t weighted = vmulq_f64(magnitude, db);
    db = vaddq_f64(db, four);
    // The low parts dropped from p, q, c and z, relative to the smallest factors of the rest (at
    // j, past every sign change).
    double j = vgetq_lane_f64(k, 0);
    double drops = std::fabs(p.lo) / (p.hi + j) + std::fabs(q.lo) / (q.hi + j) +
                   std::fabs(c.lo) / (c.hi + j) + std::fabs(z.lo) / az;
    double steps = 1;
    for (; steps < kMaxTerms; ++steps) {
        k = vaddq_f64(k, four);
        float64x2_t r6 = ratio(vaddq_f64(k, two));
        float64x2_t n6 = num;
        float64x2_t d6 = den;
        float64x2_t m4 = pair(r4, r6);
        float64x2_t r8 = ratio(vaddq_f64(k, four));
        a = vmulq_f64(a, vmulq_f64(m0, m2));
        b = vmulq_f64(b, vmulq_f64(m2, m4));
        sum = vaddq_f64(sum, vaddq_f64(a, b));
        float64x2_t ma = vabsq_f64(a);
        float64x2_t mb = vabsq_f64(b);
        magnitude = vaddq_f64(magnitude, vaddq_f64(ma, mb));
        weighted = vfmaq_f64(vfmaq_f64(weighted, ma, da), mb, db);
        da = vaddq_f64(da, four);
        db = vaddq_f64(db, four);
        m0 = m4;
        m2 = pair(r6, r8);
        r4 = r8;
        // The ratio after the newest term t_(j+7) is lane 1 of r6.
        double at = std::fabs(vgetq_lane_f64(b, 1));
        double n1 = std::fabs(vgetq_lane_f64(n6, 1));
        double d1 = std::fabs(vgetq_lane_f64(d6, 1));
        if ((at * n1 <= room * (d1 - n1) && at * az <= room * (1.0 - az)) || !(at < kInf)) {
            break;
        }
    }
    if (steps >= kMaxTerms) {
        return {sum, kInf};
    }
    // Per ratio 7 roundings and the dropped low parts, and per term about one product:
    // (8 u + drops) per distance; per lane and step two additions, and the last fused
    // multiply-add. The factor 1.01 covers the second-order terms.
    double u = 0x1p-53;
    double error = 1.01 * ((8.0 * u + drops) * vaddvq_f64(weighted) +
                           2.0 * u * (steps + 2.0) * vaddvq_f64(magnitude));
    return {vfmaq_f64(sum, sum, vdivq_f64(tl, th)), std::isfinite(error) ? error : kInf};
}

/**
 * sum_k (p)_k (q)_k / (c)_k z^k / k! = m 2^e (without the factor (q)_k when Q is false), z exact
 * in double-double, stopped once the tail bound is below `tail` of the sum; false if it did not
 * converge. The term ratios N / D come in pairs, one per lane: N and D as hi + lo from the exact
 * sums p + k, q + k and c + k with fused multiply-adds, and the ratio from one division. Terms are
 * carried as unnormalized hi + lo, so each keeps about 100 bits at a fraction of the cost of
 * double-double operations; each lane advances by two terms per step through the product of two
 * neighbouring ratios. Once the rest of the series weighs below kFloatTail of the sum, the terms
 * continue in float64 (float64_tail). `magnitude` receives the sum of the magnitudes of the terms
 * on the scale of m, which bounds the cancellation.
 *
 * With `budgeted` (2F1 without a terminating p or q), the float64 rest starts as soon as its
 * rounding errors are expected below about 2 u of the sum instead (budgeted_tail), and
 * `float_error` receives their bound on the scale of m.
 */
template <bool Q>
bool lite_series(DD p, DD q, DD c, DD z, double tail, DD& m, int& e, double& magnitude,
                 bool budgeted = false, double* float_error = nullptr) {
    Shifted sp = shifted(p);
    Shifted sq = shifted(q);
    Shifted sc = shifted(c);
    float64x2_t zh = vdupq_n_f64(z.hi);
    float64x2_t zl = vdupq_n_f64(z.lo);
    float64x2_t one = vdupq_n_f64(1.0);
    double az = std::fabs(z.hi);
    // The tail bound holds once every factor p + k, q + k and c + k is past its sign change, so
    // no test ends the series before.
    double settled = std::fmax(std::fmax(-p.hi, Q ? -q.hi : 0.0), -c.hi) + 2.0;
    if (!(settled < kMaxTerms)) {
        return false;
    }
    // N = (p + k)(q + k) z and D = (c + k)(k + 1) as hi + lo, for the two k of a pair.
    auto ratio_parts = [&](float64x2_t k, float64x2_t& nh, float64x2_t& nl, float64x2_t& dh,
                           float64x2_t& dl) {
        float64x2_t h;
        float64x2_t l;
        shift(sp, k, h, l);
        float64x2_t vh = h;
        float64x2_t vl = l;
        if constexpr (Q) {
            float64x2_t g;
            float64x2_t d;
            shift(sq, k, g, d);
            vh = vmulq_f64(h, g);
            vl = vsubq_f64(vfmaq_f64(vmulq_f64(d, h), l, g), vfmsq_f64(vh, h, g));
        }
        nh = vmulq_f64(vh, zh);
        nl = vsubq_f64(vfmaq_f64(vmulq_f64(vh, zl), vl, zh), vfmsq_f64(nh, vh, zh));
        float64x2_t ch;
        float64x2_t cl;
        shift(sc, k, ch, cl);
        float64x2_t k1 = vaddq_f64(k, one);
        dh = vmulq_f64(ch, k1);
        dl = vsubq_f64(vmulq_f64(cl, k1), vfmsq_f64(dh, ch, k1));
    };
    // The ratios r_k = N / D of a pair as hi + lo; a zero numerator gives exactly 0, also where
    // a pole of the denominator follows the end of a terminating series.
    float64x2_t nh;
    float64x2_t nl;
    float64x2_t dh;
    float64x2_t dl;
    auto ratios = [&](float64x2_t kk, float64x2_t& rh, float64x2_t& rl) {
        ratio_parts(kk, nh, nl, dh, dl);
        float64x2_t inv = vdivq_f64(one, dh);
        rh = vmulq_f64(nh, inv);
        rl = vmulq_f64(vaddq_f64(vfmsq_f64(nh, rh, dh), vfmsq_f64(nl, rh, dl)), inv);
        uint64x2_t zero = vceqzq_f64(nh);
        rh = vbslq_f64(zero, nh, rh);
        rl = vbslq_f64(zero, nh, rl);
    };
    // The lanes hold the terms t_k and t_(k+1) for even k and advance by two each step:
    // t_(k+2) = t_k (r_k r_(k+1)) and t_(k+3) = t_(k+1) (r_(k+1) r_(k+2)), so every product of
    // the dependency chain serves two terms. Each lane keeps its own sum.
    float64x2_t k = {0.0, 1.0};
    float64x2_t two = vdupq_n_f64(2.0);
    float64x2_t rh;
    float64x2_t rl;
    ratios(k, rh, rl);
    float64x2_t th = vsetq_lane_f64(1.0, vdupq_laneq_f64(rh, 0), 0);
    float64x2_t tl = vsetq_lane_f64(0.0, vdupq_laneq_f64(rl, 0), 0);
    float64x2_t sh = th;
    float64x2_t sl = tl;
    float64x2_t ab = vabsq_f64(th);
    e = 0;
    bool more = vgetq_lane_f64(nh, 0) != 0 && vgetq_lane_f64(nh, 1) != 0;
    for (double n = 2; more; n += 2) {
        if (n >= kMaxTerms) {
            return false;
        }
        k = vaddq_f64(k, two);
        float64x2_t qh;
        float64x2_t ql;
        ratios(k, qh, ql);
        float64x2_t eh = vextq_f64(rh, qh, 1);
        float64x2_t el = vextq_f64(rl, ql, 1);
        float64x2_t ph = vmulq_f64(rh, eh);
        float64x2_t pl =
            vaddq_f64(vfmaq_f64(vnegq_f64(ph), rh, eh), vfmaq_f64(vmulq_f64(rl, eh), rh, el));
        float64x2_t uh = vmulq_f64(th, ph);
        tl = vaddq_f64(vfmaq_f64(vnegq_f64(uh), th, ph), vfmaq_f64(vmulq_f64(tl, ph), th, pl));
        th = uh;
        // Two-sum of each lane: the sums of one-signed terms keep about 100 bits.
        float64x2_t s = vaddq_f64(sh, th);
        float64x2_t bb = vsubq_f64(s, sh);
        float64x2_t err = vaddq_f64(vsubq_f64(sh, vsubq_f64(s, bb)), vsubq_f64(th, bb));
        sh = s;
        sl = vaddq_f64(sl, vaddq_f64(err, tl));
        ab = vaddq_f64(ab, vabsq_f64(th));
        rh = qh;
        rl = ql;
        // A zero ratio ends the series: every later term is zero.
        double n0 = vgetq_lane_f64(nh, 0);
        double n1 = vgetq_lane_f64(nh, 1);
        if (n0 == 0 || n1 == 0) {
            break;
        }
        // The ratios after r_(k+3) approach |z| (2F1) or 0 (1F1) from either side, so the
        // terms after t_(k+3) sum to at most t_(k+3) rho / (1 - rho) for the larger rho of r_(k+3)
        // and |z|.
        double total = std::fabs(vgetq_lane_f64(sh, 0) + vgetq_lane_f64(sh, 1));
        double at = std::fabs(vgetq_lane_f64(th, 1));
        double gap = std::fabs(vgetq_lane_f64(dh, 1)) - std::fabs(n1);
        auto below = [&](double room) {
            bool small = at * std::fabs(n1) <= room * gap;
            if constexpr (Q) {
                small = small && at * az <= room * (1.0 - az);
            }
            return small;
        };
        bool past = vgetq_lane_f64(k, 0) >= settled;
        if (past && below(tail * total)) {
            break;
        }
        if constexpr (Q) {
            // A float64 term m places on carries about 9 m u of rounding errors, and the rest
            // after t_(k+3) weighs at most t rho^i (i + 1) for its i-th term: switch once
            // 9 u t rho (2 - rho) / (1 - rho)^2 is below 2 u of the sum.
            double rho = std::fmax(std::fabs(n1) / std::fabs(vgetq_lane_f64(dh, 1)), az);
            if (budgeted && past && rho < 1.0 &&
                9.0 * at * rho * (2.0 - rho) <= 2.0 * total * (1.0 - rho) * (1.0 - rho)) {
                FloatTail rest = budgeted_tail(p, q, c, z, k, rh, th, tl, tail * total);
                sl = vaddq_f64(sl, rest.sum);
                *float_error = rest.error;
                break;
            }
        }
        if (past && below(kFloatTail * total) && tail < kFloatTail && !budgeted) {
            // The rest weighs below kFloatTail of the sum: float64 terms suffice.
            float64_tail<Q>(sp, sq, sc, zh, k, rh, th, tl, tail * total, sl, ab);
            break;
        }
        if (!std::isfinite(total)) {
            return false;
        }
        if (total > 1e290) {
            float64x2_t f = vdupq_n_f64(0x1p-960);
            sh = vmulq_f64(sh, f);
            sl = vmulq_f64(sl, f);
            th = vmulq_f64(th, f);
            tl = vmulq_f64(tl, f);
            ab = vmulq_f64(ab, f);
            e += 960;
        }
    }
    DD hi = two_sum(vgetq_lane_f64(sh, 0), vgetq_lane_f64(sh, 1));
    m = two_sum(hi.hi, hi.lo + (vgetq_lane_f64(sl, 0) + vgetq_lane_f64(sl, 1)));
    magnitude = vgetq_lane_f64(ab, 0) + vgetq_lane_f64(ab, 1);
    return std::isfinite(m.hi);
}

/** sum_k (p)_k / (b)_k z^k / k! = m 2^e; false if it did not converge. */
bool series_1f1(DD p, double b, double z, DD& m, int& e) {
    double magnitude = 0;
    return lite_series<false>(p, {0.0, 0.0}, {b, 0.0}, {z, 0.0}, kSeriesTail, m, e, magnitude);
}

/** sum_s (p)_s (q)_s / s! y^-s, false unless the terms fall below the rounding level before
 * they start to grow. */
bool asymptotic_sum(DD p, DD q, double y, DD& sum) {
    DD t{1.0, 0.0};
    DDAccumulator acc{1.0, 0.0};
    for (double s = 0; s < 1000; ++s) {
        DD next = t * ((p + s) * (q + s) / ((s + 1.0) * y));
        if (std::fabs(next.hi) > std::fabs(t.hi)) {
            return false;
        }
        t = next;
        acc.add(t);
        // The error of an asymptotic series stopped here is about its next term.
        if (std::fabs(t.hi) <= kSeriesTail * std::fabs(acc.hi)) {
            sum = acc.value();
            return true;
        }
    }
    return false;
}

/** The limit of 1F1(a; b; x) at x = +-inf, for b not a non-positive integer. */
double hyp1f1_infinite(double a, double b, double x) {
    if (a == 0) {
        return 1.0;
    }
    if (is_nonpositive_integer(a)) {
        // A polynomial of degree m = -a with leading coefficient (-1)^m / (b)_m.
        bool odd = std::fmod(-a, 2.0) != 0;
        double sign = odd ? -1.0 : 1.0;
        // (b)_m has one negative factor b + k for each k < min(m, -b).
        double negative = b < 0 ? std::fmin(-a, std::ceil(-b)) : 0.0;
        sign *= std::fmod(negative, 2.0) != 0 ? -1.0 : 1.0;
        return (x < 0 && odd ? -sign : sign) * kInf;
    }
    if (x > 0) {
        // Gamma(b) / Gamma(a) e^x x^(a - b).
        return gamma_sign(b) * gamma_sign(a) * kInf;
    }
    // Gamma(b) / Gamma(b - a) |x|^-a.
    return a > 0 ? 0.0 : gamma_sign(b) * gamma_sign(b - a) * kInf;
}

/** sum_k (p)_k (q)_k / (c)_k z^k / k! = m 2^e, z exact in double-double, and the sum of the
 * magnitudes of its terms on the same scale; false if it did not converge. */
bool series_2f1(DD p, DD q, DD c, DD z, DD& m, int& e, double& magnitude) {
    return lite_series<true>(p, q, c, z, kSeriesTail, m, e, magnitude);
}

/** The bound on the relative error of the float64 rest of a budgeted 2F1 series (5 u). */
constexpr double kTailBudget = 0x1.4p-51;

/** The tail bound, relative to the sum, at which a budgeted 2F1 series stops. */
constexpr double kBudgetedTail = 0x1p-56;

/**
 * 2F1(p, q; c; z) = m 2^e by the series with the budgeted float64 rest, relative error below
 * kTailBudget + kBudgetedTail where the bound of the rest allows, else by the series with the
 * float64 rest from kFloatTail on; false if it did not converge.
 */
bool series_2f1(DD p, DD q, double c, DD z, DD& m, int& e) {
    double magnitude = 0;
    bool terminating =
        (is_nonpositive_integer(p.hi) && p.lo == 0) || (is_nonpositive_integer(q.hi) && q.lo == 0);
    if (!terminating) {
        double error = 0;
        if (!lite_series<true>(p, q, {c, 0.0}, z, kBudgetedTail, m, e, magnitude, true, &error)) {
            return false;
        }
        if (error <= kTailBudget * std::fabs(m.hi)) {
            return true;
        }
    }
    return series_2f1(p, q, {c, 0.0}, z, m, e, magnitude);
}

/** K = 2F1(p, q; c; z0) - 1 and K' for 0 < z0 < 1, scaled by 2^-e, from the series. Leaving out
 * the leading 1 keeps K to full relative precision when p q is tiny. */
bool series_2f1_derivative(DD p, DD q, double c, double z0, DD& g, DD& gp, int& e) {
    DD t{1.0, 0.0};
    DDAccumulator s;
    DDAccumulator sd; // sum k t_k = z K'
    e = 0;
    for (double k = 0; k < kMaxTerms; ++k) {
        DD ck = two_sum(c, k);
        t = t * ((p + k) * (q + k) * z0 / (ck * (k + 1.0)));
        s.add(t);
        sd.add(t * (k + 1.0));
        // The derivative only enters the next steps through h K', so both sums are measured
        // against the larger of the two.
        if (std::fabs(t.hi) * (k + 1.0) <=
                kTaylorTail * std::fmax(std::fabs(s.hi), std::fabs(sd.hi)) &&
            std::fabs((p.hi + k + 1.0) * (q.hi + k + 1.0) * z0) <
                std::fabs((ck.hi + 1.0) * (k + 2.0))) {
            g = s.value();
            gp = sd.value() / z0;
            return true;
        }
        if (!std::isfinite(s.hi) || e > (1 << 20) || e < -(1 << 20)) {
            return false;
        }
        if (std::fabs(s.hi) > 1e290) {
            s.scale(0x1p-960);
            t = t * 0x1p-960;
            sd.scale(0x1p-960);
            e += 960;
        }
        // K is of the size of p q, which may be far below the double range of the terms.
        if (s.hi != 0 && std::fabs(s.hi) < 1e-200) {
            s.scale(0x1p600);
            t = t * 0x1p600;
            sd.scale(0x1p600);
            e -= 600;
        }
    }
    return false;
}

/** 2F1(p, q; c; z) for 3/4 < z < 1 with w = 1 - z exact in double-double. The series gives
 * K = 2F1 - 1 and K' at z = 3/4, then Taylor steps of
 * z (1 - z) K'' + (c - (p + q + 1) z) K' - p q K = p q carry them towards 1, each step half the
 * distance to the singular point. Following K rather than 2F1 keeps the part of 2F1 that is
 * singular at 1 to full relative precision even when its coefficient, a multiple of p q, is
 * tiny. */
bool continued_2f1(DD p, DD q, double c, DD w_target, DD& m, int& e) {
    DD g{0.0, 0.0};
    DD gp{0.0, 0.0};
    if (!series_2f1_derivative(p, q, c, 0.75, g, gp, e)) {
        return false;
    }
    DD pq = p * q;
    DD rhs = pq * std::ldexp(1.0, -e);
    DD w{0.25, 0.0};
    DD pq1 = p + q + 1.0;
    // Inside the guaranteed domain a few thousand steps suffice; far outside it (c of 1e20, say)
    // the stiff steps would take billions, so the step count is bounded.
    for (int steps = 0; (w - w_target).hi > 0; ++steps) {
        if (steps == kMaxTaylorSteps) {
            return false;
        }
        DD h = w * 0.5;
        DD z0 = DD{1.0, 0.0} - w;
        // Locally K behaves like e^(lambda t) with z0 w lambda^2 + B lambda - p q = 0,
        // B = c - (p + q + 1) z0. A Taylor step of length h sums terms up to e^(|lambda| h)
        // (with alternating signs when lambda < 0), so the step is held to kStiffStep / |lambda|.
        double bz_hi = c - pq1.hi * z0.hi;
        double zw = z0.hi * w.hi;
        double lambda =
            (std::fabs(bz_hi) + std::sqrt(bz_hi * bz_hi + 4.0 * zw * std::fabs(pq.hi))) /
            (2.0 * zw);
        if (lambda * h.hi > kStiffStep) {
            h = DD{kStiffStep / lambda, 0.0};
        }
        if ((w - h - w_target).hi < 0) {
            h = w - w_target;
        }
        // With u_n = k_n h^n the Taylor coefficients of K at z0 satisfy
        // u_(n+2) = ((n + p)(n + q) h^2 u_n - (n + 1)((1 - 2 z0) n + c - (p + q + 1) z0) h u_(n+1)
        //           + [n = 0] p q h^2) / (z0 (1 - z0) (n + 1)(n + 2)).
        DD inv_a = DD{1.0, 0.0} / (z0 * w);
        DD d = w * 2.0 - 1.0;
        DD bz = DD{c, 0.0} - pq1 * z0;
        DD h2 = h * h;
        DD h2a = h2 * inv_a;
        DD ha = h * inv_a;
        DD u0 = g;
        DD u1 = gp * h;
        DDAccumulator value;
        value.add(u0);
        value.add(u1);
        DDAccumulator slope; // sum n u_n = h K'(z0 + h)
        slope.add(u1);
        for (double n = 0; n < 10000; ++n) {
            // u_(n+2) = f0 u_n - f1 u_(n+1): the factors do not depend on the coefficients, so
            // only two products and a sum lie on the dependency chain.
            double nn = (n + 1.0) * (n + 2.0);
            DD f0 = (p + n) * (q + n) * h2a / nn;
            DD f1 = (d * n + bz) * ha / (n + 2.0);
            DD u2 = f0 * u0 - f1 * u1;
            if (n == 0) {
                u2 = u2 + rhs * h2a / nn;
            }
            value.add(u2);
            slope.add(u2 * (n + 2.0));
            double size = std::fabs(u1.hi) + std::fabs(u2.hi);
            if (n > 2 && size * (n + 2.0) <=
                             kTaylorTail * std::fmax(std::fabs(value.hi), std::fabs(slope.hi))) {
                break;
            }
            u0 = u1;
            u1 = u2;
        }
        g = value.value();
        gp = slope.value() / h;
        w = w - h;
        // One step changes K by at most about 2^|c - p - q|: keep it well inside the range.
        double size = std::fmax(std::fabs(g.hi), std::fabs(gp.hi * w.hi));
        if (size > 1e150 || (size < 1e-150 && size > 0)) {
            int shift = std::ilogb(size);
            g = g * std::ldexp(1.0, -shift);
            gp = gp * std::ldexp(1.0, -shift);
            rhs = rhs * std::ldexp(1.0, -shift);
            e += shift;
        }
        // Beyond 2^20 in the exponent the value is far outside the float64 range.
        if (!std::isfinite(g.hi) || !std::isfinite(gp.hi) || e > (1 << 20) || e < -(1 << 20)) {
            return false;
        }
    }
    // 2F1 = 1 + K, with the 1 on the same scale.
    m = g + std::ldexp(1.0, -e);
    return true;
}

/** w^p = m 2^e for w > 0 in double-double, from log_ext (absolute error below 5e-21); inside the
 * float64 range, exp_ext_dd takes the exponent directly and e = 0. */
DD pow_split(DD w, DD p, int& e) {
    DD l = (detail::log_ext(w.hi) + w.lo / w.hi) * p;
    if (std::fabs(l.hi) < 700.0) {
        e = 0;
        return detail::exp_ext_dd(l);
    }
    return exp_split(l, e);
}

/** True for an exact integer. */
bool is_integer_dd(DD v) {
    return v.lo == 0 && v.hi == std::nearbyint(v.hi);
}

/** The smallest z from which gauss_2f1 tries the connection formula at 1 - z. */
constexpr double kConnectionFrom = 0.75;

/** The largest bound on the relative error at which the connection formula is accepted. */
constexpr double kConnectionError = 0x1p-50;

/**
 * 2F1(p, q; c; z) = m 2^e for 1/2 < z < 1 by the connection formula at w = 1 - z (DLMF 15.8.4),
 * with s = c - p - q:
 *   Gamma(c) Gamma(s) / (Gamma(c - p) Gamma(c - q)) 2F1(p, q; 1 - s; w)
 *   + w^s Gamma(c) Gamma(-s) / (Gamma(p) Gamma(q)) 2F1(c - p, c - q; 1 + s; w),
 * whose series converge like w^k instead of z^k. The Gamma ratios carry about 70 bits; the two
 * terms may cancel, and so may the terms of each series, so the result is accepted only where a
 * bound on its relative error, from the ratios' bounds, the magnitudes of the series terms and the
 * sizes of the two terms, is below kConnectionError. False otherwise, also for integer s (where
 * the formula needs its limit) and outside the range of the Gamma ratios.
 */
bool connection_2f1(DD p, DD q, double c, DD w, DD& m, int& e) {
    DD cc{c, 0.0};
    DD s = cc - p - q;
    if (is_integer_dd(s)) {
        return false;
    }
    DD cp = cc - p;
    DD cq = cc - q;
    // Each term as a double-double mantissa times 2^k with a bound on its relative error; a
    // factor 1 / Gamma at a pole makes the term zero.
    DD v[2] = {{0.0, 0.0}, {0.0, 0.0}};
    int k[2] = {0, 0};
    double bound[2] = {0.0, 0.0};
    DD lw = detail::log_ext(w.hi) + w.lo / w.hi;
    for (int t = 0; t < 2; ++t) {
        DD a = t == 0 ? p : cp;
        DD b = t == 0 ? q : cq;
        DD den[2] = {t == 0 ? cp : p, t == 0 ? cq : q};
        if ((is_nonpositive_integer(den[0].hi) && den[0].lo == 0) ||
            (is_nonpositive_integer(den[1].hi) && den[1].lo == 0)) {
            continue;
        }
        DD sign_s = t == 0 ? s : -s;
        DD num[2] = {cc, sign_s};
        DD ratio{0.0, 0.0};
        DD exponent{0.0, 0.0};
        double error = 0;
        if (!gamma_ratio(num, den, ratio, exponent, error)) {
            return false;
        }
        DD f{0.0, 0.0};
        int ef = 0;
        double magnitude = 0;
        if (!series_2f1(a, b, DD{1.0, 0.0} - sign_s, w, f, ef, magnitude)) {
            return false;
        }
        if (t == 1) {
            DD power = lw * s;
            exponent = exponent + power;
            error += std::fabs(power.hi) * 0x1p-66;
        }
        int ke = 0;
        v[t] = ratio * f * exp_split(exponent, ke);
        k[t] = ke + ef;
        bound[t] = error + 0x1p-60 * magnitude / std::fabs(f.hi);
    }
    int top = std::max(k[0], k[1]);
    DD a0 = v[0] * std::ldexp(1.0, std::max(k[0] - top, -1000));
    DD a1 = v[1] * std::ldexp(1.0, std::max(k[1] - top, -1000));
    DD total = a0 + a1;
    double error = std::fabs(a0.hi) * bound[0] + std::fabs(a1.hi) * bound[1];
    if (!(error <= kConnectionError * std::fabs(total.hi))) {
        return false;
    }
    m = total;
    e = top;
    return true;
}

/**
 * 2F1(p, q; c; z) for 0 <= z < 1, z exact in double-double, with w = 1 - z exact in double-double
 * from `one_minus_x`: w itself, or its reciprocal for Pfaff's z = x / (x - 1). w is formed only
 * where z needs it.
 */
bool gauss_2f1(DD p, DD q, double c, DD z, DD one_minus_x, bool reciprocal, DD& m, int& e) {
    bool polynomial = is_nonpositive_integer(p.hi) && p.lo == 0;
    polynomial = polynomial || (is_nonpositive_integer(q.hi) && q.lo == 0);
    if (!polynomial && z.hi >= kConnectionFrom) {
        DD w = reciprocal ? DD{1.0, 0.0} / one_minus_x : one_minus_x;
        if (connection_2f1(p, q, c, w, m, e)) {
            return true;
        }
        if (z.hi > 0.9) {
            return continued_2f1(p, q, c, w, m, e);
        }
    }
    return series_2f1(p, q, c, z, m, e);
}

} // namespace

double hyp1f1(double a, double b, double x) {
    if (std::isnan(a) || std::isnan(b) || std::isnan(x) || std::isinf(a) || std::isinf(b)) {
        return kNan;
    }
    // At a pole b = -n the function is defined only when the series stops first, at a = -m
    // with m <= n.
    bool terminating = is_nonpositive_integer(a);
    if (is_nonpositive_integer(b) && !(terminating && a >= b)) {
        return kNan;
    }
    if (x == 0 || a == 0) {
        return 1.0;
    }
    if (std::isinf(x)) {
        return hyp1f1_infinite(a, b, x);
    }
    DD m{0.0, 0.0};
    int e = 0;
    if (terminating || x > 0) {
        if (!terminating && x > kAsymptotic && a > 0 && b > 0) {
            // Gamma(b) / Gamma(a) e^x x^(a - b) sum (b - a)_s (1 - a)_s / s! x^-s.
            DD sum{0.0, 0.0};
            DD bma = two_sum(b, -a);
            if (asymptotic_sum(bma, two_sum(1.0, -a), x, sum)) {
                DD lg = lgamma_dd(DD{b, 0.0}) - lgamma_dd(DD{a, 0.0}) + x - bma * log_dd(x);
                DD f = exp_split(lg, e);
                return scaled_to_double(f * sum, e);
            }
        }
        if (!terminating && x > kAsymptotic) {
            // |1F1| ~ |Gamma(b) / Gamma(a)| e^x x^(a - b): far beyond the range it overflows,
            // with the sign of Gamma(b) / Gamma(a).
            double size = std::lgamma(b) - std::lgamma(a) + x + (a - b) * std::log(x);
            if (size > 720.0) {
                return gamma_sign(b) * gamma_sign(a) * kInf;
            }
        }
        if (!series_1f1(DD{a, 0.0}, b, x, m, e)) {
            return kNan;
        }
        return scaled_to_double(m, e);
    }
    // Kummer's transformation 1F1(a; b; x) = e^x 1F1(b - a; b; -x) makes the terms of one sign
    // for a <= b, with b - a exact in double-double.
    double y = -x;
    DD bma = two_sum(b, -a);
    if (y > kAsymptotic && b > 0 && bma.hi > 0) {
        // Gamma(b) / Gamma(b - a) y^-a sum (a)_s (1 + a - b)_s / s! y^-s.
        DD sum{0.0, 0.0};
        if (asymptotic_sum(DD{a, 0.0}, DD{1.0, 0.0} - bma, y, sum)) {
            DD lg = lgamma_dd(DD{b, 0.0}) - lgamma_dd(bma) - log_dd(y) * a;
            DD f = exp_split(lg, e);
            return scaled_to_double(f * sum, e);
        }
    }
    if (!series_1f1(bma, b, y, m, e)) {
        return kNan;
    }
    int ex = 0;
    DD f = exp_split(DD{x, 0.0}, ex);
    return scaled_to_double(m * f, e + ex);
}

double hyp2f1(double a, double b, double c, double x) {
    if (std::isnan(a) || std::isnan(b) || std::isnan(c) || std::isnan(x) || std::isinf(a) ||
        std::isinf(b) || std::isinf(c)) {
        return kNan;
    }
    // A polynomial when a or b is a non-positive integer: -m with the smaller m stops first.
    double stop = -kInf;
    if (is_nonpositive_integer(a)) {
        stop = a;
    }
    if (is_nonpositive_integer(b)) {
        stop = std::fmax(stop, b);
    }
    bool terminating = stop > -kInf;
    if (is_nonpositive_integer(c) && !(terminating && stop >= c)) {
        return kNan;
    }
    if (x == 0 || a == 0 || b == 0) {
        return 1.0;
    }
    DD m{0.0, 0.0};
    int e = 0;
    if (terminating) {
        if (std::isinf(x)) {
            return kNan;
        }
        if (!series_2f1(DD{a, 0.0}, DD{b, 0.0}, c, DD{x, 0.0}, m, e)) {
            return kNan;
        }
        return scaled_to_double(m, e);
    }
    if (!(x < 1.0)) {
        // The series diverges at x = 1 when every term is positive; beyond 1 the value is complex.
        return x == 1.0 && a > 0 && b > 0 && c > 0 && c - a - b <= 0 ? kInf : kNan;
    }
    if (x == -kInf) {
        return a > 0 && b > 0 ? 0.0 : kNan;
    }
    DD cma = two_sum(c, -a);
    DD cmb = two_sum(c, -b);
    DD one_minus_x = two_sum(1.0, -x);
    if (x > 0) {
        // Direct series, or Euler's transformation (1 - x)^(c - a - b) 2F1(c - a, c - b; c; x),
        // whichever has terms of one sign.
        bool direct = (a > 0 && b > 0) || !(cma.hi > 0 && cmb.hi > 0);
        if (direct) {
            if (!gauss_2f1(DD{a, 0.0}, DD{b, 0.0}, c, DD{x, 0.0}, one_minus_x, false, m, e)) {
                return kNan;
            }
            return scaled_to_double(m, e);
        }
        if (!gauss_2f1(cma, cmb, c, DD{x, 0.0}, one_minus_x, false, m, e)) {
            return kNan;
        }
        int ep = 0;
        DD f = pow_split(one_minus_x, cma - b, ep);
        return scaled_to_double(m * f, e + ep);
    }
    // Pfaff's transformation (1 - x)^-a 2F1(a, c - b; c; x / (x - 1)), with a and b exchanged
    // when that gives terms of one sign; z = x / (x - 1) lies in (0, 1) and is exact.
    bool swap = !(a > 0 && cmb.hi >= 0) && (b > 0 && cma.hi >= 0);
    DD p = swap ? DD{b, 0.0} : DD{a, 0.0};
    DD q = swap ? cma : cmb;
    DD z = DD{x, 0.0} / -one_minus_x;
    if (!gauss_2f1(p, q, c, z, one_minus_x, true, m, e)) {
        return kNan;
    }
    int ep = 0;
    DD f = pow_split(one_minus_x, -p, ep);
    return scaled_to_double(m * f, e + ep);
}

void hyp1f1(const double* a, const double* b, const double* x, double* y, std::int64_t n,
            DomainCount& count) {
    detail::batch<3>(
        kIndexHyp1f1, [](double p, double q, double z) { return hyp1f1(p, q, z); }, {a, b, x}, y, n,
        count);
}

void hyp2f1(const double* a, const double* b, const double* c, const double* x, double* y,
            std::int64_t n, DomainCount& count) {
    detail::batch<4>(
        kIndexHyp2f1, [](double p, double q, double r, double z) { return hyp2f1(p, q, r, z); },
        {a, b, c, x}, y, n, count);
}

} // namespace pyst::special
