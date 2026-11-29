// SPDX-License-Identifier: MIT
/**
 * @file
 * Confluent and Gauss hypergeometric functions of real arguments (docs/design/special.md
 * section 14).
 */

#include <cmath>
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

bool is_nonpositive_integer(double v) {
    return v <= 0 && v == std::nearbyint(v);
}

/** A value m 2^e with m in double-double, rounded once to double. */
double scaled_to_double(DD m, int e) {
    return std::ldexp(to_double(m), e);
}

/** e^z = m 2^e with m within about 70 bits (exp_ext_dd of the reduced argument). */
DD exp_split(DD z, int& e) {
    double k = std::nearbyint(z.hi / kLn2.hi);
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

/** The product of two unnormalized hi + lo values, as hi + lo. */
inline void lite_mul(double ah, double al, double bh, double bl, double& h, double& l) {
    h = ah * bh;
    l = std::fma(ah, bh, -h) + std::fma(ah, bl, al * bh);
}

/**
 * sum_k (p)_k (q)_k / (c)_k z^k / k! = m 2^e (without the factor (q)_k when Q is false), z exact
 * in double-double, stopped once the tail bound is below `tail` of the sum; false if it did not
 * converge. The term ratios N / D come in pairs, one per lane: N and D as hi + lo from the exact
 * sums p + k, q + k and c + k with fused multiply-adds, and the ratio from one division. Terms are
 * carried as unnormalized hi + lo, so each keeps about 100 bits at a fraction of the cost of
 * double-double operations; the second term of a pair comes from the first term of the pair
 * before and the product of both ratios, so one product per pair lies on the dependency chain.
 * The ratios of the next pair are formed one step ahead, so the tail test needs no division.
 */
template <bool Q>
bool lite_series(DD p, DD q, double c, DD z, double tail, DD& m, int& e) {
    Shifted sp = shifted(p);
    Shifted sq = shifted(q);
    Shifted sc = shifted({c, 0.0});
    float64x2_t zh = vdupq_n_f64(z.hi);
    float64x2_t zl = vdupq_n_f64(z.lo);
    float64x2_t one = vdupq_n_f64(1.0);
    double az = std::fabs(z.hi);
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
    double th = 1.0;
    double tl = 0.0;
    DDAccumulator s{1.0, 0.0};
    e = 0;
    float64x2_t k = {0.0, 1.0};
    float64x2_t two = vdupq_n_f64(2.0);
    float64x2_t nh;
    float64x2_t nl;
    float64x2_t dh;
    float64x2_t dl;
    ratio_parts(k, nh, nl, dh, dl);
    for (double n = 0;; n += 2) {
        if (n >= kMaxTerms) {
            return false;
        }
        double n0 = vgetq_lane_f64(nh, 0);
        double n1 = vgetq_lane_f64(nh, 1);
        if (n0 == 0 || n1 == 0) {
            // The series terminates within this pair: (p + k)(q + k) = 0 exactly.
            if (n0 != 0) {
                double r0h = n0 / vgetq_lane_f64(dh, 0);
                double r0l = (std::fma(-r0h, vgetq_lane_f64(dh, 0), n0) +
                              std::fma(-r0h, vgetq_lane_f64(dl, 0), vgetq_lane_f64(nl, 0))) /
                             vgetq_lane_f64(dh, 0);
                double t1h = 0;
                double t1l = 0;
                lite_mul(th, tl, r0h, r0l, t1h, t1l);
                s.add({t1h, t1l});
            }
            break;
        }
        float64x2_t inv = vdivq_f64(one, dh);
        float64x2_t rh = vmulq_f64(nh, inv);
        float64x2_t rl = vmulq_f64(vaddq_f64(vfmsq_f64(nh, rh, dh), vfmsq_f64(nl, rh, dl)), inv);
        double r0h = vgetq_lane_f64(rh, 0);
        double r0l = vgetq_lane_f64(rl, 0);
        double r1h = vgetq_lane_f64(rh, 1);
        double r1l = vgetq_lane_f64(rl, 1);
        double ph = 0;
        double pl = 0;
        lite_mul(r0h, r0l, r1h, r1l, ph, pl);
        double t1h = 0;
        double t1l = 0;
        lite_mul(th, tl, r0h, r0l, t1h, t1l);
        lite_mul(th, tl, ph, pl, th, tl);
        s.add({t1h, t1l});
        s.add({th, tl});
        k = vaddq_f64(k, two);
        ratio_parts(k, nh, nl, dh, dl);
        // The ratios after the next one approach |z| (2F1) or 0 (1F1) from either side.
        double an = std::fabs(vgetq_lane_f64(nh, 0));
        double room = tail * std::fabs(s.hi);
        double at = std::fabs(th);
        bool done = at * an <= room * (std::fabs(vgetq_lane_f64(dh, 0)) - an);
        if constexpr (Q) {
            done = done && at * az <= room * (1.0 - az);
        }
        if (done) {
            break;
        }
        if (std::fabs(s.hi) > 1e290) {
            s.scale(0x1p-960);
            th *= 0x1p-960;
            tl *= 0x1p-960;
            e += 960;
        }
    }
    m = s.value();
    return std::isfinite(m.hi);
}

/** sum_k (p)_k / (b)_k z^k / k! = m 2^e; false if it did not converge. */
bool series_1f1(DD p, double b, double z, DD& m, int& e) {
    return lite_series<false>(p, {0.0, 0.0}, b, {z, 0.0}, kSeriesTail, m, e);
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
        for (double k = 0; k < -a; ++k) {
            sign *= (b + k < 0) ? -1.0 : 1.0;
        }
        return (x < 0 && odd ? -sign : sign) * kInf;
    }
    if (x > 0) {
        // Gamma(b) / Gamma(a) e^x x^(a - b).
        return gamma_sign(b) * gamma_sign(a) * kInf;
    }
    // Gamma(b) / Gamma(b - a) |x|^-a.
    return a > 0 ? 0.0 : gamma_sign(b) * gamma_sign(b - a) * kInf;
}

/** sum_k (p)_k (q)_k / (c)_k z^k / k! = m 2^e, z exact in double-double; false if it did not
 * converge. */
bool series_2f1(DD p, DD q, double c, DD z, DD& m, int& e) {
    return lite_series<true>(p, q, c, z, kSeriesTail, m, e);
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
    while ((w - w_target).hi > 0) {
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
        if (!std::isfinite(g.hi) || !std::isfinite(gp.hi)) {
            return false;
        }
    }
    // 2F1 = 1 + K, with the 1 on the same scale.
    m = g + std::ldexp(1.0, -e);
    return true;
}

/** 2F1(p, q; c; z) for 0 <= z < 1 with w = 1 - z, both exact in double-double. */
bool gauss_2f1(DD p, DD q, double c, DD z, DD w, DD& m, int& e) {
    bool polynomial = is_nonpositive_integer(p.hi) && p.lo == 0;
    polynomial = polynomial || (is_nonpositive_integer(q.hi) && q.lo == 0);
    if (polynomial || z.hi <= 0.9) {
        return series_2f1(p, q, c, z, m, e);
    }
    return continued_2f1(p, q, c, w, m, e);
}

/** w^p = m 2^e for w > 0 in double-double, from log_ext (absolute error below 5e-21). */
DD pow_split(DD w, DD p, int& e) {
    DD l = detail::log_ext(w.hi) + w.lo / w.hi;
    return exp_split(l * p, e);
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
            if (!gauss_2f1(DD{a, 0.0}, DD{b, 0.0}, c, DD{x, 0.0}, one_minus_x, m, e)) {
                return kNan;
            }
            return scaled_to_double(m, e);
        }
        if (!gauss_2f1(cma, cmb, c, DD{x, 0.0}, one_minus_x, m, e)) {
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
    if (!gauss_2f1(p, q, c, z, DD{1.0, 0.0} / one_minus_x, m, e)) {
        return kNan;
    }
    int ep = 0;
    DD f = pow_split(one_minus_x, -p, ep);
    return scaled_to_double(m * f, e + ep);
}

void hyp1f1(const double* a, const double* b, const double* x, double* y, std::int64_t n,
            DomainCount& count) {
    detail::batch<3>(
        kDomainHyp1f1, [](double p, double q, double z) { return hyp1f1(p, q, z); }, {a, b, x}, y,
        n, count);
}

void hyp2f1(const double* a, const double* b, const double* c, const double* x, double* y,
            std::int64_t n, DomainCount& count) {
    detail::batch<4>(
        kDomainHyp2f1, [](double p, double q, double r, double z) { return hyp2f1(p, q, r, z); },
        {a, b, c, x}, y, n, count);
}

} // namespace pyst::special
