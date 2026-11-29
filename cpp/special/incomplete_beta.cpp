// SPDX-License-Identifier: MIT
/**
 * @file
 * The regularized incomplete beta function and its inverse in x (docs/design/special.md
 * section 7).
 */

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

#include <arm_neon.h>

#include "special/approx.hpp"
#include "special/batch.hpp"
#include "special/double_double.hpp"
#include "special/kernels.hpp"
#include "special/special.hpp"

namespace pyst::special {

namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kTiny = 1e-300;
constexpr int kMaxTerms = 2'000'000;
/** Parameters a up to which 1 - I comes from complement_small_a for x <= 1/2 and b x <= 1. */
constexpr double kSmallA = 1e-6;

/**
 * log(z^a (1 - z)^b / (a B(a, b))) with z and 1 - z both given exactly; with `full`, log a is a
 * double-double too.
 */
DD log_prefix_dd(double a, double b, DD z, DD one_minus_z, bool full) {
    DD log_a = full ? log_dd(a) : DD{std::log(a), 0.0};
    return log_dd(z) * a + log_dd(one_minus_z) * b - log_a - log_beta_dd(a, b);
}

/**
 * The continued fraction of I_z(a, b) = prefix * fraction (modified Lentz, in double-double),
 * which converges fast for z < (a + 1) / (a + b + 2); the iteration stops when a step changes the
 * value by less than `tolerance` relative.
 */
DD continued_fraction(double a, double b, DD z, double tolerance) {
    DD qab = DD{a, 0.0} + b;
    DD qap = DD{a, 0.0} + 1.0;
    DD qam = DD{a, 0.0} - 1.0;
    DD one{1.0, 0.0};
    auto guard = [](DD v) {
        return std::fabs(v.hi) < kTiny ? DD{kTiny, 0.0} : v;
    };
    DD c = one;
    DD d = guard(one - qab * z / qap);
    d = one / d;
    DD h = d;
    for (int m = 1; m < kMaxTerms; ++m) {
        auto dm = static_cast<double>(m);
        double m2 = 2.0 * dm;
        // Even step: m (b - m) z / ((a - 1 + 2m) (a + 2m)).
        DD aa = (DD{b, 0.0} - dm) * dm * z / ((qam + m2) * (DD{a, 0.0} + m2));
        d = one / guard(one + aa * d);
        c = guard(one + aa / c);
        h = h * d * c;
        // Odd step: -(a + m) (a + b + m) z / ((a + 2m) (a + 1 + 2m)).
        aa = -((DD{a, 0.0} + dm) * (qab + dm) * z) / ((DD{a, 0.0} + m2) * (qap + m2));
        d = one / guard(one + aa * d);
        c = guard(one + aa / c);
        DD delta = d * c;
        h = h * delta;
        if (std::fabs((delta - 1.0).hi) < tolerance) {
            break;
        }
    }
    return h;
}

/** Parameters up to which the prefix may come from the 70-bit kernels (lgamma_ext). */
constexpr double kExtParameter = 256.0;

/**
 * z^a (1 - z)^b / (a B(a, b)) with about 70 bits, for a + b <= kExtParameter: log_ext, lgamma_ext
 * (absolute error below 6e-19 there) and exp_ext_dd. Its exponent is at most about 1e4 in size, so
 * the prefix is within 1e-17 relative.
 */
DD prefix_ext(double a, double b, DD z, DD one_minus_z) {
    DD log_beta = lgamma_ext(DD{a, 0.0}) + lgamma_ext(DD{b, 0.0}) - lgamma_ext(two_sum(a, b));
    DD l = (detail::log_ext(z.hi) + z.lo / z.hi) * a +
           (detail::log_ext(one_minus_z.hi) + one_minus_z.lo / one_minus_z.hi) * b -
           detail::log_ext(a) - log_beta;
    return detail::exp_ext_dd(l);
}

/**
 * I_z(a, b) by its continued fraction. The float64 log a costs about |log a| / 2 ULP of I, so it
 * is a double-double for a >= 1e5, for a >= 8 when b <= 1e-6 (where the other terms of the
 * prefix are exact enough for it to reach 4 ULP), and with `exact` (the inverse, whose root
 * amplifies the error of I by about 1/a). When `complement` asks for 1 - I as well and I exceeds
 * 1/2, the error of I is amplified by I / (1 - I): log a is then a double-double too, and above
 * 0.999 (small a below the mean) the fraction also runs on to a relative change of 1e-30.
 */
DD fraction(double a, double b, DD z, DD one_minus_z, bool complement, bool exact) {
    DD h = continued_fraction(a, b, z, 1e-20);
    DD i{0.0, 0.0};
    bool ext = !exact && a + b <= kExtParameter;
    if (ext) {
        i = prefix_ext(a, b, z, one_minus_z) * h;
    }
    // Near the bottom of the range the prefix and the fraction are combined before the one
    // rounding of the exponential.
    if (!ext || i.hi < 0x1p-1000) {
        bool full = exact || a >= 1e5 || (a >= 8.0 && b <= kSmallA);
        DD log_prefix = log_prefix_dd(a, b, z, one_minus_z, full);
        i = log_prefix.hi > -700.0 ? exp_dd(log_prefix) * h : exp_dd(log_prefix + log_dd(h));
    }
    if (complement && i.hi > 0.5) {
        if (i.hi > 0.999) {
            h = continued_fraction(a, b, z, 1e-30);
        }
        i = exp_dd(log_prefix_dd(a, b, z, one_minus_z, true)) * h;
    }
    return i;
}

/** I_x(a, b) and 1 - I_x(a, b) for 0 < x < 1. */
struct Pair {
    DD lower;
    DD upper;
};

/**
 * psi(z) in double-double for z = hi + lo >= 1: the upward shift
 * psi(z) = psi(z + n) - sum_(j < n) 1 / (z + j) to z + n >= 16, then the asymptotic series
 * log z - 1 / (2z) - sum_(k = 1..8) B_2k / (2k z^2k), whose next term is below 7e-22.
 */
DD digamma_dd(DD z) {
    DD shift{0.0, 0.0};
    while (z.hi < 16.0) {
        shift = shift + DD{1.0, 0.0} / z;
        z = z + 1.0;
    }
    double w = 1.0 / (z.hi * z.hi);
    // B_2k / (2k) for k = 1 .. 8.
    constexpr std::array<double, 8> kBernoulli{1.0 / 12.0,   -1.0 / 120.0,    1.0 / 252.0,
                                               -1.0 / 240.0, 1.0 / 132.0,     -691.0 / 32760.0,
                                               1.0 / 12.0,   -3617.0 / 8160.0};
    double tail = kBernoulli[7];
    for (std::size_t k = 7; k-- > 0;) {
        tail = std::fma(tail, w, kBernoulli[k]);
    }
    return log_dd(z) - DD{0.5, 0.0} / z - tail * w - shift;
}

/**
 * 1 - I_x(a, b) for a <= 1e-6, x <= 1/2 and b x <= 1, where I is close to 1 below the mean and
 * no form of I has the absolute accuracy that 1 - I, about a E_1(b x) or a (-log x - psi(b)),
 * needs; above the mean the continued fraction of I_(1-x)(b, a) converges only for b x > 1.
 * From the series I = x^a G (1 + a S), G = Gamma(a + b) / (Gamma(1 + a) Gamma(b)),
 * S = sum_(n >= 1) (1 - b)_n x^n / (n! (n + a)) (DLMF 8.17.7; its first-order form in a is
 * DiDonato and Morris's APSER, ACM TOMS 18, 1992): 1 - I = -expm1(L) - e^L a S with
 * L = a log x + log G and
 * log G = -log1p(a / b) + log Gamma(1 + a + b) - log Gamma(1 + a) - log Gamma(1 + b)
 *       = -log1p(a / b) + a (psi(1 + b) + euler) + a^2 / 2 (psi'(1 + b) - zeta(2))
 *         + a^3 / 6 (psi''(1 + b) + 2 zeta(3)) + O(a^4).
 * The polygamma functions at 1 + b are bounded by their values at 1, so the neglected terms are
 * below 1e-24 a, while 1 - I exceeds 0.2 a. For b x near 1, log x + psi(1 + b) and the two
 * terms of 1 - I cancel by a few digits, so psi, L and S are double-doubles.
 */
double complement_small_a(double a, double b, double x) {
    constexpr double kZeta2 = 1.6449340668482264;
    constexpr double kTwoZeta3 = 2.4041138063191885;
    DD inner = log_dd(x) + digamma_dd(two_sum(1.0, b)) + kEulerDd;
    double higher =
        0.5 * a * a *
        ((polygamma(1.0, 1.0 + b) - kZeta2) + a / 3.0 * (polygamma(2.0, 1.0 + b) + kTwoZeta3));
    DD l = inner * a - std::log1p(a / b) + higher;
    DD term{1.0, 0.0};
    DD s{0.0, 0.0};
    for (double n = 1; n < 200; ++n) {
        term = term * two_sum(n, -b) * x / n;
        DD t = term / two_sum(n, a);
        s = s + t;
        if (std::fabs(t.hi) <= 1e-32 * std::fabs(s.hi)) {
            break;
        }
    }
    return to_double(-expm1_dd(l) - exp_dd(l) * s * a);
}

/**
 * I_x(a, b) and its complement; the one selected by `upper` has its full relative accuracy, and
 * `exact` takes the prefix in double-double throughout.
 */
Pair beta_pair(double a, double b, double x, bool upper, bool exact) {
    DD z{x, 0.0};
    DD w = two_sum(1.0, -x);
    if (upper && !exact && a <= kSmallA && x <= 0.5 && b * x <= 1.0) {
        double j = complement_small_a(a, b, x);
        return {DD{1.0, 0.0} - j, DD{j, 0.0}};
    }
    if (x < a / (a + b)) {
        DD i = fraction(a, b, z, w, upper, exact);
        return {i, DD{1.0, 0.0} - i};
    }
    // 1 - I_x(a, b) = I_(1 - x)(b, a).
    DD j = fraction(b, a, w, z, !upper, exact);
    return {DD{1.0, 0.0} - j, j};
}

/** A float64 product with the roundings of its factors and products carried apart. */
struct Product {
    double hi = 1.0;
    double lo = 0.0;

    void multiply(DD f) {
        double p = hi * f.hi;
        lo = std::fma(hi, f.hi, -p) + (lo * f.hi + hi * f.lo);
        hi = p;
    }
};

/** A sum of double-doubles: the high parts by two_sum, the low parts in float64. */
struct Sum {
    double hi = 0.0;
    double lo = 0.0;

    void add(DD v) {
        DD s = two_sum(hi, v.hi);
        hi = s.hi;
        lo += s.lo + v.lo;
    }
};

/** log z for z = hi + lo > 0 with about 70 bits. */
DD log_ext(DD z) {
    DD l = detail::log_ext(z.hi);
    return {l.hi, l.lo + z.lo / z.hi};
}

/**
 * The shift of log Gamma(z) = log Gamma(z + k) - log(z (z + 1) ... (z + k - 1)) to z + k in
 * [8, 9), for 0 < z < 8 (k = 0 for z >= 8): with z = n + f, n = floor(z), the factors are f + m for
 * m = n ... 7, each exact as a double-double from one fast two-sum, and z + k = f + 8.
 */
struct Shift {
    Product product;
    double k = 0.0;
    DD shifted{0.0, 0.0};
};

[[gnu::always_inline]] inline Shift shift_up(DD z) {
    Shift r;
    if (z.hi >= 8.0) {
        r.shifted = z;
        return r;
    }
    double n = std::floor(z.hi);
    double f = z.hi - n;
    r.k = 8.0 - n;
    for (int j = 0; j < 8; ++j) {
        auto m = static_cast<double>(j);
        double s = m + f;
        DD factor{s, (f - (s - m)) + z.lo};
        r.product.multiply(m >= n ? factor : DD{1.0, 0.0});
    }
    double top = 8.0 + f;
    r.shifted = {top, (f - (top - 8.0)) + z.lo};
    return r;
}

/**
 * (z - 1/2) log z + mu(z) for z >= 8, Stirling's series without -z + log(2 pi) / 2, about 70
 * bits; mu(z) = P(1 / z^2) / z is below 0.011 and needs only float64.
 */
[[gnu::always_inline]] inline DD stirling_part(DD z) {
    double w = 1.0 / z.hi;
    double mu = w * kStirlingScaled.pieces[0](w * w);
    DD lz = detail::log_ext(z.hi);
    lz.lo += z.lo * w;
    DD l = lz * DD{z.hi - 0.5, z.lo};
    return {l.hi, l.lo + mu};
}

/** Parameters inside which the float64 algorithms of beta_fast apply. */
constexpr double kFastLow = 1e-3;
constexpr double kFastHigh = 1e5;

/** Two double-doubles in the lanes of NEON vectors, for the log Gamma parts of a and b. */
struct DDPair {
    float64x2_t hi;
    float64x2_t lo;
};

inline DDPair two_sum_pair(float64x2_t a, float64x2_t b) {
    float64x2_t s = vaddq_f64(a, b);
    float64x2_t v = vsubq_f64(s, a);
    return {s, vaddq_f64(vsubq_f64(a, vsubq_f64(s, v)), vsubq_f64(b, v))};
}

inline DDPair quick_two_sum_pair(float64x2_t a, float64x2_t b) {
    float64x2_t s = vaddq_f64(a, b);
    return {s, vsubq_f64(b, vsubq_f64(s, a))};
}

inline DDPair two_prod_pair(float64x2_t a, float64x2_t b) {
    float64x2_t p = vmulq_f64(a, b);
    return {p, vfmaq_f64(vnegq_f64(p), a, b)};
}

/** The product of the double-doubles of the lanes, as operator* of two DD. */
inline DDPair multiply_pair(DDPair a, DDPair b) {
    DDPair p = two_prod_pair(a.hi, b.hi);
    return quick_two_sum_pair(
        p.hi, vaddq_f64(p.lo, vaddq_f64(vmulq_f64(a.hi, b.lo), vmulq_f64(a.lo, b.hi))));
}

/** Product::multiply in both lanes. */
inline void multiply_product(DDPair& product, DDPair f) {
    float64x2_t p = vmulq_f64(product.hi, f.hi);
    float64x2_t e = vfmaq_f64(vnegq_f64(p), product.hi, f.hi);
    product.lo = vaddq_f64(e, vaddq_f64(vmulq_f64(product.lo, f.hi), vmulq_f64(product.hi, f.lo)));
    product.hi = p;
}

/** detail::log_ext for the normal positive numbers of both lanes, in the same operations. */
inline DDPair log_ext_pair(float64x2_t x) {
    uint64x2_t bits = vreinterpretq_u64_f64(x);
    float64x2_t e =
        vcvtq_f64_s64(vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(bits, 52)), vdupq_n_s64(1023)));
    uint64x2_t index = vandq_u64(vshrq_n_u64(bits, 45), vdupq_n_u64(127));
    auto i0 = static_cast<std::size_t>(vgetq_lane_u64(index, 0));
    auto i1 = static_cast<std::size_t>(vgetq_lane_u64(index, 1));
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

/** shift_up of two float64 arguments, one per lane. */
struct ShiftPair {
    DDPair product;
    float64x2_t k;
    DDPair shifted;
};

inline ShiftPair shift_up_pair(float64x2_t z) {
    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t zero = vdupq_n_f64(0.0);
    float64x2_t eight = vdupq_n_f64(8.0);
    uint64x2_t small = vcltq_f64(z, eight);
    float64x2_t n = vrndmq_f64(z);
    float64x2_t f = vsubq_f64(z, n);
    float64x2_t first = vbslq_f64(small, n, eight);
    ShiftPair r{{one, zero}, vsubq_f64(eight, first), {z, zero}};
    if ((vgetq_lane_u64(small, 0) | vgetq_lane_u64(small, 1)) == 0) {
        return r;
    }
    for (int j = 0; j < 8; ++j) {
        float64x2_t m = vdupq_n_f64(static_cast<double>(j));
        float64x2_t s = vaddq_f64(m, f);
        float64x2_t lo = vsubq_f64(f, vsubq_f64(s, m));
        uint64x2_t take = vcgeq_f64(m, first);
        multiply_product(r.product, {vbslq_f64(take, s, one), vbslq_f64(take, lo, zero)});
    }
    float64x2_t top = vaddq_f64(eight, f);
    r.shifted = {vbslq_f64(small, top, z),
                 vbslq_f64(small, vsubq_f64(f, vsubq_f64(top, eight)), zero)};
    return r;
}

/** stirling_part of both lanes. */
inline DDPair stirling_part_pair(DDPair z) {
    const auto& poly = kStirlingScaled.pieces[0];
    float64x2_t w = vdivq_f64(vdupq_n_f64(1.0), z.hi);
    float64x2_t s =
        vmulq_f64(vsubq_f64(vmulq_f64(w, w), vdupq_n_f64(poly.mid)), vdupq_n_f64(poly.scale));
    float64x2_t p = vdupq_n_f64(poly.c[poly.c.size() - 1]);
    for (std::size_t i = poly.c.size() - 1; i-- > 0;) {
        p = vfmaq_f64(vdupq_n_f64(poly.c[i]), p, s);
    }
    float64x2_t mu = vmulq_f64(w, p);
    DDPair lz = log_ext_pair(z.hi);
    lz.lo = vfmaq_f64(lz.lo, z.lo, w);
    DDPair l = multiply_pair(lz, {vsubq_f64(z.hi, vdupq_n_f64(0.5)), z.lo});
    return {l.hi, vaddq_f64(l.lo, mu)};
}

/**
 * The part of the prefix that depends on a and b alone: -log B(a, b) from Stirling's series after
 * the upward shifts of a, b and a + b to [8, 9) (the terms -z cancel up to the integer shifts),
 * without the shift products, which multiply the exponential as their ratio.
 */
struct BetaPart {
    Sum log;
    Product num;
    Product den;
};

BetaPart beta_part(double a, double b) {
    DD s = two_sum(a, b);
    ShiftPair h = shift_up_pair(float64x2_t{a, b});
    Shift hs = shift_up(s);
    DDPair st = stirling_part_pair(h.shifted);
    BetaPart r;
    r.num = {vgetq_lane_f64(h.product.hi, 0), vgetq_lane_f64(h.product.lo, 0)};
    r.num.multiply({vgetq_lane_f64(h.product.hi, 1), vgetq_lane_f64(h.product.lo, 1)});
    r.den = hs.product;
    r.log.add(stirling_part(hs.shifted));
    r.log.add({-vgetq_lane_f64(st.hi, 0), -vgetq_lane_f64(st.lo, 0)});
    r.log.add({-vgetq_lane_f64(st.hi, 1), -vgetq_lane_f64(st.lo, 1)});
    r.log.add({(vgetq_lane_f64(h.k, 0) + vgetq_lane_f64(h.k, 1)) - hs.k, 0.0});
    r.log.add(-kHalfLogTwoPi);
    return r;
}

/**
 * x^a y^b / (d B(a, b)) with x and y = 1 - x exact, about 70 bits, as a double-double; 0 when it
 * is below about e^-700. `with_y` false leaves out y^b.
 */
DD prefix_from(const BetaPart& part, double a, double b, DD x, DD y, double d, bool with_y) {
    Sum l = part.log;
    Product den = part.den;
    den.multiply({d, 0.0});
    DD lx = log_ext(x);
    l.add(two_prod(lx.hi, a));
    l.lo += lx.lo * a;
    if (with_y) {
        DD ly = log_ext(y);
        l.add(two_prod(ly.hi, b));
        l.lo += ly.lo * b;
    }
    if (!(l.hi > -700.0)) {
        return {0.0, 0.0};
    }
    double inv = 1.0 / den.hi;
    double q = part.num.hi * inv;
    double q_lo = (std::fma(-q, den.hi, part.num.hi) + part.num.lo - q * den.lo) * inv;
    return detail::exp_ext_dd(quick_two_sum(l.hi, l.lo)) * DD{q, q_lo};
}

/**
 * sum_(j >= 1) (1 - b)_j x^j / (j! (a + j)), the power series of DiDonato and Morris's BPSER:
 * I_x(a, b) = x^a / (a B(a, b)) (1 + a times it), up to a term below `tolerance` of the sum.
 */
double power_series(double a, double b, double x, double tolerance) {
    double c = 1.0;
    double s = 0.0;
    for (double j = 1; j < 400; ++j) {
        c *= (j - b) * x / j;
        double t = c / (a + j);
        s += t;
        if (std::fabs(t) <= tolerance * std::fabs(s)) {
            break;
        }
    }
    return s;
}

/** The most steps of fraction_f64. */
constexpr int kFractionSteps = 256;

/**
 * The most steps of beta_inc's fractions: longer ones (a small second parameter near the mean)
 * reach about 4 ULP and go to the double-double path. The inverse, whose roots are found within a
 * few ULP from such residuals, takes up to kFractionSteps on the side lambda >= 0.
 */
constexpr int kFractionStepsShort = 64;

/**
 * The continued fraction of DiDonato and Morris's BFRAC in float64, I_x(a, b) = x^a y^b / B(a, b)
 * times it, for lambda = a y - b x >= 0, where its terms are positive: r = 1 / (beta_0 +
 * alpha_1 / (beta_1 + alpha_2 / (beta_2 + ...))). The forward recurrence of the convergents
 * (rescaled every fourth step) finds the number of steps, where a step changes the value by
 * less than `tolerance`; the value is then evaluated backward
 * from one step further, where each rounding is damped by the steps above it (about 2 ULP,
 * against up to 6 for the forward value). Returns 0 when it has not converged after `limit` steps.
 */
double fraction_f64(double a, double b, double x, double y, double lambda, int limit,
                    double tolerance) {
    // Written before being read: no initialization.
    std::array<double, kFractionSteps + 2> alpha;
    std::array<double, kFractionSteps + 2> beta_;
    double c = 1.0 + lambda;
    double c0 = b / a;
    double inv_a = 1.0 / a;
    double yp1 = y + 1.0;
    double beta0 = c / (1.0 + inv_a);
    // With s_n = a + 2n - 1: alpha_n = p (p + b/a) (a/s_n)^2 w x and
    // beta_n = n + w/s_n + (a + n)/s_(n+1) (c + n (y + 1)), p = 1 + (n - 1)/a, w = n (b - n) x.
    double inv_s = 1.0 / (a + 1.0);
    auto coefficient = [&](int k) {
        auto n = static_cast<double>(k);
        double p = 1.0 + (n - 1.0) * inv_a;
        double inv_next = 1.0 / (a + (2.0 * n + 1.0));
        double w = n * (b - n) * x;
        double e = a * inv_s;
        alpha[static_cast<std::size_t>(k)] = (p * (p + c0) * e * e) * (w * x);
        beta_[static_cast<std::size_t>(k)] = n + w * inv_s + (a + n) * inv_next * (c + n * yp1);
        inv_s = inv_next;
    };
    double an = 0.0;
    double bn = 1.0;
    double anp1 = 1.0;
    double bnp1 = beta0;
    double r = 1.0 / beta0;
    int steps = 0;
    for (int k = 1; k <= limit; ++k) {
        coefficient(k);
        double al = alpha[static_cast<std::size_t>(k)];
        double be = beta_[static_cast<std::size_t>(k)];
        // The older convergents enter through the product, so that one fused multiply-add per
        // step lies on the dependency chain.
        double a2 = std::fma(be, anp1, al * an);
        double b2 = std::fma(be, bnp1, al * bn);
        an = anp1;
        bn = bnp1;
        anp1 = a2;
        bnp1 = b2;
        if ((k & 1) == 0) {
            double r0 = r;
            r = a2 / b2;
            if (std::fabs(r - r0) <= tolerance * r) {
                steps = k;
                break;
            }
        }
        if ((k & 3) == 0) {
            // Rescaled by the power of two that brings b2 into [1, 2): exact, and no division.
            auto e = (std::bit_cast<std::uint64_t>(b2) >> 52U) & 0x7ffU;
            double scale = std::bit_cast<double>((0x7feULL - e) << 52U);
            an *= scale;
            bn *= scale;
            anp1 *= scale;
            bnp1 *= scale;
        }
    }
    if (steps == 0) {
        return 0.0;
    }
    // Backward: g_k = beta_k + alpha_(k+1) / g_(k+1) as the ratio u / v of two recurrences
    // without divisions, rescaled by powers of two. A slowly converging fraction still changes
    // by about its last step divided by 1 - rho (rho the ratio of the steps) when that step is
    // small, so long fractions start an eighth further down.
    int depth = std::min(steps + 1 + steps / 8, kFractionSteps + 1);
    for (int k = steps + 1; k <= depth; ++k) {
        coefficient(k);
    }
    double u = beta_[static_cast<std::size_t>(depth)];
    double v = 1.0;
    for (int k = depth - 1; k >= 1; --k) {
        double next = std::fma(beta_[static_cast<std::size_t>(k)], u,
                               alpha[static_cast<std::size_t>(k + 1)] * v);
        v = u;
        u = next;
        if (std::fabs(u) > 0x1p500) {
            u *= 0x1p-500;
            v *= 0x1p-500;
        }
    }
    // r = 1 / (beta_0 + alpha_1 / g_1) = u / (beta_0 u + alpha_1 v).
    return u / std::fma(beta0, u, alpha[1] * v);
}

/** The stopping tolerance of full evaluations; cheap ones (the inverse far from the root) stop at
 * kCheapTolerance. */
constexpr double kFullTolerance = 0x1p-55;
constexpr double kCheapTolerance = 0x1p-36;

/** How plan_fast leaves an element to finish_fast. */
enum class Method : unsigned char { kSeries, kFraction, kZero, kSlow };

/**
 * The float64 evaluation of one element, split in two: plan_fast chooses the side and the method
 * and computes the prefix, which has no hard-to-predict branches, so that the batched loop overlaps
 * the prefixes of consecutive elements; finish_fast runs the series or the fraction.
 */
struct Plan {
    double a;
    double b;
    DD x;
    DD y;
    double lambda;
    DD prefix;
    Method method;
    bool complement;
    int limit;
    /** The relative size of the last term or step of the series and the fraction. */
    double tolerance = kFullTolerance;
    /** log B(a, b) for a float64 prefix (about 1e-13 relative), or nan for the 70-bit one. */
    double log_beta = kNan;
};

/**
 * The prefix of I_x(a, b) for the power series where b x <= 0.7 and x <= 0.2, else for the
 * continued fraction (lambda = a y - b x).
 */
void plan_side(const BetaPart& part, Plan& p) {
    double xf = to_double(p.x);
    bool series = p.b * xf <= 0.7 && xf <= 0.2;
    p.method = series ? Method::kSeries : Method::kFraction;
    if (std::isnan(p.log_beta)) {
        p.prefix = prefix_from(part, p.a, p.b, p.x, p.y, series ? p.a : 1.0, !series);
    } else {
        double l = p.a * (std::log(p.x.hi) + p.x.lo / p.x.hi) - p.log_beta;
        l += series ? -std::log(p.a) : p.b * (std::log(p.y.hi) + p.y.lo / p.y.hi);
        p.prefix = {l > -700.0 ? std::exp(l) : 0.0, 0.0};
    }
    if (!(p.prefix.hi > 0)) {
        p.method = Method::kZero;
    }
}

/**
 * I_x(a, b) of a planned side as a double-double, with a bound `error` on its absolute error, or
 * false where the fraction has not converged. The series enters as 1 + a s with a s exact, so
 * that its rounding shrinks with a; the fraction is within about 2 ULP. A prefix below about
 * e^-700 gives 0.
 */
bool finish_side(const Plan& p, DD& t, double& error) {
    if (p.method == Method::kZero) {
        t = {0.0, 0.0};
        error = 0.0;
        return true;
    }
    if (p.method == Method::kSeries) {
        DD as = two_prod(p.a, power_series(p.a, p.b, to_double(p.x), p.tolerance));
        t = p.prefix * (DD{1.0, 0.0} + as);
        error = p.prefix.hi * (std::fabs(as.hi) * 0x1p-51 + 0x1p-62);
        return true;
    }
    int limit = p.lambda >= 0 ? p.limit : kFractionStepsShort;
    double r = fraction_f64(p.a, p.b, to_double(p.x), to_double(p.y), p.lambda, limit, p.tolerance);
    t = p.prefix * r;
    error = t.hi * 0x1p-52;
    return r > 0;
}

/** Whether 1 - T keeps the error of T within one ULP of 1 - T. */
bool complement_accurate(DD t, double error) {
    return error <= 0x1p-52 * (1.0 - t.hi);
}

/**
 * The plan of I_x(a, b), or of 1 - I_x(a, b) with `upper`, for 0 < x < 1 and parameters inside
 * [kFastLow, kFastHigh]; anything else is left to the double-double path. The side with
 * lambda >= 0 (x at most the mean) is evaluated.
 */
Plan plan_with(const BetaPart& part, double a, double b, double x, bool upper, int limit,
               double log_beta = kNan) {
    Plan p{a, b, {x, 0.0}, two_sum(1.0, -x), 0.0, {0.0, 0.0}, Method::kSlow, upper, limit};
    if (!std::isnan(log_beta)) {
        p.tolerance = kCheapTolerance;
        p.log_beta = log_beta;
    }
    p.lambda = to_double(two_prod(a, p.y.hi) - two_prod(b, x) + a * p.y.lo);
    if (p.lambda < 0) {
        std::swap(p.a, p.b);
        std::swap(p.x, p.y);
        p.lambda = -p.lambda;
        p.complement = !upper;
    }
    plan_side(part, p);
    return p;
}

bool fast_parameters(double a, double b) {
    return a >= kFastLow && a <= kFastHigh && b >= kFastLow && b <= kFastHigh;
}

Plan plan_fast(double a, double b, double x, bool upper) {
    if (!(fast_parameters(a, b) && x > 0 && x < 1)) {
        return {a, b, {x, 0.0}, {0.0, 0.0}, 0.0, {0.0, 0.0}, Method::kSlow, upper, 0};
    }
    return plan_with(beta_part(a, b), a, b, x, upper, kFractionStepsShort);
}

/** The largest tail T taken for 1 - T where the other side has failed (an amplification of 3). */
constexpr double kComplementLimit = 0.75;

/**
 * The value of a plan as a double-double, or false for the double-double path. When the wanted
 * value is 1 - T and the tail T exceeds 1/2, the other side (lambda < 0) is evaluated directly
 * instead: the fraction, evaluated backward, keeps its accuracy a little beyond the mean. Where the
 * fraction does not converge (a small second parameter near the mean), the other side may still
 * have the power series. The other side needs B(b, a) = B(a, b) again (`part`, recomputed when
 * null).
 */
bool finish_dd(const Plan& p, const BetaPart* part, DD& out) {
    if (p.method == Method::kSlow) {
        return false;
    }
    // The other side: the same options, the parameters and arguments exchanged.
    Plan q = p;
    std::swap(q.a, q.b);
    std::swap(q.x, q.y);
    q.lambda = -p.lambda;
    q.complement = !p.complement;
    DD t{0.0, 0.0};
    double error = 0.0;
    if (finish_side(p, t, error)) {
        if (!p.complement || complement_accurate(t, error)) {
            out = p.complement ? DD{1.0, 0.0} - t : t;
            return true;
        }
        plan_side(part != nullptr ? *part : beta_part(p.b, p.a), q);
        double other_error = 0.0;
        if (q.method != Method::kZero && finish_side(q, out, other_error)) {
            return true;
        }
        if (t.hi <= kComplementLimit) {
            out = DD{1.0, 0.0} - t;
            return true;
        }
        return false;
    }
    plan_side(part != nullptr ? *part : beta_part(p.b, p.a), q);
    if (q.method != Method::kSeries) {
        return false;
    }
    finish_side(q, t, error);
    if (q.complement && !complement_accurate(t, error) && t.hi > kComplementLimit) {
        return false;
    }
    out = q.complement ? DD{1.0, 0.0} - t : t;
    return true;
}

bool finish_fast(const Plan& p, double& out) {
    DD v{0.0, 0.0};
    // Values below the normal range need the double-double path, which rounds them once.
    if ((p.method == Method::kZero && !p.complement) || !finish_dd(p, nullptr, v)) {
        return false;
    }
    out = to_double(v);
    return true;
}

/** The double-double evaluation, for everything that finish_fast leaves. */
double beta_inc_slow(double a, double b, double x, bool upper) {
    if (std::isnan(a) || std::isnan(b) || std::isnan(x) || !(a > 0) || !(b > 0) || x < 0 || x > 1 ||
        std::isinf(a) || std::isinf(b)) {
        return kNan;
    }
    if (x == 0 || x == 1) {
        return (x == 1) != upper ? 1.0 : 0.0;
    }
    Pair r = beta_pair(a, b, x, upper, false);
    return to_double(upper ? r.upper : r.lower);
}

} // namespace

double beta_inc(double a, double b, double x, bool upper) {
    double v = 0.0;
    return finish_fast(plan_fast(a, b, x, upper), v) ? v : beta_inc_slow(a, b, x, upper);
}

namespace {

/** The inverse by the double-double evaluations, for everything that inverse_fast leaves. */
double beta_inc_inv_slow(double a, double b, double p, bool upper) {
    if (std::isnan(a) || std::isnan(b) || std::isnan(p) || !(a > 0) || !(b > 0) || p < 0 || p > 1 ||
        std::isinf(a) || std::isinf(b)) {
        return kNan;
    }
    if (p == 0 || p == 1) {
        return (p == 1) != upper ? 1.0 : 0.0;
    }
    // Solve I_z(alpha, beta) = t with t <= 1/2: z = x for the lower function, z = 1 - x (and the
    // parameters swapped) for the upper one, since 1 - I_x(a, b) = I_(1 - x)(b, a). 1 - p is
    // exact for p >= 1/2.
    bool complement = upper ? p <= 0.5 : p > 0.5;
    double t = p <= 0.5 ? p : 1.0 - p;
    double alpha = complement ? b : a;
    double beta_ = complement ? a : b;
    // The unknown u is z when the root is at most 1/2, otherwise w = 1 - z (F(w) =
    // 1 - I_w(beta, alpha) = I_z(alpha, beta)), so that u is never close to 1.
    bool flip = to_double(beta_pair(alpha, beta_, 0.5, false, false).lower) < t;
    double first = flip ? beta_ : alpha;
    // Starting value: for the lower tail the leading term z^alpha / (alpha B), in double-double
    // (it is the answer itself when the root is tiny); otherwise Majumder and Bhattacharjee
    // (AS 109) for alpha, beta > 1, or the middle of the half interval.
    double u = 0.25;
    double tail = 1.0;
    DD log_b = log_beta_dd(alpha, beta_);
    if (!flip) {
        DD log_u = (log_dd(t) + std::log(alpha) + log_b) / alpha;
        if (log_u.hi < -700.0) {
            // Below the normal range the leading term is exact to first order.
            u = to_double(exp_dd(log_u));
            return complement ? to_double(two_sum(1.0, -u)) : u;
        }
        tail = to_double(exp_dd(log_u));
    }
    if (tail < 1e-3) {
        u = tail;
    } else if (alpha > 1 && beta_ > 1) {
        double y = std::sqrt(2.0) * erfc_inv(2.0 * t);
        double r = (y * y - 3.0) / 6.0;
        double s = 1.0 / (2.0 * alpha - 1.0);
        double v = 1.0 / (2.0 * beta_ - 1.0);
        double h = 2.0 / (s + v);
        double w = y * std::sqrt(h + r) / h - (v - s) * (r + 5.0 / 6.0 - 2.0 / (3.0 * h));
        double e = beta_ * std::exp(2.0 * w);
        u = flip ? e / (alpha + e) : alpha / (alpha + e);
    } else if (!flip) {
        u = tail;
    }
    if (!(u > 0 && u < 0.5)) {
        u = 0.25;
    }
    // Halley's method on h(s) = log F(e^s) - log t, s = log u, inside a bracket. The residuals
    // come from the 70-bit evaluation until they fall below 1e-12, then from double-double
    // evaluations (`exact`), the last of which confirms the root.
    double low = 0;
    double high = 0.5;
    double other = flip ? alpha : beta_;
    bool exact = false;
    for (int iteration = 0; iteration < 300; ++iteration) {
        bool exact_residual = exact;
        DD v_dd = two_sum(1.0, -u);
        // F and the derivative of F against log u.
        Pair r = flip ? beta_pair(beta_, alpha, u, true, exact)
                      : beta_pair(alpha, beta_, u, false, exact);
        DD f_dd = flip ? r.upper : r.lower;
        double f = to_double(f_dd);
        // u F'(u) = u^first (1 - u)^(other - 1) / B, with sign - when flipped (F decreases);
        // 70 bits are plenty for it.
        DD log_v = detail::log_ext(v_dd.hi) + v_dd.lo / v_dd.hi;
        double slope = detail::exp_ext(detail::log_ext(u) * first + log_v * (other - 1.0) - log_b);
        slope = flip ? -slope : slope;
        if (!(f > 0)) {
            // F underflowed: u is too small (not flipped) or too large (flipped).
            (flip ? high : low) = u;
            u = flip ? (low > 0 ? std::sqrt(low * u) : 0.5 * u) : 0.5 * (u + high);
            continue;
        }
        double ratio = f / t;
        double g = ratio > 0.5 && ratio < 2.0 ? std::log1p(to_double((f_dd - t) / t))
                                              : std::log(f) - std::log(t);
        // The sign of a 70-bit residual this close to the root may be wrong, so it does not move
        // the bracket.
        bool reliable = exact_residual || std::fabs(g) >= 1e-12;
        if (!reliable) {
            exact = true;
        }
        if (reliable) {
            if ((g > 0) != flip) {
                high = u;
            } else {
                low = u;
            }
        }
        if (g == 0) {
            if (exact_residual) {
                break;
            }
            continue;
        }
        if (slope == 0) {
            // The derivative underflowed far from the root: bisect.
            u = low > 0 ? std::sqrt(low * high) : 0.5 * high;
            continue;
        }
        // h' = d = u F' / F and, with u F'' / F' = (first - 1) - (other - 1) u / (1 - u),
        // h'' = d (first - (other - 1) u / (1 - u) - d); the Halley correction is taken only
        // where it changes the Newton step by less than half.
        double d = slope / f;
        double step = g / d;
        double halley = 1.0 - 0.5 * step * (first - (other - 1.0) * u / v_dd.hi - d);
        if (halley > 0.5 && halley < 2.0) {
            step /= halley;
        }
        double next = u * std::exp(-step);
        if (std::fabs(next - u) <= 4e-16 * u) {
            u = next;
            if (exact_residual) {
                break;
            }
            exact = true;
            continue;
        }
        if (!(next > low && next < high)) {
            next = low > 0 ? std::sqrt(low * high) : 0.5 * high;
        }
        u = next;
    }
    // x = z or 1 - z, with z = u or 1 - u.
    return complement != flip ? to_double(two_sum(1.0, -u)) : u;
}

/** Halley steps below this size (in log u) end the inverse without another evaluation. */
constexpr double kStepLimit = 1e-6;

/** Predicted next steps above this size leave the next evaluation cheap. */
constexpr double kCheapStep = 1e-5;

/**
 * The inverse in float64 where the float64 evaluation applies (false elsewhere): the same Halley
 * iteration on h(s) = log F(e^s) - log t as the double-double inverse, with F from finish_dd. Its
 * residual is accurate to a few ULP of F, so the root is within a few ULP where
 * d = u F'(u) / F >= 1; where d is small (a small first parameter), the root lies low enough for
 * the power series, whose rounding enters through a s and so shrinks with d. B(alpha, beta) is
 * computed once; the derivative needs only float64.
 */
bool inverse_fast(double a, double b, double p, bool upper, double& out) {
    if (!fast_parameters(a, b)) {
        return false;
    }
    bool complement = upper ? p <= 0.5 : p > 0.5;
    double t = p <= 0.5 ? p : 1.0 - p;
    double alpha = complement ? b : a;
    double beta_ = complement ? a : b;
    BetaPart part = beta_part(alpha, beta_);
    double log_b = -(part.log.hi + part.log.lo) - std::log(part.num.hi / part.den.hi);
    // A cheap evaluation (float64 prefix, residual within about 1e-10) serves the first step,
    // which starts far from the root; the steps that end the iteration use full ones.
    auto evaluate = [&](double u, bool flipped, DD& f, bool cheap) {
        double l = cheap ? log_b : kNan;
        Plan q = flipped ? plan_with(part, beta_, alpha, u, true, kFractionSteps, l)
                         : plan_with(part, alpha, beta_, u, false, kFractionSteps, l);
        return finish_dd(q, &part, f);
    };
    // The start, as for the double-double inverse, also decides the orientation: the unknown is
    // z while the start is at most 1/2, else 1 - z. A step beyond 1/2 checks it at 1/2 once.
    double log_u = (std::log(t) + std::log(alpha) + log_b) / alpha;
    if (log_u < -700.0) {
        return false;
    }
    double tail = std::exp(log_u);
    double z = 0.25;
    double one_minus_z = 0.75;
    if (tail < 1e-3) {
        z = tail;
        one_minus_z = 1.0 - tail;
    } else if (alpha > 1 && beta_ > 1) {
        double y = std::sqrt(2.0) * erfc_inv(2.0 * t);
        double r = (y * y - 3.0) / 6.0;
        double s = 1.0 / (2.0 * alpha - 1.0);
        double v = 1.0 / (2.0 * beta_ - 1.0);
        double h = 2.0 / (s + v);
        double w = y * std::sqrt(h + r) / h - (v - s) * (r + 5.0 / 6.0 - 2.0 / (3.0 * h));
        double e = beta_ * std::exp(2.0 * w);
        z = alpha / (alpha + e);
        one_minus_z = e / (alpha + e);
    } else {
        z = tail;
        one_minus_z = 1.0 - tail;
    }
    bool flip = z > 0.5;
    double u = flip ? one_minus_z : z;
    if (!(u > 0 && u < 0.5)) {
        u = 0.25;
    }
    double first = flip ? beta_ : alpha;
    double other = flip ? alpha : beta_;
    bool checked = false;
    double low = 0;
    double high = 0.5;
    bool done = false;
    bool cheap = true;
    for (int iteration = 0; iteration < 100; ++iteration) {
        DD f_dd{0.0, 0.0};
        if (!evaluate(u, flip, f_dd, cheap)) {
            return false;
        }
        double f = to_double(f_dd);
        if (!(f > 0)) {
            (flip ? high : low) = u;
            u = flip ? (low > 0 ? std::sqrt(low * u) : 0.5 * u) : 0.5 * (u + high);
            continue;
        }
        double ratio = f / t;
        double g = ratio > 0.5 && ratio < 2.0 ? std::log1p(to_double((f_dd - t) / t))
                                              : std::log(f) - std::log(t);
        if (cheap && std::fabs(g) < 1e-9) {
            // Too close to the root for the sign of a cheap residual.
            cheap = false;
            continue;
        }
        if ((g > 0) != flip) {
            high = u;
        } else {
            low = u;
        }
        if (g == 0) {
            done = true;
            break;
        }
        // u F'(u) = u^first (1 - u)^(other - 1) / B, with sign - when flipped.
        double slope = std::exp(first * std::log(u) + (other - 1.0) * std::log1p(-u) - log_b);
        slope = flip ? -slope : slope;
        if (!(slope != 0 && std::isfinite(slope))) {
            u = low > 0 ? std::sqrt(low * high) : 0.5 * high;
            continue;
        }
        double d = slope / f;
        double step = g / d;
        double curvature = first - (other - 1.0) * u / (1.0 - u) - d;
        double halley = 1.0 - 0.5 * step * curvature;
        if (halley > 0.5 && halley < 2.0) {
            step /= halley;
        }
        // The next step is about step^3 (curvature / 2)^2; while it is not yet small enough to
        // end the iteration, the next evaluation may be cheap.
        double scale = std::fmax(1.0, 0.25 * curvature * curvature);
        bool was_cheap = cheap;
        cheap = std::fabs(step * step * step) * scale > kCheapStep;
        double next = u * std::exp(-step);
        if (std::fabs(step) <= kStepLimit && !was_cheap) {
            // Halley's step leaves an error of the order of step^3.
            u = next;
            done = true;
            break;
        }
        if (!(next > low && next < high)) {
            if (next >= high && high == 0.5 && !checked) {
                checked = true;
                DD half{0.0, 0.0};
                if (!evaluate(0.5, flip, half, false)) {
                    return false;
                }
                if ((half.hi < t) != flip) {
                    // The root lies beyond 1/2: the other orientation.
                    flip = !flip;
                    std::swap(first, other);
                    low = 0;
                    high = 0.5;
                    u = next < 1.0 ? 1.0 - next : 0.25;
                    continue;
                }
            }
            next = low > 0 ? std::sqrt(low * high) : 0.5 * high;
        }
        u = next;
    }
    if (!done) {
        return false;
    }
    out = complement != flip ? to_double(two_sum(1.0, -u)) : u;
    return true;
}

} // namespace

double beta_inc_inv(double a, double b, double p, bool upper) {
    if (std::isnan(a) || std::isnan(b) || std::isnan(p) || !(a > 0) || !(b > 0) || p < 0 || p > 1 ||
        std::isinf(a) || std::isinf(b)) {
        return kNan;
    }
    if (p == 0 || p == 1) {
        return (p == 1) != upper ? 1.0 : 0.0;
    }
    double v = 0.0;
    return inverse_fast(a, b, p, upper, v) ? v : beta_inc_inv_slow(a, b, p, upper);
}

namespace {

/**
 * The batched beta_inc in blocks: first the plans of a block (its arguments read before any result
 * is written, so that y may alias them), then their values.
 */
template <std::size_t M>
void beta_inc_blocks(const std::array<Box<3>, M>& domain, const double* a, const double* b,
                     const double* x, double* y, std::int64_t n, bool upper, DomainCount& count) {
    constexpr std::int64_t kBlock = 32;
    std::array<Plan, kBlock> plans;
    std::array<std::array<double, 3>, kBlock> args;
    std::int64_t outside = 0;
    for (std::int64_t start = 0; start < n; start += kBlock) {
        std::int64_t m = std::min(kBlock, n - start);
        for (std::int64_t i = 0; i < m; ++i) {
            auto k = static_cast<std::size_t>(i);
            args[k] = {a[start + i], b[start + i], x[start + i]};
            plans[k] = plan_fast(args[k][0], args[k][1], args[k][2], upper);
        }
        for (std::int64_t i = 0; i < m; ++i) {
            auto k = static_cast<std::size_t>(i);
            double v = 0.0;
            if (!finish_fast(plans[k], v)) {
                v = beta_inc_slow(args[k][0], args[k][1], args[k][2], upper);
            }
            y[start + i] = v;
            outside += counts_outside(domain, args[k], v) ? 1 : 0;
        }
    }
    count.outside += outside;
}

} // namespace

void beta_inc(const double* a, const double* b, const double* x, double* y, std::int64_t n,
              bool upper, DomainCount& count) {
    if (upper) {
        beta_inc_blocks(kDomainBetaIncUpper, a, b, x, y, n, true, count);
    } else {
        beta_inc_blocks(kDomainBetaInc, a, b, x, y, n, false, count);
    }
}

void beta_inc_inv(const double* a, const double* b, const double* p, double* y, std::int64_t n,
                  bool upper, DomainCount& count) {
    if (upper) {
        detail::batch<3>(
            kDomainBetaIncInvUpper,
            [](double s, double t, double u) { return beta_inc_inv(s, t, u, true); }, {a, b, p}, y,
            n, count);
    } else {
        detail::batch<3>(
            kDomainBetaIncInv,
            [](double s, double t, double u) { return beta_inc_inv(s, t, u, false); }, {a, b, p}, y,
            n, count);
    }
}

} // namespace pyst::special
