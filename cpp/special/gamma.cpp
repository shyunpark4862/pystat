// SPDX-License-Identifier: MIT
/**
 * @file
 * The gamma family: Gamma, log Gamma, 1/Gamma, polygamma, zeta, Pochhammer, beta and binomial
 * coefficients (docs/design/special.md section 5).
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
constexpr double kInvPi = 0x1.45f306dc9c883p-2;
/** Above this argument Gamma overflows. */
constexpr double kGammaOverflow = 171.62437695630272;

bool is_integer(double x) {
    return std::isfinite(x) && x == std::floor(x);
}

/** A pole of Gamma: zero or a negative integer. */
bool is_pole(double x) {
    return x <= 0 && is_integer(x);
}

bool is_pole(DD z) {
    return z.lo == 0 && is_pole(z.hi);
}

double sinpi_reduced(double r) {
    return r * detail::piecewise(kSinpi, r * r);
}

double cospi_reduced(double r) {
    return detail::piecewise(kCospi, r * r);
}

/** sin(pi z) and cos(pi z) of z = hi + lo, reduced exactly to |r| <= 1/4 and a quadrant. */
double trig_pi(DD z, bool cosine) {
    double parity = 1.0;
    if (std::fabs(z.hi) >= 0x1p52) {
        // hi is an integer: sin(pi (hi + lo)) = (-1)^hi sin(pi lo), likewise for cos; lo carries
        // the fraction if any.
        parity = std::fmod(z.hi, 2.0) != 0 ? -1.0 : 1.0;
        z = {z.lo, 0};
    }
    double n = std::nearbyint(2 * z.hi);
    double r = (z.hi - 0.5 * n) + z.lo;
    auto q = static_cast<std::int64_t>(std::fmod(n, 4.0));
    q = (q + (cosine ? 1 : 0) + 4) % 4;
    double v = (q & 1) != 0 ? cospi_reduced(r) : sinpi_reduced(r);
    return parity * ((q & 2) != 0 ? -v : v);
}

/**
 * log Gamma(x) for 8 <= x < 2^52 as a double-double accurate to about 1e-21 relative, enough for
 * a float64 result within 0.51 ULP: (x - 1/2) log x - x + log(2 pi) / 2 + mu(x) with log x from
 * log_ext and the Stirling remainder mu(x) = P(1 / x^2) / x fitted in float64 (it is below 0.011,
 * so its rounding is below 2e-18 absolute).
 */
DD lgamma_ext(double x) {
    double w = 1.0 / x;
    double mu = w * kStirlingScaled.pieces[0](w * w);
    DD l = detail::log_ext(x) * (x - 0.5) - x;
    return (l + kHalfLogTwoPi) + mu;
}

/**
 * log Gamma(x) for 7.5 <= x < 172.5 as an unnormalized double-double with an absolute error below
 * 1e-17, enough for exp_ext to give Gamma and 1 / Gamma within 0.51 ULP: the Taylor series
 * log Gamma(n) + psi(n) f + f^2 P(f) at the nearest integer n, f = x - n exact, with log Gamma(n)
 * and psi(n) as double-doubles and the 12 coefficients of P from tables (its terms beyond f^13 are
 * below 1e-18). P(f) is at most 0.07 and f psi(n) at most 2.6, so the float64 parts round below
 * 1e-17 and only f psi(n) needs its exact product.
 */
DD lgamma_table(double x) {
    constexpr std::size_t kTerms = 12;
    double n = std::nearbyint(x);
    double f = x - n;
    auto i = static_cast<std::size_t>(static_cast<std::int64_t>(n) - 8);
    const double* c = &kLgammaTaylor[i * kTerms];
    double p = c[kTerms - 1];
    for (std::size_t j = kTerms - 1; j-- > 0;) {
        p = std::fma(p, f, c[j]);
    }
    DD l = kLgammaInteger[i];
    DD psi = kDigammaInteger[i];
    double eh = f * psi.hi;
    double el = std::fma(f, psi.hi, -eh) + f * psi.lo;
    // |f^2 P| < |f psi| and |f psi| < log Gamma(n), so the fast two-sums are exact.
    DD e = quick_two_sum(eh, f * f * p);
    DD s = quick_two_sum(l.hi, e.hi);
    return {s.hi, s.lo + (l.lo + (e.lo + el))};
}

/** log_ext of a double-double a > 0: the low part enters to first order. */
DD log_ext(DD a) {
    return detail::log_ext(a.hi) + a.lo / a.hi;
}

} // namespace

// For z >= 8 the Stirling sum with z a double-double; below, the shift
// log Gamma(z + k) - log(z (z + 1) ... (z + k - 1)) with the product in double-double.
DD lgamma_ext(DD z) {
    if (z.hi >= 8.0) {
        // mu = 1/(12 z) + T(1/z^2) / z^3 with 1/z and the leading term in double-double: the
        // float64 part is below 6e-6, so mu is accurate to 1e-21.
        double w = 1.0 / z.hi;
        DD inv{w, std::fma(-w, z.hi, 1.0) * w - z.lo * w * w};
        double w2 = w * w;
        DD mu = (inv / 12.0) + w * w2 * kStirlingScaledTail.pieces[0](w2);
        DD l = log_ext(z) * (z - 0.5) - z;
        return (l + kHalfLogTwoPi) + mu;
    }
    auto k = static_cast<int>(std::ceil(8.0 - z.hi));
    DD product = z;
    DD factor = z;
    for (int j = 1; j < k; ++j) {
        factor = factor + 1.0;
        product = product * factor;
    }
    return lgamma_ext(z + static_cast<double>(k)) - log_ext(product);
}

namespace {

/** Gamma(x) for 0 < x, without the double-double path where a polynomial suffices. */
[[gnu::always_inline]] inline double gamma_positive(double x) {
    if (x < 1.0) {
        return detail::piecewise_indexed<kGammaMid>(x + 1.0) / x;
    }
    if (x <= 23.0 && is_integer(x)) {
        return kFactorials[static_cast<std::size_t>(x) - 1];
    }
    if (x < 8.0) {
        return detail::piecewise_indexed<kGammaMid>(x);
    }
    if (x > kGammaOverflow) {
        return kInf;
    }
    return detail::exp_ext(lgamma_table(x));
}

/**
 * The Stirling remainder mu(z) = log Gamma(z) - (z - 1/2) log z + z - log(2 pi) / 2 for z >= 8: the
 * two leading terms in double-double, the rest in float64.
 */
DD stirling_remainder_dd(DD z) {
    double w = 1.0 / z.hi;
    double w2 = w * w;
    double rest = kStirling[kStirling.size() - 1];
    for (std::size_t k = kStirling.size() - 1; k-- > 2;) {
        rest = std::fma(rest, w2, kStirling[k]);
    }
    // 1 / (12 z) - 1 / (360 z^3) in double-double; the low part of z enters to first order
    // through mu'(z) = -1 / (12 z^2).
    DD lead = (DD{1.0, 0.0} / 12.0) / z.hi - ((DD{1.0, 0.0} / 360.0) / z.hi) * (w2);
    return lead + (rest * w2 * w2 * w - z.lo * w2 / 12.0);
}

/** Gamma(z) for z = hi + lo > 0: the low part enters to first order through digamma. */
double gamma_positive_dd(DD z) {
    if (z.hi >= 8.0) {
        return z.hi > kGammaOverflow ? kInf : to_double(exp_dd(lgamma_dd(z)));
    }
    double g = gamma_positive(z.hi);
    return z.lo == 0 ? g : g * (1.0 + digamma(z.hi) * z.lo);
}

/**
 * log Gamma(x + m) - log Gamma(x) for x >= 8 and x + m >= 8, from the Stirling series without
 * the cancellation of the two logarithms: (x - 1/2) log1p(m / x) + m log(x + m) - m + mu(x + m) -
 * mu(x).
 */
DD log_pochhammer_dd(double x, DD m) {
    DD z = m + x;
    DD ratio = m / x;
    DD l = (DD{x, 0} - 0.5) * log_dd(ratio + 1.0) + m * log_dd(z) - m;
    return l + (stirling_remainder_dd(z) - stirling_remainder_dd({x, 0}));
}

/** log |Gamma(z)| and the sign of Gamma(z); poles give (inf, nan). */
DD log_abs_gamma_dd(DD z, double& sign) {
    if (z.hi > 0) {
        sign = 1;
        return lgamma_dd(z);
    }
    if (is_pole(z)) {
        sign = kNan;
        return {kInf, 0};
    }
    double s = trig_pi(z, false);
    sign = s < 0 ? -1.0 : 1.0;
    // Gamma(z) = pi / (sin(pi z) Gamma(1 - z)).
    return kLogPi - log_dd(std::fabs(s)) - lgamma_dd(-z + 1.0);
}

/** Arguments up to this size keep the 70-bit sums of lgamma_ext below 1e-17 absolute. */
constexpr double kExtLimit = 256.0;

/**
 * A bound on the absolute error of lgamma_ext(z) and log_abs_gamma_ext: log_ext rounds its series
 * below 2e-21, which (z - 1/2) scales, and the shift and the remainder add less than 1e-20.
 */
double lgamma_ext_error(double z) {
    return 2e-21 * (std::fabs(z) + 8.0) + 1e-20;
}

/**
 * log |Gamma(z)| and the sign of Gamma(z) for |z| <= kExtLimit with about 70 bits, as
 * log_abs_gamma_dd; poles give (inf, nan).
 */
DD log_abs_gamma_ext(DD z, double& sign) {
    if (z.hi > 0) {
        sign = 1;
        return lgamma_ext(z);
    }
    if (is_pole(z)) {
        sign = kNan;
        return {kInf, 0};
    }
    double s = trig_pi(z, false);
    sign = s < 0 ? -1.0 : 1.0;
    return kLogPi - detail::log_ext(std::fabs(s)) - lgamma_ext(-z + 1.0);
}

/** True when every argument lies within kExtLimit, where the 70-bit paths suffice. */
bool ext_range(double a, double b) {
    return std::fabs(a) <= kExtLimit && std::fabs(b) <= kExtLimit;
}

/**
 * Gamma(x + l) for 1 <= x < 8 and a low part |l| <= 2^-52 x from the pieces of width 1/4 of
 * kGammaFine, with the constant term replaced by Gamma at the centre as a double-double (they
 * differ by about 1e-18 relative) and the sum left unrounded: the error is that of the rest of the
 * polynomial, about 0.3 ULP. x - centre is exact (Sterbenz), and l enters through the argument of
 * the polynomial, where its rounding costs below 2^-56 relative.
 */
[[gnu::always_inline]] inline DD gamma_fine(double x, double l) {
    auto k = std::min<std::size_t>(static_cast<std::size_t>((x - 1.0) * 4.0),
                                   kGammaFine.pieces.size() - 1);
    const auto& p = kGammaFine.pieces[k];
    double t = ((x - p.mid) + l) * p.scale;
    double q = p.c[p.c.size() - 1];
    for (std::size_t j = p.c.size() - 1; j-- > 1;) {
        q = std::fma(q, t, p.c[j]);
    }
    return quick_two_sum(kGammaFineCentre[k].hi, std::fma(q, t, kGammaFineCentre[k].lo));
}

/**
 * A ratio of Gamma functions, prod Gamma(numerator arguments) / prod Gamma(denominator arguments),
 * in float64: arguments from 8 on add lgamma_ext (about 70 bits) to the exponent e; arguments in
 * (0, 8) multiply the products n and d by the polynomial gamma_fine (within 0.3 ULP), x < 1 by
 * Gamma(1 + x) / x;
 * negative arguments by the reflection Gamma(x) = pi / (sin(pi x) Gamma(1 - x)) with the sine
 * reduced exactly. No shift products are needed; n, d and the value (n / d) exp(e) are
 * double-doubles until the result is rounded once. The arguments must be off the poles, |x| <=
 * kExtLimit and |x| >= 2^-300, so that the products neither overflow nor underflow.
 */
struct GammaRatio {
    DD n{1.0, 0.0};
    DD d{1.0, 0.0};
    DDAccumulator e;
    /** The multiple of log(2 pi) / 2 in the exponent. */
    double half_log_two_pi = 0.0;

    /** Rounding errors of the float64 factors, in units of 2^-53 relative. */
    double roundings = 0.0;
    /** The bound on the absolute error of the exponent. */
    double exponent_error = 0.0;

    /**
     * Gamma(x) for x > 0 into the ratio with about 70 bits: below 8 by the upward shift
     * Gamma(x) = Gamma(x + k) / (x (x + 1) ... (x + k - 1)), the factors exact double-doubles and
     * their product a double-double, so that only the error of Stirling's sum remains.
     */
    void add_shifted(DD x, bool numerator) {
        if (x.hi < 8.0) {
            auto k = static_cast<int>(std::ceil(8.0 - x.hi));
            DD product = x;
            for (int j = 1; j < k; ++j) {
                product = product * (two_sum(x.hi, static_cast<double>(j)) + x.lo);
            }
            DD& other = numerator ? d : n;
            other = other * product;
            x = two_sum(x.hi, static_cast<double>(k)) + x.lo;
        }
        add_positive(x, numerator, true);
    }

    /**
     * Gamma(x) for x > 0 into the ratio. With `precise`, the leading term 1/(12 x) of the Stirling
     * remainder is a double-double, as in lgamma_ext(DD), so that the remainder is accurate to
     * 1e-21 instead of 2e-18.
     */
    [[gnu::always_inline]] void add_positive(DD x, bool numerator, bool precise = false) {
        if (x.hi >= 8.0) {
            // Stirling's sum as lgamma_ext, its large parts (x - 1/2) log x and x collected with
            // their rounding errors; the low part of x enters through
            // psi(x) = log x - 1/(2x) - 1/(12x^2) + O(x^-4).
            double sign = numerator ? 1.0 : -1.0;
            double w = 1.0 / x.hi;
            DD l = detail::log_ext(x.hi);
            double xm = x.hi - 0.5;
            DD p = two_prod(xm, l.hi);
            double mu = 0;
            if (precise) {
                DD twelfth = DD{w, std::fma(-w, x.hi, 1.0) * w} / 12.0;
                double w2 = w * w;
                e.add({sign * twelfth.hi, sign * twelfth.lo});
                mu = w * w2 * kStirlingScaledTail.pieces[0](w2);
            } else {
                mu = w * kStirlingScaled.pieces[0](w * w);
            }
            double psi = l.hi - w * std::fma(w, 1.0 / 12.0, 0.5);
            e.add({sign * p.hi, 0.0});
            e.add({-sign * x.hi, sign * (p.lo + std::fma(xm, l.lo, std::fma(psi, x.lo, mu)))});
            half_log_two_pi += sign;
            exponent_error += lgamma_ext_error(x.hi) + (precise ? 0.0 : 2e-18);
            return;
        }
        // gamma_fine within 0.3 ULP, the low part of the argument and the products.
        roundings += 0.5;
        DD& same = numerator ? n : d;
        if (x.hi >= 1.0) {
            same = same * gamma_fine(x.hi, x.lo);
            return;
        }
        // Gamma(x) = Gamma(1 + x) / x with 1 + x = h + l exact.
        DD h = two_sum(1.0, x.hi);
        same = same * gamma_fine(h.hi, h.lo + x.lo);
        DD& other = numerator ? d : n;
        other = other * x.hi;
    }

    [[gnu::always_inline]] void add(DD x, bool numerator) {
        if (x.hi > 0) {
            add_positive(x, numerator);
            return;
        }
        // Gamma(x) = pi / (sin(pi x) Gamma(1 - x)).
        double s = trig_pi(x, false);
        roundings += 1.2;
        DD& same = numerator ? n : d;
        DD& other = numerator ? d : n;
        same = same * kPiDd;
        other = other * s;
        add_positive(-x + 1.0, !numerator);
    }

    /** The ratio; inf or 0 where it leaves the float64 range. */
    [[nodiscard]] DD exponent() const {
        DD v = e.value();
        return half_log_two_pi == 0 ? v : v + kHalfLogTwoPi * half_log_two_pi;
    }

    [[nodiscard]] DD ratio() const { return n / d; }

    /** A bound on the absolute error of log |n / d| + e. */
    [[nodiscard]] double error_bound() const {
        return (roundings + 0.1) * 0x1p-53 + exponent_error + 1e-20;
    }
};

/** The value m exp(e) of a GammaRatio with m = n / d and e its exponent, rounded once; inf or 0
 * where it leaves the float64 range. */
double ratio_value(DD m, DD e) {
    if (e.hi == 0 && e.lo == 0) {
        return to_double(m);
    }
    if (std::fabs(e.hi) > 600.0) {
        // exp(e) alone may leave the float64 range where m exp(e) does not.
        double v = detail::exp_ext(log_ext(m.hi < 0 ? -m : m) + e);
        return m.hi < 0 ? -v : v;
    }
    DD x = detail::exp_ext_dd(e);
    return std::fma(m.hi, x.hi, std::fma(m.hi, x.lo, m.lo * x.hi));
}

/**
 * Whether the arguments of a GammaRatio lie in its range (the poles are checked apart): within
 * kExtLimit and not below 2^-300 in magnitude.
 */
bool ratio_range(double x) {
    double a = std::fabs(x);
    return a <= kExtLimit && a >= 0x1p-300;
}

/**
 * |sin(pi x)| in double-double for a float64 x that is not an integer, |x| < 2^52: x = n/2 + r with
 * |r| <= 1/4 exactly, then the Taylor series of sin t or cos t at t = pi r. The terms up to t^5
 * (sine) or t^4 (cosine) are double-double; the rest are below 1/2000 of the result and need only
 * float64 for a relative error below 1e-19.
 */
DD abs_sinpi_dd(double x) {
    double n = std::nearbyint(2 * x);
    DD t = kPiDd * (x - 0.5 * n);
    DD t2 = t * t;
    double u = t2.hi;
    DD v{0.0, 0.0};
    if (std::fmod(n, 2.0) == 0) {
        // sin t = t (1 - t^2/3! + t^4/5!) - t^7 (1/7! - t^2/9! + ... + t^12/19!).
        double p = 1.0 / 121645100408832000.0;
        for (double c : {-1.0 / 355687428096000.0, 1.0 / 1307674368000.0, -1.0 / 6227020800.0,
                         1.0 / 39916800.0, -1.0 / 362880.0, 1.0 / 5040.0}) {
            p = std::fma(p, u, c);
        }
        DD inner = t2 * (t2 / 120.0 - DD{1.0, 0.0} / 6.0) + 1.0;
        v = t * inner - t.hi * (u * u * u) * p;
    } else {
        // cos t = 1 - t^2/2! + t^4/4! - t^6 (1/6! - t^2/8! + ... - t^14/20!).
        double q = -1.0 / 2432902008176640000.0;
        for (double c : {1.0 / 6402373705728000.0, -1.0 / 20922789888000.0, 1.0 / 87178291200.0,
                         -1.0 / 479001600.0, 1.0 / 3628800.0, -1.0 / 40320.0, 1.0 / 720.0}) {
            q = std::fma(q, u, c);
        }
        v = t2 * (t2 / 24.0 - 0.5) + 1.0 - (u * u * u) * q;
    }
    return v.hi < 0 ? -v : v;
}

/**
 * log |Gamma(x)| for x <= -1/2 off the poles, by the reflection log pi - log |sin(pi x)| -
 * log Gamma(1 - x) with the sine in double-double. Between two poles |Gamma| has a minimum where
 * |sin(pi x)| is far from 1 and the result is small; a float64 sine would limit it to an absolute
 * error of about 1e-16 there, several ULP of the result.
 */
double log_abs_gamma_negative(double x) {
    if (is_pole(x)) {
        return kInf;
    }
    return to_double(kLogPi - log_dd(abs_sinpi_dd(x)) - lgamma_dd(two_sum(1.0, -x)));
}

/**
 * exp_ext(log_ext(a) * -s) in both lanes of a > 0, the powers of two direct terms of
 * euler_maclaurin_zeta at once: the algorithms of log_ext and exp_ext_dd (about 70 bits) with
 * vector operations, and the scalar functions for a lane outside their fast paths (a subnormal
 * base, a result beyond the normal range or nan).
 */
float64x2_t power_pair(float64x2_t a, double s) {
    using detail::exp_ext;
    using detail::log_ext;
    double a0 = vgetq_lane_f64(a, 0);
    double a1 = vgetq_lane_f64(a, 1);
    if (!(std::fmin(a0, a1) >= 0x1p-1022)) {
        return float64x2_t{exp_ext(log_ext(a0) * -s), exp_ext(log_ext(a1) * -s)};
    }
    // log_ext: a = 2^e m, c = kLogTableC[i] with r = m c - 1 exact, the series of log1p(r) - r.
    uint64x2_t bits = vreinterpretq_u64_f64(a);
    float64x2_t e =
        vcvtq_f64_s64(vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(bits, 52)), vdupq_n_s64(1023)));
    std::uint64_t i0 = (vgetq_lane_u64(bits, 0) >> 45U) & 127U;
    std::uint64_t i1 = (vgetq_lane_u64(bits, 1) >> 45U) & 127U;
    float64x2_t m = vreinterpretq_f64_u64(vorrq_u64(
        vandq_u64(bits, vdupq_n_u64(0x000fffffffffffffULL)), vdupq_n_u64(0x3ff0000000000000ULL)));
    float64x2_t c = {kLogTableC[i0], kLogTableC[i1]};
    float64x2_t r = vfmaq_f64(vdupq_n_f64(-1.0), m, c);
    float64x2_t q = vfmaq_f64(vdupq_n_f64(-1.0 / 8.0), r, vdupq_n_f64(1.0 / 9.0));
    q = vfmaq_f64(vdupq_n_f64(1.0 / 7.0), r, q);
    q = vfmaq_f64(vdupq_n_f64(-1.0 / 6.0), r, q);
    q = vfmaq_f64(vdupq_n_f64(1.0 / 5.0), r, q);
    q = vfmaq_f64(vdupq_n_f64(-1.0 / 4.0), r, q);
    q = vfmaq_f64(vdupq_n_f64(1.0 / 3.0), r, q);
    q = vfmaq_f64(vdupq_n_f64(-0.5), r, q);
    q = vmulq_f64(q, vmulq_f64(r, r));
    auto two_sum2 = [](float64x2_t x, float64x2_t y, float64x2_t& lo) {
        float64x2_t sum = vaddq_f64(x, y);
        float64x2_t v = vsubq_f64(sum, x);
        lo = vaddq_f64(vsubq_f64(x, vsubq_f64(sum, v)), vsubq_f64(y, v));
        return sum;
    };
    float64x2_t ln2 = vdupq_n_f64(kLn2.hi);
    float64x2_t ah = vmulq_f64(e, ln2);
    float64x2_t al = vfmaq_f64(vnegq_f64(ah), e, ln2);
    float64x2_t bl;
    float64x2_t bh = two_sum2(ah, float64x2_t{kLogTableHi[i0], kLogTableHi[i1]}, bl);
    float64x2_t ul;
    float64x2_t uh = two_sum2(bh, r, ul);
    float64x2_t low =
        vaddq_f64(vaddq_f64(vfmaq_f64(al, e, vdupq_n_f64(kLn2.lo)),
                            vaddq_f64(bl, float64x2_t{kLogTableLo[i0], kLogTableLo[i1]})),
                  vaddq_f64(ul, q));
    float64x2_t lh = vaddq_f64(uh, low);
    float64x2_t ll = vsubq_f64(low, vsubq_f64(lh, uh));
    // Times -s: the exponent x = xh + xl, as DD times double.
    float64x2_t ms = vdupq_n_f64(-s);
    float64x2_t ph = vmulq_f64(lh, ms);
    float64x2_t pl = vaddq_f64(vfmaq_f64(vnegq_f64(ph), lh, ms), vmulq_f64(ll, ms));
    float64x2_t xh = vaddq_f64(ph, pl);
    float64x2_t xl = vsubq_f64(pl, vsubq_f64(xh, ph));
    double x0 = vgetq_lane_f64(xh, 0);
    double x1 = vgetq_lane_f64(xh, 1);
    if (!(std::fmax(x0, x1) < 700.0 && std::fmin(x0, x1) > -700.0)) {
        return float64x2_t{exp_ext({x0, vgetq_lane_f64(xl, 0)}),
                           exp_ext({x1, vgetq_lane_f64(xl, 1)})};
    }
    // exp_ext_dd: x = k log 2 / 64 + t + l, 2^(k / 64) (1 + expm1(t + l)).
    constexpr double kInvLn2x64 = 0x1.71547652b82fep0 * 64.0;
    constexpr double kLn2a = 0x1.62e42fefap-7;
    constexpr double kLn2b = (kLn2.hi - 0x1.62e42fefap-1) * 0x1p-6;
    constexpr double kLn2c = kLn2.lo * 0x1p-6;
    float64x2_t kd = vrndnq_f64(vmulq_f64(xh, vdupq_n_f64(kInvLn2x64)));
    float64x2_t rh = vfmsq_f64(xh, kd, vdupq_n_f64(kLn2a));
    float64x2_t rl;
    float64x2_t t = two_sum2(rh, vmulq_f64(vnegq_f64(kd), vdupq_n_f64(kLn2b)), rl);
    float64x2_t l = vaddq_f64(rl, vfmsq_f64(xl, kd, vdupq_n_f64(kLn2c)));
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
    float64x2_t yl = vfmaq_f64(vmulq_f64(tl, vaddq_f64(one, pm)), th, pm);
    float64x2_t yh = vaddq_f64(th, yl);
    yl = vsubq_f64(yl, vsubq_f64(yh, th));
    // |x| < 700 keeps 2^n, n = (k - j) / 64, a normal number.
    int64x2_t n = vshrq_n_s64(vsubq_s64(k, j), 6);
    float64x2_t scale = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(n, vdupq_n_s64(1023)), 52));
    return vmulq_f64(vaddq_f64(yh, yl), scale);
}

/** Hurwitz zeta(s, q) for s > 1 (or q = 1 and s < 1, s != 1), q > 0, by Euler-Maclaurin. */
double euler_maclaurin_zeta(double s, double q) {
    // Direct terms up to a >= 8.5 + 0.36 s: the remainder terms, of relative size about
    // 2 (s - 1) (s)_(2j-1) / (2 pi a)^(2j), then decrease below 1e-19 of the leading term within
    // the 30 terms (the smallest such a, found with 40-digit arithmetic, is 7.75 at s = 2, 11.5 at
    // s = 10, 25.75 at s = 50 and 42.75 at s = 100).
    double target = 8.5 + 0.36 * s;
    double sum = 0;
    double carry = 0;
    double k = 0;
    // Two terms at a time; a second term at or beyond the target is not added.
    for (; q + k < target; k += 2.0) {
        DD a0 = two_sum(q, k);
        DD a1 = two_sum(q, k + 1.0);
        // pow of the rounded base, corrected to first order for the rounding.
        float64x2_t hi = {a0.hi, a1.hi};
        float64x2_t lo = {a0.lo, a1.lo};
        float64x2_t sv = vdupq_n_f64(s);
        float64x2_t power = vmulq_f64(
            power_pair(hi, s), vsubq_f64(vdupq_n_f64(1.0), vdivq_f64(vmulq_f64(sv, lo), hi)));
        bool second = q + (k + 1.0) < target;
        for (int lane = 0; lane < (second ? 2 : 1); ++lane) {
            double t = lane == 0 ? vgetq_lane_f64(power, 0) : vgetq_lane_f64(power, 1);
            double u = sum + t;
            carry += std::fabs(sum) >= std::fabs(t) ? (sum - u) + t : (t - u) + sum;
            sum = u;
            if (s > 1 && std::fabs(t) <= 1e-18 * std::fabs(sum)) {
                return sum + carry;
            }
        }
        if (!second) {
            k += 1.0;
            break;
        }
    }
    DD a = two_sum(q, k);
    // The two leading tail terms a^(1 - s) / (s - 1) + a^-s / 2 in double-double.
    DD power = detail::exp_ext_dd(log_ext(a) * (-s));
    double as = to_double(power);
    DD lead = (power * a) / (s - 1.0) + power * 0.5;
    double tail = 0;
    // B_2j / (2j)! s (s + 1) ... (s + 2j - 2) a^(-s - 2j + 1).
    double f = s * as / a.hi;
    double inv2 = 1.0 / (a.hi * a.hi);
    for (std::size_t j = 0; j < kZetaSeries.size(); ++j) {
        double term = kZetaSeries[j] * f;
        tail += term;
        if (std::fabs(term) <= 1e-18 * std::fabs(sum + lead.hi)) {
            break;
        }
        auto m = static_cast<double>(2 * j + 2);
        f *= (s + m - 1.0) * (s + m) * inv2;
    }
    return to_double(lead + tail + sum + carry);
}

/** Riemann zeta(s) for s < -1 by the functional equation, in logarithms. */
double zeta_reflected(double s) {
    double h = trig_pi({0.5 * s, 0}, false);
    if (h == 0) {
        return 0.0;
    }
    // zeta(s) = 2^s pi^(s - 1) sin(pi s / 2) Gamma(1 - s) zeta(1 - s).
    DD one_minus = two_sum(1.0, -s);
    DD l = kLn2 * s - kLogPi * one_minus + log_dd(std::fabs(h)) + lgamma_dd(one_minus) +
           log_dd(euler_maclaurin_zeta(one_minus.hi, 1.0));
    return std::copysign(to_double(exp_dd(l)), h);
}

/** C(n, k) for integers 0 <= k <= n < 2^53, exactly while the value fits 64 bits; else -1. */
double exact_binomial(double n, double k) {
    double kk = std::fmin(k, n - k);
    unsigned __int128 c = 1;
    for (double i = 1; i <= kk; ++i) {
        c = c * static_cast<unsigned __int128>(n - kk + i) / static_cast<unsigned __int128>(i);
        if (c >> 64U != 0) {
            return -1;
        }
    }
    return static_cast<double>(c);
}

} // namespace

double sinpi_dd(DD z) {
    return trig_pi(z, false);
}

double cospi_dd(DD z) {
    return trig_pi(z, true);
}

double sinpi(double x) {
    return std::isfinite(x) ? trig_pi({x, 0}, false) : kNan;
}

double cospi(double x) {
    return std::isfinite(x) ? trig_pi({x, 0}, true) : kNan;
}

DD lgamma_dd(DD z) {
    if (!(z.hi > 0) || std::isinf(z.hi)) {
        return {z.hi > 0 ? kInf : kNan, 0};
    }
    if (z.hi >= 8.0) {
        DD t = (z - 0.5) * log_dd(z) - z + kHalfLogTwoPi;
        return t + stirling_remainder_dd(z);
    }
    // log Gamma(z) = log Gamma(z + k) - log(z (z + 1) ... (z + k - 1)).
    auto k = static_cast<int>(std::ceil(8.0 - z.hi));
    DD product = z;
    DD factor = z;
    for (int j = 1; j < k; ++j) {
        factor = factor + 1.0;
        product = product * factor;
    }
    return lgamma_dd(z + static_cast<double>(k)) - log_dd(product);
}

bool gamma_ratio(std::span<const DD> numerator, std::span<const DD> denominator, DD& m, DD& e,
                 double& error) {
    for (std::span<const DD> part : {numerator, denominator}) {
        for (DD z : part) {
            if (!ratio_range(z.hi) || is_pole(z)) {
                return false;
            }
        }
    }
    GammaRatio r;
    for (DD z : numerator) {
        r.add(z, true);
    }
    for (DD z : denominator) {
        r.add(z, false);
    }
    m = r.ratio();
    e = r.exponent();
    error = r.error_bound();
    return true;
}

namespace {

/** Gamma(x) outside 0 < x: the special values and the reflection, out of line so that the
 * positive path inlines into the batched loop. */
[[gnu::noinline]] double gamma_rest(double x) {
    if (std::isnan(x)) {
        return x;
    }
    if (x == 0) {
        return std::copysign(kInf, x);
    }
    if (is_pole(x)) {
        return kNan;
    }
    double s = sinpi(x);
    DD y = two_sum(1.0, -x);
    if (y.hi < 171.0) {
        // Gamma(x) = pi / (sin(pi x) Gamma(1 - x)), with 1 - x = y.hi + y.lo.
        double g = gamma_positive_dd(y);
        return to_double(kPiDd / (s * g));
    }
    double sign = 0;
    return std::copysign(to_double(exp_dd(log_abs_gamma_dd({x, 0}, sign))), s);
}

[[gnu::always_inline]] inline double gamma_inline(double x) {
    return x > 0 ? gamma_positive(x) : gamma_rest(x);
}

} // namespace

double gamma(double x) {
    return gamma_inline(x);
}

double log_gamma(double x) {
    if (std::isnan(x)) {
        return x;
    }
    if (std::isinf(x) || x == 0) {
        return kInf;
    }
    if (x <= -0.5) {
        return log_abs_gamma_negative(x);
    }
    if (x < 0.5) {
        // log |Gamma(x)| = log Gamma(1 + x) - log |x|, with log Gamma(1 + x) = x P(1 + x); for
        // x < 0, Gamma(1 + x) > 0 and log |x| keeps tiny and subnormal x exact.
        return x * detail::piecewise(kLgammaOne, 1.0 + x) - std::log(std::fabs(x));
    }
    if (x < 1.5) {
        return (x - 1.0) * detail::piecewise(kLgammaOne, x);
    }
    if (x < 3.0) {
        return (x - 2.0) * detail::piecewise(kLgammaTwo, x);
    }
    if (x < 8.0) {
        return std::log(detail::piecewise_indexed<kGammaMid>(x));
    }
    if (x < 0x1p52) {
        return to_double(lgamma_ext(x));
    }
    return to_double(lgamma_dd({x, 0}));
}

double gamma_sign(double x) {
    if (std::isnan(x) || x == -kInf || (x < 0 && is_pole(x))) {
        return kNan;
    }
    if (x == 0) {
        return std::copysign(1.0, x);
    }
    if (x > 0) {
        return 1.0;
    }
    return sinpi(x) < 0 ? -1.0 : 1.0;
}

namespace {

/** 1 / Gamma(x) outside 0 < x < 171: out of line, so that the positive path inlines into the
 * batched loop. */
[[gnu::noinline]] double reciprocal_gamma_rest(double x) {
    if (x < 0 && ratio_range(x) && !is_pole(x)) {
        GammaRatio r;
        r.add({x, 0}, false);
        return ratio_value(r.ratio(), r.exponent());
    }
    if (std::isnan(x) || x == -kInf) {
        return x == -kInf ? kNan : x;
    }
    if (x == kInf) {
        return 0.0;
    }
    if (x == 0 || is_pole(x)) {
        return x == 0 ? x : 0.0;
    }
    if (x > 0) {
        return to_double(exp_dd(-lgamma_dd({x, 0})));
    }
    // 1 / Gamma(x) = sin(pi x) Gamma(1 - x) / pi.
    double s = sinpi(x);
    DD y = two_sum(1.0, -x);
    if (y.hi < 171.0) {
        return to_double(two_prod(s, gamma_positive_dd(y)) * kInvPi);
    }
    // Gamma(1 - x) overflows, but the product with sin(pi x) need not (it is finite down to
    // about -171.09, and next to the poles down to about -177): the same formula in logarithms.
    double sign = 0;
    return std::copysign(to_double(exp_dd(-log_abs_gamma_dd({x, 0}, sign))), s);
}

[[gnu::always_inline]] inline double reciprocal_gamma_inline(double x) {
    if (!(x > 0 && x < 171.0)) {
        return reciprocal_gamma_rest(x);
    }
    if (x >= 8.0) {
        return detail::exp_ext(-lgamma_table(x));
    }
    if (x >= 1.0) {
        return to_double(DD{1.0, 0.0} / gamma_fine(x, 0.0));
    }
    // 1 / Gamma(x) = x / Gamma(1 + x) with 1 + x = h + l exact.
    DD h = two_sum(1.0, x);
    return to_double(DD{x, 0.0} / gamma_fine(h.hi, h.lo));
}

} // namespace

double reciprocal_gamma(double x) {
    return reciprocal_gamma_inline(x);
}

namespace {

/** Terms of the asymptotic series of digamma from 10 on: the next is below 3e-19 of the result. */
constexpr std::size_t kDigammaTerms = 9;

/**
 * Digamma for finite x > 0: psi(x + 1) - 1 / x below 1, with the shift selected without a
 * branch; (x - x0) P(x) around the zero x0 up to 2, the fits up to 10, and the asymptotic series
 * beyond.
 */
[[gnu::always_inline]] inline double digamma_positive(double x) {
    bool small = x < 1.0;
    double y = small ? x + 1.0 : x;
    double shift = small ? 1.0 / x : 0.0;
    double v = 0;
    if (y < 2.0) {
        double d = (y - kDigammaRoot.hi) - kDigammaRoot.lo;
        v = d * detail::piecewise(kDigammaNearRoot, y);
    } else if (y < 10.0) {
        v = detail::piecewise_indexed<kDigammaMid>(y);
    } else {
        double w2 = 1.0 / (y * y);
        double series = kDigammaSeries[kDigammaTerms - 1];
        for (std::size_t k = kDigammaTerms - 1; k-- > 0;) {
            series = std::fma(series, w2, kDigammaSeries[k]);
        }
        v = std::log(y) - 0.5 / y - series * w2;
    }
    return v - shift;
}

/** Digamma outside 0 < x < inf: the special values and the reflection, out of line. */
[[gnu::noinline]] double digamma_rest(double x) {
    if (std::isnan(x) || x == kInf) {
        return x;
    }
    if (x == -kInf) {
        return kNan;
    }
    if (x == 0) {
        return -std::copysign(kInf, x);
    }
    if (is_pole(x)) {
        return kNan;
    }
    // Reflection: psi(x) = psi(1 - x) - pi cot(pi x).
    return digamma_positive(1.0 - x) - kPiDd.hi * cospi(x) / sinpi(x);
}

[[gnu::always_inline]] inline double digamma_inline(double x) {
    return x > 0 && x < kInf ? digamma_positive(x) : digamma_rest(x);
}

} // namespace

double digamma(double x) {
    return digamma_inline(x);
}

double polygamma(double n, double x) {
    if (std::isnan(n) || std::isnan(x) || !is_integer(n) || n < 0) {
        return kNan;
    }
    if (n == 0) {
        return digamma_inline(x);
    }
    if (x == -kInf) {
        return kNan;
    }
    // psi^(n)(x) = (-1)^(n + 1) n! zeta(n + 1, x).
    double sign = std::fmod(n, 2.0) == 1.0 ? 1.0 : -1.0;
    double factorial = gamma_positive(n + 1.0);
    if (x == kInf) {
        return sign * 0.0;
    }
    if (x == 0) {
        return sign * factorial / std::pow(x, n + 1.0);
    }
    if (x > 0) {
        return sign * factorial * euler_maclaurin_zeta(n + 1.0, x);
    }
    if (is_pole(x)) {
        return sign > 0 ? kInf : kNan;
    }
    // Shift to x + m > 0: psi^(n)(x) = psi^(n)(x + m) + (-1)^(n + 1) n! sum (x + j)^-(n + 1).
    double m = std::ceil(-x);
    // The shift costs one term per unit of -x; beyond 10^7 the sum is not attempted.
    if (m > 1e7) {
        return kNan;
    }
    double sum = 0;
    for (double j = 0; j < m; ++j) {
        sum += std::pow(x + j, -(n + 1.0));
    }
    return sign * factorial * (euler_maclaurin_zeta(n + 1.0, x + m) + sum);
}

double zeta(double s, double q) {
    if (std::isnan(s) || std::isnan(q)) {
        return kNan;
    }
    if (q != 1.0) {
        if (!(s > 1.0) || !(q > 0.0)) {
            return kNan;
        }
        if (s == kInf) {
            return q < 1.0 ? kInf : 0.0;
        }
        return euler_maclaurin_zeta(s, q);
    }
    if (s == 1.0 || s == -kInf) {
        return kNan;
    }
    if (s == kInf) {
        return 1.0;
    }
    if (s >= -1.0 && s <= 1.5) {
        // (s - 1) zeta(s) is entire; near s = 1 the difference s - 1 is exact.
        return detail::piecewise_indexed<kZetaNearPole>(s) / (s - 1.0);
    }
    if (s < 0) {
        return zeta_reflected(s);
    }
    // Above 1.5, 1 plus zeta(s) - 1 from its fits; beyond 64, 1 + 2^-s + 3^-s, whose next term
    // 4^-s is below 2^-128 of the result.
    if (s <= 4.0) {
        return 1.0 + detail::piecewise_indexed<kZetaMinusOne>(s);
    }
    if (s <= 64.0) {
        return 1.0 + std::exp2(-s) * detail::piecewise_indexed<kZetaScaled>(s);
    }
    return 1.0 + std::exp2(-s) * (1.0 + std::exp2(-s * 0.5849625007211562));
}

namespace {

/** Fills r with Gamma(x + m) / Gamma(x) where the float64 ratio serves; false elsewhere. */
[[gnu::always_inline]] inline bool pochhammer_ratio(double x, double m, GammaRatio& r) {
    if (!(std::isfinite(x) && std::isfinite(m)) || m == 0 || (is_integer(m) && m > 0 && m <= 64)) {
        return false;
    }
    DD z = two_sum(x, m);
    if (!ratio_range(x) || !ratio_range(z.hi) || is_pole(x) || is_pole(z)) {
        return false;
    }
    r.add(z, true);
    r.add({x, 0}, false);
    return true;
}

} // namespace

double pochhammer(double x, double m) {
    GammaRatio r;
    if (pochhammer_ratio(x, m, r)) {
        return ratio_value(r.ratio(), r.exponent());
    }
    if (std::isnan(x) || std::isnan(m)) {
        return kNan;
    }
    if (m == 0) {
        return 1.0;
    }
    if (is_integer(m) && m > 0 && m <= 64) {
        // The product x (x + 1) ... (x + m - 1) in double-double.
        DD product{x, 0};
        DD factor{x, 0};
        for (double j = 1; j < m; ++j) {
            factor = factor + 1.0;
            product = product * factor;
        }
        return to_double(product);
    }
    if (std::isinf(x) || std::isinf(m)) {
        if (x == kInf && std::isfinite(m)) {
            return m > 0 ? kInf : 0.0;
        }
        if (std::isfinite(x) && m == kInf) {
            return kInf;
        }
        return kNan;
    }
    DD z = two_sum(x, m);
    if (is_pole(x)) {
        if (!is_pole(z)) {
            return 0.0;
        }
        // Both are poles: the ratio of residues, (-1)^m Gamma(1 - x) / Gamma(1 - x - m).
        double sign = std::fmod(std::fabs(m), 2.0) == 1.0 ? -1.0 : 1.0;
        return sign * to_double(exp_dd(lgamma_dd({1.0 - x, 0}) - lgamma_dd(-z + 1.0)));
    }
    if (is_pole(z)) {
        return kNan;
    }
    double sx = 0;
    double sz = 0;
    if (ext_range(x, z.hi)) {
        DD lx = log_abs_gamma_ext({x, 0}, sx);
        DD lz = log_abs_gamma_ext(z, sz);
        return sx * sz * detail::exp_ext(lz - lx);
    }
    if (x >= 8.0 && z.hi >= 8.0) {
        return to_double(exp_dd(log_pochhammer_dd(x, {m, 0})));
    }
    DD lx = log_abs_gamma_dd({x, 0}, sx);
    DD lz = log_abs_gamma_dd(z, sz);
    return sx * sz * to_double(exp_dd(lz - lx));
}

namespace {

/** log |B(a, b)| and the sign of B(a, b) away from poles of Gamma(a), Gamma(b). */
DD log_abs_beta_dd(double a, double b, double& sign) {
    if (a > 0 && b > 0 && std::fmax(a, b) >= 8.0) {
        // log B(a, b) = log Gamma(small) - [log Gamma(large + small) - log Gamma(large)].
        sign = 1;
        double large = std::fmax(a, b);
        double small = std::fmin(a, b);
        return lgamma_dd({small, 0}) - log_pochhammer_dd(large, {small, 0});
    }
    double sa = 0;
    double sb = 0;
    double sz = 0;
    DD l = log_abs_gamma_dd({a, 0}, sa) + log_abs_gamma_dd({b, 0}, sb) -
           log_abs_gamma_dd(two_sum(a, b), sz);
    sign = sa * sb * (std::isnan(sz) ? 1.0 : sz);
    return l;
}

/** log |B(a, b)| and its sign with about 70 bits, for |a|, |b|, |a + b| <= kExtLimit. */
DD log_abs_beta_ext(double a, double b, double& sign) {
    double sa = 0;
    double sb = 0;
    double sz = 0;
    DD l = log_abs_gamma_ext({a, 0}, sa) + log_abs_gamma_ext({b, 0}, sb) -
           log_abs_gamma_ext(two_sum(a, b), sz);
    sign = sa * sb * (std::isnan(sz) ? 1.0 : sz);
    return l;
}

} // namespace

namespace {

/** Fills r with B(a, b) where the float64 ratio serves; false elsewhere. */
[[gnu::always_inline]] inline bool beta_ratio(double a, double b, GammaRatio& r) {
    if (!(std::isfinite(a) && std::isfinite(b)) || a == 1.0 || b == 1.0) {
        return false;
    }
    DD z = two_sum(a, b);
    if (!ratio_range(a) || !ratio_range(b) || !ratio_range(z.hi) || is_pole(a) || is_pole(b) ||
        is_pole(z)) {
        return false;
    }
    r.add({a, 0}, true);
    r.add({b, 0}, true);
    r.add(z, false);
    return true;
}

/**
 * log |B(a, b)| from the parts of its GammaRatio, where the error bound is below 2 ULP of the
 * result (false elsewhere: near log B = 0 the bound exceeds it).
 */
bool log_beta_finish(DD m, DD e, double bound, double& out) {
    DD f = log_ext(m.hi < 0 ? -m : m) + e;
    if (std::fabs(f.hi) * 0x1p-51 >= bound) {
        out = to_double(f);
        return true;
    }
    return false;
}

} // namespace

DD log_beta_dd(double a, double b) {
    double sign = 0;
    return log_abs_beta_dd(a, b, sign);
}

double beta(double a, double b) {
    GammaRatio r;
    if (beta_ratio(a, b, r)) {
        return ratio_value(r.ratio(), r.exponent());
    }
    if (std::isnan(a) || std::isnan(b)) {
        return kNan;
    }
    // B(1, b) = 1 / b exactly.
    if (a == 1.0 || b == 1.0) {
        return 1.0 / (a == 1.0 ? b : a);
    }
    if (a > 0 && b > 0 && (std::isinf(a) || std::isinf(b))) {
        return 0.0;
    }
    bool pa = is_pole(a);
    bool pb = is_pole(b);
    bool pz = is_pole(two_sum(a, b));
    if (pa || pb) {
        if (pa && pb) {
            return kNan;
        }
        // B(a, b) = Gamma(b) / pochhammer(a, b): finite when a + b is a pole too.
        if (pz) {
            return pa ? gamma(b) / pochhammer(a, b) : gamma(a) / pochhammer(b, a);
        }
        // B(a, b) ~ 1/a as a -> 0: +-inf at a signed zero, as Gamma(+-0) = +-inf; at a negative
        // integer the two sides differ in sign, so the value is nan, as for Gamma.
        double z = pa ? a : b;
        return z == 0.0 ? std::copysign(std::numeric_limits<double>::infinity(), z) : kNan;
    }
    if (pz) {
        return 0.0;
    }
    double sign = 0;
    if (ext_range(a, b) && std::fabs(a + b) <= kExtLimit) {
        DD l = log_abs_beta_ext(a, b, sign);
        return sign * detail::exp_ext(l);
    }
    DD l = log_abs_beta_dd(a, b, sign);
    return sign * to_double(exp_dd(l));
}

namespace {

/** log_beta where its float64 ratio does not serve. */
double log_beta_slow(double a, double b) {
    if (std::isnan(a) || std::isnan(b)) {
        return kNan;
    }
    // B(1, b) = 1 / b exactly.
    if (a == 1.0 || b == 1.0) {
        return -std::log(a == 1.0 ? b : a);
    }
    if (a > 0 && b > 0 && (std::isinf(a) || std::isinf(b))) {
        return -kInf;
    }
    bool pa = is_pole(a);
    bool pb = is_pole(b);
    bool pz = is_pole(two_sum(a, b));
    if (pa || pb) {
        return pz && !(pa && pb) ? std::log(std::fabs(beta(a, b))) : kInf;
    }
    if (pz) {
        return -kInf;
    }
    double sign = 0;
    if (a > 0 && b > 0 && ratio_range(a) && ratio_range(b) && ratio_range(a + b)) {
        // The 70-bit ratio where its error bound is below 2^-56 of the result (1/8 ULP).
        GammaRatio r;
        r.add_shifted({a, 0}, true);
        r.add_shifted({b, 0}, true);
        r.add_shifted(two_sum(a, b), false);
        DD l = log_ext(r.ratio()) + r.exponent();
        if (std::fabs(l.hi) * 0x1p-56 >= r.exponent_error + 1e-20) {
            return to_double(l);
        }
    } else if (ext_range(a, b) && std::fabs(a + b) <= kExtLimit) {
        // Accept the 70-bit sum where its error bound is below 2^-56 of the result (1/8 ULP);
        // log B near 0 needs the double-double sum.
        DD l = log_abs_beta_ext(a, b, sign);
        double bound = lgamma_ext_error(a) + lgamma_ext_error(b) + lgamma_ext_error(a + b);
        if (std::fabs(l.hi) * 0x1p-56 >= bound) {
            return to_double(l);
        }
    }
    return to_double(log_abs_beta_dd(a, b, sign));
}

} // namespace

double log_beta(double a, double b) {
    GammaRatio r;
    double out = 0;
    if (beta_ratio(a, b, r) && log_beta_finish(r.ratio(), r.exponent(), r.error_bound(), out)) {
        return out;
    }
    return log_beta_slow(a, b);
}

namespace {

/** Fills r with C(n, k) where the float64 ratio serves; false elsewhere. */
[[gnu::always_inline]] inline bool binomial_ratio(double n, double k, GammaRatio& r) {
    if (!(std::isfinite(n) && std::isfinite(k)) || (is_integer(n) && is_integer(k))) {
        return false;
    }
    DD n1 = two_sum(n, 1.0);
    DD k1 = two_sum(k, 1.0);
    DD nk1 = two_sum(n, -k) + 1.0;
    if (!ratio_range(n1.hi) || !ratio_range(k1.hi) || !ratio_range(nk1.hi) || is_pole(n1) ||
        is_pole(k1) || is_pole(nk1)) {
        return false;
    }
    r.add(n1, true);
    r.add(k1, false);
    r.add(nk1, false);
    return true;
}

} // namespace

double binomial(double n, double k) {
    GammaRatio r;
    if (binomial_ratio(n, k, r)) {
        return ratio_value(r.ratio(), r.exponent());
    }
    if (std::isnan(n) || std::isnan(k)) {
        return kNan;
    }
    if (is_integer(n) && is_integer(k) && std::fabs(n) < 0x1p53) {
        if (k < 0) {
            return 0.0;
        }
        if (n >= 0) {
            if (k > n) {
                return 0.0;
            }
            double c = exact_binomial(n, k);
            if (c >= 0) {
                return c;
            }
        } else if (k - n - 1 < 0x1p53) {
            // C(n, k) = (-1)^k C(k - n - 1, k) for negative integers n.
            double sign = std::fmod(k, 2.0) == 1.0 ? -1.0 : 1.0;
            return sign * binomial(k - n - 1, k);
        }
    }
    if (std::isinf(n) || std::isinf(k)) {
        return kNan;
    }
    // C(n, k) = Gamma(n + 1) / (Gamma(k + 1) Gamma(n - k + 1)).
    DD n1 = two_sum(n, 1.0);
    DD k1 = two_sum(k, 1.0);
    DD nk1 = two_sum(n, -k) + 1.0;
    bool p1 = is_pole(n1);
    if (!p1 && (is_pole(k1) || is_pole(nk1))) {
        return 0.0;
    }
    if (p1) {
        return kNan;
    }
    double s1 = 0;
    double s2 = 0;
    double s3 = 0;
    if (ext_range(n1.hi, k1.hi) && std::fabs(nk1.hi) <= kExtLimit) {
        DD l = log_abs_gamma_ext(n1, s1) - log_abs_gamma_ext(k1, s2) - log_abs_gamma_ext(nk1, s3);
        return s1 * s2 * s3 * detail::exp_ext(l);
    }
    DD l = log_abs_gamma_dd(n1, s1) - log_abs_gamma_dd(k1, s2) - log_abs_gamma_dd(nk1, s3);
    return s1 * s2 * s3 * to_double(exp_dd(l));
}

void gamma(const double* x, double* y, std::int64_t n, DomainCount& count) {
    detail::batch<1>(kDomainGamma, [](double a) { return gamma_inline(a); }, {x}, y, n, count);
}

void log_gamma(const double* x, double* y, std::int64_t n, DomainCount& count) {
    detail::batch<1>(kDomainLogGamma, [](double a) { return log_gamma(a); }, {x}, y, n, count);
}

void log_gamma(const double* x, double* sign, double* y, std::int64_t n, DomainCount& count) {
    std::int64_t outside = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        double a = x[i];
        double v = log_gamma(a);
        sign[i] = gamma_sign(a);
        y[i] = v;
        outside += counts_outside(kDomainLogGamma, {a}, v) ? 1 : 0;
    }
    count.outside += outside;
}

void reciprocal_gamma(const double* x, double* y, std::int64_t n, DomainCount& count) {
    detail::batch<1>(
        kDomainReciprocalGamma, [](double a) { return reciprocal_gamma_inline(a); }, {x}, y, n,
        count);
}

void polygamma(const double* order, const double* x, double* y, std::int64_t n,
               DomainCount& count) {
    detail::batch<2>(
        kDomainPolygamma,
        [](double a, double b) {
            return a == 0 && b > 0 && b < kInf ? digamma_positive(b) : polygamma(a, b);
        },
        {order, x}, y, n, count);
}

void zeta(const double* s, const double* q, double* y, std::int64_t n, DomainCount& count) {
    detail::batch<2>(
        kDomainZeta, [](double a, double b) { return zeta(a, b); }, {s, q}, y, n, count);
}

namespace {

/**
 * The batched kernel of a function with a GammaRatio path, in blocks: the first pass forms the
 * ratios (or evaluates the elements they do not serve), the second their exponentials, so that
 * the long dependency chains of the two passes overlap across elements. `finish(m, e, bound, out)`
 * turns the parts into the result or returns false, and `slow` evaluates the rest.
 */
template <std::size_t M, class Ratio, class Finish, class Slow>
void ratio_batch(const std::array<Box<2>, M>& domain, Ratio ratio, Finish finish, Slow slow,
                 const double* x0, const double* x1, double* y, std::int64_t n,
                 DomainCount& count) {
    constexpr std::int64_t kBlock = 64;
    std::array<double, kBlock> a{};
    std::array<double, kBlock> b{};
    std::array<DD, kBlock> m{};
    std::array<double, kBlock> bound{};
    std::array<DD, kBlock> e{};
    std::array<bool, kBlock> fast{};
    std::int64_t outside = 0;
    for (std::int64_t start = 0; start < n; start += kBlock) {
        std::int64_t len = std::min(kBlock, n - start);
        for (std::int64_t i = 0; i < len; ++i) {
            auto j = static_cast<std::size_t>(i);
            a[j] = x0[start + i];
            b[j] = x1[start + i];
            GammaRatio r;
            fast[j] = ratio(a[j], b[j], r);
            if (fast[j]) {
                m[j] = r.ratio();
                e[j] = r.exponent();
                bound[j] = r.error_bound();
            }
        }
        for (std::int64_t i = 0; i < len; ++i) {
            auto j = static_cast<std::size_t>(i);
            double v = 0;
            if (!fast[j] || !finish(m[j], e[j], bound[j], v)) {
                v = slow(a[j], b[j]);
            }
            y[start + i] = v;
            outside += counts_outside(domain, {a[j], b[j]}, v) ? 1 : 0;
        }
    }
    count.outside += outside;
}

bool value_finish(DD m, DD e, [[maybe_unused]] double bound, double& out) {
    out = ratio_value(m, e);
    return true;
}

} // namespace

void pochhammer(const double* x, const double* m, double* y, std::int64_t n, DomainCount& count) {
    ratio_batch(
        kDomainPochhammer,
        [](double p, double q, GammaRatio& r) { return pochhammer_ratio(p, q, r); },
        [](DD m, DD e, double bound, double& out) { return value_finish(m, e, bound, out); },
        [](double p, double q) { return pochhammer(p, q); }, x, m, y, n, count);
}

void beta(const double* a, const double* b, double* y, std::int64_t n, DomainCount& count) {
    ratio_batch(
        kDomainBeta, [](double p, double q, GammaRatio& r) { return beta_ratio(p, q, r); },
        [](DD m, DD e, double bound, double& out) { return value_finish(m, e, bound, out); },
        [](double p, double q) { return beta(p, q); }, a, b, y, n, count);
}

void log_beta(const double* a, const double* b, double* y, std::int64_t n, DomainCount& count) {
    ratio_batch(
        kDomainLogBeta, [](double p, double q, GammaRatio& r) { return beta_ratio(p, q, r); },
        [](DD m, DD e, double bound, double& out) { return log_beta_finish(m, e, bound, out); },
        log_beta_slow, a, b, y, n, count);
}

void binomial(const double* m, const double* k, double* y, std::int64_t n, DomainCount& count) {
    ratio_batch(
        kDomainBinomial, [](double p, double q, GammaRatio& r) { return binomial_ratio(p, q, r); },
        [](DD m, DD e, double bound, double& out) { return value_finish(m, e, bound, out); },
        [](double p, double q) { return binomial(p, q); }, m, k, y, n, count);
}

} // namespace pyst::special
