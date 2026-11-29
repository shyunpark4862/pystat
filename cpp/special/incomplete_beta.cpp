// SPDX-License-Identifier: MIT
/**
 * @file
 * The regularized incomplete beta function and its inverse in x (docs/design/special.md
 * section 7).
 */

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>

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

} // namespace

double beta_inc(double a, double b, double x, bool upper) {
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

double beta_inc_inv(double a, double b, double p, bool upper) {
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

void beta_inc(const double* a, const double* b, const double* x, double* y, std::int64_t n,
              bool upper, DomainCount& count) {
    if (upper) {
        detail::batch<3>(
            kDomainBetaIncUpper,
            [](double s, double t, double u) { return beta_inc(s, t, u, true); }, {a, b, x}, y, n,
            count);
    } else {
        detail::batch<3>(
            kDomainBetaInc, [](double s, double t, double u) { return beta_inc(s, t, u, false); },
            {a, b, x}, y, n, count);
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
