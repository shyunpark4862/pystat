// SPDX-License-Identifier: MIT
/**
 * @file
 * The regularized incomplete gamma functions P and Q and their inverses in x
 * (docs/design/special.md section 6).
 */

#include <cmath>
#include <limits>

#include "special/approx.hpp"
#include "special/batch.hpp"
#include "special/double_double.hpp"
#include "special/kernels.hpp"
#include "special/special.hpp"

namespace pyst::special {

namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
/** Iteration limit of the series and the continued fraction (about 9 sqrt(a) steps are needed). */
constexpr int kMaxTerms = 2'000'000;
constexpr double kTiny = 1e-300;

/** log(x^a e^-x / Gamma(a + 1)) in double-double. */
DD log_prefix_dd(double a, double x) {
    return log_dd(x) * a - x - lgamma_dd(two_sum(a, 1.0));
}

/** Below this a, the 70-bit prefix is within 1e-17 absolute (log_ext and lgamma_ext). */
constexpr double kExtA = 1000.0;

/**
 * x^a e^-x / Gamma(a + 1) times s as a double-double: with about 70 bits for the evaluation of P
 * and Q (`ext`, a < kExtA), in double-double for the residuals of the inverse.
 */
DD prefix_times(double a, double x, DD s, bool ext) {
    if (ext) {
        DD l = detail::log_ext(x) * a - x - lgamma_ext(two_sum(a, 1.0));
        return detail::exp_ext_dd(l + (detail::log_ext(s.hi) + s.lo / s.hi));
    }
    return exp_dd(log_prefix_dd(a, x) + log_dd(s));
}

/**
 * P by its power series: x^a e^-x / Gamma(a + 1) * sum x^n / ((a + 1) ... (a + n)). The terms and
 * their sum are kept in double-double: with about 9 sqrt(a) terms for x near a, a float64 product
 * recurrence would accumulate an error of that many ULP.
 */
DD lower_series(double a, double x, bool ext) {
    DDAccumulator sum{1.0, 0.0};
    DD term{1.0, 0.0};
    for (int n = 1; n < kMaxTerms; ++n) {
        // The ratio x / (a + n) as a double-double from one division: a + n = s exactly, and the
        // residual of the quotient q divided by s (1 / s is q / x to float64 accuracy).
        DD d = two_sum(a, static_cast<double>(n));
        double q = x / d.hi;
        double q_low = q > 0 ? (std::fma(-q, d.hi, x) - q * d.lo) * (q / x) : 0.0;
        term = term * DD{q, q_low};
        sum.add(term);
        // The rest of the series is below term * r / (1 - r) for any r above the later ratios,
        // such as q; it is much more than the last term when x is close to a. Summed to the
        // accuracy of the prefix, since 1 - P serves as Q.
        if (q < 1 && term.hi * q <= (ext ? 1e-22 : 1e-32) * (1 - q) * sum.hi) {
            break;
        }
    }
    return prefix_times(a, x, sum.value(), ext);
}

/**
 * Q by Legendre's continued fraction (modified Lentz) in double-double: in float64 the rounding of
 * every step would compound into the product. (Wallis's recurrences, which need no division, lose
 * most digits here: their two solutions grow at nearly the same rate.)
 */
DD upper_fraction(double a, double x, bool ext) {
    DD b = DD{x, 0.0} + 1.0 - a;
    DD c{1.0 / kTiny, 0.0};
    DD d = DD{1.0, 0.0} / b;
    DD h = d;
    for (int n = 1; n < kMaxTerms; ++n) {
        auto dn = static_cast<double>(n);
        DD an = -((DD{dn, 0.0} - a) * dn);
        b = b + 2.0;
        d = an * d + b;
        if (std::fabs(d.hi) < kTiny) {
            d = {kTiny, 0.0};
        }
        c = b + an / c;
        if (std::fabs(c.hi) < kTiny) {
            c = {kTiny, 0.0};
        }
        d = DD{1.0, 0.0} / d;
        DD delta = c * d;
        h = h * delta;
        if (std::fabs((delta - 1.0).hi) < 1e-20) {
            break;
        }
    }
    // Q = x^a e^-x / Gamma(a) * h = a * prefix * h.
    return prefix_times(a, x, h * a, ext);
}

/**
 * Q for 0 < a < 1 and x < 1/2 (Gautschi): Q = u - x^a / Gamma(1 + a) * sum_{n >= 1} (-1)^n a x^n /
 * (n! (a + n)), with u = 1 - x^a / Gamma(1 + a) formed from expm1 and 1 / Gamma(1 + a) - 1.
 */
double upper_small_a(double a, double x) {
    double e = std::expm1(a * std::log(x));
    double g = a * (1.0 - a) * kRgamma1pm1(a);
    double u = -(e + g + e * g);
    double sum = 0;
    double power = 1.0;
    for (int n = 1; n < 60; ++n) {
        power *= -x / n;
        double term = a * power / (a + n);
        sum += term;
        if (std::fabs(term) <= 1e-17 * std::fabs(sum)) {
            break;
        }
    }
    return u - (1.0 + e) * (1.0 + g) * sum;
}

/**
 * Gautschi's form of upper_small_a in double-double, for the inverse: where Q is small and x is
 * tiny, Q is about a (-log x - euler), and the root amplifies its relative error by |log x|.
 * 1 / Gamma(1 + a) - 1 = expm1(-log Gamma(1 + a)), with log Gamma(1 + a) =
 * -euler a + sum_k (-1)^k zeta(k) / k a^k for a < 1/1000 and lgamma_dd beyond (its absolute
 * error of about 1e-22 is then far below Q).
 */
DD upper_small_a_dd(double a, double x) {
    DD e = expm1_dd(log_dd(x) * a);
    DD lg{0.0, 0.0};
    if (a < 1e-3) {
        double tail = kLgammaAroundOne[10];
        for (std::size_t k = 10; k-- > 0;) {
            tail = std::fma(tail, a, kLgammaAroundOne[k]);
        }
        lg = (-kEulerDd + two_prod(tail, a)) * a;
    } else {
        lg = lgamma_dd(two_sum(1.0, a));
    }
    DD g = expm1_dd(-lg);
    DD u = -(e + g + e * g);
    DD sum{0.0, 0.0};
    DD power{1.0, 0.0};
    for (int n = 1; n < 80; ++n) {
        power = power * -x / static_cast<double>(n);
        DD term = power * a / (DD{a, 0.0} + static_cast<double>(n));
        sum = sum + term;
        if (std::fabs(term.hi) <= 1e-33 * std::fabs(sum.hi)) {
            break;
        }
    }
    return u - (e + 1.0) * (g + 1.0) * sum;
}

/** sqrt(u v) for u, v >= 0; for ends of a bracket below about 1e-154 the product underflows. */
double geometric_mean(double u, double v) {
    double product = u * v;
    return product >= 0x1p-1000 ? std::sqrt(product) : std::sqrt(u) * std::sqrt(v);
}

/** P and Q as double-doubles, each with its own relative accuracy. */
struct LowerUpper {
    DD p;
    DD q;
};

/**
 * P and Q for a > 0 and 0 < x < inf. In the small-a region Q comes from Gautschi's form, and 1 - P
 * in double-double is used instead where it is accurate (P below 0.99), so that the inverse has
 * double-double residuals; `exact` (the inverse) takes Gautschi's form in double-double too.
 */
LowerUpper gamma_pq(double a, double x, bool exact = false) {
    bool ext = !exact && a < kExtA;
    if (a < 1.0 && x < 0.5) {
        DD p = lower_series(a, x, ext);
        DD q = p.hi <= 0.99 ? DD{1.0, 0.0} - p
               : exact      ? upper_small_a_dd(a, x)
                            : DD{upper_small_a(a, x), 0.0};
        return {p, q};
    }
    if (x < a) {
        DD p = lower_series(a, x, ext);
        return {p, DD{1.0, 0.0} - p};
    }
    if (x < a + 3.0 * std::sqrt(a) + 2.5) {
        // Up to about the point where Q falls to 1e-2, the series takes a few dozen cheap terms
        // where Legendre's fraction needs many more expensive steps (hundreds for small x).
        // Q = 1 - P amplifies the absolute error of P by 1 / Q: with the 70-bit prefix that error
        // is below 4e-20 + 3e-21 a (1 + |log x|) (lgamma_ext and a log_ext(x)), in double-double
        // below 1e-30 (1 + a (1 + |log x|)); Q is taken from P where this stays below 2^-56 of
        // it (0.07 ULP) or 2^-70 for the residuals of the inverse.
        DD p = lower_series(a, x, ext);
        DD q = DD{1.0, 0.0} - p;
        double scale = a * (1.0 + std::fabs(std::log(x)));
        double error = ext ? 4e-20 + 3e-21 * scale : 1e-30 * (1.0 + scale);
        if (q.hi * (ext ? 0x1p-56 : 0x1p-70) >= error) {
            return {p, q};
        }
    }
    DD q = upper_fraction(a, x, ext);
    return {DD{1.0, 0.0} - q, q};
}

} // namespace

double gamma_inc(double a, double x, bool upper) {
    if (std::isnan(a) || std::isnan(x) || !(a > 0) || x < 0) {
        return kNan;
    }
    if (x == 0 || a == kInf) {
        return upper ? 1.0 : 0.0;
    }
    if (x == kInf) {
        return upper ? 0.0 : 1.0;
    }
    LowerUpper r = gamma_pq(a, x);
    return to_double(upper ? r.q : r.p);
}

double gamma_inc_inv(double a, double p, bool upper) {
    if (std::isnan(a) || std::isnan(p) || !(a > 0) || p < 0 || p > 1 || a == kInf) {
        return kNan;
    }
    if (p == 0) {
        return upper ? kInf : 0.0;
    }
    if (p == 1) {
        return upper ? 0.0 : kInf;
    }
    // Solve for the smaller of P and Q, so that tails keep their relative accuracy; 1 - p is
    // exact for p >= 1/2.
    bool solve_lower = upper ? p > 0.5 : p <= 0.5;
    double t = (upper == solve_lower) ? 1.0 - p : p;
    // Starting value: Wilson-Hilferty, or the leading term of a tail.
    double z = std::sqrt(2.0) * erfc_inv(2.0 * t) * (solve_lower ? -1.0 : 1.0);
    double c = 1.0 / (9.0 * a);
    double w = 1.0 - c + z * std::sqrt(c);
    double x = a * w * w * w;
    if (a < 1.0 || !(x > 0)) {
        if (solve_lower) {
            // P ~ x^a / Gamma(a + 1).
            x = std::exp((std::log(t) + log_gamma(a + 1.0)) / a);
        } else {
            // Q ~ x^(a - 1) e^-x / Gamma(a).
            x = std::fmax(a, -std::log(t));
            for (int i = 0; i < 4; ++i) {
                x = -std::log(t) - log_gamma(a) + (a - 1.0) * std::log(x);
                x = std::fmax(x, 1e-300);
            }
        }
    }
    // Newton's method on log F against log x, with a bracket kept in x. The steps far from the
    // root evaluate F with 70 bits; from a residual of 1e-12 on, and for the bracket near the
    // root, F has double-double residuals.
    double low = 0;
    double high = kInf;
    bool exact = false;
    for (int iteration = 0; iteration < 100; ++iteration) {
        bool exact_residual = exact;
        LowerUpper r = gamma_pq(a, x, exact);
        DD f_dd = solve_lower ? r.p : r.q;
        double f = to_double(f_dd);
        if (f == 0 || !std::isfinite(f)) {
            // F underflowed: x is too small for P and too large for Q.
            (solve_lower ? low : high) = x;
            x = solve_lower ? (std::isfinite(high) ? geometric_mean(x, high) : 2.0 * x)
                            : geometric_mean(std::fmax(low, x * 1e-6), x);
            continue;
        }
        // log(F / t) = log1p((F - t) / t), from the double-double F: a difference of two large
        // logarithms would hide the residual, and a float64 F would limit x to the condition
        // number (about 1 / a) times its rounding.
        // Far from the root the plain difference of logarithms is accurate enough.
        double ratio = f / t;
        double g = ratio > 0.5 && ratio < 2.0 ? std::log1p(to_double((f_dd - t) / t))
                                              : std::log(f) - std::log(t);
        // From here on the residuals are double-doubles; the step from this 70-bit residual
        // already lands within about 1e-20 of the root, so one double-double residual confirms it.
        // The sign of so small a 70-bit residual may be wrong, so it does not move the bracket.
        bool reliable = exact_residual || std::fabs(g) >= 1e-12;
        if (!reliable) {
            exact = true;
        }
        // x F'(x) / F(x), with F'(x) = +-x^(a - 1) e^-x / Gamma(a); 70 bits are plenty for it.
        double prefix =
            a < 0x1p50 ? detail::exp_ext(detail::log_ext(x) * a - x - lgamma_ext(two_sum(a, 1.0)))
                       : to_double(exp_dd(log_prefix_dd(a, x)));
        double derivative = a * prefix / f;
        double slope = solve_lower ? derivative : -derivative;
        if (reliable) {
            if (g > 0) {
                (solve_lower ? high : low) = x;
            } else {
                (solve_lower ? low : high) = x;
            }
        }
        if (g == 0 || slope == 0) {
            if (exact_residual) {
                return x;
            }
            continue;
        }
        // Halley's step on h(u) = log F(e^u) - log t: with F'' / F' = (a - 1) / x - 1,
        // h'' = h' (a - x - h'), so the third-order correction costs no evaluation. It is taken
        // only where it changes the Newton step by less than half.
        double step = g / slope;
        double halley = 1.0 - 0.5 * step * (a - x - slope);
        if (halley > 0.5 && halley < 2.0) {
            step /= halley;
        }
        double next = x * std::exp(-step);
        // Converged steps are accepted before the bracket test: x itself has just become one
        // end of the bracket.
        if (std::fabs(next - x) <= 4e-16 * x) {
            if (exact_residual) {
                return next;
            }
            // Confirm with double-double residuals; the bracket test would reject next, since x
            // has just become one of its ends.
            exact = true;
            x = next;
            continue;
        }
        if (!(next > low && next < high)) {
            next =
                std::isfinite(high) ? geometric_mean(std::fmax(low, high * 1e-300), high) : 2.0 * x;
        }
        x = next;
    }
    return x;
}

void gamma_inc(const double* a, const double* x, double* y, std::int64_t n, bool upper,
               DomainCount& count) {
    if (upper) {
        detail::batch<2>(
            kDomainGammaIncUpper, [](double s, double t) { return gamma_inc(s, t, true); }, {a, x},
            y, n, count);
    } else {
        detail::batch<2>(
            kDomainGammaInc, [](double s, double t) { return gamma_inc(s, t, false); }, {a, x}, y,
            n, count);
    }
}

void gamma_inc_inv(const double* a, const double* p, double* y, std::int64_t n, bool upper,
                   DomainCount& count) {
    if (upper) {
        detail::batch<2>(
            kDomainGammaIncInvUpper, [](double s, double t) { return gamma_inc_inv(s, t, true); },
            {a, p}, y, n, count);
    } else {
        detail::batch<2>(
            kDomainGammaIncInv, [](double s, double t) { return gamma_inc_inv(s, t, false); },
            {a, p}, y, n, count);
    }
}

} // namespace pyst::special
