// SPDX-License-Identifier: MIT
/**
 * @file
 * The regularized incomplete beta function and its inverse in x (docs/design/special.md
 * section 7).
 */

#include <cmath>
#include <limits>

#include "special/batch.hpp"
#include "special/double_double.hpp"
#include "special/special.hpp"

namespace pyst::special {

namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kTiny = 1e-300;
constexpr int kMaxTerms = 2'000'000;

/**
 * log(z^a (1 - z)^b / (a B(a, b))) with z and 1 - z both given exactly; with `full`, log a is a
 * double-double too.
 */
DD log_prefix_dd(double a, double b, DD z, DD one_minus_z, bool full) {
    DD log_a = full ? log_dd(a) : DD{std::log(a), 0.0};
    return log_dd(z) * a + log_dd(one_minus_z) * b - log_a - log_beta_dd(a, b);
}

/**
 * The logarithm of the continued fraction of I_z(a, b) = prefix * fraction (modified Lentz, in
 * double-double), which converges fast for z < (a + 1) / (a + b + 2); the iteration stops when a
 * step changes the value by less than `tolerance` relative.
 */
DD log_fraction(double a, double b, DD z, double tolerance) {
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
    return log_dd(h);
}

/**
 * I_z(a, b) by its continued fraction. The float64 log a costs about |log a| ULP of I, so it is a
 * double-double for a >= 1e5 and with `exact` (the inverse, whose root amplifies the error of I
 * by about 1/a). When `complement` asks for 1 - I as well and I exceeds 1/2, the error of I is
 * amplified by I / (1 - I): log a is then a double-double too, and above 0.999 (small a below
 * the mean) the fraction also runs on to a relative change of 1e-30.
 */
DD fraction(double a, double b, DD z, DD one_minus_z, bool complement, bool exact) {
    DD log_h = log_fraction(a, b, z, 1e-20);
    bool full = exact || a >= 1e5;
    DD i = exp_dd(log_prefix_dd(a, b, z, one_minus_z, full) + log_h);
    if (complement && i.hi > 0.5) {
        if (i.hi > 0.999) {
            log_h = log_fraction(a, b, z, 1e-30);
        }
        i = exp_dd(log_prefix_dd(a, b, z, one_minus_z, true) + log_h);
    }
    return i;
}

/** I_x(a, b) and 1 - I_x(a, b) for 0 < x < 1. */
struct Pair {
    DD lower;
    DD upper;
};

/**
 * I_x(a, b) and its complement; the one selected by `upper` has its full relative accuracy, and
 * `exact` takes the prefix in double-double throughout.
 */
Pair beta_pair(double a, double b, double x, bool upper, bool exact) {
    DD z{x, 0.0};
    DD w = two_sum(1.0, -x);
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
    if (!flip) {
        DD log_u = (log_dd(t) + std::log(alpha) + log_beta_dd(alpha, beta_)) / alpha;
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
    // Newton's method on log F against log u inside a bracket, with double-double residuals.
    double low = 0;
    double high = 0.5;
    for (int iteration = 0; iteration < 300; ++iteration) {
        DD u_dd{u, 0.0};
        DD v_dd = two_sum(1.0, -u);
        // F and the derivative of F against log u.
        Pair r =
            flip ? beta_pair(beta_, alpha, u, true, true) : beta_pair(alpha, beta_, u, false, true);
        DD f_dd = flip ? r.upper : r.lower;
        double f = to_double(f_dd);
        // u F'(u) = u^first (1 - u)^(other - 1) / B, with sign - when flipped (F decreases).
        double other = flip ? alpha : beta_;
        double slope = to_double(exp_dd(log_dd(u_dd) * first + log_dd(v_dd) * (other - 1.0) -
                                        log_beta_dd(alpha, beta_)));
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
        if ((g > 0) != flip) {
            high = u;
        } else {
            low = u;
        }
        if (g == 0) {
            break;
        }
        if (slope == 0) {
            // The derivative underflowed far from the root: bisect.
            u = low > 0 ? std::sqrt(low * high) : 0.5 * high;
            continue;
        }
        double next = u * std::exp(-g * f / slope);
        if (std::fabs(next - u) <= 4e-16 * u) {
            u = next;
            break;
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
