// SPDX-License-Identifier: MIT
/**
 * @file
 * Confluent and Gauss hypergeometric functions of real arguments (docs/design/special.md
 * section 14).
 */

#include <cmath>
#include <limits>

#include "special/approx.hpp"
#include "special/double_double.hpp"
#include "special/special.hpp"

namespace pyst::special {

namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kMaxTerms = 1e7;
// Beyond this |x| the exponentially small half of Kummer's asymptotic expansion is negligible.
constexpr double kAsymptotic = 750.0;

bool is_nonpositive_integer(double v) {
    return v <= 0 && v == std::nearbyint(v);
}

/** A value m 2^e with m in double-double, rounded once to double. */
double scaled_to_double(DD m, int e) {
    return std::ldexp(to_double(m), e);
}

/** e^z = m 2^e with m in double-double. */
DD exp_split(DD z, int& e) {
    double k = std::nearbyint(z.hi / kLn2.hi);
    e = static_cast<int>(k);
    return exp_dd(z - kLn2 * k);
}

/** sum_k (p)_k / (b)_k z^k / k! = m 2^e in double-double; false if it did not converge. */
bool series_1f1(DD p, double b, double z, DD& m, int& e) {
    DD t{1.0, 0.0};
    DD s{1.0, 0.0};
    e = 0;
    for (double k = 0; k < kMaxTerms; ++k) {
        DD pk = p + k;
        if (pk.hi == 0 && pk.lo == 0) {
            m = s;
            return true; // the series terminates
        }
        DD bk = two_sum(b, k);
        t = t * pk / (bk * (k + 1.0)) * z;
        s = s + t;
        // Stop once the terms are negligible and decrease from here on.
        bool decreasing = std::fabs((pk.hi + 1.0) * z) < std::fabs((bk.hi + 1.0) * (k + 2.0));
        if (decreasing && std::fabs(t.hi) <= 1e-33 * std::fabs(s.hi)) {
            m = s;
            return true;
        }
        if (std::fabs(s.hi) > 1e290) {
            s = s * 0x1p-960;
            t = t * 0x1p-960;
            e += 960;
        }
    }
    return false;
}

/** sum_s (p)_s (q)_s / s! y^-s, false unless the terms fall below the rounding level before
 * they start to grow. */
bool asymptotic_sum(DD p, DD q, double y, DD& sum) {
    DD t{1.0, 0.0};
    sum = t;
    for (double s = 0; s < 1000; ++s) {
        DD next = t * (p + s) * (q + s) / ((s + 1.0) * y);
        if (std::fabs(next.hi) > std::fabs(t.hi)) {
            return false;
        }
        t = next;
        sum = sum + t;
        if (std::fabs(t.hi) <= 1e-33 * std::fabs(sum.hi)) {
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

} // namespace pyst::special
