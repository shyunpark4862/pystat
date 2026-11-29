// SPDX-License-Identifier: MIT
/**
 * @file
 * Double-double arithmetic: values hi + lo with |lo| <= ulp(hi) / 2, about 106 bits. Used where a
 * float64 result depends on an intermediate of large magnitude, such as the exponent of Gamma.
 */

#pragma once

#include <cmath>
#include <limits>

namespace pyst::special {

/** hi + lo, not overlapping. */
struct DoubleDouble {
    double hi;
    double lo;
};

using DD = DoubleDouble;

/** log 2 as a double-double. */
inline constexpr DD kLn2{0x1.62e42fefa39efp-1, 0x1.abc9e3b39803fp-56};

/** a + b exactly (Knuth). */
inline DD two_sum(double a, double b) {
    double s = a + b;
    double v = s - a;
    return {s, (a - (s - v)) + (b - v)};
}

/** a + b exactly when |a| >= |b| (Dekker). */
inline DD quick_two_sum(double a, double b) {
    double s = a + b;
    return {s, b - (s - a)};
}

/** a * b exactly. */
inline DD two_prod(double a, double b) {
    double p = a * b;
    return {p, std::fma(a, b, -p)};
}

inline DD operator+(DD a, DD b) {
    DD s = two_sum(a.hi, b.hi);
    DD t = two_sum(a.lo, b.lo);
    s = quick_two_sum(s.hi, s.lo + t.hi);
    return quick_two_sum(s.hi, s.lo + t.lo);
}

inline DD operator+(DD a, double b) {
    DD s = two_sum(a.hi, b);
    return quick_two_sum(s.hi, s.lo + a.lo);
}

inline DD operator-(DD a) {
    return {-a.hi, -a.lo};
}

inline DD operator-(DD a, DD b) {
    return a + (-b);
}

inline DD operator-(DD a, double b) {
    return a + (-b);
}

inline DD operator*(DD a, DD b) {
    DD p = two_prod(a.hi, b.hi);
    return quick_two_sum(p.hi, p.lo + (a.hi * b.lo + a.lo * b.hi));
}

inline DD operator*(DD a, double b) {
    DD p = two_prod(a.hi, b);
    return quick_two_sum(p.hi, p.lo + a.lo * b);
}

inline DD operator/(DD a, double b) {
    double q = a.hi / b;
    DD p = two_prod(q, b);
    double r = ((a.hi - p.hi) - p.lo + a.lo) / b;
    return quick_two_sum(q, r);
}

inline DD operator/(DD a, DD b) {
    double q1 = a.hi / b.hi;
    DD r = a - b * q1;
    double q2 = r.hi / b.hi;
    r = r - b * q2;
    double q3 = r.hi / b.hi;
    return quick_two_sum(q1, q2) + q3;
}

/** sqrt(a) for a >= 0, by one Newton step from the float64 square root. */
inline DD sqrt_dd(DD a) {
    double s = std::sqrt(a.hi);
    if (s == 0) {
        return {0.0, 0.0};
    }
    DD r = a - two_prod(s, s);
    return quick_two_sum(s, (r.hi + r.lo) / (2.0 * s));
}

/** The float64 nearest to a. */
inline double to_double(DD a) {
    return a.hi + a.lo;
}

/** exp(a) as a double-double; overflow gives inf and underflow 0. */
DD exp_dd(DD a);

/** exp(a) - 1 as a double-double, with its relative accuracy for small |a|. */
DD expm1_dd(DD a);

/** log(x) as a double-double for x > 0. */
DD log_dd(double x);

/** log(a) as a double-double for a > 0. */
DD log_dd(DD a);

} // namespace pyst::special
