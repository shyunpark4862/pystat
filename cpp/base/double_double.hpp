// SPDX-License-Identifier: MIT
/**
 * @file
 * Double-double arithmetic: values hi + lo with |lo| <= ulp(hi) / 2, about 106 bits, for kernels
 * whose float64 result depends on an intermediate of large magnitude (such as the exponent of
 * Gamma) or on a phase that must be exact to far below one float64 ULP (such as the twiddle
 * factors of an FFT). Complex numbers with double-double parts and the double-double
 * trigonometric functions they need come with it.
 */

#pragma once

#include <cmath>
#include <limits>

namespace pyst {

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

/** a / b with relative error below 2^-103, as for the division by a double-double below. */
inline DD operator/(DD a, double b) {
    double inv = 1.0 / b;
    double q = a.hi / b;
    double r = std::fma(-q, b, a.hi) + a.lo;
    return quick_two_sum(q, r * inv);
}

/**
 * a / b with relative error below 2^-102: the float64 quotient q and one correction from the
 * residual a - b q, whose leading part is exact by a fused multiply-add. The correction is about
 * 2^-53 of q, so taking it with the reciprocal of b.hi (computed alongside q, not after it) keeps
 * its own rounding below 2^-104 of the result.
 */
inline DD operator/(DD a, DD b) {
    double inv = 1.0 / b.hi;
    double q1 = a.hi / b.hi;
    double r = std::fma(-q1, b.hi, a.hi);
    r = (r + a.lo) - q1 * b.lo;
    double q2 = r * inv;
    return quick_two_sum(q1, q2);
}

/**
 * A running sum of double-doubles with a dependency chain of one float64 addition per term
 * (Ogita, Rump and Oishi, Accurate sum and dot product, 2005, Algorithm 4.4): the leading parts
 * are added with their exact rounding errors, which collect with the low parts in a float64
 * correction. After n terms its error is below n^2 2^-106 of the sum of the magnitudes, against
 * about n 2^-106 for repeated double-double additions, which cost four dependent two_sum steps.
 */
struct DDAccumulator {
    double hi = 0;
    double lo = 0;

    void add(DD t) {
        DD s = two_sum(hi, t.hi);
        hi = s.hi;
        lo += s.lo + t.lo;
    }

    /** Multiplies the sum by f, a power of two. */
    void scale(double f) {
        hi *= f;
        lo *= f;
    }

    [[nodiscard]] DD value() const { return two_sum(hi, lo); }
};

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

#include "base/approx.inc"

/** re + i im with double-double parts. */
struct ComplexDd {
    DD re;
    DD im;
};

inline ComplexDd operator+(ComplexDd a, ComplexDd b) {
    return {a.re + b.re, a.im + b.im};
}

inline ComplexDd operator-(ComplexDd a, ComplexDd b) {
    return {a.re - b.re, a.im - b.im};
}

inline ComplexDd operator-(ComplexDd a) {
    return {-a.re, -a.im};
}

inline ComplexDd operator*(ComplexDd a, DD b) {
    return {a.re * b, a.im * b};
}

inline ComplexDd operator*(ComplexDd a, double b) {
    return {a.re * b, a.im * b};
}

inline ComplexDd operator*(ComplexDd a, ComplexDd b) {
    return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

/** 1 / a, scaled by a power of two first so that the squared norm neither overflows nor
 * underflows. */
inline ComplexDd reciprocal(ComplexDd a) {
    int e = std::ilogb(std::fmax(std::fabs(a.re.hi), std::fabs(a.im.hi)));
    double down = std::ldexp(1.0, -e);
    DD re = a.re * down;
    DD im = a.im * down;
    DD norm = re * re + im * im;
    return {re / norm * down, -im / norm * down};
}

inline ComplexDd operator/(ComplexDd a, ComplexDd b) {
    return a * reciprocal(b);
}

/** |a| to float64 precision, for convergence tests. */
inline double magnitude(ComplexDd a) {
    return std::hypot(a.re.hi, a.im.hi);
}

/** sin t and cos t for finite t, reduced by multiples of pi/2 in double-double. */
void sincos_dd(DD t, DD& s, DD& c);

/** sin(pi x) and cos(pi x) for a float64 x, reduced exactly. */
void sincospi_dd(double x, DD& s, DD& c);

/** atan2(y, x) in double-double. */
DD atan2_dd(DD y, DD x);

} // namespace pyst
