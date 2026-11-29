// SPDX-License-Identifier: MIT
/**
 * @file
 * Complex numbers with double-double parts, and the double-double trigonometric functions they
 * need: for complex kernels whose phase or logarithm must be exact to far below one float64 ULP.
 */

#pragma once

#include <cmath>

#include "special/double_double.hpp"

namespace pyst::special {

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

/** exp(z) = m 2^e: the modulus is carried as a binary exponent so that it never overflows
 * (detail::exp_split for the real part). */
ComplexDd exp_split(ComplexDd z, int& e);

/** The principal logarithm of z != 0. */
ComplexDd log_cdd(ComplexDd z);

} // namespace pyst::special
