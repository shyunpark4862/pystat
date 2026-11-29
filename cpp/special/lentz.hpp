// SPDX-License-Identifier: MIT
/**
 * @file
 * Continued fractions by the modified Lentz method in double-double, real or complex: the forward
 * evaluation shared by the fractions of the incomplete gamma and beta functions, E_n, the Bessel
 * function ratios, Steed's method and erfcx.
 */

#pragma once

#include <cmath>

#include "special/complex_dd.hpp"
#include "special/double_double.hpp"

namespace pyst::special::detail {

/** The value that replaces a vanishing C or D, and the start of a fraction whose b0 is 0. */
inline constexpr double kLentzTiny = 1e-300;

inline DD lentz_guard(DD v) {
    return std::fabs(v.hi) < kLentzTiny ? DD{kLentzTiny, 0.0} : v;
}

/** The complex guard compares the 1-norm, within a factor sqrt 2 of the modulus: no square root
 * on the dependency chain of every step. */
inline ComplexDd lentz_guard(ComplexDd v) {
    return std::fabs(v.re.hi) + std::fabs(v.im.hi) < kLentzTiny
               ? ComplexDd{{kLentzTiny, 0.0}, {0.0, 0.0}}
               : v;
}

inline DD lentz_quotient(DD a, DD c) {
    return a / c;
}

inline ComplexDd lentz_quotient(DD a, ComplexDd c) {
    return reciprocal(c) * a;
}

inline DD lentz_reciprocal(DD d) {
    return DD{1.0, 0.0} / d;
}

inline ComplexDd lentz_reciprocal(ComplexDd d) {
    return reciprocal(d);
}

/** |delta - 1| to float64 precision, the relative change of the value by one step; with the low
 * part of delta, so that tolerances below 2^-53 hold. */
inline double lentz_change(DD delta) {
    return std::fabs((delta - 1.0).hi);
}

inline double lentz_change(ComplexDd delta) {
    return std::fabs((delta.re - 1.0).hi) + std::fabs(delta.im.hi);
}

/**
 * The modified Lentz method for f = b0 + a1 / (b1 + a2 / (b2 + ...)) (Lentz, Applied Optics 15,
 * 1976; Thompson and Barnett, J. Comput. Phys. 64, 1986): f_i = f_(i-1) C_i D_i with
 * C_i = b_i + a_i / C_(i-1) and D_i = 1 / (b_i + a_i D_(i-1)). With `Guarded`, a vanishing C or D
 * is replaced by kLentzTiny; a fraction whose C and D stay away from 0 (all a_i, b_i positive, for
 * example) leaves the tests off its dependency chain. The usual start is f = c = b0 (kLentzTiny
 * for b0 = 0) and d = 0; a fraction may also start after its first step.
 */
template <class T, bool Guarded = true>
struct Lentz {
    T f;
    T c;
    T d;

    /** One step with the partial numerator a and denominator b; true once it changes f by less
     * than `tolerance` relative. Inlined: the steps are the dependency chain of the loops. */
    [[gnu::always_inline]] bool step(DD a, T b, double tolerance) {
        d = b + d * a;
        c = b + lentz_quotient(a, c);
        if constexpr (Guarded) {
            d = lentz_guard(d);
            c = lentz_guard(c);
        }
        d = lentz_reciprocal(d);
        T delta = c * d;
        f = f * delta;
        return lentz_change(delta) < tolerance;
    }
};

} // namespace pyst::special::detail
