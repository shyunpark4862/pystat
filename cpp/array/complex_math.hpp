// SPDX-License-Identifier: MIT
/**
 * @file
 * Complex inverse trigonometric and inverse hyperbolic functions: asin, acos, asinh, acosh, atan
 * and atanh of complex<float> and complex<double>.
 *
 * asin and acos follow Hull, Fairgrieve and Tang, "Implementing the complex arcsine and arc-cosine
 * functions using exception handling", ACM TOMS 23 (1997) 299-335; atanh follows Kahan, "Branch
 * cuts for complex elementary functions, or much ado about nothing's sign bit" (1987). The other
 * functions come from the identities asinh(z) = -i asin(iz), atan(z) = -i atanh(iz) and
 * acosh(z) = +-i acos(z), applied by exchanging and negating parts so that signed zeros pass
 * through exactly. Special values (infinities, nan, signed zeros on the branch cuts) are those of
 * C99 Annex G (sections G.6.1 and G.6.2).
 *
 * The arithmetic is done in double for both element types. For complex<float> only the final
 * elementary function of each part (asin, acos, atan, log or log1p) is evaluated in float, on an
 * argument that double arithmetic has already made accurate: that costs at most one rounding of
 * the argument, and the float functions are up to three times faster.
 */

#pragma once

#include <cmath>
#include <complex>
#include <limits>
#include <numbers>
#include <type_traits>

namespace pyst::detail {

namespace complex_math {

inline constexpr double kInf = std::numeric_limits<double>::infinity();
inline constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
inline constexpr double kPi = std::numbers::pi;
inline constexpr double kHalfPi = std::numbers::pi / 2;
inline constexpr double kQuarterPi = std::numbers::pi / 4;
inline constexpr double kLn2 = std::numbers::ln2;

// Above this magnitude of either part, |z|^2 could overflow in the general formulas; there the
// asymptotic forms are exact to a relative 2^-1000. float arguments never reach it.
inline constexpr double kLarge = 0x1p500;

// Crossover points: below B = 0.6417 (Hull, Fairgrieve and Tang, section 3) the real part comes
// from asin(B) or acos(B) directly, whose condition number is still small. The imaginary part
// comes from log1p(A - 1 + sqrt(A^2 - 1)) up to A = 10, beyond the paper's 1.5: log1p's argument
// is accurate there and its condition number t / ((1 + t) log1p(t)) is below that of log, which
// measurably lowers the largest error for 1.5 < A < 10; above, log(A + sqrt(A^2 - 1)) is cheaper.
inline constexpr double kBCross = 0.6417;
inline constexpr double kACross = 10;

// Final elementary functions in the precision of the element type P.

template <class P>
double fin_asin(double v) {
    if constexpr (std::is_same_v<P, float>) {
        return static_cast<double>(std::asin(static_cast<float>(v)));
    } else {
        return std::asin(v);
    }
}

template <class P>
double fin_acos(double v) {
    if constexpr (std::is_same_v<P, float>) {
        return static_cast<double>(std::acos(static_cast<float>(v)));
    } else {
        return std::acos(v);
    }
}

template <class P>
double fin_atan(double v) {
    if constexpr (std::is_same_v<P, float>) {
        return static_cast<double>(std::atan(static_cast<float>(v)));
    } else {
        return std::atan(v);
    }
}

template <class P>
double fin_log1p(double v) {
    if constexpr (std::is_same_v<P, float>) {
        return static_cast<double>(std::log1p(static_cast<float>(v)));
    } else {
        return std::log1p(v);
    }
}

template <class P>
double fin_log(double v) {
    if constexpr (std::is_same_v<P, float>) {
        // |z| of a float argument may exceed the float range by a factor of up to 2 sqrt(2).
        if (v < 0x1p127) {
            return static_cast<double>(std::log(static_cast<float>(v)));
        }
    }
    return std::log(v);
}

/** atan2(num, den) for num >= 0, in [0, pi], from atan of a quotient at most 1 in magnitude. */
template <class P>
double angle(double num, double den) {
    double m = std::fabs(den);
    if (num <= m) {
        double t = fin_atan<P>(num / m);
        return std::signbit(den) ? kPi - t : t;
    }
    return kHalfPi - fin_atan<P>(den / num);
}

/** Real and imaginary part of a result, before the signs of the argument are applied. */
struct Parts {
    double re;
    double im;
};

/**
 * asin(x + iy) for finite x >= 0 and y >= 0 (Hull, Fairgrieve and Tang, section 2), or acos when
 * `Acos` is true; the imaginary part is returned with a positive sign (acos negates it). With
 * `negative`, the real part of acos is that of acos(-x + iy) = pi - acos(x - iy), evaluated
 * directly where that saves a rounding.
 *
 * With r = |z + 1|, s = |z - 1|, A = (r + s) / 2 and B = x / A, asin z = asin(B) + i log(A +
 * sqrt(A^2 - 1)). Where B is close to 1, or A close to 1, the differences A - x and A - 1 are
 * formed from r - (x + 1) = y^2 / (r + x + 1) and the matching identities for s, so that no
 * cancellation occurs; the factor y is kept outside the square roots so that tiny y does not
 * underflow.
 */
template <class P, bool Acos>
Parts asin_core(double x, double y, bool negative = false) {
    if (x > kLarge || y > kLarge) {
        // A = |z| and B = x / |z| to a relative 2^-1000: asin z = atan2(x, y) + i log(2 |z|).
        double h = std::hypot(x * 0.5, y * 0.5);
        double im = std::log(h) + 2 * kLn2;
        return {Acos ? std::atan2(y, negative ? -x : x) : std::atan2(x, y), im};
    }
    double xp1 = x + 1;
    double xm1 = x - 1;
    double y2 = y * y;
    // Below kLarge the squares cannot overflow, and x + 1 >= 1 keeps r away from underflow. For
    // s, (x - 1)^2 >= 2^-106 unless x = 1, so an underflowing y^2 is negligible there.
    double r = std::sqrt(std::fma(xp1, xp1, y2));
    double s = xm1 == 0 ? y : std::sqrt(std::fma(xm1, xm1, y2));

    // Am1 = A - 1 without cancellation, and sqrt(A^2 - 1) = sqrt(Am1 (A + 1)).
    double a, am1, root;
    if (x < 1) {
        // Am1 = (y^2 / (r + x + 1) + y^2 / (s + 1 - x)) / 2. A = 1 + Am1 then carries one
        // rounding plus the damped errors of Am1, instead of the errors of r and s.
        double p = r + xp1;
        double q = s - xm1;
        if (y > 0x1p-500) {
            am1 = 0.5 * (y2 / p + y2 / q);
            a = 1 + am1;
            root = std::sqrt(am1 * (a + 1));
        } else {
            // y^2 may underflow: sqrt(Am1 (A + 1)) = y sqrt(c (A + 1)) with Am1 = y^2 c.
            double c = 0.5 * (1 / p + 1 / q);
            am1 = y2 * c;
            a = 1 + am1;
            root = y * std::sqrt(c * (a + 1));
        }
    } else {
        am1 = 0.5 * (y2 / (r + xp1) + (s + xm1));
        a = 0.5 * (r + s);
        root = std::sqrt(am1 * (a + 1));
    }
    double b = x / a;

    double re;
    if (b <= kBCross) {
        // acos(-B) directly: pi - acos(B) would round twice in float.
        re = Acos ? fin_acos<P>(negative ? -b : b) : fin_asin<P>(b);
    } else {
        // tan(asin B) = x / sqrt((A - x)(A + x)), with A - x = (y^2 / (r + x + 1) + s + 1 - x) / 2
        // and, for x > 1, s + 1 - x = y^2 / (s + x - 1).
        double d;
        if (x <= 1) {
            d = std::sqrt(0.5 * (a + x) * (y2 / (r + xp1) + (s - xm1)));
        } else {
            double apx = a + x;
            d = y * std::sqrt(0.5 * (apx / (r + xp1) + apx / (s + xm1)));
        }
        if constexpr (Acos) {
            double t = fin_atan<P>(d / x);
            re = negative ? kPi - t : t;
        } else {
            re = fin_atan<P>(x / d);
        }
    }

    // log(A + sqrt(A^2 - 1)) = log1p(Am1 + sqrt(A^2 - 1)) keeps the relative accuracy while A is
    // close to 1, and has the smaller condition number up to moderate A.
    double im = a <= kACross ? fin_log1p<P>(am1 + root) : fin_log<P>(0.5 * (r + s) + root);
    return {re, im};
}

/** asinh(x + iy) for x >= 0 and y >= 0 of any class: C99 G.6.2.2 for the special values. */
template <class P>
Parts asinh_abs(double x, double y) {
    if (std::isinf(x)) {
        if (std::isnan(y)) {
            return {kInf, kNaN};
        }
        return {kInf, std::isinf(y) ? kQuarterPi : 0.0};
    }
    if (std::isnan(x)) {
        if (std::isinf(y)) {
            return {kInf, kNaN};
        }
        return {kNaN, y == 0 ? y : kNaN};
    }
    if (std::isinf(y)) {
        return {kInf, kHalfPi};
    }
    if (std::isnan(y)) {
        return {kNaN, kNaN};
    }
    // asinh(x + iy) = -i asin(i (x + iy)) = -i asin(-y + ix): the parts exchange.
    Parts p = asin_core<P, false>(y, x);
    return {p.im, p.re};
}

/**
 * acos(x + iy) for x >= 0 and y >= 0 of any class, with the imaginary part's magnitude only
 * (C99 G.6.1.1 for the special values); with `negative`, the real part is that for -x.
 */
template <class P>
Parts acos_abs(double x, double y, bool negative) {
    if (std::isfinite(x) && std::isfinite(y)) {
        return asin_core<P, true>(x, y, negative);
    }
    Parts p;
    if (std::isinf(x)) {
        p = {std::isnan(y) ? kNaN : (std::isinf(y) ? kQuarterPi : 0.0), kInf};
    } else if (std::isnan(x)) {
        p = {kNaN, std::isinf(y) ? kInf : kNaN};
    } else if (std::isinf(y)) {
        p = {kHalfPi, kInf};
    } else {
        p = {x == 0 ? kHalfPi : kNaN, kNaN};
    }
    if (negative) {
        // acos(-z) = pi - acos(z): pi - pi/4 = 3 pi / 4, pi - 0 = pi, and pi - pi/2 is exact.
        p.re = kPi - p.re;
    }
    return p;
}

/**
 * acos(x + iy) of any class: the real part in [0, pi], the imaginary part with the sign opposite
 * to y (C99 G.6.1.1).
 */
template <class P>
std::complex<double> acos(double x, double y) {
    Parts p = acos_abs<P>(std::fabs(x), std::fabs(y), std::signbit(x));
    return {p.re, -std::copysign(p.im, y)};
}

/**
 * atanh(x + iy) for x >= 0 and y >= 0 of any class (Kahan 1987, procedure CATANH; C99 G.6.2.3
 * for the special values).
 *
 * From (1 + z) / (1 - z), atanh z = log1p(4x / ((1 - x)^2 + y^2)) / 4 + i atan2(2y, (1 - x)(1 +
 * x) - y^2) / 2. The quotient form of the real part has no cancellation; x = 1 needs its own form
 * because (1 - x)^2 + y^2 = y^2 may underflow.
 */
template <class P>
Parts atanh_abs(double x, double y) {
    if (std::isnan(x)) {
        return {std::isinf(y) ? 0.0 : kNaN, std::isinf(y) ? kHalfPi : kNaN};
    }
    if (std::isinf(x)) {
        return {0.0, std::isnan(y) ? kNaN : kHalfPi};
    }
    if (std::isinf(y)) {
        return {0.0, kHalfPi};
    }
    if (std::isnan(y)) {
        return {x == 0 ? x : kNaN, kNaN};
    }
    if (x > kLarge || y > kLarge) {
        // atanh z = atanh(1 / z) + i pi/2 and atanh w = w to a relative |w|^2 < 2^-1000:
        // the real part is Re(1 / z) = x / (x^2 + y^2), scaled by the larger part.
        double re;
        if (x >= y) {
            double t = y / x;
            re = (1 / x) / (1 + t * t);
        } else {
            double t = x / y;
            re = (t / y) / (1 + t * t);
        }
        return {re, kHalfPi};
    }
    if (x == 1) {
        // Re = log(sqrt(4 + y^2) / y) / 2 and Im = (pi/2 + atan(y / 2)) / 2. Both square roots are
        // taken before dividing so that a subnormal y does not overflow the quotient.
        if (y == 0) {
            return {kInf, 0.0};
        }
        double re = fin_log<P>(std::sqrt(std::sqrt(4 + y * y)) / std::sqrt(y));
        double im = 0.5 * (kHalfPi + fin_atan<P>(0.5 * y));
        return {re, im};
    }
    double omx = 1 - x;
    double re = 0.25 * fin_log1p<P>(4 * x / (omx * omx + y * y));
    // (1 - x)(1 + x) - y^2 is not zero here: it vanishes for y = 0 only at x = 1.
    double im = 0.5 * angle<P>(2 * y, std::fma(-y, y, omx * (1 + x)));
    return {re, im};
}

template <class P>
std::complex<P> narrow(std::complex<double> w) {
    return {static_cast<P>(w.real()), static_cast<P>(w.imag())};
}

} // namespace complex_math

/** Principal value of asinh z; odd, and symmetric under conjugation. */
template <class P>
std::complex<P> complex_asinh(std::complex<P> z) {
    namespace cm = complex_math;
    double x = static_cast<double>(z.real()), y = static_cast<double>(z.imag());
    cm::Parts p = cm::asinh_abs<P>(std::fabs(x), std::fabs(y));
    return cm::narrow<P>({std::copysign(p.re, x), std::copysign(p.im, y)});
}

/** Principal value of asin z = -i asinh(iz). */
template <class P>
std::complex<P> complex_asin(std::complex<P> z) {
    namespace cm = complex_math;
    double x = static_cast<double>(z.real()), y = static_cast<double>(z.imag());
    // asinh(iz) = asinh(-y + ix) = P + iQ, so asin z = Q - iP; with the symmetries of asinh this
    // is asinh(|y| + i|x|) with the parts exchanged and the signs of x and y applied.
    cm::Parts p = cm::asinh_abs<P>(std::fabs(y), std::fabs(x));
    return cm::narrow<P>({std::copysign(p.im, x), std::copysign(p.re, y)});
}

/** Principal value of acos z, with real part in [0, pi]. */
template <class P>
std::complex<P> complex_acos(std::complex<P> z) {
    return complex_math::narrow<P>(
        complex_math::acos<P>(static_cast<double>(z.real()), static_cast<double>(z.imag())));
}

/**
 * Principal value of acosh z, with real part >= 0: i acos z when the imaginary part of z has a
 * positive sign, -i acos z otherwise (C99 G.6.2.1).
 */
template <class P>
std::complex<P> complex_acosh(std::complex<P> z) {
    namespace cm = complex_math;
    double x = static_cast<double>(z.real()), y = static_cast<double>(z.imag());
    if (std::isnan(y)) {
        // acos(+-0 + i nan) has the real part pi/2, but acosh(+-0 + i nan) is nan + i nan.
        return cm::narrow<P>({std::isinf(x) ? cm::kInf : cm::kNaN, cm::kNaN});
    }
    std::complex<double> w = cm::acos<P>(x, y);
    return cm::narrow<P>({std::fabs(w.imag()), std::copysign(w.real(), y)});
}

/** Principal value of atanh z; odd, and symmetric under conjugation. */
template <class P>
std::complex<P> complex_atanh(std::complex<P> z) {
    namespace cm = complex_math;
    double x = static_cast<double>(z.real()), y = static_cast<double>(z.imag());
    cm::Parts p = cm::atanh_abs<P>(std::fabs(x), std::fabs(y));
    return cm::narrow<P>({std::copysign(p.re, x), std::copysign(p.im, y)});
}

/** Principal value of atan z = -i atanh(iz). */
template <class P>
std::complex<P> complex_atan(std::complex<P> z) {
    namespace cm = complex_math;
    double x = static_cast<double>(z.real()), y = static_cast<double>(z.imag());
    // atanh(iz) = atanh(-y + ix) = P + iQ, so atan z = Q - iP: atanh(|y| + i|x|) with the parts
    // exchanged and the signs of x and y applied.
    cm::Parts p = cm::atanh_abs<P>(std::fabs(y), std::fabs(x));
    return cm::narrow<P>({std::copysign(p.im, x), std::copysign(p.re, y)});
}

} // namespace pyst::detail
