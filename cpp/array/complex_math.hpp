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
 * the argument, and the float functions are up to three times faster. Contiguous complex<float>
 * arrays of asin, acos, asinh and acosh take a branch-free form of the same algorithm instead,
 * two elements per NEON register in float64 lanes with float64 atan and log kernels
 * (asin_core_lanes), and the scalar form for non-finite parts. For complex<double>, asin
 * and its relatives carry their intermediate quantities in double-double where A <= 10, the
 * region of their largest float64 errors (asin_core_dd).
 */

#pragma once

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <type_traits>

#include <arm_neon.h>

#include "array/real_math.hpp"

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

// Double-double values for the complex<double> kernel: hi + lo, where hi follows the float64
// computation and lo collects the rounding error of each step, found by an error-free
// transformation (Knuth's two_sum, Dekker's fast_two_sum, the fma product), plus the lo parts of
// the operands to first order. lo is not renormalized: it stays within a few ulps of hi. Since lo
// is a correction of a few ulps, a reciprocal good to 2^-16 suffices to divide it, and the sum
// hi + lo carries a relative error near 2^-66. Keeping hi a plain float64 chain, and the lo chains
// free of divisions, leaves the latency of the kernel almost unchanged.

struct Dd {
    double hi;
    double lo;
};

/** Rounding error of s = a + b (Knuth). */
inline double sum_error(double a, double b, double s) {
    double v = s - a;
    return (a - (s - v)) + (b - v);
}

/** Rounding error of s = a + b when |a| >= |b| or a = 0 (Dekker). */
inline double fast_sum_error(double a, double b, double s) {
    return b - (s - a);
}

/** 1 / d to a relative 2^-16 (more than enough for a lo part): the NEON estimate and one Newton
 * step, pipelined where a division is not. 0 when 1 / d is below the normal range. */
inline double rcp(double d) {
    float64x1_t v = vdup_n_f64(d);
    float64x1_t e = vrecpe_f64(v);
    e = vmul_f64(e, vrecps_f64(v, e));
    return vget_lane_f64(e, 0);
}

inline Dd dd_add(Dd a, Dd b) {
    double s = a.hi + b.hi;
    return {s, sum_error(a.hi, b.hi, s) + (a.lo + b.lo)};
}

inline Dd dd_mul(Dd a, Dd b) {
    double p = a.hi * b.hi;
    return {p, std::fma(a.hi, b.hi, -p) + std::fma(a.hi, b.lo, a.lo * b.hi)};
}

inline Dd dd_mul(Dd a, double b) {
    double p = a.hi * b;
    return {p, std::fma(a.hi, b, -p) + a.lo * b};
}

/** a / b; the remainder a - q b of the float64 quotient q is exact by fma (Boldo). */
inline Dd dd_div(Dd a, Dd b) {
    double q = a.hi / b.hi;
    return {q, ((std::fma(-q, b.hi, a.hi) + a.lo) - q * b.lo) * rcp(b.hi)};
}

/** sqrt(a) by one Newton step from h, sqrt(a.hi) to an ulp or two. */
inline Dd dd_sqrt(Dd a, double h) {
    return {h, (std::fma(-h, h, a.hi) + a.lo) * rcp(2 * h)};
}

/** The low part of pi: kPi + kPiLo = pi to a relative 2^-107. */
inline constexpr double kPiLo = 0x1.1a62633145c07p-53;

/** atan(v.hi + v.lo) to first order in v.lo; a quotient v.hi that overflows v.hi^2 drops it. */
inline Dd dd_atan(Dd v) {
    return {std::atan(v.hi), v.lo * rcp(1 + v.hi * v.hi)};
}

/** Real and imaginary part of a result, before the signs of the argument are applied. */
struct Parts {
    double re;
    double im;
};

/**
 * The complex<double> asin_core for A <= 10, in double-double up to the final elementary
 * functions, given the float64 r and s as starting points of their square roots. Requires x < 1
 * or y > 2^-500.
 *
 * In float64 the quantities r, s, Am1, sqrt(A^2 - 1) and B carry several roundings each, which
 * reach the result through log1p and asin almost undamped (up to about 3 ULP of |asin z| near
 * |z| = 0.25). Carried in double-double they are exact to a relative 2^-66, and each part costs
 * only the error of its final function plus one rounding: f(v.hi + v.lo) = f(v.hi) + f'(v.hi) v.lo.
 * The arguments v are not renormalized first: that would put the lo chains on the critical path
 * (about 30 % slower), for a largest error lower by only about 0.2 ULP.
 *
 * k = 1 / sqrt(1 - B^2) = sqrt(A^2 - 1) / y, which follows from x = A B and y = sqrt(A^2 - 1)
 * sqrt(1 - B^2), is the derivative of asin at B and gives tan(asin B) = B k without the
 * cancellation in 1 - B^2. For x < 1 it is sqrt(c (A + 1)) with Am1 = y^2 c, which also holds
 * for tiny y; for x >= 1 it is the quotient, hence the bound on y.
 */
template <bool Acos>
Parts asin_core_dd(double x, double y, double r_approx, double s_approx, bool negative) {
    double y2h = y * y;
    Dd y2{y2h, std::fma(y, y, -y2h)};
    Dd am1, a, root, k;
    if (x < 1) {
        double xp1h = 1 + x;
        double omxh = 1 - x;
        Dd xp1{xp1h, fast_sum_error(1, x, xp1h)};
        Dd omx{omxh, fast_sum_error(1, -x, omxh)};
        Dd r = dd_sqrt(dd_add(dd_mul(xp1, xp1), y2), r_approx);
        Dd s = dd_sqrt(dd_add(dd_mul(omx, omx), y2), s_approx);
        // Am1 = (y^2 / (r + x + 1) + y^2 / (s + 1 - x)) / 2 = y^2 c with c = (p + q) / (2 p q).
        Dd p = dd_add(r, xp1);
        Dd q = dd_add(s, omx);
        Dd c = dd_div(dd_add(p, q), dd_mul(p, q));
        c = {0.5 * c.hi, 0.5 * c.lo};
        am1 = dd_mul(c, y2);
        double ah = 1 + am1.hi;
        double ap1h = 2 + am1.hi;
        a = {ah, sum_error(1, am1.hi, ah) + am1.lo};
        Dd ap1{ap1h, sum_error(2, am1.hi, ap1h) + am1.lo};
        Dd w = dd_mul(c, ap1);
        k = dd_sqrt(w, std::sqrt(w.hi));
        root = dd_mul(k, y);
    } else {
        // x - 1 is exact for x >= 1.
        double xm1 = x - 1;
        double xp1h = x + 1;
        Dd xp1{xp1h, fast_sum_error(x, 1, xp1h)};
        Dd r = dd_sqrt(dd_add(dd_mul(xp1, xp1), y2), r_approx);
        Dd s = dd_sqrt(dd_add(dd_mul(Dd{xm1, 0}, xm1), y2), s_approx);
        // Am1 = (y^2 / (r + x + 1) + s + x - 1) / 2 and A = (r + s) / 2.
        am1 = dd_add(dd_div(y2, dd_add(r, xp1)), dd_add(s, Dd{xm1, 0}));
        am1 = {0.5 * am1.hi, 0.5 * am1.lo};
        a = dd_add(r, s);
        a = {0.5 * a.hi, 0.5 * a.lo};
        double ap1h = a.hi + 1;
        Dd ap1{ap1h, fast_sum_error(a.hi, 1, ap1h) + a.lo};
        Dd w = dd_mul(am1, ap1);
        root = dd_sqrt(w, std::sqrt(w.hi));
        k = dd_div(root, Dd{y, 0});
    }
    Dd b = dd_div(Dd{x, 0}, a);

    double re;
    if (b.hi <= kBCross) {
        // asin'(B) = k and acos'(B) = -k.
        double corr = b.lo * k.hi;
        if constexpr (Acos) {
            re = negative ? std::acos(-b.hi) + corr : std::acos(b.hi) - corr;
        } else {
            re = std::asin(b.hi) + corr;
        }
    } else {
        Dd u = dd_mul(b, k);
        if constexpr (Acos) {
            // acos B = atan(1 / (B k)); acos(-B) = pi - acos B with pi in double-double.
            Dd t = dd_atan(dd_div(Dd{1, 0}, u));
            re = negative ? (kPi - t.hi) + (kPiLo - t.lo) : t.hi + t.lo;
        } else {
            Dd t = dd_atan(u);
            re = t.hi + t.lo;
        }
    }

    Dd t = dd_add(am1, root);
    double im = std::log1p(t.hi) + t.lo * rcp(1 + t.hi);
    return {re, im};
}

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
    if constexpr (std::is_same_v<P, double>) {
        // r + s = 2A to a few ulps; which path takes the points within them of A = 10 does not
        // matter, as both are accurate there.
        if (r + s <= 2 * kACross && (x < 1 || y > 0x1p-500)) {
            return asin_core_dd<Acos>(x, y, r, s, negative);
        }
    }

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

namespace complex_math {

// ---------------------------------------------------------------------------------------------
// The complex<float> asin family in float64 lanes.

using F2 = float64x2_t;
using M2 = uint64x2_t;

inline F2 splat(double v) {
    return vdupq_n_f64(v);
}

inline F2 select(M2 mask, F2 yes, F2 no) {
    return vbslq_f64(mask, yes, no);
}

/** The polynomial of one piece of tools/approx.py at s by Horner's rule (as Polynomial). */
template <std::size_t N>
F2 horner(const std::array<double, N>& c, F2 s) {
    F2 p = splat(c.back());
    for (std::size_t i = N - 1; i-- > 0;) {
        p = vfmaq_f64(splat(c[i]), p, s);
    }
    return p;
}

/** tan(pi / 8), the bound of the reduced argument of atan2_lanes. */
inline constexpr double kTanEighthPi = 0x1.a827999fcef32p-2;

/**
 * atan2(n, d) for n, d >= 0, not both zero, to a relative 1e-10 or so: q = min / max <= 1, reduced
 * to |u| <= tan(pi / 8) by atan q = pi / 4 + atan((q - 1) / (q + 1)) where q > tan(pi / 8) (one
 * division either way), then atan u = u + u^3 P(u^2) (kAtanTailF32) and pi / 2 - atan q where
 * n > d.
 */
inline F2 atan2_lanes(F2 n, F2 d) {
    constexpr const auto& piece = kAtanTailF32.pieces[0];
    const F2 big = vmaxq_f64(n, d);
    const F2 small = vminq_f64(n, d);
    const M2 mid = vcgtq_f64(small, vmulq_f64(splat(kTanEighthPi), big));
    const F2 u = vdivq_f64(select(mid, vsubq_f64(small, big), small),
                           select(mid, vaddq_f64(small, big), big));
    const F2 z = vmulq_f64(u, u);
    const F2 t = horner(piece.c, vfmaq_f64(splat(-piece.mid * piece.scale), z, splat(piece.scale)));
    const F2 base = select(mid, splat(kQuarterPi), splat(0.0));
    const F2 q = vaddq_f64(base, vfmaq_f64(u, vmulq_f64(u, z), t));
    return select(vcgtq_f64(n, d), vsubq_f64(splat(kHalfPi), q), q);
}

/**
 * log w for finite w >= 1 to a relative 1e-11 or so: w = 2^k m with sqrt(2) / 2 <= m < sqrt(2)
 * from the bits, and log m = 2 atanh(s) = 2 (s + s^3 P(s^2)) with s = (m - 1) / (m + 1)
 * (kLogTailF32).
 */
inline F2 log_lanes(F2 w) {
    constexpr const auto& piece = kLogTailF32.pieces[0];
    const int64x2_t bits = vreinterpretq_s64_f64(w);
    // k = floor(log2(w / (sqrt(2) / 2))) from the exponent field of w over that of sqrt(2) / 2.
    const int64x2_t k = vshrq_n_s64(vsubq_s64(bits, vdupq_n_s64(0x3fe6a09e667f3bcd)), 52);
    const F2 m = vreinterpretq_f64_s64(vsubq_s64(bits, vshlq_n_s64(k, 52)));
    const F2 f = vsubq_f64(m, splat(1.0));
    const F2 s = vdivq_f64(f, vaddq_f64(f, splat(2.0)));
    const F2 z = vmulq_f64(s, s);
    const F2 t = horner(piece.c, vfmaq_f64(splat(-piece.mid * piece.scale), z, splat(piece.scale)));
    const F2 half_log = vfmaq_f64(s, vmulq_f64(s, z), t);
    return vfmaq_f64(vaddq_f64(half_log, half_log), vcvtq_f64_s64(k), splat(kLn2));
}

/** Real and imaginary parts of two lanes. */
struct Parts2 {
    F2 re;
    F2 im;
};

/**
 * asin_core for complex<float> arguments in two float64 lanes: x >= 0 and y >= 0 finite, with
 * `negative` the lanes whose real part is that for -x (Acos only). The branches of asin_core
 * become selects between both of their sides (the side not taken may compute nonsense, never a
 * trap), the final functions are atan2_lanes and log_lanes in float64, and the cases of asin_core
 * that only arguments beyond the float range reach are left out:
 *
 * - The real part is atan2 of the two legs whose ratio asin_core takes: asin B = atan2(B,
 *   sqrt((1 - B)(1 + B))) and acos B = atan2(sqrt((1 - B)(1 + B)), B) below kBCross, and the
 *   tangents x / d and d / x above.
 * - The imaginary part is log(1 + Am1 + sqrt(A^2 - 1)) up to A = kACross, with log1p(v) = v -
 *   v^2 / 2 + v^3 / 3 for v < 2^-20 (error below v^4 / 4) where 1 + v would round away v's
 *   accuracy, and log(A + sqrt(A^2 - 1)) above. The rounding of 1 + v costs at most 2^-53 / v <
 *   2^-33 relative.
 *
 * Every quantity is accurate to about 2^-32 relative or better before the final rounding to float.
 */
template <bool Acos>
Parts2 asin_core_lanes(F2 x, F2 y, M2 negative) {
    const F2 one = splat(1.0);
    const F2 half = splat(0.5);
    const F2 xp1 = vaddq_f64(x, one);
    const F2 xm1 = vsubq_f64(x, one);
    const F2 y2 = vmulq_f64(y, y);
    const F2 r = vsqrtq_f64(vfmaq_f64(y2, xp1, xp1));
    const F2 s = select(vceqzq_f64(xm1), y, vsqrtq_f64(vfmaq_f64(y2, xm1, xm1)));
    const M2 below = vcltq_f64(x, one);
    const F2 p = vaddq_f64(r, xp1);
    const F2 inv_p = vdivq_f64(one, p);
    // q = s + 1 - x below 1 and s + x - 1 from 1 on; asin_core divides y^2 or A + x by both.
    const F2 inv_q = vdivq_f64(one, select(below, vsubq_f64(s, xm1), vaddq_f64(s, xm1)));
    const F2 sum = vaddq_f64(inv_p, inv_q);
    const F2 y2p = vmulq_f64(y2, inv_p);
    const F2 am1 = select(below, vmulq_f64(half, vmulq_f64(y2, sum)),
                          vmulq_f64(half, vaddq_f64(y2p, vaddq_f64(s, xm1))));
    const F2 a = select(below, vaddq_f64(one, am1), vmulq_f64(half, vaddq_f64(r, s)));
    const F2 root = vsqrtq_f64(vmulq_f64(am1, vaddq_f64(a, one)));
    const F2 b = vdivq_f64(x, a);
    const F2 apx = vaddq_f64(a, x);
    const F2 d =
        select(vcleq_f64(x, one),
               vsqrtq_f64(vmulq_f64(vmulq_f64(half, apx), vaddq_f64(y2p, vsubq_f64(s, xm1)))),
               vmulq_f64(y, vsqrtq_f64(vmulq_f64(vmulq_f64(half, apx), sum))));
    const M2 small_b = vcleq_f64(b, splat(kBCross));
    const F2 cb = vsqrtq_f64(vmulq_f64(vsubq_f64(one, b), vaddq_f64(one, b)));
    F2 re;
    if constexpr (Acos) {
        const F2 t = atan2_lanes(select(small_b, cb, d), select(small_b, b, x));
        re = select(negative, vsubq_f64(splat(kPi), t), t);
    } else {
        re = atan2_lanes(select(small_b, b, x), select(small_b, cb, d));
    }
    const F2 v = vaddq_f64(am1, root);
    const M2 large = vcgtq_f64(a, splat(kACross));
    const F2 w =
        select(large, vaddq_f64(vmulq_f64(half, vaddq_f64(r, s)), root), vaddq_f64(one, v));
    const F2 series = vfmsq_f64(v, vmulq_f64(v, v), vfmsq_f64(half, v, splat(1.0 / 3.0)));
    const M2 tiny = vbicq_u64(vcltq_f64(v, splat(0x1p-20)), large);
    return {re, select(tiny, series, log_lanes(w))};
}

/** The functions of the asin family that asin_core_lanes serves. */
enum class AsinFamily { Asin, Acos, Asinh, Acosh };

/** copysign(value, sign) of two lanes. */
inline F2 copysign_lanes(F2 value, F2 sign) {
    return vbslq_f64(vdupq_n_u64(0x8000000000000000), sign, value);
}

/**
 * asin, acos, asinh or acosh of two complex<float> elements with finite parts x + iy, promoted to
 * float64 lanes; the same identities and sign rules as complex_asin, complex_acos, complex_asinh
 * and complex_acosh.
 */
template <AsinFamily K>
Parts2 asin_family_lanes(F2 x, F2 y) {
    const F2 ax = vabsq_f64(x);
    const F2 ay = vabsq_f64(y);
    if constexpr (K == AsinFamily::Asin) {
        const Parts2 c = asin_core_lanes<false>(ax, ay, vdupq_n_u64(0));
        return {copysign_lanes(c.re, x), copysign_lanes(c.im, y)};
    } else if constexpr (K == AsinFamily::Asinh) {
        const Parts2 c = asin_core_lanes<false>(ay, ax, vdupq_n_u64(0));
        return {copysign_lanes(c.im, x), copysign_lanes(c.re, y)};
    } else {
        const M2 negative = vcltzq_s64(vreinterpretq_s64_f64(x));
        const Parts2 c = asin_core_lanes<true>(ax, ay, negative);
        if constexpr (K == AsinFamily::Acos) {
            return {c.re, copysign_lanes(c.im, vnegq_f64(y))};
        } else {
            return {c.im, copysign_lanes(c.re, y)};
        }
    }
}

/** asin_family_lanes of one complex<float> element (both lanes alike), rounded to float. */
template <AsinFamily K>
std::complex<float> asin_family_float(std::complex<float> v) {
    const Parts2 r = asin_family_lanes<K>(splat(static_cast<double>(v.real())),
                                          splat(static_cast<double>(v.imag())));
    return {static_cast<float>(vgetq_lane_f64(r.re, 0)),
            static_cast<float>(vgetq_lane_f64(r.im, 0))};
}

/**
 * asin_family_float over n elements, four at a time; returns whether some element has a
 * non-finite part (its value here is meaningless and must be replaced).
 */
template <AsinFamily K>
bool asin_family_float_block(const std::complex<float>* x, std::complex<float>* out,
                             std::int64_t n) {
    const float* in = reinterpret_cast<const float*>(x);
    float* o = reinterpret_cast<float*>(out);
    const float32x4_t largest = vdupq_n_f32(std::numeric_limits<float>::max());
    uint32x4_t finite = vdupq_n_u32(0xffffffffU);
    std::int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4x2_t v = vld2q_f32(in + 2 * i);
        finite = vandq_u32(finite,
                           vandq_u32(vcaleq_f32(v.val[0], largest), vcaleq_f32(v.val[1], largest)));
        const Parts2 lo = asin_family_lanes<K>(vcvt_f64_f32(vget_low_f32(v.val[0])),
                                               vcvt_f64_f32(vget_low_f32(v.val[1])));
        const Parts2 hi =
            asin_family_lanes<K>(vcvt_high_f64_f32(v.val[0]), vcvt_high_f64_f32(v.val[1]));
        const float32x4x2_t r{vcvt_high_f32_f64(vcvt_f32_f64(lo.re), hi.re),
                              vcvt_high_f32_f64(vcvt_f32_f64(lo.im), hi.im)};
        vst2q_f32(o + 2 * i, r);
    }
    bool rare = vminvq_u32(finite) == 0;
    for (; i < n; ++i) {
        out[i] = asin_family_float<K>(x[i]);
        rare = rare || !(std::isfinite(x[i].real()) && std::isfinite(x[i].imag()));
    }
    return rare;
}

} // namespace complex_math

} // namespace pyst::detail
