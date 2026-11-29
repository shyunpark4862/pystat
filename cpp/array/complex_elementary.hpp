// SPDX-License-Identifier: MIT
/**
 * @file
 * Complex log, log10, sqrt, tan, tanh and division of complex<float> and complex<double>
 * where the C++ standard library misses the accuracy contract of contracts/array.toml.
 *
 * complex<float> is computed in double and rounded once at the end (sqrt excepted, which works in
 * the precision of its argument): the double results are accurate to far below a float ulp, and
 * double arithmetic keeps |z|^2 of every float argument free of overflow and underflow. Non-finite
 * arguments keep the special values of C99 Annex G through the standard library.
 */

#pragma once

#include <cmath>
#include <complex>
#include <limits>
#include <type_traits>

#include "array/real_math.hpp"

namespace pyst::detail {

namespace complex_elementary {

/** log10(e) = kLog10EHi + kLog10ELo to a relative 2^-107 (mpmath at 200 bits). */
inline constexpr double kLog10EHi = 0x1.bcb7b1526e50ep-2;
inline constexpr double kLog10ELo = 0x1.95355baaafad3p-57;

template <class P>
std::complex<P> narrow(double re, double im) {
    return {static_cast<P>(re), static_cast<P>(im)};
}

inline bool finite(double x, double y) {
    return std::isfinite(x) && std::isfinite(y);
}

/** a + b as a double-double {hi, lo} (Knuth's two-sum) plus a correction `extra` in lo. */
inline void two_sum(double a, double b, double extra, double& hi, double& lo) {
    hi = a + b;
    double v = hi - a;
    lo = ((a - (hi - v)) + (b - v)) + extra;
}

/**
 * log|z| for finite z != 0, from s = |z|^2 as a double-double: the squares are exact as hi + lo
 * pairs (fma) and x_hi^2 + y_hi^2 is formed by an error-free sum. Where 1/2 <= s <= 2 it is
 * log1p(s - 1) / 2, with s - 1 exact (Sterbenz) and accurate to a few units of 2^-106 relative to
 * itself, which removes the cancellation of log near the unit circle (where |log z| can be small
 * too). Elsewhere, while s neither overflows nor underflows, it is (log(s_hi) + s_lo / s_hi) / 2,
 * which leaves only the rounding of log; beyond, log(hypot(x, y)), whose error is damped by
 * |log|z|| > 340.
 */
inline double log_abs(double x, double y) {
    double ax = std::fabs(x), ay = std::fabs(y);
    double xh = ax * ax;
    double yh = ay * ay;
    double s = xh + yh;
    if (!(s > 0x1p-1000 && s < 0x1p1000)) {
        return std::log(std::hypot(ax, ay));
    }
    double xl = std::fma(ax, ax, -xh);
    double yl = std::fma(ay, ay, -yh);
    double v = s - xh;
    double low = ((xh - (s - v)) + (yh - v)) + (xl + yl);
    if (s >= 0.5 && s <= 2.0) {
        return 0.5 * std::log1p((s - 1.0) + low);
    }
    return 0.5 * std::log(s) + 0.5 * (low / s);
}

/**
 * tanh(x + iy) as {re, im} for finite x and y: with s = sinh x, c = cosh x = sqrt(1 + s^2),
 * tanh z = (s c + i sin y cos y) / (s^2 + cos^2 y), since cosh 2x + cos 2y = 2 (s^2 + cos^2 y).
 * The denominator is a sum of squares, so the poles at x = 0, y = (k + 1/2) pi cancel nothing,
 * and it is carried as a double-double, as are the numerators, with the quotients corrected once
 * (as in divide_core): only the errors of sinh, sin and cos and the final roundings remain, where
 * float64 evaluation of the formula loses up to 4 ulp to its own roundings. c is the square root
 * of the double-double 1 + s^2 with one Newton correction. For |x| > 22, tanh z = sign(x) +
 * i 4 sin(y) cos(y) exp(-2|x|) to a relative 4 exp(-44) < 2^-61.
 */
inline void tanh_parts(double x, double y, double& re, double& im) {
    double sy = std::sin(y), cy = std::cos(y);
    if (std::fabs(x) > 22.0) {
        re = std::copysign(1.0, x);
        im = 4.0 * sy * cy * std::exp(-2.0 * std::fabs(x));
        return;
    }
    double s = std::sinh(x);
    double sh = s * s;
    double sl = std::fma(s, s, -sh);
    double ah, al;
    two_sum(1.0, sh, sl, ah, al);
    double c = std::sqrt(ah);
    c += (std::fma(-c, c, ah) + al) / (2.0 * c);
    double ch = cy * cy;
    double dh, dl;
    two_sum(sh, ch, sl + std::fma(cy, cy, -ch), dh, dl);
    double inverse = 1.0 / dh;
    double rh = s * c;
    double rl = std::fma(s, c, -rh);
    double ih = sy * cy;
    double il = std::fma(sy, cy, -ih);
    re = rh * inverse;
    re += (std::fma(-re, dh, rh) + std::fma(-re, dl, rl)) * inverse;
    im = ih * inverse;
    im += (std::fma(-im, dh, ih) + std::fma(-im, dl, il)) * inverse;
}

/**
 * tanh_parts for float x and y, in double from the float tan and sinh, by Kahan's form of the
 * same quotient (Branch Cuts for Complex Elementary Functions, 1987): with t = tan y,
 * beta = 1 + t^2 and s = sinh x, tanh z = (beta s sqrt(1 + s^2) + i t) / (1 + beta s^2), again
 * without cancellation. Double arithmetic adds nothing at float precision, and the float
 * functions are within half a float ulp. For |x| > 12 the asymptotic form of tanh_parts is
 * within a relative 4 exp(-24) < 2^-32.
 */
inline void tanh_parts_float(float x, float y, double& re, double& im) {
    if (std::fabs(x) > 12.0f) {
        double yd = static_cast<double>(y);
        re = std::copysign(1.0, static_cast<double>(x));
        im = 4.0 * std::sin(yd) * std::cos(yd) * std::exp(-2.0 * std::fabs(static_cast<double>(x)));
        return;
    }
    double t = static_cast<double>(std::tan(y));
    double s = static_cast<double>(std::sinh(x));
    double beta = std::fma(t, t, 1.0);
    double inverse = 1.0 / std::fma(beta * s, s, 1.0);
    re = beta * s * std::sqrt(std::fma(s, s, 1.0)) * inverse;
    im = t * inverse;
}

/** a b + c d as a double-double, from the exact products of fma. */
inline void sum_of_products(double a, double b, double c, double d, double& hi, double& lo) {
    double p = a * b;
    double q = c * d;
    two_sum(p, q, std::fma(a, b, -p) + std::fma(c, d, -q), hi, lo);
}

/**
 * (a + ib) / (c + id) for parts whose products neither overflow nor underflow. The numerators and
 * c^2 + d^2 are double-doubles exact to a relative 2^-104 or so; each quotient n / den is
 * q0 = n_hi / den_hi corrected by (n_hi - q0 den_hi + n_lo - q0 den_lo) / den_hi, whose first term
 * is exact by fma, so only the final rounding remains.
 */
inline std::complex<double> divide_core(double a, double b, double c, double d) {
    double dh, dl, rh, rl, ih, il;
    sum_of_products(c, c, d, d, dh, dl);
    sum_of_products(a, c, b, d, rh, rl);
    sum_of_products(b, c, -a, d, ih, il);
    double inverse = 1.0 / dh;
    double qr = rh * inverse;
    double qi = ih * inverse;
    qr += (std::fma(-qr, dh, rh) + std::fma(-qr, dl, rl)) * inverse;
    qi += (std::fma(-qi, dh, ih) + std::fma(-qi, dl, il)) * inverse;
    return {qr, qi};
}

/**
 * log|z| / 2 of a complex<float> z != 0 in float precision, from s = |z|^2 in double, where the
 * squares are exact: log1p(s - 1) from s = 1/2 up, with s - 1 exact to a relative 2^-50 near 1
 * (error-free sum) and exact beyond, and log(s) below, each in float on the argument rounded to
 * float. Outside the float range of s (|z| below 2^-63 or above 2^63) the float64 log is used.
 */
inline double half_log_norm_float(float x, float y) {
    double a = static_cast<double>(x), b = static_cast<double>(y);
    double xh = a * a, yh = b * b;
    double s = xh + yh;
    if (s >= 0.5 && s <= 0x1p127) {
        double v = s - xh;
        double e = (xh - (s - v)) + (yh - v);
        return 0.5 * static_cast<double>(std::log1p(static_cast<float>((s - 1.0) + e)));
    }
    if (s < 0x1p-126 || s > 0x1p127) {
        return 0.5 * std::log(s);
    }
    return 0.5 * static_cast<double>(std::log(static_cast<float>(s)));
}

} // namespace complex_elementary

/**
 * Principal square root of a complex number without cancellation (Kahan, Branch Cuts for Complex
 * Elementary Functions, 1987): the larger component comes from sqrt((|x| + |z|) / 2) and the
 * smaller one from a division, so purely imaginary and negative real inputs give exact zeros.
 */
template <class P>
std::complex<P> complex_sqrt(std::complex<P> z) {
    P x = z.real(), y = z.imag();
    if (std::isinf(y)) {
        return {std::numeric_limits<P>::infinity(), y};
    }
    // C99 G.6.4.2: sqrt(+inf + i nan) = +inf + i nan and sqrt(-inf + i nan) = nan +- i inf.
    if (std::isinf(x) && std::isnan(y)) {
        return x > P(0) ? std::complex<P>{x, y} : std::complex<P>{y, -x};
    }
    if (std::isnan(x) || std::isnan(y)) {
        return {std::numeric_limits<P>::quiet_NaN(), std::numeric_limits<P>::quiet_NaN()};
    }
    if (x == P(0) && y == P(0)) {
        return {P(0), y};
    }
    if (std::isinf(x)) {
        return x > P(0) ? std::complex<P>{x, std::copysign(P(0), y)}
                        : std::complex<P>{P(0), std::copysign(-x, y)};
    }
    // Tiny arguments are scaled up and huge ones down by an even power of two, so that |x| / 2
    // and hypot(x, y) / 2 neither underflow nor overflow (sqrt(z 4^k) = sqrt(z) 2^k).
    constexpr int kScale = std::numeric_limits<P>::max_exponent - 24;
    P m = std::fmax(std::fabs(x), std::fabs(y));
    if (m < std::ldexp(P(1), std::numeric_limits<P>::min_exponent + 4)) {
        std::complex<P> r = complex_sqrt(
            std::complex<P>{std::ldexp(x, 2 * (kScale / 2)), std::ldexp(y, 2 * (kScale / 2))});
        return {std::ldexp(r.real(), -(kScale / 2)), std::ldexp(r.imag(), -(kScale / 2))};
    }
    if (m > std::ldexp(P(1), std::numeric_limits<P>::max_exponent - 4)) {
        std::complex<P> r = complex_sqrt(std::complex<P>{std::ldexp(x, -4), std::ldexp(y, -4)});
        return {std::ldexp(r.real(), 2), std::ldexp(r.imag(), 2)};
    }
    // Halves keep |x| + hypot(x, y) from overflowing.
    P t = std::sqrt((std::fabs(x) / P(2)) + std::hypot(x, y) / P(2));
    if (x >= P(0)) {
        return {t, y / (P(2) * t)};
    }
    return {std::fabs(y) / (P(2) * t), std::copysign(t, y)};
}

/**
 * Principal value of log z. complex<float> takes its parts in float from arguments that double
 * arithmetic has made accurate (half_log_norm_float and atan2 of the float parts).
 */
template <class P>
std::complex<P> complex_log(std::complex<P> z) {
    namespace ce = complex_elementary;
    double x = static_cast<double>(z.real()), y = static_cast<double>(z.imag());
    if (!ce::finite(x, y) || (x == 0 && y == 0)) {
        std::complex<double> w = std::log(std::complex<double>(x, y));
        return ce::narrow<P>(w.real(), w.imag());
    }
    if constexpr (std::is_same_v<P, float>) {
        return {static_cast<float>(ce::half_log_norm_float(z.real(), z.imag())),
                std::atan2(z.imag(), z.real())};
    } else {
        return {ce::log_abs(x, y), std::atan2(y, x)};
    }
}

/** Principal value of log10 z = log(z) log10(e), with log10(e) as a double-double. */
template <class P>
std::complex<P> complex_log10(std::complex<P> z) {
    namespace ce = complex_elementary;
    double x = static_cast<double>(z.real()), y = static_cast<double>(z.imag());
    if (!ce::finite(x, y) || (x == 0 && y == 0)) {
        std::complex<double> w = std::log10(std::complex<double>(x, y));
        return ce::narrow<P>(w.real(), w.imag());
    }
    double re, im;
    if constexpr (std::is_same_v<P, float>) {
        re = ce::half_log_norm_float(z.real(), z.imag());
        im = static_cast<double>(std::atan2(z.imag(), z.real()));
    } else {
        re = ce::log_abs(x, y);
        im = std::atan2(y, x);
    }
    return ce::narrow<P>(std::fma(re, ce::kLog10EHi, re * ce::kLog10ELo),
                         std::fma(im, ce::kLog10EHi, im * ce::kLog10ELo));
}

/** tanh z for complex<float> and complex<double> (tanh_parts, tanh_parts_float). */
template <class P>
std::complex<P> complex_tanh(std::complex<P> z) {
    namespace ce = complex_elementary;
    double x = static_cast<double>(z.real()), y = static_cast<double>(z.imag());
    if (!ce::finite(x, y)) {
        std::complex<double> w = std::tanh(std::complex<double>(x, y));
        return ce::narrow<P>(w.real(), w.imag());
    }
    double re, im;
    if constexpr (std::is_same_v<P, float>) {
        ce::tanh_parts_float(z.real(), z.imag(), re, im);
    } else {
        ce::tanh_parts(x, y, re, im);
    }
    return ce::narrow<P>(re, im);
}

/** tan z = -i tanh(iz): with tanh(-y + ix) = a + ib, tan z = b - ia. */
template <class P>
std::complex<P> complex_tan(std::complex<P> z) {
    namespace ce = complex_elementary;
    double x = static_cast<double>(z.real()), y = static_cast<double>(z.imag());
    if (!ce::finite(x, y)) {
        std::complex<double> w = std::tan(std::complex<double>(x, y));
        return ce::narrow<P>(w.real(), w.imag());
    }
    double a, b;
    if constexpr (std::is_same_v<P, float>) {
        ce::tanh_parts_float(-z.imag(), z.real(), a, b);
    } else {
        ce::tanh_parts(-y, x, a, b);
    }
    return ce::narrow<P>(b, -a);
}

/**
 * z / w. complex<float> is divided in double by the textbook formula, whose products of float
 * parts are exact there. complex<double> uses (ac + bd + i(bc - ad)) / (c^2 + d^2) in
 * double-double (divide_core), after scaling both operands by powers of two where their
 * magnitudes could overflow or underflow the products. Non-finite operands and a zero divisor
 * keep the special values of C99 Annex G.
 */
template <class P>
std::complex<P> complex_divide(std::complex<P> z, std::complex<P> w) {
    namespace ce = complex_elementary;
    if constexpr (std::is_same_v<P, float>) {
        double a = static_cast<double>(z.real()), b = static_cast<double>(z.imag());
        double c = static_cast<double>(w.real()), d = static_cast<double>(w.imag());
        double denominator = c * c + d * d;
        if (!ce::finite(a, b) || !(denominator > 0) || std::isinf(denominator)) {
            return z / w;
        }
        return ce::narrow<float>((a * c + b * d) / denominator, (b * c - a * d) / denominator);
    } else {
        double a = z.real(), b = z.imag(), c = w.real(), d = w.imag();
        double m = std::fmax(std::fabs(c), std::fabs(d));
        double n = std::fmax(std::fabs(a), std::fabs(b));
        // Inside these bounds no product of a part of z and a part of w that matters at the
        // precision of the quotient overflows or underflows.
        bool scale = !(m >= 0x1p-500 && m <= 0x1p500 && n <= 0x1p500 && (n >= 0x1p-500 || n == 0));
        if (scale) {
            if (!ce::finite(a, b) || !ce::finite(c, d) || m == 0) {
                return z / w;
            }
            int ew = std::ilogb(m);
            int ez = n > 0 ? std::ilogb(n) : 0;
            std::complex<double> q = ce::divide_core(std::scalbn(a, -ez), std::scalbn(b, -ez),
                                                     std::scalbn(c, -ew), std::scalbn(d, -ew));
            return {std::scalbn(q.real(), ez - ew), std::scalbn(q.imag(), ez - ew)};
        }
        return ce::divide_core(a, b, c, d);
    }
}

} // namespace pyst::detail
