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

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <type_traits>

#include <arm_neon.h>

#include "array/loops.hpp"
#include "array/real_math.hpp"
#include "base/double_double.hpp"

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
    const DD s = ::pyst::two_sum(a, b);
    hi = s.hi;
    lo = s.lo + extra;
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
    double low = ::pyst::two_sum(xh, yh).lo + (xl + yl);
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
 * by their exact residuals (fma): only the errors of sinh, sin and cos and the final roundings
 * remain, where float64 evaluation of the formula loses up to 4 ulp to its own roundings. c is the
 * square root of the double-double 1 + s^2 with one Newton correction. For |x| > 22, tanh z =
 * sign(x) + i 4 sin(y) cos(y) exp(-2|x|) to a relative 4 exp(-44) < 2^-61.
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

/**
 * (a + ib) / (c + id) for parts whose products neither overflow nor underflow.
 *
 * The products d d, b d and b c are split exactly by fma into a rounded part and its error. The
 * denominator is den = fma(c, c, d^2) with the error e_den of d^2 kept aside, the numerators
 * n = fma(a, c, b d) and fma(-a, d, b c) with the errors e_n of b d and b c kept aside, so that
 * each of the three sums is rounded once. The reciprocal of den - e_den is ih + il, with ih = 1 /
 * den and il = ih (1 - ih den + ih e_den), whose first residual is exact by fma; each part of the
 * quotient is then fma(n, ih, n il - e_n ih), in which n ih enters exactly. What remains are the
 * roundings of the two fma sums, each at most half an ulp relative to |z| |w| or |w|^2, and the
 * last rounding: within 2.5 ulps of |z / w| normwise, 2 ulps over the sweeps of
 * contracts/array.toml.
 */
inline std::complex<double> divide_core(double a, double b, double c, double d) {
    double dd = d * d;
    double den = std::fma(c, c, dd);
    double den_e = std::fma(-d, d, dd);
    double p = b * d;
    double re = std::fma(a, c, p);
    double re_e = std::fma(-b, d, p);
    double t = b * c;
    double im = std::fma(-a, d, t);
    double im_e = std::fma(-b, c, t);
    double ih = 1.0 / den;
    double il = ih * std::fma(ih, den_e, std::fma(-ih, den, 1.0));
    double xr = std::fma(-re_e, ih, re * il);
    double xi = std::fma(-im_e, ih, im * il);
    return {std::fma(re, ih, xr), std::fma(im, ih, xi)};
}

/** divide_core of two lanes, with the same bits. */
inline float64x2x2_t divide_core(float64x2_t a, float64x2_t b, float64x2_t c, float64x2_t d) {
    float64x2_t dd = vmulq_f64(d, d);
    float64x2_t den = vfmaq_f64(dd, c, c);
    float64x2_t den_e = vfmsq_f64(dd, d, d);
    float64x2_t p = vmulq_f64(b, d);
    float64x2_t re = vfmaq_f64(p, a, c);
    float64x2_t re_e = vfmsq_f64(p, b, d);
    float64x2_t t = vmulq_f64(b, c);
    float64x2_t im = vfmsq_f64(t, a, d);
    float64x2_t im_e = vfmsq_f64(t, b, c);
    const float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t ih = vdivq_f64(one, den);
    float64x2_t il = vmulq_f64(ih, vfmaq_f64(vfmsq_f64(one, ih, den), ih, den_e));
    float64x2_t xr = vfmsq_f64(vmulq_f64(re, il), re_e, ih);
    float64x2_t xi = vfmsq_f64(vmulq_f64(im, il), im_e, ih);
    return {vfmaq_f64(xr, re, ih), vfmaq_f64(xi, im, ih)};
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
 * True where complex_sqrt_fast does not apply: zero, non-finite parts, and for complex<double>
 * a larger part outside [2^-500, 2^500].
 */
template <class P>
bool complex_sqrt_rare(std::complex<P> z) {
    if constexpr (std::is_same_v<P, float>) {
        float ax = std::fabs(z.real()), ay = std::fabs(z.imag());
        float m = ax > ay ? ax : ay;
        // Also true for nan, for which the comparisons fail.
        return !(m > 0.0f && ax <= std::numeric_limits<float>::max() &&
                 ay <= std::numeric_limits<float>::max());
    } else {
        double ax = std::fabs(z.real()), ay = std::fabs(z.imag());
        return !(ax <= 0x1p500 && ay <= 0x1p500 && (ax >= 0x1p-500 || ay >= 0x1p-500));
    }
}

/**
 * complex_sqrt without the special cases, for the arguments where complex_sqrt_rare is false,
 * without branches so that loops vectorize it. The method is that of complex_sqrt.
 *
 * complex<float> is computed in double, where the squares and their sum are exact to 2^-53 and
 * every operation adds a rounding of 2^-53 at most, so both parts are within half a float ulp
 * plus a few units of 2^-50 before the final rounding.
 *
 * complex<double> carries |z|^2 = s + e as a double-double (exact squares by fma, error-free sum
 * of the larger and the smaller square), corrects h = sqrt(s) by one Newton step to h + hl, forms
 * u = (|x| + h + hl) / 2 as a double-double (|x| <= h), and corrects t = sqrt(u) by one Newton
 * step to t + tl; the smaller part y / (2t) is corrected by the same relative amount. The
 * corrections are of the size of a rounding error, so they divide by the reciprocal estimate
 * (8 bits), and the only long operations are the two square roots and one division. Both parts
 * are then the rounding of values exact to about 2^-60 relative.
 */
template <class P>
std::complex<P> complex_sqrt_fast(std::complex<P> z) {
    if constexpr (std::is_same_v<P, float>) {
        double x = static_cast<double>(z.real()), y = static_cast<double>(z.imag());
        double ax = std::fabs(x), ay = std::fabs(y);
        double h = std::sqrt(std::fma(ax, ax, ay * ay));
        double t = std::sqrt(0.5 * (ax + h));
        double small = ay / (2.0 * t);
        bool positive = !(x < 0.0);
        double re = positive ? t : small;
        double im = std::copysign(positive ? small : t, y);
        return {static_cast<float>(re), static_cast<float>(im)};
    } else {
        // Each statement is one operation of complex_sqrt_fast_block, in the same order; none
        // holds a product and a sum that the compiler could contract.
        double x = z.real(), y = z.imag();
        double ax = std::fabs(x), ay = std::fabs(y);
        double mx = std::fmax(ax, ay), mn = std::fmin(ax, ay);
        double p = mx * mx;
        double q = mn * mn;
        double s = p + q;
        double c = s - p;
        double el = std::fma(-mx, mx, p);
        el += std::fma(-mn, mn, q);
        double e = q - c;
        e -= el;
        double h = std::sqrt(s);
        double rh = vrecped_f64(h + h);
        double res = std::fma(-h, h, s);
        res += e;
        double uh = ax + h;
        double eu = uh - h;
        eu = ax - eu;
        double ul = std::fma(res, rh, eu);
        uh *= 0.5;
        double t = std::sqrt(uh);
        double rt = vrecped_f64(t);
        double rest = std::fma(-t, t, uh);
        rest = std::fma(ul, 0.5, rest);
        double tl = rest * 0.5;
        tl *= rt;
        double q0 = 0.5 * ay;
        q0 /= t;
        double ratio = tl * rt;
        double small = std::fma(-q0, ratio, q0);
        double big = t + tl;
        bool positive = !(x < 0.0);
        double re = positive ? big : small;
        double im = std::copysign(positive ? small : big, y);
        return {re, im};
    }
}

/**
 * out[i] = complex_sqrt_fast(x[i]) for i < n, two complex<double> at a time with the same
 * operations in the same order; returns whether complex_sqrt_rare holds for any x[i].
 */
inline bool complex_sqrt_fast_block(const std::complex<double>* x, std::complex<double>* out,
                                    std::int64_t n) {
    const float64x2_t half = vdupq_n_f64(0.5);
    const float64x2_t high = vdupq_n_f64(0x1p500);
    const float64x2_t low = vdupq_n_f64(0x1p-500);
    const uint64x2_t sign = vdupq_n_u64(0x8000000000000000ull);
    uint64x2_t inside = vdupq_n_u64(~0ull);
    auto pair = [&](const std::complex<double>* xp, std::complex<double>* op) {
        float64x2x2_t z = vld2q_f64(reinterpret_cast<const double*>(xp));
        float64x2_t ax = vabsq_f64(z.val[0]), ay = vabsq_f64(z.val[1]);
        // vmaxq_f64 returns nan if either part is nan, which fails both comparisons.
        float64x2_t mx = vmaxq_f64(ax, ay), mn = vminq_f64(ax, ay);
        inside = vandq_u64(inside, vandq_u64(vcleq_f64(mx, high), vcgeq_f64(mx, low)));
        float64x2_t p = vmulq_f64(mx, mx);
        float64x2_t q = vmulq_f64(mn, mn);
        float64x2_t s = vaddq_f64(p, q);
        float64x2_t c = vsubq_f64(s, p);
        float64x2_t el = vfmsq_f64(p, mx, mx);
        el = vaddq_f64(el, vfmsq_f64(q, mn, mn));
        float64x2_t e = vsubq_f64(vsubq_f64(q, c), el);
        float64x2_t h = vsqrtq_f64(s);
        float64x2_t rh = vrecpeq_f64(vaddq_f64(h, h));
        float64x2_t res = vaddq_f64(vfmsq_f64(s, h, h), e);
        float64x2_t uh = vaddq_f64(ax, h);
        float64x2_t eu = vsubq_f64(ax, vsubq_f64(uh, h));
        float64x2_t ul = vfmaq_f64(eu, res, rh);
        uh = vmulq_f64(uh, half);
        float64x2_t t = vsqrtq_f64(uh);
        float64x2_t rt = vrecpeq_f64(t);
        float64x2_t rest = vfmaq_f64(vfmsq_f64(uh, t, t), ul, half);
        float64x2_t tl = vmulq_f64(vmulq_f64(rest, half), rt);
        float64x2_t q0 = vdivq_f64(vmulq_f64(half, ay), t);
        float64x2_t small = vfmsq_f64(q0, q0, vmulq_f64(tl, rt));
        float64x2_t big = vaddq_f64(t, tl);
        uint64x2_t negative = vcltzq_f64(z.val[0]);
        float64x2x2_t r;
        r.val[0] = vbslq_f64(negative, small, big);
        r.val[1] = vbslq_f64(sign, z.val[1], vbslq_f64(negative, big, small));
        vst2q_f64(reinterpret_cast<double*>(op), r);
    };
    std::int64_t i = 0;
    // Two pairs per iteration give the scheduler two independent chains of long latency.
    for (; i + 4 <= n; i += 4) {
        pair(x + i, out + i);
        pair(x + i + 2, out + i + 2);
    }
    for (; i + 2 <= n; i += 2) {
        pair(x + i, out + i);
    }
    bool any = vminvq_u32(vreinterpretq_u32_u64(inside)) == 0;
    for (; i < n; ++i) {
        out[i] = complex_sqrt_fast(x[i]);
        any |= complex_sqrt_rare(x[i]);
    }
    return any;
}

/** complex_sqrt_fast_block for complex<float>, four at a time, each half in double. */
inline bool complex_sqrt_fast_block(const std::complex<float>* x, std::complex<float>* out,
                                    std::int64_t n) {
    const float64x2_t half = vdupq_n_f64(0.5);
    const float64x2_t two = vdupq_n_f64(2.0);
    const uint64x2_t sign = vdupq_n_u64(0x8000000000000000ull);
    const float32x4_t largest = vdupq_n_f32(std::numeric_limits<float>::max());
    uint32x4_t outside = vdupq_n_u32(0);
    auto part = [&](float64x2_t x2, float64x2_t y2, float64x2_t& re, float64x2_t& im) {
        float64x2_t ax = vabsq_f64(x2), ay = vabsq_f64(y2);
        float64x2_t h = vsqrtq_f64(vfmaq_f64(vmulq_f64(ay, ay), ax, ax));
        float64x2_t t = vsqrtq_f64(vmulq_f64(half, vaddq_f64(ax, h)));
        float64x2_t small = vdivq_f64(ay, vmulq_f64(two, t));
        uint64x2_t negative = vcltzq_f64(x2);
        re = vbslq_f64(negative, small, t);
        im = vbslq_f64(sign, y2, vbslq_f64(negative, t, small));
    };
    std::int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4x2_t z = vld2q_f32(reinterpret_cast<const float*>(x + i));
        float32x4_t ax = vabsq_f32(z.val[0]), ay = vabsq_f32(z.val[1]);
        uint32x4_t inside = vandq_u32(vcgtzq_f32(vmaxq_f32(ax, ay)),
                                      vandq_u32(vcleq_f32(ax, largest), vcleq_f32(ay, largest)));
        outside = vorrq_u32(outside, vmvnq_u32(inside));
        float64x2_t re0, im0, re1, im1;
        part(vcvt_f64_f32(vget_low_f32(z.val[0])), vcvt_f64_f32(vget_low_f32(z.val[1])), re0, im0);
        part(vcvt_high_f64_f32(z.val[0]), vcvt_high_f64_f32(z.val[1]), re1, im1);
        float32x4x2_t r;
        r.val[0] = vcvt_high_f32_f64(vcvt_f32_f64(re0), re1);
        r.val[1] = vcvt_high_f32_f64(vcvt_f32_f64(im0), im1);
        vst2q_f32(reinterpret_cast<float*>(out + i), r);
    }
    bool any = vmaxvq_u32(outside) != 0;
    for (; i < n; ++i) {
        out[i] = complex_sqrt_fast(x[i]);
        any |= complex_sqrt_rare(x[i]);
    }
    return any;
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
 * parts are exact there. complex<double> uses (ac + bd + i(bc - ad)) / (c^2 + d^2) with fma
 * products (divide_core), after scaling both operands by powers of two where their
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

namespace complex_elementary {

/** The bounds of complex_divide for two lanes: all ones where divide_core applies as it is. The
 * maxima ignore nan as fmax does. */
inline uint64x2_t divide_inside(float64x2x2_t u, float64x2x2_t v) {
    const float64x2_t high = vdupq_n_f64(0x1p500);
    const float64x2_t low = vdupq_n_f64(0x1p-500);
    float64x2_t m = vmaxnmq_f64(vabsq_f64(v.val[0]), vabsq_f64(v.val[1]));
    float64x2_t k = vmaxnmq_f64(vabsq_f64(u.val[0]), vabsq_f64(u.val[1]));
    return vandq_u64(vandq_u64(vcgeq_f64(m, low), vcleq_f64(vmaxnmq_f64(m, k), high)),
                     vorrq_u64(vcgeq_f64(k, low), vceqzq_f64(k)));
}

/**
 * A sufficient condition for divide_inside on two pairs of lanes that costs less: |z|^2 and
 * |w|^2, as fma forms them, lie in [2^-998, 2^999]. Then max(|a|, |b|)^2 >= |z|^2 / 2 > 2^-1000
 * and max(|a|, |b|)^2 <= |z|^2 < 2^1000 even after the roundings, and the same for w. The squares
 * of w are those of divide_core, so they are formed once. A zero z fails this test but passes
 * divide_inside.
 */
inline bool divide_safe(float64x2x2_t u0, float64x2x2_t v0, float64x2x2_t u1, float64x2x2_t v1) {
    float64x2_t z0 = vfmaq_f64(vmulq_f64(u0.val[1], u0.val[1]), u0.val[0], u0.val[0]);
    float64x2_t w0 = vfmaq_f64(vmulq_f64(v0.val[1], v0.val[1]), v0.val[0], v0.val[0]);
    float64x2_t z1 = vfmaq_f64(vmulq_f64(u1.val[1], u1.val[1]), u1.val[0], u1.val[0]);
    float64x2_t w1 = vfmaq_f64(vmulq_f64(v1.val[1], v1.val[1]), v1.val[0], v1.val[0]);
    // The minimum and maximum propagate nan, which then fails the comparisons.
    float64x2_t low = vminq_f64(vminq_f64(z0, w0), vminq_f64(z1, w1));
    float64x2_t high = vmaxq_f64(vmaxq_f64(z0, w0), vmaxq_f64(z1, w1));
    uint64x2_t inside =
        vandq_u64(vcgeq_f64(low, vdupq_n_f64(0x1p-998)), vcleq_f64(high, vdupq_n_f64(0x1p999)));
    return vminvq_u32(vreinterpretq_u32_u64(inside)) != 0;
}

/** True when every lane of `mask` is all ones. */
inline bool all_lanes(uint64x2_t mask) {
    return vminvq_u32(vreinterpretq_u32_u64(mask)) != 0;
}

/** complex_divide_block for operands with steps A and B (0 or 1 element). */
template <int A, int B>
void complex_divide_run(const std::complex<double>* a, const std::complex<double>* b,
                        std::complex<double>* out, std::int64_t n) {
    const double* x = reinterpret_cast<const double*>(a);
    const double* y = reinterpret_cast<const double*>(b);
    double* o = reinterpret_cast<double*>(out);
    const float64x2x2_t u_scalar{vdupq_n_f64(x[0]), vdupq_n_f64(x[1])};
    const float64x2x2_t v_scalar{vdupq_n_f64(y[0]), vdupq_n_f64(y[1])};
    std::int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float64x2x2_t u0 = A ? vld2q_f64(x + 2 * i) : u_scalar;
        const float64x2x2_t u1 = A ? vld2q_f64(x + 2 * i + 4) : u_scalar;
        const float64x2x2_t v0 = B ? vld2q_f64(y + 2 * i) : v_scalar;
        const float64x2x2_t v1 = B ? vld2q_f64(y + 2 * i + 4) : v_scalar;
        float64x2x2_t r0 = divide_core(u0.val[0], u0.val[1], v0.val[0], v0.val[1]);
        float64x2x2_t r1 = divide_core(u1.val[0], u1.val[1], v1.val[0], v1.val[1]);
        if (!divide_safe(u0, v0, u1, v1)) [[unlikely]] {
            if (!all_lanes(vandq_u64(divide_inside(u0, v0), divide_inside(u1, v1)))) {
                for (std::int64_t j = 0; j < 4; ++j) {
                    out[i + j] = complex_divide(a[(i + j) * A], b[(i + j) * B]);
                }
                continue;
            }
        }
        vst2q_f64(o + 2 * i, r0);
        vst2q_f64(o + 2 * i + 4, r1);
    }
    for (; i < n; ++i) {
        out[i] = complex_divide(a[i * A], b[i * B]);
    }
}

} // namespace complex_elementary

/**
 * complex_divide of complex<double> over n elements, with steps of 0 or 1 element: four elements
 * at a time by two-lane divide_core, and complex_divide element by element for a group where any
 * element needs scaling or has a non-finite part, so the values are those of complex_divide.
 * `out` may be the very same elements as a or b.
 */
inline void complex_divide_block(const std::complex<double>* a, std::int64_t a_step,
                                 const std::complex<double>* b, std::int64_t b_step,
                                 std::complex<double>* out, std::int64_t n) {
    loops::for_block_steps(a_step, b_step, n, std::max<std::int64_t>(n, 1),
                           [&]<int A, int B>(std::int64_t, std::int64_t m) {
                               complex_elementary::complex_divide_run<A, B>(a, b, out, m);
                           });
}

} // namespace pyst::detail
