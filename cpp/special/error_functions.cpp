// SPDX-License-Identifier: MIT
/**
 * @file
 * Error functions, Dawson's integral and the inverse error functions
 * (docs/design/special.md section 4).
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

#include <arm_neon.h>

#include "special/approx.hpp"
#include "special/batch.hpp"
#include "special/kernels.hpp"
#include "special/kernels_neon.hpp"
#include "special/special.hpp"

namespace pyst::special {

namespace {

constexpr double kInvSqrtPi = 0x1.20dd750429b6dp-1; // 1 / sqrt(pi)

/** exp(x^2) with x^2 split exactly, so that the result keeps its relative accuracy. */
double exp_square(double x) {
    double h = x * x;
    double l = std::fma(x, x, -h);
    return std::exp(h) * (1.0 + l);
}

constexpr double kSqrtPiOverTwo = 0x1.c5bf891b4ef6bp-1; // sqrt(pi) / 2

/** erf_inv(y) for |y| < 0.875. */
double erf_inv_central(double y) {
    return y * detail::piecewise(kErfInvCentral, -std::log1p(-y * y));
}

/** erfc_inv(q) for 0 < q <= 0.125. */
double erfc_inv_tail(double q) {
    return detail::piecewise_indexed<kErfcInvTail>(std::sqrt(-std::log(q * (2.0 - q))));
}

/** erf(x) for |x| < 0.5. */
double erf_small(double x) {
    return x * detail::piecewise(kErfSmall, x * x);
}

/** sum (-1)^n (2n - 1)!! u^n or, with `alternating` false, sum (2n - 1)!! u^n, for n <= 14. */
double double_factorial_series(double u, bool alternating) {
    constexpr double kCoefficients[] = {1.0,
                                        1.0,
                                        3.0,
                                        15.0,
                                        105.0,
                                        945.0,
                                        10395.0,
                                        135135.0,
                                        2027025.0,
                                        34459425.0,
                                        654729075.0,
                                        13749310575.0,
                                        316234143225.0,
                                        7905853580625.0,
                                        213458046676875.0};
    double v = alternating ? -u : u;
    double r = kCoefficients[14];
    for (int n = 13; n >= 0; --n) {
        r = std::fma(r, v, kCoefficients[n]);
    }
    return r;
}

/** erfcx(x) for x >= 12 by its asymptotic series; 1 / (2 x^2) is at most 1/288, where 14 terms
 * reach 1e-20. */
double erfcx_series(double x) {
    double u = 0.5 / (x * x);
    return kInvSqrtPi / x * double_factorial_series(u, true);
}

/** erfcx(x) for x >= 0.5: the fit below 12, evaluated by the scheme S, then the series. */
template <detail::Scheme S>
double erfcx_large(double x) {
    if (x < 12.0) {
        return detail::piecewise_indexed<kErfcx, S>(x);
    }
    return erfcx_series(x);
}

// erf and erfc evaluate both of their forms and select one: with random arguments a branch on
// |x| < 1/2 is mispredicted often enough to cost more than the short series. For b = |x| >= 1/2
// the tail is exp(-b^2) erfcx(b) with b^2 = h + l split exactly and
// exp(-b^2) erfcx(b) = exp(-h) (erfcx(b) (1 - l)); the exponential is exp_inline, which inlines
// and overlaps the fit of erfcx, so one value takes about the latency of the fit.

/** erfcx(b) (1 - l) for b >= 1/2 with b^2 = h + l exactly. */
[[gnu::always_inline]] inline double tail_factor(double b, double h, double c) {
    double l = std::fma(b, b, -h);
    return std::fma(-c, l, c);
}

/** erf(x) for |x| >= 1/2 (a = |x|). For a > 6 the tail at 6, below 2^-55, leaves exactly 1. */
[[gnu::always_inline]] inline double erf_large(double x, double a) {
    double b = std::fmin(a, 6.0);
    double h = b * b;
    double c = detail::piecewise_indexed<kErfcx, detail::Scheme::Estrin>(b);
    double tail = detail::exp_inline(-h) * tail_factor(b, h, c);
    return std::copysign(1.0 - tail, x);
}

/** erf(x), both forms evaluated and one selected. A nan fails the comparison and takes the
 * series, which is nan. */
[[gnu::always_inline]] inline double erf_kernel(double x) {
    double a = std::fabs(x);
    double small = erf_small(x);
    double large = erf_large(x, std::fmax(a, 0.5));
    return a >= 0.5 ? large : small;
}

/** erf of one value with a branch on |x| < 1/2, the same bits: a single value costs less this
 * way than both forms and the constants of both. */
double erf_one(double x) {
    double a = std::fabs(x);
    return a >= 0.5 ? erf_large(x, a) : erf_small(x);
}

/** erfc(x) for |x| >= 1/2 (a = |x|); beyond 27.3, where erfc is below the smallest subnormal,
 * 0 and 2 exactly. The tail rounds once in the subnormal range (exp_inline_times). */
[[gnu::always_inline]] inline double erfc_large(double x, double a) {
    double b = std::fmin(a, 27.3);
    double h = b * b;
    double tail =
        detail::exp_inline_times(-h, tail_factor(b, h, erfcx_large<detail::Scheme::Estrin>(b)));
    double large = x < 0 ? 2.0 - tail : tail;
    double limit = x < 0 ? 2.0 : 0.0;
    return a <= 27.3 ? large : limit;
}

/** erfc(x) the same way as erf_kernel. */
[[gnu::always_inline]] inline double erfc_kernel(double x) {
    double a = std::fabs(x);
    double small = 1.0 - erf_small(x);
    double large = erfc_large(x, std::fmax(a, 0.5));
    return a >= 0.5 ? large : small;
}

/** erfc of one value with a branch, as erf_one. */
double erfc_one(double x) {
    double a = std::fabs(x);
    return a >= 0.5 ? erfc_large(x, a) : 1.0 - erf_small(x);
}

} // namespace

double erf(double x) {
    return erf_one(x);
}

double erfc(double x) {
    return erfc_one(x);
}

double erfcx(double x) {
    if (std::isnan(x)) {
        return x;
    }
    if (x >= 0.5) {
        return erfcx_large<detail::Scheme::Horner>(x);
    }
    if (x >= 0) {
        return exp_square(x) * (1.0 - erf_small(x));
    }
    if (x < -26.7) {
        return kInf;
    }
    return 2.0 * exp_square(x) - erfcx(-x);
}

double dawson(double x) {
    if (std::isnan(x)) {
        return x;
    }
    double a = std::fabs(x);
    if (a < 1.0) {
        return x * detail::piecewise(kDawsonSmall, x * x);
    }
    if (a < 16.0) {
        return std::copysign(detail::piecewise_indexed<kDawson>(a), x);
    }
    // Asymptotic series; 1 / (2 x^2) is at most 1/512, where 14 terms reach 1e-24.
    double u = 0.5 / (a * a);
    return std::copysign(0.5 / a * double_factorial_series(u, false), x);
}

double erf_inv(double y) {
    if (std::isnan(y)) {
        return y;
    }
    double a = std::fabs(y);
    if (a > 1.0) {
        return kNan;
    }
    if (a == 1.0) {
        return std::copysign(kInf, y);
    }
    if (a < 0.875) {
        return erf_inv_central(y);
    }
    // 1 - |y| is exact for |y| >= 1/2.
    return std::copysign(erfc_inv_tail(1.0 - a), y);
}

double erfc_inv(double q) {
    if (std::isnan(q)) {
        return q;
    }
    if (q < 0.0 || q > 2.0) {
        return kNan;
    }
    if (q == 0.0) {
        return kInf;
    }
    if (q == 2.0) {
        return -kInf;
    }
    if (q <= 0.125) {
        return erfc_inv_tail(q);
    }
    if (q >= 1.875) {
        // 2 - q is exact for q >= 1.
        return -erfc_inv_tail(2.0 - q);
    }
    // erf_inv(1 - q): 1 - q = y + e exactly, and the rounding error e enters to first order
    // through the derivative sqrt(pi) / 2 * exp(x^2).
    double y = 1.0 - q;
    double e = (1.0 - y) - q;
    double x = erf_inv_central(y);
    return std::fma(e * kSqrtPiOverTwo, exp_square(x), x);
}

namespace {

// The loops over many elements are functions of their own: they hold the constants of both forms
// in registers, which a call of one element would otherwise save and set up as well.

[[gnu::noinline]] void erf_many(const double* x, double* y, std::int64_t n, DomainCount& count) {
    detail::batch<1>(kDomainErf, [](double a) { return erf_kernel(a); }, {x}, y, n, count);
}

/** erfc_kernel of both lanes, in the same operations, where each lane is below 12 in magnitude
 * or nan: there erfcx is its fit, and the exponential's argument is a normal number. */
[[gnu::always_inline]] inline float64x2_t erfc_lanes(float64x2_t x) {
    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t a = vabsq_f64(x);
    float64x2_t small = vsubq_f64(
        one, vmulq_f64(x, detail::polynomial_lanes(kErfSmall.pieces[0], vmulq_f64(x, x))));
    float64x2_t b = vminnmq_f64(vmaxnmq_f64(a, vdupq_n_f64(0.5)), vdupq_n_f64(27.3));
    float64x2_t h = vmulq_f64(b, b);
    float64x2_t c = detail::piecewise_indexed_lanes<kErfcx, detail::Scheme::Estrin>(b);
    float64x2_t l = vfmaq_f64(vnegq_f64(h), b, b);
    float64x2_t tail = detail::exp_inline_times_lanes(vnegq_f64(h), vfmsq_f64(c, c, l));
    float64x2_t large = vbslq_f64(vcltzq_f64(x), vsubq_f64(vdupq_n_f64(2.0), tail), tail);
    return vbslq_f64(vcgeq_f64(a, vdupq_n_f64(0.5)), large, small);
}

/** erfc_lanes over the m elements of x (m even, each below 12 in magnitude or nan), returning the
 * number that count for the domain. A function of its own without calls, so that the constants
 * of the loop stay in registers. */
[[gnu::noinline]] std::int64_t erfc_pairs(const double* x, double* y, std::int64_t m) {
    // The lanes that count for the domain, each adding 1 as the mask's -1 is subtracted.
    uint64x2_t outside = vdupq_n_u64(0);
    std::int64_t i = 0;
    for (; i + 4 <= m; i += 4) {
        float64x2_t a0 = vld1q_f64(x + i);
        float64x2_t a1 = vld1q_f64(x + i + 2);
        float64x2_t v0 = erfc_lanes(a0);
        float64x2_t v1 = erfc_lanes(a1);
        vst1q_f64(y + i, v0);
        vst1q_f64(y + i + 2, v1);
        outside = vsubq_u64(outside, detail::outside_lanes<kDomainErfc>(a0, v0));
        outside = vsubq_u64(outside, detail::outside_lanes<kDomainErfc>(a1, v1));
    }
    for (; i < m; i += 2) {
        float64x2_t a = vld1q_f64(x + i);
        float64x2_t v = erfc_lanes(a);
        vst1q_f64(y + i, v);
        outside = vsubq_u64(outside, detail::outside_lanes<kDomainErfc>(a, v));
    }
    return static_cast<std::int64_t>(vaddvq_u64(outside));
}

/** erfc_kernel over x, a block at a time: erfc_pairs for the pairs of a block whose elements all
 * lie below 12 in magnitude (or are nan), erfc_kernel element by element for other blocks and the
 * last odd element. */
[[gnu::noinline]] void erfc_many(const double* x, double* y, std::int64_t n, DomainCount& count) {
    constexpr std::int64_t kBlock = 256;
    const float64x2_t limit = vdupq_n_f64(12.0);
    for (std::int64_t start = 0; start < n; start += kBlock) {
        const std::int64_t m = std::min(kBlock, n - start) & ~std::int64_t{1};
        const double* xs = x + start;
        double* ys = y + start;
        uint64x2_t far = vdupq_n_u64(0);
        for (std::int64_t i = 0; i < m; i += 2) {
            far = vorrq_u64(far, vcgeq_f64(vabsq_f64(vld1q_f64(xs + i)), limit));
        }
        if ((vgetq_lane_u64(far, 0) | vgetq_lane_u64(far, 1)) == 0) {
            count.outside += erfc_pairs(xs, ys, m);
        } else {
            detail::batch<1>(
                kDomainErfc, [](double a) { return erfc_kernel(a); }, {xs}, ys, m, count);
        }
    }
    if (n % 2 != 0) {
        detail::batch<1>(
            kDomainErfc, [](double a) { return erfc_kernel(a); }, {x + n - 1}, y + n - 1, 1, count);
    }
}

} // namespace

void erf(const double* x, double* y, std::int64_t n, DomainCount& count) {
    if (n == 1) {
        detail::batch<1>(kDomainErf, [](double a) { return erf_one(a); }, {x}, y, n, count);
        return;
    }
    erf_many(x, y, n, count);
}

void erfc(const double* x, double* y, std::int64_t n, bool scaled, DomainCount& count) {
    if (scaled) {
        detail::batch<1>(kDomainErfcScaled, [](double a) { return erfcx(a); }, {x}, y, n, count);
    } else if (n == 1) {
        detail::batch<1>(kDomainErfc, [](double a) { return erfc_one(a); }, {x}, y, n, count);
    } else {
        erfc_many(x, y, n, count);
    }
}

void dawson(const double* x, double* y, std::int64_t n, DomainCount& count) {
    detail::batch<1>(kDomainDawson, [](double a) { return dawson(a); }, {x}, y, n, count);
}

void erf_inv(const double* y, double* x, std::int64_t n, DomainCount& count) {
    detail::batch<1>(kDomainErfInv, [](double a) { return erf_inv(a); }, {y}, x, n, count);
}

void erfc_inv(const double* q, double* x, std::int64_t n, DomainCount& count) {
    // The elements of a block are split into the tails and the rest (the central form and the
    // special values) without a branch. The tails then take two passes, the logarithm and square
    // root of every element first and the fit afterwards: the library's logarithm clobbers the
    // registers that would hold the fit's constants, and the two chains overlap across elements.
    constexpr std::int64_t kBlock = 256;
    std::array<std::uint16_t, kBlock> tail;
    std::array<std::uint16_t, kBlock> rest;
    std::array<double, kBlock> arg;
    std::array<double, kBlock> u;
    std::int64_t outside = 0;
    for (std::int64_t start = 0; start < n; start += kBlock) {
        const std::int64_t m = std::min(kBlock, n - start);
        const double* qs = q + start;
        double* xs = x + start;
        std::size_t tails = 0;
        std::size_t rests = 0;
        for (std::int64_t i = 0; i < m; ++i) {
            double a = qs[i];
            bool is_tail = (a > 0.0 && a <= 0.125) || (a >= 1.875 && a < 2.0);
            tail[tails] = static_cast<std::uint16_t>(i);
            rest[rests] = static_cast<std::uint16_t>(i);
            tails += is_tail ? 1 : 0;
            rests += is_tail ? 0 : 1;
        }
        for (std::size_t j = 0; j < tails; ++j) {
            double a = qs[tail[j]];
            // 2 - q is exact for q >= 1.
            double r = a > 1.0 ? 2.0 - a : a;
            arg[j] = a;
            u[j] = std::sqrt(-std::log(r * (2.0 - r)));
        }
        for (std::size_t j = 0; j < rests; ++j) {
            double a = qs[rest[j]];
            double v = erfc_inv(a);
            xs[rest[j]] = v;
            outside += counts_outside(kDomainErfcInv, std::array<double, 1>{a}, v) ? 1 : 0;
        }
        for (std::size_t j = 0; j < tails; ++j) {
            double v = detail::piecewise_indexed<kErfcInvTail>(u[j]);
            v = arg[j] > 1.0 ? -v : v;
            xs[tail[j]] = v;
            outside += counts_outside(kDomainErfcInv, std::array<double, 1>{arg[j]}, v) ? 1 : 0;
        }
    }
    count.outside += outside;
}

} // namespace pyst::special
