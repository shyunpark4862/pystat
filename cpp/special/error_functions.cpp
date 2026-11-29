// SPDX-License-Identifier: MIT
/**
 * @file
 * Error functions, Dawson's integral and the inverse error functions
 * (docs/design/special.md section 4).
 */

#include <cmath>
#include <limits>
#include <utility>

#include "special/approx.hpp"
#include "special/batch.hpp"
#include "special/kernels.hpp"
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

/** erfcx(x) for x >= 0.5. */
double erfcx_large(double x) {
    if (x < 12.0) {
        return detail::piecewise_indexed<kErfcx>(x);
    }
    // Asymptotic series; 1 / (2 x^2) is at most 1/288, where 14 terms reach 1e-20.
    double u = 0.5 / (x * x);
    return kInvSqrtPi / x * double_factorial_series(u, true);
}

// erf and erfc evaluate both of their forms and select one: with random arguments a branch on
// |x| < 1/2 is mispredicted often enough to cost more than the short series. Their work runs
// around one call of exp (detail::batch_two_pass): erf_pre forms the series, erfcx and the
// factor 1 - l of exp(-x^2) = exp(-h) (1 - l), x^2 = h + l exactly, for b = max(|x|, 1/2).

/** The argument -h of exp, the series at x and the fused factor erfcx(b) (1 - l). No member
 * initializers: the blocks of batch_two_pass hold them uninitialized until the first pass. */
struct ErfState {
    double h;
    double small;
    double factor;
};

/** erfcx(b) (1 - l) for b >= 1/2, with b^2 = h + l exactly. */
double large_factor(double b) {
    double l = std::fma(b, b, -(b * b));
    double c = erfcx_large(b);
    return std::fma(-c, l, c);
}

/** The state of erf and erfc at x. */
ErfState erf_pre(double x) {
    double b = std::fmax(std::fabs(x), 0.5);
    return {-(b * b), erf_small(x), large_factor(b)};
}

double erf_post(double x, const ErfState& s, double e) {
    double a = std::fabs(x);
    if (!(a <= 6.0)) {
        return std::isnan(x) ? x : std::copysign(1.0, x);
    }
    double c = e * s.factor;
    return a < 0.5 ? s.small : std::copysign(1.0 - c, x);
}

double erfc_post(double x, const ErfState& s, double e) {
    double a = std::fabs(x);
    if (!(a <= 27.3)) {
        return std::isnan(x) ? x : (x < 0 ? 2.0 : 0.0);
    }
    double large = e * s.factor;
    large = x < 0 ? 2.0 - large : large;
    return a < 0.5 ? 1.0 - s.small : large;
}

/** erf with a branch on |x| < 1/2: one value costs less this way than both forms, with the
 * same bits. */
double erf_one(double x) {
    double a = std::fabs(x);
    if (a < 0.5) {
        return erf_small(x);
    }
    return erf_post(x, {0.0, 0.0, large_factor(a)}, std::exp(-a * a));
}

/** erfc the same way. */
double erfc_one(double x) {
    double a = std::fabs(x);
    if (a < 0.5) {
        return 1.0 - erf_small(x);
    }
    return erfc_post(x, {0.0, 0.0, large_factor(a)}, std::exp(-a * a));
}

} // namespace

double erf(double x) {
    ErfState s = erf_pre(x);
    return erf_post(x, s, std::exp(s.h));
}

double erfc(double x) {
    ErfState s = erf_pre(x);
    return erfc_post(x, s, std::exp(s.h));
}

double erfcx(double x) {
    if (std::isnan(x)) {
        return x;
    }
    if (x >= 0.5) {
        return erfcx_large(x);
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

/** The branch of erfc_inv: the tails, the central erf_inv. */
int erfc_inv_branch(double q) {
    return q > 0.125 && q < 1.875 ? 1 : 0;
}

} // namespace

namespace {

// The passes over many elements are functions of their own: their blocks of states take a large
// stack frame and most registers, which a call of one element would otherwise set up as well.

[[gnu::noinline]] void erf_many(const double* x, double* y, std::int64_t n, DomainCount& count) {
    detail::batch_two_pass<64, 1>(
        kDomainErf, erf_pre,
        [](const std::array<double, 1>& a, const ErfState& s) {
            return erf_post(a[0], s, std::exp(s.h));
        },
        {x}, y, n, count);
}

[[gnu::noinline]] void erfc_many(const double* x, double* y, std::int64_t n, DomainCount& count) {
    detail::batch_two_pass<64, 1>(
        kDomainErfc, erf_pre,
        [](const std::array<double, 1>& a, const ErfState& s) {
            return erfc_post(a[0], s, std::exp(s.h));
        },
        {x}, y, n, count);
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
    detail::batch_grouped<2, 1>(
        kDomainErfcInv, erfc_inv_branch, [](double a) { return erfc_inv(a); }, {q}, x, n, count);
}

} // namespace pyst::special
