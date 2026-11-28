// SPDX-License-Identifier: MIT
/**
 * @file
 * Error functions, Dawson's integral and the inverse error functions
 * (docs/design/special.md section 4).
 */

#include <cmath>
#include <limits>

#include "special/approx.hpp"
#include "special/batch.hpp"
#include "special/special.hpp"

namespace pyst::special {

namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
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
    return y * kErfinvCentral(-std::log1p(-y * y));
}

/** erfc_inv(q) for 0 < q <= 0.125. */
double erfc_inv_tail(double q) {
    return kErfcinvTail(std::sqrt(-std::log(q * (2.0 - q))));
}

/** erf(x) for |x| < 0.5. */
double erf_small(double x) {
    return x * kErfSmall(x * x);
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
        return kErfcx(x);
    }
    // Asymptotic series; 1 / (2 x^2) is at most 1/288, where 14 terms reach 1e-20.
    double u = 0.5 / (x * x);
    return kInvSqrtPi / x * double_factorial_series(u, true);
}

} // namespace

double erf(double x) {
    if (std::isnan(x)) {
        return x;
    }
    double a = std::fabs(x);
    if (a < 0.5) {
        return erf_small(x);
    }
    double r = a > 6.0 ? 1.0 : 1.0 - erfc(a);
    return std::copysign(r, x);
}

double erfc(double x) {
    if (std::isnan(x)) {
        return x;
    }
    if (std::fabs(x) < 0.5) {
        return 1.0 - erf_small(x);
    }
    if (x < 0) {
        return 2.0 - erfc(-x);
    }
    if (x > 27.3) {
        return 0.0;
    }
    // exp(-x^2) = exp(-h) (1 - l) with x^2 = h + l exactly; the factor 1 - l is fused.
    double h = x * x;
    double l = std::fma(x, x, -h);
    double c = erfcx_large(x);
    return std::exp(-h) * std::fma(-c, l, c);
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
        return x * kDawsonSmall(x * x);
    }
    if (a < 16.0) {
        return std::copysign(kDawson(a), x);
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

void erf(const double* x, double* y, std::int64_t n, DomainCount& count) {
    detail::batch<1>(kDomainErf, [](double a) { return erf(a); }, {x}, y, n, count);
}

void erfc(const double* x, double* y, std::int64_t n, bool scaled, DomainCount& count) {
    if (scaled) {
        detail::batch<1>(kDomainErfcScaled, [](double a) { return erfcx(a); }, {x}, y, n, count);
    } else {
        detail::batch<1>(kDomainErfc, [](double a) { return erfc(a); }, {x}, y, n, count);
    }
}

void dawson(const double* x, double* y, std::int64_t n, DomainCount& count) {
    detail::batch<1>(kDomainDawson, [](double a) { return dawson(a); }, {x}, y, n, count);
}

void erf_inv(const double* y, double* x, std::int64_t n, DomainCount& count) {
    detail::batch<1>(kDomainErfInv, [](double a) { return erf_inv(a); }, {y}, x, n, count);
}

void erfc_inv(const double* q, double* x, std::int64_t n, DomainCount& count) {
    detail::batch<1>(kDomainErfcInv, [](double a) { return erfc_inv(a); }, {q}, x, n, count);
}

} // namespace pyst::special
