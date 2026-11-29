// SPDX-License-Identifier: MIT
/**
 * @file
 * Numerically stable helpers and integer functions (docs/design/special.md section 3).
 */

#include <bit>
#include <cmath>
#include <limits>
#include <numbers>
#include <utility>

#include "special/batch.hpp"
#include "special/special.hpp"

namespace pyst::special {

namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

std::uint64_t magnitude(std::int64_t a) {
    auto u = static_cast<std::uint64_t>(a);
    return a < 0 ? 0 - u : u;
}

std::uint64_t binary_gcd(std::uint64_t u, std::uint64_t v) {
    if (u == 0) {
        return v;
    }
    if (v == 0) {
        return u;
    }
    int shift = std::countr_zero(u | v);
    u >>= std::countr_zero(u);
    do {
        v >>= std::countr_zero(v);
        if (u > v) {
            std::swap(u, v);
        }
        v -= u;
    } while (v != 0);
    return u << shift;
}

} // namespace

double logistic(double x) {
    // 1 / (1 + e^-x) for x >= 0 and e^x / (1 + e^x) below, with one exponential and no branch.
    double e = std::exp(-std::fabs(x));
    return (x >= 0 ? 1.0 : e) / (1.0 + e);
}

double logit(double p) {
    // The ratio r = p / (1 - p) = r_hi (1 + d) with 1 - p exact as a pair (fast two-sum, since
    // p <= 1) and d from the exact residual; then log r = log(r_hi) + d. Near p = 1/2 the
    // logarithm of r_hi keeps its relative accuracy, so no branch is needed.
    double q = 1.0 - p;
    double q_lo = (1.0 - q) - p;
    double r = p / q;
    double d = (std::fma(-r, q, p) - r * q_lo) / p;
    double v = std::log(r) + (std::isfinite(d) ? d : 0.0);
    return p >= 0.0 && p <= 1.0 ? v : kNan;
}

double softplus(double x) {
    if (x > 0) {
        return x + std::log1p(std::exp(-x));
    }
    return std::log1p(std::exp(x));
}

double log_add_exp(double x, double y) {
    if (std::isnan(x) || std::isnan(y)) {
        return kNan;
    }
    if (x == y) {
        return x + std::numbers::ln2;
    }
    double m = std::fmax(x, y);
    return m + std::log1p(std::exp(-std::fabs(x - y)));
}

double log_sub_exp(double x, double y) {
    if (std::isnan(x) || std::isnan(y) || x < y || (x == y && std::isinf(x) && x > 0)) {
        return kNan;
    }
    if (x == y) {
        return -std::numeric_limits<double>::infinity();
    }
    if (std::isinf(y) || std::isinf(x)) {
        return x;
    }
    double d = y - x;
    if (d > -std::numbers::ln2) {
        return x + std::log(-std::expm1(d));
    }
    return x + std::log1p(-std::exp(d));
}

double x_log_y(double x, double y) {
    if (x == 0 && !std::isnan(y)) {
        return 0.0;
    }
    return x * std::log(y);
}

double x_log1p_y(double x, double y) {
    if (x == 0 && !std::isnan(y)) {
        return 0.0;
    }
    return x * std::log1p(y);
}

std::int64_t gcd(std::int64_t a, std::int64_t b) {
    return static_cast<std::int64_t>(binary_gcd(magnitude(a), magnitude(b)));
}

std::int64_t lcm(std::int64_t a, std::int64_t b) {
    if (a == 0 || b == 0) {
        return 0;
    }
    std::uint64_t u = magnitude(a);
    std::uint64_t v = magnitude(b);
    return static_cast<std::int64_t>(u / binary_gcd(u, v) * v);
}

void logistic(const double* x, double* y, std::int64_t n, DomainCount& count) {
    detail::batch<1>(kDomainLogistic, [](double a) { return logistic(a); }, {x}, y, n, count);
}

void logit(const double* p, double* y, std::int64_t n, DomainCount& count) {
    detail::batch<1>(kDomainLogit, [](double a) { return logit(a); }, {p}, y, n, count);
}

void softplus(const double* x, double* y, std::int64_t n, DomainCount& count) {
    detail::batch<1>(kDomainSoftplus, [](double a) { return softplus(a); }, {x}, y, n, count);
}

void log_add_exp(const double* x, const double* y, double* r, std::int64_t n, DomainCount& count) {
    detail::batch<2>(
        kDomainLogAddExp, [](double a, double b) { return log_add_exp(a, b); }, {x, y}, r, n,
        count);
}

void log_sub_exp(const double* x, const double* y, double* r, std::int64_t n, DomainCount& count) {
    detail::batch<2>(
        kDomainLogSubExp, [](double a, double b) { return log_sub_exp(a, b); }, {x, y}, r, n,
        count);
}

void x_log_y(const double* x, const double* y, double* r, std::int64_t n, DomainCount& count) {
    detail::batch<2>(
        kDomainXLogY, [](double a, double b) { return x_log_y(a, b); }, {x, y}, r, n, count);
}

void x_log1p_y(const double* x, const double* y, double* r, std::int64_t n, DomainCount& count) {
    detail::batch<2>(
        kDomainXLog1pY, [](double a, double b) { return x_log1p_y(a, b); }, {x, y}, r, n, count);
}

void gcd(const std::int64_t* a, const std::int64_t* b, std::int64_t* r, std::int64_t n) {
    for (std::int64_t i = 0; i < n; ++i) {
        r[i] = gcd(a[i], b[i]);
    }
}

void lcm(const std::int64_t* a, const std::int64_t* b, std::int64_t* r, std::int64_t n) {
    for (std::int64_t i = 0; i < n; ++i) {
        r[i] = lcm(a[i], b[i]);
    }
}

} // namespace pyst::special
