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
    if (x >= 0) {
        return 1.0 / (1.0 + std::exp(-x));
    }
    double e = std::exp(x);
    return e / (1.0 + e);
}

double logit(double p) {
    if (!(p >= 0.0 && p <= 1.0)) {
        return kNan;
    }
    if (p < 0.25) {
        return std::log(p) - std::log1p(-p);
    }
    if (p <= 0.75) {
        // 2p - 1 is exact here, so the quotient keeps its relative accuracy near p = 1/2.
        return std::log1p((2.0 * p - 1.0) / (1.0 - p));
    }
    return std::log(p / (1.0 - p));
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

double xlogy(double x, double y) {
    if (x == 0 && !std::isnan(y)) {
        return 0.0;
    }
    return x * std::log(y);
}

double xlog1py(double x, double y) {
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

} // namespace pyst::special
