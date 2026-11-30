// SPDX-License-Identifier: MIT
/**
 * @file
 * Numerically stable helpers and integer functions (docs/design/special.md section 3).
 */

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <utility>

#include "special/batch.hpp"
#include "special/kernels.hpp"
#include "special/special.hpp"

namespace pyst::special {

namespace {

std::uint64_t magnitude(std::int64_t a) {
    auto u = static_cast<std::uint64_t>(a);
    return a < 0 ? 0 - u : u;
}

/** Operands up to this bit width take the binary steps in a loop of fixed length. */
constexpr int kFixedGcdWidth = 16;

/** The smaller operands whose gcd with every smaller value is read from kSmallGcd. */
constexpr std::uint64_t kSmallGcdLimit = 64;

/** gcd(u, v) for 0 < v < u <= kSmallGcdLimit (Euclid's algorithm at compile time). */
constexpr auto kSmallGcd = [] {
    std::array<std::array<std::uint8_t, kSmallGcdLimit>, kSmallGcdLimit + 1> table{};
    for (std::uint64_t u = 1; u <= kSmallGcdLimit; ++u) {
        for (std::uint64_t v = 1; v < u; ++v) {
            std::uint64_t a = u;
            std::uint64_t b = v;
            while (b != 0) {
                std::uint64_t r = a % b;
                a = b;
                b = r;
            }
            table[u][v] = static_cast<std::uint8_t>(a);
        }
    }
    return table;
}();

/** Bit widths apart from which the Euclidean step precedes the binary steps. */
constexpr int kEuclidGap = 4;

/**
 * gcd(u, v) by Stein's binary algorithm, whose steps shed about one bit of the larger value each:
 * where the operands are of similar size it needs no division. A small operand against a large
 * one (a scalar such as 12) would take dozens of steps, so where their widths are kEuclidGap or
 * more apart, or the smaller u is at most kSmallGcdLimit, one Euclidean step (v mod u) comes
 * first; then a small u reads the result from a table, and up to kFixedGcdWidth bits the at most
 * bit_width(u) remaining steps run that many times without a data-dependent exit (a step on
 * v = 0 leaves both unchanged), so that a fixed small operand costs no mispredicted branch.
 */
std::uint64_t binary_gcd(std::uint64_t u, std::uint64_t v) {
    if (u == 0) {
        return v;
    }
    if (v == 0) {
        return u;
    }
    if (u > v) {
        std::swap(u, v);
    }
    int width = std::bit_width(u);
    if (u <= kSmallGcdLimit || std::bit_width(v) - width >= kEuclidGap) {
        v %= u;
        if (v == 0) {
            return u;
        }
        if (u <= kSmallGcdLimit) {
            return kSmallGcd[u][v];
        }
        if (width <= kFixedGcdWidth) {
            int shift = std::countr_zero(u | v);
            u >>= std::countr_zero(u);
            for (int i = 0; i < width; ++i) {
                // countr_zero(0) = 64; the mask keeps the shift defined, and v = 0 stays 0.
                std::uint64_t t = v >> (static_cast<unsigned>(std::countr_zero(v)) & 63U);
                std::uint64_t lo = std::min(u, t);
                std::uint64_t hi = std::max(u, t);
                bool live = v != 0;
                u = live ? lo : u;
                v = live ? hi - lo : 0;
            }
            return u << shift;
        }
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

/** Pairs whose gcds kGcdLanes evaluates together. */
constexpr std::size_t kGcdLanes = 8;

/**
 * gcd of the magnitudes of kGcdLanes pairs at once by Euclid's algorithm: the hardware division of
 * this machine finishes early on small quotients, so a step costs a few cycles, and the steps of
 * the independent pairs overlap. A pair that has finished (b = 0) divides a by a | 1, a quotient
 * the divider finishes at once, and keeps b = 0, so the loop has no branch but its exit, which is
 * shared by the pairs.
 */
std::array<std::uint64_t, kGcdLanes> gcd_lanes(std::array<std::uint64_t, kGcdLanes> a,
                                               std::array<std::uint64_t, kGcdLanes> b) {
    auto any = [&] {
        std::uint64_t live = 0;
        for (std::uint64_t v : b) {
            live |= v;
        }
        return live != 0;
    };
    while (any()) {
        for (std::size_t k = 0; k < kGcdLanes; ++k) {
            std::uint64_t d = b[k] != 0 ? b[k] : (a[k] | 1U);
            std::uint64_t t = b[k] != 0 ? a[k] % d : 0;
            a[k] = b[k] != 0 ? b[k] : a[k];
            b[k] = t;
        }
    }
    return a;
}

/** The gcds of kGcdLanes pairs: gcd_lanes, or binary_gcd per pair where an operand is at most
 * kSmallGcdLimit (a scalar such as 12, or 0), which it reads from its table after one division. */
std::array<std::uint64_t, kGcdLanes> gcd_group(const std::array<std::uint64_t, kGcdLanes>& a,
                                               const std::array<std::uint64_t, kGcdLanes>& b) {
    bool small = false;
    for (std::size_t k = 0; k < kGcdLanes; ++k) {
        small |= std::min(a[k], b[k]) <= kSmallGcdLimit;
    }
    if (!small) {
        return gcd_lanes(a, b);
    }
    std::array<std::uint64_t, kGcdLanes> g{};
    for (std::size_t k = 0; k < kGcdLanes; ++k) {
        std::uint64_t u = std::min(a[k], b[k]);
        std::uint64_t v = std::max(a[k], b[k]);
        if (u == 0 || u > kSmallGcdLimit) {
            g[k] = binary_gcd(u, v);
            continue;
        }
        // binary_gcd's path for a small u, inline: one division and the table.
        std::uint64_t r = v % u;
        g[k] = r == 0 ? u : kSmallGcd[u][r];
    }
    return g;
}

} // namespace

namespace {

/** |x| up to which logistic_fast holds (exp_inline's range). */
constexpr double kLogisticFast = 708.0;

/**
 * 1 / (1 + e) for x >= 0 and e / (1 + e) below, e = exp(-|x|), with one exponential and no
 * branch, for |x| <= kLogisticFast: exp_inline inlines into the loop, which a library call would
 * not.
 */
[[gnu::always_inline]] inline double logistic_fast(double x) {
    double e = detail::exp_inline(std::fmax(-std::fabs(x), -kLogisticFast));
    return (x >= 0 ? 1.0 : e) / (1.0 + e);
}

/** The same form with the library's exponential, for |x| > kLogisticFast and nan; out of line, to
 * keep the loop short. */
[[gnu::noinline]] double logistic_rest(double x) {
    double e = std::exp(-std::fabs(x));
    return (x >= 0 ? 1.0 : e) / (1.0 + e);
}

} // namespace

double logistic(double x) {
    return std::fabs(x) <= kLogisticFast ? logistic_fast(x) : logistic_rest(x);
}

namespace {

/** logistic, inlined into its loop. */
[[gnu::always_inline]] inline double logistic_value(double x) {
    return std::fabs(x) <= kLogisticFast ? logistic_fast(x) : logistic_rest(x);
}

} // namespace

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
    detail::batch<1>(kDomainLogistic, [](double a) { return logistic_value(a); }, {x}, y, n, count);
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
    std::int64_t i = 0;
    constexpr auto kLanes = static_cast<std::int64_t>(kGcdLanes);
    for (; i + kLanes <= n; i += kLanes) {
        std::array<std::uint64_t, kGcdLanes> u{};
        std::array<std::uint64_t, kGcdLanes> v{};
        for (std::size_t k = 0; k < kGcdLanes; ++k) {
            u[k] = magnitude(a[i + static_cast<std::int64_t>(k)]);
            v[k] = magnitude(b[i + static_cast<std::int64_t>(k)]);
        }
        std::array<std::uint64_t, kGcdLanes> g = gcd_group(u, v);
        for (std::size_t k = 0; k < kGcdLanes; ++k) {
            r[i + static_cast<std::int64_t>(k)] = static_cast<std::int64_t>(g[k]);
        }
    }
    for (; i < n; ++i) {
        r[i] = gcd(a[i], b[i]);
    }
}

void lcm(const std::int64_t* a, const std::int64_t* b, std::int64_t* r, std::int64_t n) {
    std::int64_t i = 0;
    constexpr auto kLanes = static_cast<std::int64_t>(kGcdLanes);
    for (; i + kLanes <= n; i += kLanes) {
        std::array<std::uint64_t, kGcdLanes> u{};
        std::array<std::uint64_t, kGcdLanes> v{};
        for (std::size_t k = 0; k < kGcdLanes; ++k) {
            u[k] = magnitude(a[i + static_cast<std::int64_t>(k)]);
            v[k] = magnitude(b[i + static_cast<std::int64_t>(k)]);
        }
        std::array<std::uint64_t, kGcdLanes> g = gcd_group(u, v);
        for (std::size_t k = 0; k < kGcdLanes; ++k) {
            // lcm is 0 when either operand is 0 (the gcd is then the other one, or 0).
            bool zero = u[k] == 0 || v[k] == 0;
            r[i + static_cast<std::int64_t>(k)] =
                zero ? 0 : static_cast<std::int64_t>(u[k] / g[k] * v[k]);
        }
    }
    for (; i < n; ++i) {
        r[i] = lcm(a[i], b[i]);
    }
}

} // namespace pyst::special
