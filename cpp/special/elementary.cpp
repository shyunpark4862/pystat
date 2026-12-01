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

#include <arm_neon.h>

#include "special/batch.hpp"
#include "special/kernels.hpp"
#include "special/kernels_neon.hpp"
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

namespace {

/** The cases of log_add_exp outside log_add_exp_fast: infinite or nan arguments, and arguments
 * more than 708 apart. Out of line, to keep the loop short. */
[[gnu::noinline]] double log_add_exp_rest(double x, double y) {
    if (std::isnan(x) || std::isnan(y)) {
        return kNan;
    }
    if (x == y) {
        return x + std::numbers::ln2;
    }
    double m = std::fmax(x, y);
    return m + std::log1p(std::exp(-std::fabs(x - y)));
}

/**
 * max(x, y) + log1p(exp(-|x - y|)) for finite arguments at most 708 apart, inline and without a
 * branch: the exponential from exp_inline, log1p from log1p_ext, and the sum with the maximum
 * formed exactly and rounded once.
 */
[[gnu::always_inline]] inline double log_add_exp_fast(double x, double y) {
    double m = std::fmax(x, y);
    double e = detail::exp_inline(-std::fabs(x - y));
    DD l = detail::log1p_ext(e);
    DD r = two_sum(m, l.hi);
    return r.hi + (r.lo + l.lo);
}

[[gnu::always_inline]] inline double log_add_exp_value(double x, double y) {
    bool fast = std::fabs(x) < kInf && std::fabs(y) < kInf && std::fabs(x - y) <= 708.0;
    return fast ? log_add_exp_fast(x, y) : log_add_exp_rest(x, y);
}

/** The range of d = y - x that log_sub_exp_fast covers: e^d and 1 - e^d stay normal numbers.
 * Arguments outside it (equal, ordered the wrong way, infinite, nan or far apart) are rare. */
constexpr double kLogSubExpLowest = -708.0;
constexpr double kLogSubExpHighest = -0x1p-1000;

/** The cases of log_sub_exp outside log_sub_exp_fast, with the library's functions. Out of
 * line. */
[[gnu::noinline]] double log_sub_exp_rest(double x, double y) {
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

/**
 * x + log(1 - e^d) for d = y - x in [kLogSubExpLowest, kLogSubExpHighest], inline and without a
 * branch. e^d = 2^n (T + c) with the reduction and series of exp_parts: T = 2^(j/64) rounded and
 * c = T q + T_lo (1 + q), q = expm1 of the reduced argument (|q| < 0.0055). w = 1 - e^d is
 * (1 - 2^n T) - 2^n c with the first difference split exactly, as a double-double: where w is
 * not small its error is that of 2^n c, about 2^-60 of w, and where it is small (|d| below
 * 0.017) its relative error is about 2^-53 against |log w| > 4. log w is log1p_sum of w, or for
 * e^d < 2^-9 the series of log1p(u) of u = w - 1 = -e^d (exact as a double-double), so that it
 * keeps its relative accuracy as w approaches 1; the sum with x is rounded once.
 */
[[gnu::always_inline]] inline double log_sub_exp_fast(double x, double y) {
    double d = y - x;
    double kd = std::nearbyint(d * detail::kInvLn2x64);
    double r = std::fma(-kd, detail::kLn2Over64A, d);
    r = std::fma(-kd, detail::kLn2Over64B, r);
    r = std::fma(-kd, detail::kLn2Over64C, r);
    double poly = std::fma(
        r, std::fma(r, std::fma(r, std::fma(r, 1.0 / 720.0, 1.0 / 120.0), 1.0 / 24.0), 1.0 / 6.0),
        0.5);
    double q = std::fma(r * r, poly, r);
    auto k = static_cast<std::int64_t>(kd);
    auto j = static_cast<std::size_t>(k & 63);
    double scale = detail::pow2(k >> 6);
    double table = kExp2CoarseHi[j];
    double s = table * scale;
    double c = std::fma(table, q, kExp2CoarseLo[j] * (1.0 + q)) * scale;
    double a = 1.0 - s;
    double t = ((1.0 - a) - s) - c;
    DD w = quick_two_sum(a, t);
    DD u = quick_two_sum(w.hi - 1.0, w.lo);
    bool series = std::fabs(u.hi) < detail::kLog1pSeries;
    DD l = detail::log1p_sum(w.hi, u.hi, series ? u.lo : w.lo / w.hi, series);
    DD sum = two_sum(x, l.hi);
    return sum.hi + (sum.lo + l.lo);
}

[[gnu::always_inline]] inline double log_sub_exp_value(double x, double y) {
    double d = y - x;
    bool fast = d >= kLogSubExpLowest && d <= kLogSubExpHighest;
    return fast ? log_sub_exp_fast(x, y) : log_sub_exp_rest(x, y);
}

/** x log y (or x log1p y) for y outside the range of the inline logarithm, or x infinite or nan,
 * with the library's logarithm. Out of line. */
[[gnu::noinline]] double x_log_y_rest(double x, double y) {
    if (x == 0 && !std::isnan(y)) {
        return 0.0;
    }
    return x * std::log(y);
}

[[gnu::noinline]] double x_log1p_y_rest(double x, double y) {
    if (x == 0 && !std::isnan(y)) {
        return 0.0;
    }
    return x * std::log1p(y);
}

/**
 * x log y for finite x and normal positive finite y: log_ext's double-double times x with one
 * rounding; 0 for x = 0.
 */
[[gnu::always_inline]] inline double x_log_y_value(double x, double y) {
    if (!(std::fabs(x) < kInf && y >= 0x1p-1022 && y < kInf)) [[unlikely]] {
        return x_log_y_rest(x, y);
    }
    DD l = detail::log_ext(y);
    double r = std::fma(x, l.hi, x * l.lo);
    return x == 0 ? 0.0 : r;
}

/** x log1p y for finite x and -1 < y < 2^1023, from log1p_ext likewise. */
[[gnu::always_inline]] inline double x_log1p_y_value(double x, double y) {
    if (!(std::fabs(x) < kInf && y > -1.0 && y < 0x1p1023)) [[unlikely]] {
        return x_log1p_y_rest(x, y);
    }
    DD l = detail::log1p_ext(y);
    double r = std::fma(x, l.hi, x * l.lo);
    return x == 0 ? 0.0 : r;
}

} // namespace

double log_add_exp(double x, double y) {
    return log_add_exp_value(x, y);
}

double log_sub_exp(double x, double y) {
    return log_sub_exp_value(x, y);
}

double x_log_y(double x, double y) {
    return x_log_y_value(x, y);
}

double x_log1p_y(double x, double y) {
    return x_log1p_y_value(x, y);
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

namespace {

/** exp_inline in both lanes, in the same operations. */
inline float64x2_t exp_inline_pair(float64x2_t t) {
    float64x2_t kd = vrndnq_f64(vmulq_n_f64(t, detail::kInvLn2x64));
    float64x2_t r = vfmsq_f64(t, kd, vdupq_n_f64(detail::kLn2Over64A));
    r = vfmsq_f64(r, kd, vdupq_n_f64(detail::kLn2Over64B));
    r = vfmsq_f64(r, kd, vdupq_n_f64(detail::kLn2Over64C));
    float64x2_t poly = vfmaq_f64(vdupq_n_f64(1.0 / 120.0), r, vdupq_n_f64(1.0 / 720.0));
    poly = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), r, poly);
    poly = vfmaq_f64(vdupq_n_f64(1.0 / 6.0), r, poly);
    poly = vfmaq_f64(vdupq_n_f64(0.5), r, poly);
    float64x2_t q = vfmaq_f64(r, vmulq_f64(r, r), poly);
    int64x2_t k = vcvtq_s64_f64(kd);
    int64x2_t j = vandq_s64(k, vdupq_n_s64(63));
    auto j0 = static_cast<std::size_t>(vgetq_lane_s64(j, 0));
    auto j1 = static_cast<std::size_t>(vgetq_lane_s64(j, 1));
    float64x2_t table = {kExp2CoarseHi[j0], kExp2CoarseHi[j1]};
    float64x2_t table_lo = {kExp2CoarseLo[j0], kExp2CoarseLo[j1]};
    float64x2_t m = vaddq_f64(table, vfmaq_f64(table_lo, table, q));
    int64x2_t n = vshrq_n_s64(k, 6);
    float64x2_t scale = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(n, vdupq_n_s64(1023)), 52));
    return vmulq_f64(m, scale);
}

/** log_sub_exp_fast in both lanes, in the same operations. */
inline float64x2_t log_sub_exp_pair(float64x2_t x, float64x2_t y) {
    float64x2_t d = vsubq_f64(y, x);
    float64x2_t kd = vrndnq_f64(vmulq_n_f64(d, detail::kInvLn2x64));
    float64x2_t r = vfmsq_f64(d, kd, vdupq_n_f64(detail::kLn2Over64A));
    r = vfmsq_f64(r, kd, vdupq_n_f64(detail::kLn2Over64B));
    r = vfmsq_f64(r, kd, vdupq_n_f64(detail::kLn2Over64C));
    float64x2_t poly = vfmaq_f64(vdupq_n_f64(1.0 / 120.0), r, vdupq_n_f64(1.0 / 720.0));
    poly = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), r, poly);
    poly = vfmaq_f64(vdupq_n_f64(1.0 / 6.0), r, poly);
    poly = vfmaq_f64(vdupq_n_f64(0.5), r, poly);
    float64x2_t q = vfmaq_f64(r, vmulq_f64(r, r), poly);
    int64x2_t k = vcvtq_s64_f64(kd);
    int64x2_t j = vandq_s64(k, vdupq_n_s64(63));
    auto j0 = static_cast<std::size_t>(vgetq_lane_s64(j, 0));
    auto j1 = static_cast<std::size_t>(vgetq_lane_s64(j, 1));
    float64x2_t table = {kExp2CoarseHi[j0], kExp2CoarseHi[j1]};
    float64x2_t table_lo = {kExp2CoarseLo[j0], kExp2CoarseLo[j1]};
    int64x2_t n = vshrq_n_s64(k, 6);
    float64x2_t scale = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(n, vdupq_n_s64(1023)), 52));
    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t s = vmulq_f64(table, scale);
    float64x2_t c = vmulq_f64(vfmaq_f64(vmulq_f64(table_lo, vaddq_f64(one, q)), table, q), scale);
    float64x2_t a = vsubq_f64(one, s);
    float64x2_t t = vsubq_f64(vsubq_f64(vsubq_f64(one, a), s), c);
    DDPair w = quick_two_sum_pair(a, t);
    DDPair u = quick_two_sum_pair(vsubq_f64(w.hi, one), w.lo);
    uint64x2_t series = vcltq_f64(vabsq_f64(u.hi), vdupq_n_f64(detail::kLog1pSeries));
    DDPair l =
        detail::log1p_sum_pair(w.hi, u.hi, vbslq_f64(series, u.lo, vdivq_f64(w.lo, w.hi)), series);
    DDPair sum = two_sum_pair(x, l.hi);
    return vaddq_f64(sum.hi, vaddq_f64(sum.lo, l.lo));
}

/**
 * The batched loop of a two-argument kernel with a form for two elements at once: where
 * `fast(a, b)` holds in both lanes, `pair(a, b)` gives both results (with the bits of `value`),
 * otherwise `value` evaluates each element. The domain count is fused in.
 */
template <std::size_t P, class Domain, class Fast, class Pair, class Value>
inline void batch_pairs(const Domain& domain, Fast fast, Pair pair, Value value, const double* x,
                        const double* y, double* r, std::int64_t n, DomainCount& count) {
    std::int64_t outside = 0;
    std::int64_t i = 0;
    // P pairs per step, so that their dependency chains overlap.
    constexpr auto kStep = static_cast<std::int64_t>(2 * P);
    for (; i + kStep <= n; i += kStep) {
        std::array<float64x2_t, P> a;
        std::array<float64x2_t, P> b;
        uint64x2_t ok = vdupq_n_u64(~std::uint64_t{0});
        for (std::size_t h = 0; h < P; ++h) {
            a[h] = vld1q_f64(x + i + 2 * static_cast<std::int64_t>(h));
            b[h] = vld1q_f64(y + i + 2 * static_cast<std::int64_t>(h));
            ok = vandq_u64(ok, fast(a[h], b[h]));
        }
        std::array<float64x2_t, P> v;
        if ((vgetq_lane_u64(ok, 0) & vgetq_lane_u64(ok, 1)) != 0) [[likely]] {
            for (std::size_t h = 0; h < P; ++h) {
                v[h] = pair(a[h], b[h]);
            }
        } else {
            for (std::size_t h = 0; h < P; ++h) {
                v[h] = float64x2_t{value(vgetq_lane_f64(a[h], 0), vgetq_lane_f64(b[h], 0)),
                                   value(vgetq_lane_f64(a[h], 1), vgetq_lane_f64(b[h], 1))};
            }
        }
        for (std::size_t h = 0; h < P; ++h) {
            std::array<double, 2> lo{vgetq_lane_f64(a[h], 0), vgetq_lane_f64(b[h], 0)};
            std::array<double, 2> hi{vgetq_lane_f64(a[h], 1), vgetq_lane_f64(b[h], 1)};
            outside += counts_outside(domain, lo, vgetq_lane_f64(v[h], 0)) ? 1 : 0;
            outside += counts_outside(domain, hi, vgetq_lane_f64(v[h], 1)) ? 1 : 0;
            vst1q_f64(r + i + 2 * static_cast<std::int64_t>(h), v[h]);
        }
    }
    for (; i < n; ++i) {
        std::array<double, 2> args{x[i], y[i]};
        double v = value(args[0], args[1]);
        r[i] = v;
        outside += counts_outside(domain, args, v) ? 1 : 0;
    }
    count.outside += outside;
}

inline uint64x2_t finite_lanes(float64x2_t a) {
    return vcltq_f64(vabsq_f64(a), vdupq_n_f64(kInf));
}

} // namespace

void log_add_exp(const double* x, const double* y, double* r, std::int64_t n, DomainCount& count) {
    batch_pairs<2>(
        kDomainLogAddExp,
        [](float64x2_t a, float64x2_t b) {
            return vandq_u64(vandq_u64(finite_lanes(a), finite_lanes(b)),
                             vcleq_f64(vabdq_f64(a, b), vdupq_n_f64(708.0)));
        },
        [](float64x2_t a, float64x2_t b) {
            float64x2_t m = vmaxnmq_f64(a, b);
            float64x2_t e = exp_inline_pair(vnegq_f64(vabdq_f64(a, b)));
            DDPair l = detail::log1p_ext_pair(e);
            DDPair s = two_sum_pair(m, l.hi);
            return vaddq_f64(s.hi, vaddq_f64(s.lo, l.lo));
        },
        [](double a, double b) { return log_add_exp_value(a, b); }, x, y, r, n, count);
}

void log_sub_exp(const double* x, const double* y, double* r, std::int64_t n, DomainCount& count) {
    batch_pairs<1>(
        kDomainLogSubExp,
        [](float64x2_t a, float64x2_t b) {
            float64x2_t d = vsubq_f64(b, a);
            return vandq_u64(vcgeq_f64(d, vdupq_n_f64(kLogSubExpLowest)),
                             vcleq_f64(d, vdupq_n_f64(kLogSubExpHighest)));
        },
        log_sub_exp_pair, [](double a, double b) { return log_sub_exp_value(a, b); }, x, y, r, n,
        count);
}

void x_log_y(const double* x, const double* y, double* r, std::int64_t n, DomainCount& count) {
    batch_pairs<1>(
        kDomainXLogY,
        [](float64x2_t a, float64x2_t b) {
            return vandq_u64(finite_lanes(a), vandq_u64(vcgeq_f64(b, vdupq_n_f64(0x1p-1022)),
                                                        vcltq_f64(b, vdupq_n_f64(kInf))));
        },
        [](float64x2_t a, float64x2_t b) {
            DDPair l = detail::log_ext_pair(b);
            float64x2_t v = vfmaq_f64(vmulq_f64(a, l.lo), a, l.hi);
            return vbslq_f64(vceqzq_f64(a), vdupq_n_f64(0.0), v);
        },
        [](double a, double b) { return x_log_y_value(a, b); }, x, y, r, n, count);
}

void x_log1p_y(const double* x, const double* y, double* r, std::int64_t n, DomainCount& count) {
    batch_pairs<1>(
        kDomainXLog1pY,
        [](float64x2_t a, float64x2_t b) {
            return vandq_u64(finite_lanes(a), vandq_u64(vcgtq_f64(b, vdupq_n_f64(-1.0)),
                                                        vcltq_f64(b, vdupq_n_f64(0x1p1023))));
        },
        [](float64x2_t a, float64x2_t b) {
            DDPair l = detail::log1p_ext_pair(b);
            float64x2_t v = vfmaq_f64(vmulq_f64(a, l.lo), a, l.hi);
            return vbslq_f64(vceqzq_f64(a), vdupq_n_f64(0.0), v);
        },
        [](double a, double b) { return x_log1p_y_value(a, b); }, x, y, r, n, count);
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
