// SPDX-License-Identifier: MIT
/**
 * @file
 * Kernels of their own for float32 values (docs/design/special.md section 1): evaluated in
 * float64 with approximations of about 32 bits, enough for a float32 result within its contract,
 * and without branches, table lookups or calls, so that their loops vectorize.
 */

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

#include "special/batch.hpp"
#include "special/kernels.hpp"
#include "special/special.hpp"

namespace pyst::special {

namespace {

constexpr double kInvLn2 = 0x1.71547652b82fep0;
/** log 2 in two parts: 33 bits, so that k times it is exact for |k| < 2^20, and the rest. */
constexpr double kLn2A = 0x1.62e42fefap-1;
constexpr double kLn2B = 0x1.cf79abc9e3b3ap-40;
constexpr double kLog2 = 0x1.62e42fefa39efp-1;

/** The smallest argument of exp_short: below it every kernel's float32 result is 0 or settled. */
constexpr double kExpShortMin = -120.0;

/**
 * e^t for kExpShortMin <= t <= 88, relative error below 3e-10: t = k log 2 + r with
 * |r| <= log 2 / 2, Taylor's series of e^r to r^8 (remainder below 2e-10) and 2^k from its exponent
 * bits.
 */
[[gnu::always_inline]] inline double exp_short(double t) {
    double k = std::nearbyint(t * kInvLn2);
    double r = std::fma(-k, kLn2B, std::fma(-k, kLn2A, t));
    double p = 1.0 / 40320.0;
    p = std::fma(p, r, 1.0 / 5040.0);
    p = std::fma(p, r, 1.0 / 720.0);
    p = std::fma(p, r, 1.0 / 120.0);
    p = std::fma(p, r, 1.0 / 24.0);
    p = std::fma(p, r, 1.0 / 6.0);
    p = std::fma(p, r, 0.5);
    p = std::fma(p, r, 1.0);
    p = std::fma(p, r, 1.0);
    return p * detail::pow2(static_cast<std::int64_t>(k));
}

/**
 * log u for a positive normal u, relative error below 1e-10 (absolute below 1e-16 near u = 1, so
 * that log u keeps its relative accuracy there): u = 2^k m with m in [sqrt(1/2), sqrt(2)) from the
 * bits of u, and log m = 2 atanh(s) with s = (m - 1) / (m + 1) (m - 1 exact), |s| <= 0.1716, by
 * its series to s^13 (remainder below 2e-12).
 */
[[gnu::always_inline]] inline double log_short(double u) {
    constexpr std::int64_t kSqrtHalfBits = 0x3fe6a09e667f3bcd;
    auto bits = std::bit_cast<std::int64_t>(u);
    std::int64_t k = (bits - kSqrtHalfBits) >> 52;
    double m = std::bit_cast<double>(bits - (k << 52));
    double s = (m - 1.0) / (m + 1.0);
    double s2 = s * s;
    double p = 2.0 / 13.0;
    p = std::fma(p, s2, 2.0 / 11.0);
    p = std::fma(p, s2, 2.0 / 9.0);
    p = std::fma(p, s2, 2.0 / 7.0);
    p = std::fma(p, s2, 2.0 / 5.0);
    p = std::fma(p, s2, 2.0 / 3.0);
    double log_m = std::fma(s * s2, p, 2.0 * s);
    return std::fma(static_cast<double>(k), kLog2, log_m);
}

/** log(1 + e) for 0 <= e <= 1: log_short of u = 1 + e, corrected by the rounding of u to first
 * order, so that it keeps its relative accuracy for small e. */
[[gnu::always_inline]] inline double log1p_short(double e) {
    double u = 1.0 + e;
    return log_short(u) + (e - (u - 1.0)) / u;
}

/** e^-|x| for logistic and softplus; a nan stays nan. */
[[gnu::always_inline]] inline double exp_minus_abs(double x) {
    double t = -std::fabs(x);
    return exp_short(t < kExpShortMin ? kExpShortMin : t);
}

[[gnu::always_inline]] inline float logistic_float(float x) {
    auto xd = static_cast<double>(x);
    double e = exp_minus_abs(xd);
    return static_cast<float>((xd >= 0 ? 1.0 : e) / (1.0 + e));
}

/** log(p / (1 - p)): 1 - p is exact for float32 p, and log_short keeps the relative accuracy of
 * the ratio's logarithm near p = 1/2. */
[[gnu::always_inline]] inline float logit_float(float p) {
    auto pd = static_cast<double>(p);
    double v = log_short(pd / (1.0 - pd));
    double edge = pd == 0.0 ? -kInf : (pd == 1.0 ? kInf : kNan);
    return static_cast<float>(pd > 0.0 && pd < 1.0 ? v : edge);
}

/** max(x, 0) + log(1 + e^-|x|). */
[[gnu::always_inline]] inline float softplus_float(float x) {
    auto xd = static_cast<double>(x);
    double l = log1p_short(exp_minus_abs(xd));
    return static_cast<float>((xd > 0 ? xd : 0.0) + l);
}

} // namespace

void logistic(const float* x, float* y, std::int64_t n, DomainCount& count) {
    detail::batch_float<kDomainLogistic>(logistic_float, x, y, n, count);
}

void logit(const float* p, float* y, std::int64_t n, DomainCount& count) {
    detail::batch_float<kDomainLogit>(logit_float, p, y, n, count);
}

void softplus(const float* x, float* y, std::int64_t n, DomainCount& count) {
    detail::batch_float<kDomainSoftplus>(softplus_float, x, y, n, count);
}

} // namespace pyst::special
