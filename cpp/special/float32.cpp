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

#include "special/approx.hpp"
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
    // Unsigned bit arithmetic, which wraps instead of overflowing for arguments outside the
    // range (whose results the callers discard).
    constexpr std::uint64_t kSqrtHalfBits = 0x3fe6a09e667f3bcd;
    auto bits = std::bit_cast<std::uint64_t>(u);
    std::int64_t k = static_cast<std::int64_t>(bits - kSqrtHalfBits) >> 52;
    double m = std::bit_cast<double>(bits - (static_cast<std::uint64_t>(k) << 52U));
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

/** e^-|x| for logistic and softplus, from kExpShortMin on. */
[[gnu::always_inline]] inline double exp_minus_abs(double x) {
    // A nan takes kExpShortMin too, so that exp_short never converts a nan to an integer; the
    // callers return the nan itself.
    double t = -std::fabs(x);
    return exp_short(t >= kExpShortMin ? t : kExpShortMin);
}

[[gnu::always_inline]] inline float logistic_float(float x) {
    auto xd = static_cast<double>(x);
    double e = exp_minus_abs(xd);
    double v = (xd >= 0 ? 1.0 : e) / (1.0 + e);
    return static_cast<float>(xd == xd ? v : xd);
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
    double v = (xd > 0 ? xd : 0.0) + l;
    return static_cast<float>(xd == xd ? v : xd);
}

constexpr double kHalfLogTwoPi = 0x1.d67f1c864beb5p-1;

/** The argument from which the float32 gamma kernels take Stirling's series. */
constexpr double kStirlingFrom = 4.0;

/**
 * Gamma(x) for 0 < x < 4 to about 1e-11 relative: Gamma(x) = p / (s (1 + q)) with t = x reduced
 * to [1, 2) exactly, 1 / Gamma(t) = 1 + q, q = a (1 - a) P(a) for a = t - 1 (both zeros factored
 * out, so that q keeps its relative accuracy next to them), p = t (t + 1) ... (x - 1) for x >= 2
 * (up to two factors, each exact) and s = x for x < 1. Near the zeros of log Gamma at 1 and 2 the
 * ratio stays within a few float64 roundings of its distance from 1.
 */
[[gnu::always_inline]] inline double gamma_below_four(double x) {
    double whole = std::floor(x);
    double t = x < 1.0 ? x + 1.0 : x - whole + 1.0;
    double a = t - 1.0;
    double q = a * (1.0 - a) * kRgamma1pm1Short.pieces[0](a);
    double p = (whole >= 2.0 ? t : 1.0) * (whole >= 3.0 ? t + 1.0 : 1.0);
    double s = x < 1.0 ? x : 1.0;
    return p / (s * (1.0 + q));
}

/** log Gamma(x) for x >= 4 by Stirling's series to 1 / x^7 (remainder below 4e-9 absolute), with
 * l = log x. */
[[gnu::always_inline]] inline double stirling(double x, double l) {
    double w = 1.0 / x;
    double w2 = w * w;
    double series =
        w * std::fma(w2, std::fma(w2, std::fma(w2, -1.0 / 1680.0, 1.0 / 1260.0), -1.0 / 360.0),
                     1.0 / 12.0);
    return std::fma(x - 0.5, l, -x) + (kHalfLogTwoPi + series);
}

/** True for the arguments that the float32 gamma kernels leave to the float64 ones: not
 * positive, infinite or nan. */
[[gnu::always_inline]] inline bool not_positive_finite(float x) {
    return !(x > 0.0F && x < std::numeric_limits<float>::infinity());
}

/** log Gamma(x) for positive finite x: the logarithm of gamma_below_four below 4, Stirling's
 * series from 4 on, one log_short for both. */
[[gnu::always_inline]] inline float log_gamma_float(float x) {
    auto xd = static_cast<double>(x);
    bool below = xd < kStirlingFrom;
    double u = below ? gamma_below_four(below ? xd : 1.5) : xd;
    double l = log_short(u);
    return static_cast<float>(below ? l : stirling(xd, l));
}

/** Gamma(x) for positive finite x: gamma_below_four below 4, the exponential of Stirling's series
 * from 4 on (from 36 on, where the float32 result overflows, that of 36). */
[[gnu::always_inline]] inline float gamma_float(float x) {
    auto xd = static_cast<double>(x);
    bool below = xd < kStirlingFrom;
    double small = gamma_below_four(below ? xd : 1.5);
    double xl = below ? kStirlingFrom : (xd < 36.0 ? xd : 36.0);
    double large = exp_short(stirling(xl, log_short(xl)));
    return static_cast<float>(below ? small : large);
}

} // namespace

void log_gamma(const float* x, float* y, std::int64_t n, DomainCount& count) {
    detail::batch_float<kDomainLogGamma>(
        log_gamma_float, not_positive_finite,
        [](float a) { return static_cast<float>(log_gamma(static_cast<double>(a))); }, x, y, n,
        count);
}

void gamma(const float* x, float* y, std::int64_t n, DomainCount& count) {
    detail::batch_float<kDomainGamma>(
        gamma_float, not_positive_finite,
        [](float a) { return static_cast<float>(gamma(static_cast<double>(a))); }, x, y, n, count);
}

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
