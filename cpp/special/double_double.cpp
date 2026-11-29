// SPDX-License-Identifier: MIT
/**
 * @file
 * exp and log in double-double arithmetic.
 */

#include "special/double_double.hpp"

#include <cstddef>
#include <cstdint>

#include "special/approx.hpp"

namespace pyst::special {

namespace {

constexpr double kInvLn2 = 0x1.71547652b82fep0;
/** log(2) / 2048 split for the reduction of exp_dd: 30 leading bits, then the next 23. */
constexpr double kLn2Hi = 0x1.62e42fe8p-12;
constexpr double kLn2Mid = (kLn2.hi - 0x1.62e42fe8p-1) * 0x1p-11;

} // namespace

DD exp_dd(DD a) {
    if (std::isnan(a.hi)) {
        return {a.hi, 0};
    }
    if (a.hi > 709.79) {
        return {std::numeric_limits<double>::infinity(), 0};
    }
    if (a.hi < -745.2) {
        return {0, 0};
    }
    // a = k ln2 / 2048 + r with |r| <= ln2 / 4096, k = 2048 m + 32 j1 + j0:
    // exp(a) = 2^m 2^(j1/64) 2^(j0/2048) exp(r). ln2 / 2048 is split into kLn2Hi (30 bits) and
    // kLn2Mid (23 bits), so that k times either is exact for |k| < 2^22, and the low part of
    // log 2; the rounding of k kLn2Lo is about 1e-30 of the result, the accuracy that the
    // double-double argument itself carries at |a| near 700.
    double kd = std::nearbyint(a.hi * kInvLn2 * 2048.0);
    double rh = a.hi - kd * kLn2Hi;
    DD r = two_sum(rh, -kd * kLn2Mid) + (a.lo - kd * (kLn2.lo * 0x1p-11));
    double t = r.hi;
    double l = r.lo;
    // expm1(t + l) = expm1(t) + l e^t, with |l| below 2e-20: t + t^2/2 + t^3/6 in double-double,
    // the terms from t^4/24 (below 4e-17) and the low part l e^t in float64; the neglected terms
    // are below 1e-35.
    DD t2 = two_prod(t, t);
    DD q = t2 * 0.5 + (t2 * t) / 6.0;
    double tail =
        t2.hi * t2.hi * (1.0 / 24.0 + t * (1.0 / 120.0 + t * (1.0 / 720.0 + t * (1.0 / 5040.0)))) +
        l * (1.0 + t + 0.5 * t2.hi);
    DD p = q + tail;
    p = DD{t, 0.0} + p;
    auto k = static_cast<std::int64_t>(kd);
    auto j = static_cast<std::size_t>(k & 2047);
    int m = static_cast<int>((k - static_cast<std::int64_t>(j)) / 2048);
    DD table = DD{kExp2CoarseHi[j >> 5U], kExp2CoarseLo[j >> 5U]} *
               DD{kExp2FineHi[j & 31U], kExp2FineLo[j & 31U]};
    DD e = table + table * p;
    double hi = std::ldexp(e.hi, m);
    if (!std::isfinite(hi) || std::fabs(hi) < 0x1p-1000) {
        return {hi, 0};
    }
    return {hi, std::ldexp(e.lo, m)};
}

DD expm1_dd(DD z) {
    // exp_dd(z) - 1 would keep only the float64 part of a small z, since 1 + z rounds its low
    // part away: Taylor's series below |z| = 1/1000, where 15 terms reach 1e-34.
    if (!(std::fabs(z.hi) < 1e-3)) {
        return exp_dd(z) - 1.0;
    }
    DD term = z;
    DD sum = z;
    for (double k = 2; k < 16; ++k) {
        term = term * z / k;
        sum = sum + term;
        if (std::fabs(term.hi) <= 1e-34 * std::fabs(sum.hi)) {
            break;
        }
    }
    return sum;
}

DD log_dd(double x) {
    if (!(x > 0) || std::isinf(x)) {
        return {std::log(x), 0};
    }
    // Scale out of the range where 1 / x is not a normal number.
    if (x < 0x1p-1000) {
        return log_dd(x * 0x1p200) - kLn2 * 200.0;
    }
    if (x > 0x1p1000) {
        return log_dd(x * 0x1p-200) + kLn2 * 200.0;
    }
    // One Newton step on exp: log x = h + log(x e^-h), and x e^-h - 1 is tiny.
    double h = std::log(x);
    DD e = exp_dd({-h, 0});
    double u = std::fma(x, e.hi, -1.0) + x * e.lo;
    return quick_two_sum(h, u - 0.5 * u * u);
}

DD log_dd(DD a) {
    return log_dd(a.hi) + a.lo / a.hi;
}

} // namespace pyst::special
