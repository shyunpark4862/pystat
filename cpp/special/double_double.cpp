// SPDX-License-Identifier: MIT
/**
 * @file
 * exp and log in double-double arithmetic.
 */

#include "special/double_double.hpp"

namespace pyst::special {

namespace {

constexpr double kInvLn2 = 0x1.71547652b82fep0;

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
    // a = k ln2 + r with |r| <= ln2 / 2; exp(r) = (1 + p)^(2^10) with p = expm1(r / 2^10).
    double k = std::nearbyint(a.hi * kInvLn2);
    DD r = a - (two_prod(k, kLn2.hi) + k * kLn2.lo);
    DD s{std::ldexp(r.hi, -10), std::ldexp(r.lo, -10)};
    // expm1(s) = s (1 + s/2 (1 + s/3 (1 + ... (1 + s/9)))), |s| < 3.4e-4: error below 1e-37.
    DD q{1.0, 0.0};
    for (int n = 9; n >= 2; --n) {
        q = (q * s) / static_cast<double>(n) + 1.0;
    }
    DD p = q * s;
    for (int i = 0; i < 10; ++i) {
        // (1 + p)^2 - 1 = 2p + p^2 keeps the small part exact.
        p = DD{2 * p.hi, 2 * p.lo} + p * p;
    }
    DD e = p + 1.0;
    int ik = static_cast<int>(k);
    double hi = std::ldexp(e.hi, ik);
    if (!std::isfinite(hi) || std::fabs(hi) < 0x1p-1000) {
        return {hi, 0};
    }
    return {hi, std::ldexp(e.lo, ik)};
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
