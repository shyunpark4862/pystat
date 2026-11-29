// SPDX-License-Identifier: MIT
/**
 * @file
 * Owen's T function (docs/design/special.md section 10).
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include <arm_neon.h>

#include "special/approx.hpp"
#include "special/batch.hpp"
#include "special/double_double.hpp"
#include "special/kernels.hpp"
#include "special/special.hpp"

namespace pyst::special {

namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kTwoOverSqrtPi = 0x1.20dd750429b6dp0;
constexpr double kInvTwoPi = 0x1.45f306dc9c883p-3;
constexpr DD kInvTwoPiDd{0x1.45f306dc9c883p-3, -0x1.6b01ec5417056p-57};
// The integrand is cut where h x reaches kCut: the neglected tail is below e^(-kCut^2 / 2) / kCut
// of the integral over (0, infinity), 8e-18 relative.
constexpr double kCut = 8.6;

/** A Gauss-Legendre rule by its positive nodes on (-1, 1) and their weights. */
struct Rule {
    const double* nodes;
    const double* weights;
    int half;
};

template <std::size_t N>
constexpr Rule rule(const std::array<double, N>& nodes, const std::array<double, N>& weights) {
    return {nodes.data(), weights.data(), static_cast<int>(N)};
}

constexpr std::array<Rule, 9> kRules{
    rule(kOwensGl8Nodes, kOwensGl8Weights),   rule(kOwensGl10Nodes, kOwensGl10Weights),
    rule(kOwensGl12Nodes, kOwensGl12Weights), rule(kOwensGl14Nodes, kOwensGl14Weights),
    rule(kOwensGl16Nodes, kOwensGl16Weights), rule(kOwensGl18Nodes, kOwensGl18Weights),
    rule(kOwensGl20Nodes, kOwensGl20Weights), rule(kOwensGl22Nodes, kOwensGl22Weights),
    rule(kOwensGl24Nodes, kOwensGl24Weights),
};

// The rule (index into kRules: 8 + 2 i points) for the integrand exp(-h^2 x^2 / 2) / (1 + x^2) on
// [0, u], by u in quarters and h u in halves up to kCut: the smallest rule within 4e-18 relative at
// the upper corner of each cell, measured against 40-digit quadrature (the need grows with both).
constexpr std::array<std::array<std::uint8_t, 18>, 4> kRuleTable{{
    {0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 7, 8, 8, 8},
    {1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 7, 8, 8, 8},
    {2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 7, 8, 8, 8},
    {3, 3, 3, 4, 4, 4, 4, 4, 5, 5, 6, 6, 7, 7, 7, 8, 8, 8},
}};

/** exp(t) for -40 <= t <= 0 in both lanes, within about one ULP: t = k log 2 / 64 + r, 2^(k/64)
 * from the table of exp_dd and e^r by Taylor's series to r^5 (|r| <= log 2 / 128, remainder below
 * 4e-17). */
inline float64x2_t exp_lanes(float64x2_t t) {
    constexpr double kInvLn2x64 = 0x1.71547652b82fep0 * 64.0;
    constexpr double kLn2a = 0x1.62e42fefap-7;
    constexpr double kLn2b = (kLn2.hi - 0x1.62e42fefap-1) * 0x1p-6;
    float64x2_t kd = vrndnq_f64(vmulq_n_f64(t, kInvLn2x64));
    float64x2_t r = vfmsq_f64(t, kd, vdupq_n_f64(kLn2a));
    r = vfmsq_f64(r, kd, vdupq_n_f64(kLn2b));
    float64x2_t poly = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), r, vdupq_n_f64(1.0 / 120.0));
    poly = vfmaq_f64(vdupq_n_f64(1.0 / 6.0), r, poly);
    poly = vfmaq_f64(vdupq_n_f64(0.5), r, poly);
    float64x2_t q = vfmaq_f64(r, vmulq_f64(r, r), poly);
    int64x2_t k = vcvtq_s64_f64(kd);
    int64x2_t j = vandq_s64(k, vdupq_n_s64(63));
    int64x2_t n = vshrq_n_s64(k, 6);
    float64x2_t table = {kExp2CoarseHi[static_cast<std::size_t>(vgetq_lane_s64(j, 0))],
                         kExp2CoarseHi[static_cast<std::size_t>(vgetq_lane_s64(j, 1))]};
    float64x2_t scale = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(n, vdupq_n_s64(1023)), 52));
    return vmulq_f64(vfmaq_f64(table, table, q), scale);
}

/** erfcx(y) for y >= 0.5: below 12 the piecewise polynomial of erfcx with the piece counted
 * without branches, so that the two tails of owens_t meet no unpredictable exits. */
double erfcx_upper(double y) {
    if (!(y < 12.0)) {
        return erfcx(y);
    }
    std::size_t k = 0;
    for (std::size_t i = 1; i + 1 < kErfcx.breaks.size(); ++i) {
        k += y >= kErfcx.breaks[i] ? 1 : 0;
    }
    return kErfcx.pieces[k](y);
}

/**
 * The upper normal tail Q(x) = erfc(x / sqrt 2) / 2 of x = hi + lo >= 0, with y = x / sqrt 2 formed
 * in double-double and its low part applied to first order (the relative sensitivity of Q grows
 * like x^2): erfc(y) = exp(-y.hi^2) (erfcx(y.hi) - 2 y.lo / sqrt pi), with y.hi^2 exact.
 */
double normal_q(DD x) {
    DD y = x * kInvSqrt2;
    if (y.hi > 0.5) {
        DD p = two_prod(y.hi, y.hi);
        // exp(-y^2) is zero in float64 beyond this; it also keeps the low part of y^2 finite.
        if (!(p.hi < 746.0)) {
            return 0.0;
        }
        double e = std::exp(-p.hi);
        e = std::fma(-e, p.lo, e);
        return 0.5 * e * std::fma(-kTwoOverSqrtPi, y.lo, erfcx_upper(y.hi));
    }
    // exp(-y^2) to about 1e-3 suffices for the first-order term.
    double y2 = y.hi * y.hi;
    return 0.5 * std::fma(-kTwoOverSqrtPi * y.lo, std::fma(0.5 * y2, y2, 1.0 - y2), erfc(y.hi));
}

/**
 * T(h, a) for h > 0 and 0 < a <= 1, with h = hi + lo:
 * exp(-h^2 / 2) / (2 pi) * integral_0^a exp(-h^2 x^2 / 2) / (1 + x^2) dx. The integrand is
 * positive, so one Gauss-Legendre rule over [0, min(a, kCut / h)] keeps relative accuracy; its
 * size comes from kRuleTable. The terms are summed in float64; the prefactor is the 70-bit
 * exponential of -h^2 / 2, formed exactly as a double-double.
 */
double owens_t_small_a(DD h, double a) {
    double hh = h.hi;
    // The prefactor exp(-h^2 / 2) / (2 pi) is zero in float64 beyond this; it also keeps h^2
    // finite.
    if (!(0.5 * hh * hh < 746.0)) {
        return 0.0;
    }
    double upper = std::fmin(a, kCut / hh);
    double width = hh * upper;
    // A width that underflows to zero takes the first column, like every width up to 0.5.
    auto column = static_cast<std::size_t>(std::clamp(std::ceil(2.0 * width) - 1.0, 0.0, 17.0));
    auto row = static_cast<std::size_t>(std::fmax(std::ceil(4.0 * upper) - 1.0, 0.0));
    const Rule& r = kRules[kRuleTable[row][width > 0.5 ? column : 0]];
    double half = 0.5 * upper;
    float64x2_t q = vdupq_n_f64(-0.5 * hh * hh);
    float64x2_t sign = {1.0, -1.0};
    float64x2_t sum0 = vdupq_n_f64(0.0);
    float64x2_t sum1 = vdupq_n_f64(0.0);
    for (int k = 0; k < r.half; ++k) {
        // The pair of nodes half (1 +- s).
        auto kk = static_cast<std::size_t>(k);
        float64x2_t x = vfmaq_n_f64(vdupq_n_f64(half), sign, half * r.nodes[kk]);
        float64x2_t x2 = vmulq_f64(x, x);
        float64x2_t f = vdivq_f64(exp_lanes(vmulq_f64(q, x2)), vaddq_f64(vdupq_n_f64(1.0), x2));
        if ((k & 1) == 0) {
            sum0 = vfmaq_n_f64(sum0, f, r.weights[kk]);
        } else {
            sum1 = vfmaq_n_f64(sum1, f, r.weights[kk]);
        }
    }
    float64x2_t sum = vaddq_f64(sum0, sum1);
    double integral = (vgetq_lane_f64(sum, 0) + vgetq_lane_f64(sum, 1)) * half;
    // exp(-(hi + lo)^2 / 2) / (2 pi) to about 70 bits, with (hi + lo)^2 = p + 2 hi lo.
    DD p = two_prod(hh, hh);
    DD e = detail::exp_ext_dd({-0.5 * p.hi, -std::fma(0.5, p.lo, hh * h.lo)}) * kInvTwoPiDd;
    return std::fma(e.hi, integral, e.lo * integral);
}

} // namespace

double owens_t(double h, double a) {
    if (std::isnan(h) || std::isnan(a)) {
        return kNan;
    }
    double sign = std::signbit(a) ? -1.0 : 1.0;
    h = std::fabs(h);
    a = std::fabs(a);
    if (a == 0 || h == kInf) {
        return sign * 0.0;
    }
    if (a == kInf) {
        return sign * (h == 0 ? 0.25 : 0.5 * normal_q({h, 0.0}));
    }
    if (h == 0) {
        return sign * std::atan(a) * kInvTwoPi;
    }
    if (a <= 1) {
        return sign * owens_t_small_a({h, 0.0}, a);
    }
    // T(h, a) = (Q(h) + Q(a h)) / 2 - Q(h) Q(a h) - T(a h, 1 / a) for a > 1, h >= 0.
    DD ah = two_prod(a, h);
    double qh = normal_q({h, 0.0});
    // Q(a h) and T(a h, 1 / a) <= Q(a h) / 2 change the result by at most about
    // 2 Q(a h) / Q(h) <= e^(-(a h)^2 / 2) / Q(h) relative; below 2^-60 the result is Q(h) / 2
    // (Q(h) >= 2^ilogb(Q(h)) bounds the logarithm). This also covers a h beyond the float64 range.
    double bound = 2.0 * kLn2.hi * (60.0 - static_cast<double>(std::ilogb(qh)));
    if (!(ah.hi * ah.hi <= bound)) {
        return sign * 0.5 * qh;
    }
    double qah = normal_q(ah);
    return sign * (0.5 * (qh + qah) - qh * qah - owens_t_small_a(ah, 1.0 / a));
}

void owens_t(const double* h, const double* a, double* y, std::int64_t n, DomainCount& count) {
    detail::batch<2>(
        kDomainOwensT, [](double p, double q) { return owens_t(p, q); }, {h, a}, y, n, count);
}

} // namespace pyst::special
