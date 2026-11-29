// SPDX-License-Identifier: MIT
/**
 * @file
 * The regularized incomplete gamma functions P and Q and their inverses in x
 * (docs/design/special.md section 6).
 */

#include <array>
#include <cmath>
#include <limits>

#include "special/approx.hpp"
#include "special/batch.hpp"
#include "special/double_double.hpp"
#include "special/kernels.hpp"
#include "special/special.hpp"

namespace pyst::special {

namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
/** Iteration limit of the series and the continued fraction (about 9 sqrt(a) steps are needed). */
constexpr int kMaxTerms = 2'000'000;
constexpr double kTiny = 1e-300;

/** log(x^a e^-x / Gamma(a + 1)) in double-double. */
DD log_prefix_dd(double a, double x) {
    return log_dd(x) * a - x - lgamma_dd(two_sum(a, 1.0));
}

/** Below this a, the 70-bit prefix is within 1e-17 absolute (log_ext and lgamma_ext). */
constexpr double kExtA = 1000.0;

/**
 * log Gamma(1 + a) for 0 < a < kExtA with about 70 bits: lgamma_ext at 1 + a + k >= 8, less the
 * logarithm of the shift product (a + 1) ... (a + k), whose factors are exact double-doubles and
 * whose product keeps the rounding of each step in its low part.
 */
DD lgamma1p_ext(double a) {
    if (a >= 7.0) {
        return lgamma_ext(two_sum(a, 1.0));
    }
    double k = std::ceil(7.0 - a);
    DD f = two_sum(a, 1.0);
    double hi = f.hi;
    double lo = f.lo;
    for (double j = 2; j <= k; ++j) {
        DD g = two_sum(a, j);
        double p = hi * g.hi;
        lo = std::fma(hi, g.hi, -p) + std::fma(hi, g.lo, lo * g.hi);
        hi = p;
    }
    return lgamma_ext(two_sum(a, 1.0 + k)) - (detail::log_ext(hi) + lo / hi);
}

/**
 * log(x^a e^-x / Gamma(a + 1)) given lg = lgamma1p_ext(a): about 70 bits below kExtA (absolute
 * error below 4e-20 + 3e-21 a (1 + |log x|)), double-double above (where lg is not used).
 */
DD log_prefix(double a, double x, DD lg) {
    if (a < kExtA) {
        return detail::log_ext(x) * a - x - lg;
    }
    return log_prefix_dd(a, x);
}

/** log Gamma(1 + a) for log_prefix: lgamma1p_ext below kExtA. */
DD lgamma1p_for_prefix(double a) {
    return a < kExtA ? lgamma1p_ext(a) : DD{0.0, 0.0};
}

/** lgamma1p_for_prefix(a), evaluated once on first use, for the steps of the inverse. */
struct Lgamma1p {
    double a;
    DD value{0.0, 0.0};
    bool ready = false;

    DD get() {
        if (!ready) {
            value = lgamma1p_for_prefix(a);
            ready = true;
        }
        return value;
    }
};

/**
 * log Gamma(1 + a) for starting values and the slope of the inverse: -log1p(a (1 - a) P(a))
 * below 1 (relative accuracy, which the start (t Gamma(1 + a))^(1 / a) needs), and above within
 * about 1e-13 absolute (a final step of 1e-7 then has its slope to 1e-13), Stirling's series to
 * 1 / z^9 at z = 1 + a + k >= 8 less the logarithm of the shift product.
 */
double lgamma1p_rough(double a) {
    if (a < 1.0) {
        return -std::log1p(a * (1.0 - a) * detail::piecewise(kRgamma1pm1, a));
    }
    double z = 1.0 + a;
    double product = 1.0;
    while (z < 8.0) {
        product *= z;
        z += 1.0;
    }
    double w = 1.0 / z;
    double w2 = w * w;
    double series =
        std::fma(w2,
                 std::fma(w2, std::fma(w2, std::fma(w2, 1.0 / 1188.0, -1.0 / 1680.0), 1.0 / 1260.0),
                          -1.0 / 360.0),
                 1.0 / 12.0);
    double stirling = (z - 0.5) * std::log(z) - z + kHalfLogTwoPi.hi + w * series;
    return stirling - std::log(product);
}

/** exp(l) s for a double-double s > 0, rounded once also where exp(l) is below the normal range. */
DD exp_times(DD l, DD s) {
    if (l.hi > -700.0) {
        return detail::exp_ext_dd(l) * s;
    }
    return detail::exp_ext_dd(l + (detail::log_ext(s.hi) + s.lo / s.hi));
}

/**
 * x^a e^-x / Gamma(a + 1) times a double-double s > 0, within about one ULP: below 8 the
 * exponential of a log x - x with 70 bits (exp_ext_dd) divided by Gamma(1 + a), from
 * 1 + a (1 - a) P(a) or a fit of Gamma; from 8 to kExtA the Stirling form
 * exp(a log(x / a) + a - x - mu(a) - log(2 pi a) / 2) with its exponent to 70 bits; beyond, the
 * double-double prefix. The exponent is summed with exact additions of its large parts and one
 * float64 sum of the low parts, not by a chain of double-double additions, and the product is
 * rounded once, also where the exponential falls below the normal range (s is then taken into its
 * argument).
 */
double prefix_times(double a, double x, DD s) {
    DD l{0.0, 0.0};
    if (a < 8.0) {
        DD lx = detail::log_ext(x);
        DD p = two_prod(lx.hi, a);
        DD h = two_sum(p.hi, -x);
        l = {h.hi, h.lo + std::fma(lx.lo, a, p.lo)};
        if (a < 1.0) {
            double g = a * (1.0 - a) * detail::piecewise(kRgamma1pm1, a);
            s = quick_two_sum(s.hi, std::fma(s.hi, g, s.lo * (1.0 + g)));
        } else {
            // 1 / (a Gamma(a)) as a double-double from the float64 reciprocal and its residual.
            DD d = two_prod(a, detail::piecewise_indexed<kGammaMid>(a));
            double r = 1.0 / d.hi;
            double r_lo = -std::fma(r, d.hi, -1.0) * r - d.lo * r * r;
            s = {s.hi * r, std::fma(s.hi, r, -s.hi * r) + std::fma(s.hi, r_lo, s.lo * r)};
        }
    } else if (a < kExtA) {
        double w = 1.0 / a;
        double mu = w * kStirlingScaled.pieces[0](w * w);
        DD lx = detail::log_ext(x);
        DD la = detail::log_ext(a);
        DD diff = two_sum(lx.hi, -la.hi);
        double diff_lo = diff.lo + (lx.lo - la.lo);
        DD p = two_prod(diff.hi, a);
        DD c = two_sum(a, -x);
        DD half = two_sum(-0.5 * la.hi, -kHalfLogTwoPi.hi);
        DD u = two_sum(p.hi, c.hi);
        DD v = two_sum(u.hi, half.hi);
        double low = (u.lo + v.lo) + (std::fma(diff_lo, a, p.lo) + c.lo) +
                     ((half.lo - 0.5 * la.lo) - kHalfLogTwoPi.lo - mu);
        l = two_sum(v.hi, low);
    } else {
        l = log_prefix_dd(a, x);
    }
    if (l.hi > -700.0) {
        DD e = detail::exp_ext_dd(l);
        return std::fma(e.hi, s.hi, std::fma(e.hi, s.lo, e.lo * s.hi));
    }
    return to_double(exp_times(l, s));
}

/**
 * sum_(n >= 0) x^n / ((a + 1) ... (a + n)) as a double-double. Each term is the previous one times
 * x / (a + n), a double-double: a + n is exact as the integer part of a plus n plus its fraction,
 * the quotient is formed from one reciprocal for two terms, and its residual by a fused
 * multiply-add. The term and the sum carry their rounding errors in float64 low parts, so one
 * float64 product lies on the dependency chain and the sum keeps about 100 bits however many terms
 * it takes. The rest of the series is below t r / (1 - r) for any ratio r above the later ones,
 * such as the current one; the sum stops when that is below `tolerance` of it. While the terms
 * decrease from the first one on (x < a + 1), none exceeds the sum.
 */
template <bool Decreasing>
DD lower_sum_terms(double a, double x, double tolerance) {
    double whole = std::floor(a);
    double fraction = a - whole;
    double t = 1.0;
    double t_lo = 0.0;
    double s = 1.0;
    double s_lo = 0.0;
    auto add = [&](double q, double q_lo) {
        double p = t * q;
        t_lo = std::fma(t, q, -p) + std::fma(t, q_lo, t_lo * q);
        t = p;
        DD u = Decreasing ? quick_two_sum(s, t) : two_sum(s, t);
        s_lo += u.lo + t_lo;
        s = u.hi;
    };
    for (double n = 1; n < kMaxTerms; n += 2) {
        DD d1 = quick_two_sum(whole + n, fraction);
        DD d2 = quick_two_sum(whole + (n + 1.0), fraction);
        double inv = 1.0 / (d1.hi * d2.hi);
        double inv1 = d2.hi * inv;
        double inv2 = d1.hi * inv;
        double q1 = x * inv1;
        double q2 = x * inv2;
        add(q1, (std::fma(-q1, d1.hi, x) - q1 * d1.lo) * inv1);
        add(q2, (std::fma(-q2, d2.hi, x) - q2 * d2.lo) * inv2);
        if (q2 < 1 && t * q2 <= tolerance * (1 - q2) * s) {
            break;
        }
    }
    return quick_two_sum(s, s_lo);
}

DD lower_sum(double a, double x, double tolerance) {
    return x < a + 1.0 ? lower_sum_terms<true>(a, x, tolerance)
                       : lower_sum_terms<false>(a, x, tolerance);
}

/**
 * The same sum with float64 terms and a compensated sum, for P alone: there the roundings of the
 * terms weigh little against those of the additions, which the low part of the sum keeps
 * (within about 1.6 ULP for x < max(a, 5/2) against about 8 ULP for a plain sum). Two terms share
 * one division: x / (a + n) and x / (a + n + 1) from x / ((a + n) (a + n + 1)).
 */
template <bool Decreasing>
DD lower_sum_pairs(double a, double x) {
    double t = 1.0;
    double s = 1.0;
    double s_lo = 0.0;
    for (double n = 1; n < kMaxTerms; n += 2) {
        double d1 = a + n;
        double d2 = a + (n + 1.0);
        double r = x / (d1 * d2);
        double q2 = r * d1;
        double t1 = t * (r * d2);
        t *= r * x;
        DD u = Decreasing ? quick_two_sum(s, t1) : two_sum(s, t1);
        DD v = Decreasing ? quick_two_sum(u.hi, t) : two_sum(u.hi, t);
        s = v.hi;
        s_lo += u.lo + v.lo;
        if (q2 < 1 && t * q2 <= 0x1p-56 * (1 - q2) * s) {
            break;
        }
    }
    return quick_two_sum(s, s_lo);
}

/**
 * The same for x <= (a + 1) / 4, where the terms fall by at least 4 and a few suffice: four
 * terms share one division, x^k / ((a + n) ... (a + n + k - 1)) for k = 1 .. 4 from the
 * reciprocal of (a + n) ... (a + n + 3), and one test.
 */
DD lower_sum_quads(double a, double x) {
    double x2 = x * x;
    double x3 = x2 * x;
    double x4 = x2 * x2;
    double t = 1.0;
    double s = 1.0;
    double s_lo = 0.0;
    auto add = [&](double term) {
        DD u = quick_two_sum(s, term);
        s = u.hi;
        s_lo += u.lo;
    };
    for (double n = 1; n < kMaxTerms; n += 4) {
        double d1 = a + n;
        double d2 = a + (n + 1.0);
        double d3 = a + (n + 2.0);
        double d4 = a + (n + 3.0);
        double d34 = d3 * d4;
        double r = t / ((d1 * d2) * d34);
        add(r * (x * d2 * d34));
        add(r * (x2 * d34));
        add(r * (x3 * d4));
        t = r * x4;
        add(t);
        if (t <= 0x1p-58 * s) {
            break;
        }
    }
    return quick_two_sum(s, s_lo);
}

/** The sum for P alone. */
DD lower_sum_p(double a, double x) {
    if (x <= 0.25 * (a + 1.0)) {
        return lower_sum_quads(a, x);
    }
    return x < a + 1.0 ? lower_sum_pairs<true>(a, x) : lower_sum_pairs<false>(a, x);
}

/**
 * The continued fraction of Legendre for Q / (a x^a e^-x / Gamma(a + 1)),
 * 1 / (b_0 + a_1 / (b_1 + a_2 / (b_2 + ...))) with b_n = x - a + 2n + 1 and a_n = -n (n - a).
 * Forward evaluation, by Lentz or by Wallis's recurrences, compounds the rounding of every step
 * (about 10 ULP after 30 steps); evaluated backward from its last level the fraction damps the
 * rounding of each level. The level N comes from the difference of consecutive convergents
 * A_n / B_n, |A_n B_(n-1) - A_(n-1) B_n| = |a_1 ... a_n|, against A_n B_(n-1) = f_n B_n B_(n-1):
 * the denominators follow B_n = b_n B_(n-1) + a_n B_(n-2) in float64, and the value of the
 * fraction is at least 0.998 times its convergent b_0 + a_1 / (b_1 + a_2 / b_2) for these arguments
 * (half of that is taken). The differences
 * decrease about like exp(-4 sqrt(n x)), so the rest of the fraction is below the last one times
 * 1 + sqrt(n / x). The backward recurrence u_k = b_k u_(k+1) + a_(k+1) u_(k+2) from u_(N+1) = 1,
 * u_N = b_N then gives the value u_1 / u_0. Both recurrences keep one fused multiply-add on their
 * dependency chains and are rescaled by powers of two.
 */
double upper_fraction_value(double a, double x) {
    double c = x - a;
    double bound =
        0.5e-17 * std::fabs((c + 1.0) + (a - 1.0) / ((c + 3.0) + 2.0 * (a - 2.0) / (c + 5.0)));
    double b_prev = 0.0;
    double b_cur = 1.0;
    double det = 1.0;
    double levels = kMaxTerms;
    // Two levels per step, so that the test runs once for both.
    for (double n = 1; n < kMaxTerms; n += 2) {
        double a1 = -n * (n - a);
        double a2 = -(n + 1.0) * ((n + 1.0) - a);
        double b1 = std::fma(c + (2.0 * n + 1.0), b_cur, a1 * b_prev);
        double b2 = std::fma(c + (2.0 * n + 3.0), b1, a2 * b_cur);
        b_prev = b1;
        b_cur = b2;
        det *= a1 * a2;
        double cross = bound * std::fabs(b_cur * b_prev);
        if (std::fabs(det) <= cross) [[unlikely]] {
            if (std::fabs(det) * (1.0 + std::sqrt((n + 1.0) / x)) <= cross) {
                levels = n + 3.0;
                break;
            }
        }
        if (std::fabs(b_cur) > 0x1p256) [[unlikely]] {
            b_prev *= 0x1p-256;
            b_cur *= 0x1p-256;
            det *= 0x1p-512;
        }
    }
    double next = 1.0;
    double u = c + (2.0 * levels + 1.0);
    for (double n = levels; n > 0; --n) {
        double un = std::fma(c + (2.0 * n - 1.0), u, (-n * (n - a)) * next);
        next = u;
        u = un;
        if (std::fabs(u) > 0x1p600) [[unlikely]] {
            u *= 0x1p-600;
            next *= 0x1p-600;
        }
    }
    return next / u;
}

/**
 * P or Q (`upper`) for a >= 20 and |x / a - 1| <= 0.4 by Temme's uniform expansion (DLMF 8.12):
 * with lambda = x / a, eta^2 / 2 = lambda - 1 - log lambda (the sign of lambda - 1) and
 * y = eta sqrt(a / 2), Q = erfc(y) / 2 + e^(-a eta^2 / 2) / sqrt(2 pi a) S and
 * P = erfc(-y) / 2 - the same term, S = sum_k c_k(eta) a^-k. With erfc(|y|) = e^(-y^2) erfcx(|y|),
 * the smaller of the two is e^(-a eta^2 / 2) (erfcx(|y|) / 2 +- S / sqrt(2 pi a)), two terms of
 * one sign but for a small cancellation where y is large, and the exponent
 * -a eta^2 / 2 = a log(x / a) - (x - a) comes with about 70 bits (double-double for a >= kExtA);
 * the larger of P and Q is 1 minus it.
 */
double temme(double a, double x, bool upper) {
    double d = x - a;
    double mu = d / a;
    double eta = mu * std::sqrt(2.0 * detail::piecewise(kLog1pmxRatio, mu));
    double w = 1.0 / a;
    double sum = 0;
    for (std::size_t k = kTemmeGammaC.size(); k-- > 0;) {
        const auto& row = kTemmeGammaC[k];
        auto size = static_cast<std::size_t>(kTemmeGammaCSizes[k]);
        double c = row[size - 1];
        for (std::size_t i = size - 1; i-- > 0;) {
            c = std::fma(c, eta, row[i]);
        }
        sum = std::fma(sum, w, c);
    }
    DD l{0.0, 0.0};
    if (a < kExtA) {
        l = (detail::log_ext(x) - detail::log_ext(a)) * a - d;
    } else {
        double q = x / a;
        l = log_dd(DD{q, std::fma(-q, a, x) / a}) * a - d;
    }
    double y = std::fabs(eta) * std::sqrt(0.5 * a);
    double scaled = sum / std::sqrt(2.0 * kPiDd.hi * a);
    bool direct_upper = eta > 0;
    double bracket = 0.5 * erfcx(y) + (direct_upper ? scaled : -scaled);
    double smaller = to_double(exp_times(l, DD{bracket, 0.0}));
    return upper == direct_upper ? smaller : 1.0 - smaller;
}

/**
 * Q for 0 < a < 1 and x < 1/2 (Gautschi): Q = u - x^a / Gamma(1 + a) * sum_{n >= 1} (-1)^n a x^n /
 * (n! (a + n)), with u = 1 - x^a / Gamma(1 + a) formed from expm1 and 1 / Gamma(1 + a) - 1.
 */
double upper_small_a(double a, double x) {
    double e = std::expm1(a * std::log(x));
    double g = a * (1.0 - a) * detail::piecewise(kRgamma1pm1, a);
    double u = -(e + g + e * g);
    double sum = 0;
    double power = 1.0;
    for (int n = 1; n < 60; ++n) {
        power *= -x / n;
        double term = a * power / (a + n);
        sum += term;
        if (std::fabs(term) <= 1e-17 * std::fabs(sum)) {
            break;
        }
    }
    return u - (1.0 + e) * (1.0 + g) * sum;
}

/** P or Q as a double-double with a bound of its relative error. */
struct Value {
    DD v;
    double error;
};

/** The relative error bound of the float64 evaluations (about 2 ULP). */
constexpr double kFloatError = 0x1p-52;

/**
 * The relative error of P from the 70-bit prefix (absolute in its exponent: 4e-20 +
 * 3e-21 a (1 + |log x|), lgamma1p_ext and a log_ext(x)), or from the double-double prefix beyond
 * kExtA, with the series summed to 1e-22.
 */
double fine_error(double a, double x) {
    double scale = a * (1.0 + std::fabs(std::log(x)));
    return a < kExtA ? 1e-22 + 4e-20 + 3e-21 * scale : 1e-22 + 1e-30 * (1.0 + scale);
}

/**
 * P or Q (`upper`) for a > 0 and 0 < x < inf in float64 arithmetic. Temme's expansion serves
 * a >= 20 near x = a; elsewhere Legendre's fraction gives Q for x >= max(a, 5/2) (for Q itself
 * from a - 1 on), where it needs fewer levels than the series needs terms (a level costs about half
 * a term), and P = 1 - Q. Below,
 * the series gives P (to about 2^-66 with the 70-bit prefix when `fine` is asked, for the
 * inverse, which passes its lgamma1p_for_prefix(a)), and Q = 1 - P; where Q is small that needs
 * the accurate P, and where even that is not enough Q comes from the fraction. For a < 1 and
 * x < 1/2, Q comes from Gautschi's form.
 */
Value gamma_pq(double a, double x, bool upper, bool fine = false, Lgamma1p* lg = nullptr) {
    bool small = a < 1.0 && x < 0.5;
    if (small && !upper) {
        if (fine) {
            return {exp_times(log_prefix(a, x, lg->get()), lower_sum(a, x, 1e-22)),
                    fine_error(a, x)};
        }
        return {{prefix_times(a, x, lower_sum_p(a, x)), 0.0}, kFloatError};
    }
    if (small) {
        if (fine) {
            // 1 - P is good to about 2^-59 of Q while P is at most 0.99.
            DD p = exp_times(log_prefix(a, x, lg->get()), lower_sum(a, x, 1e-22));
            if (p.hi <= 0.99) {
                return {DD{1.0, 0.0} - p, fine_error(a, x) * p.hi / (1.0 - p.hi)};
            }
        }
        return {{upper_small_a(a, x), 0.0}, kFloatError};
    }
    if (a >= 20.0 && std::fabs(x - a) <= 0.4 * a) {
        return {{temme(a, x, upper), 0.0}, kFloatError};
    }
    // For Q the fraction starts at a - 1, where Q from 1 - P would need the accurate P; with the
    // accurate P (for the inverse, where the root is ill-conditioned) at about Q = 1e-2.
    double series_end = !upper ? a : fine ? a + 3.0 * std::sqrt(a) + 2.5 : a - 1.0;
    if (x < std::fmax(series_end, 2.5)) {
        if (!upper) {
            if (fine) {
                return {exp_times(log_prefix(a, x, lg->get()), lower_sum(a, x, 1e-22)),
                        fine_error(a, x)};
            }
            return {{prefix_times(a, x, lower_sum_p(a, x)), 0.0}, kFloatError};
        }
        if (x < a && !fine) {
            // Q = 1 - P from a float64 P while P is small; elsewhere P has to be more accurate.
            double p = prefix_times(a, x, lower_sum_p(a, x));
            if (p <= 0.25) {
                return {DD{1.0, 0.0} - p, kFloatError};
            }
        }
        // Q = 1 - P amplifies the error of P by P / Q; P is below about 0.63 for x < a.
        DD p = exp_times(log_prefix(a, x, lg != nullptr ? lg->get() : lgamma1p_for_prefix(a)),
                         lower_sum(a, x, 1e-22));
        DD q = DD{1.0, 0.0} - p;
        double error = fine_error(a, x) * p.hi / q.hi;
        if (x < a || (q.hi > 0 && error <= 0x1p-56)) {
            return {q, error};
        }
    }
    double q = prefix_times(a, x, DD{a * upper_fraction_value(a, x), 0.0});
    return {upper ? DD{q, 0.0} : DD{1.0, 0.0} - q, kFloatError};
}

/**
 * x^a e^-x / Gamma(a + 1) times s in double-double, for the residuals of the inverse where the
 * float64 evaluation is not accurate enough.
 */
DD prefix_times_dd(double a, double x, DD s) {
    return exp_dd(log_prefix_dd(a, x) + log_dd(s));
}

/** P by its power series with the terms and their sum in double-double. */
DD lower_series_dd(double a, double x) {
    DDAccumulator sum{1.0, 0.0};
    DD term{1.0, 0.0};
    for (int n = 1; n < kMaxTerms; ++n) {
        DD d = two_sum(a, static_cast<double>(n));
        double q = x / d.hi;
        double q_low = q > 0 ? (std::fma(-q, d.hi, x) - q * d.lo) * (q / x) : 0.0;
        term = term * DD{q, q_low};
        sum.add(term);
        if (q < 1 && term.hi * q <= 1e-32 * (1 - q) * sum.hi) {
            break;
        }
    }
    return prefix_times_dd(a, x, sum.value());
}

/** Q by Legendre's continued fraction (modified Lentz) in double-double. */
DD upper_fraction_dd(double a, double x) {
    DD b = DD{x, 0.0} + 1.0 - a;
    DD c{1.0 / kTiny, 0.0};
    DD d = DD{1.0, 0.0} / b;
    DD h = d;
    for (int n = 1; n < kMaxTerms; ++n) {
        auto dn = static_cast<double>(n);
        DD an = -((DD{dn, 0.0} - a) * dn);
        b = b + 2.0;
        d = an * d + b;
        if (std::fabs(d.hi) < kTiny) {
            d = {kTiny, 0.0};
        }
        c = b + an / c;
        if (std::fabs(c.hi) < kTiny) {
            c = {kTiny, 0.0};
        }
        d = DD{1.0, 0.0} / d;
        DD delta = c * d;
        h = h * delta;
        if (std::fabs((delta - 1.0).hi) < 1e-20) {
            break;
        }
    }
    return prefix_times_dd(a, x, h * a);
}

/**
 * Gautschi's form of upper_small_a in double-double: where Q is small and x is tiny, Q is about
 * a (-log x - euler), and the root amplifies its relative error by |log x|.
 * 1 / Gamma(1 + a) - 1 = expm1(-log Gamma(1 + a)), with log Gamma(1 + a) =
 * -euler a + sum_k (-1)^k zeta(k) / k a^k for a < 1/1000 and lgamma_dd beyond (its absolute
 * error of about 1e-22 is then far below Q).
 */
DD upper_small_a_dd(double a, double x) {
    DD e = expm1_dd(log_dd(x) * a);
    DD lg{0.0, 0.0};
    if (a < 1e-3) {
        double tail = kLgammaAroundOne[10];
        for (std::size_t k = 10; k-- > 0;) {
            tail = std::fma(tail, a, kLgammaAroundOne[k]);
        }
        lg = (-kEulerDd + two_prod(tail, a)) * a;
    } else {
        lg = lgamma_dd(two_sum(1.0, a));
    }
    DD g = expm1_dd(-lg);
    DD u = -(e + g + e * g);
    DD sum{0.0, 0.0};
    DD power{1.0, 0.0};
    for (int n = 1; n < 80; ++n) {
        power = power * -x / static_cast<double>(n);
        DD term = power * a / (DD{a, 0.0} + static_cast<double>(n));
        sum = sum + term;
        if (std::fabs(term.hi) <= 1e-33 * std::fabs(sum.hi)) {
            break;
        }
    }
    return u - (e + 1.0) * (g + 1.0) * sum;
}

/** P or Q (`upper`) in double-double throughout, for the last residuals of the inverse. */
DD gamma_pq_dd(double a, double x, bool upper) {
    if (a < 1.0 && x < 0.5) {
        DD p = lower_series_dd(a, x);
        if (!upper) {
            return p;
        }
        return p.hi <= 0.99 ? DD{1.0, 0.0} - p : upper_small_a_dd(a, x);
    }
    if (x < a + 3.0 * std::sqrt(a) + 2.5) {
        DD p = lower_series_dd(a, x);
        DD q = DD{1.0, 0.0} - p;
        if (!upper) {
            return p;
        }
        double scale = a * (1.0 + std::fabs(std::log(x)));
        if (x < a || q.hi * 0x1p-70 >= 1e-30 * (1.0 + scale)) {
            return q;
        }
    }
    DD q = upper_fraction_dd(a, x);
    return upper ? q : DD{1.0, 0.0} - q;
}

/** sqrt(u v) for u, v >= 0; for ends of a bracket below about 1e-154 the product underflows. */
double geometric_mean(double u, double v) {
    double product = u * v;
    return product >= 0x1p-1000 ? std::sqrt(product) : std::sqrt(u) * std::sqrt(v);
}

/**
 * A root of P(a, x) = p below about 1 from x, by two Newton steps on log P against log x with
 * P = x^a / Gamma(a + 1) a sum_n (-x)^n / (n! (a + n)) truncated after 10 terms (within 3e-7 for
 * x <= 1); `log_target` is log(p Gamma(1 + a)). It replaces the leading term (p Gamma(1 +
 * a))^(1/a), which is off by up to a factor 2, with a start within about 1e-4, from which the first
 * step of the inverse usually lands on the root.
 */
constexpr std::array<double, 10> kReciprocals{1.0,       1.0 / 2.0, 1.0 / 3.0, 1.0 / 4.0,
                                              1.0 / 5.0, 1.0 / 6.0, 1.0 / 7.0, 1.0 / 8.0,
                                              1.0 / 9.0, 1.0 / 10.0};

double small_root(double a, double log_target, double x) {
    std::array<double, 10> inv{};
    for (std::size_t n = 0; n < inv.size(); ++n) {
        inv[n] = 1.0 / (a + static_cast<double>(n));
    }
    for (int step = 0; step < 2; ++step) {
        double b = 0;
        double db = 0;
        double term = 1;
        for (std::size_t n = 0; n < inv.size(); ++n) {
            b = std::fma(term, inv[n], b);
            db = std::fma(static_cast<double>(n) * term, inv[n], db);
            term *= -x * kReciprocals[n];
        }
        if (!(b > 0)) {
            break;
        }
        double g = a * std::log(x) + std::log(a * b) - log_target;
        x *= std::exp(-g / (a + db / b));
    }
    return x;
}

/**
 * The starting value of the inverse for the smaller tail t (of P when `solve_lower`), with
 * lga = log Gamma(1 + a). Where the root is below 1 and P is solved for, or Q is solved for but is
 * not small: the leading term x^a / Gamma(a + 1) of P refined by small_root. Otherwise the
 * Cornish-Fisher expansion in the normal quantile z of P (DiDonato and Morris), within about 1e-4
 * for |z| < sqrt(a) and a >= 3; Wilson-Hilferty beyond; and for a < 1 the leading term of the
 * tail.
 */
double inverse_start(double a, double t, bool solve_lower, double lga) {
    double log_target = std::log(solve_lower ? t : 1.0 - t) + lga;
    double lower = std::exp(log_target / a);
    bool from_lower = solve_lower || (t > 0.05 && lower <= 1.0);
    if (from_lower && lower > 0 && lower <= 1.0) {
        return small_root(a, log_target, lower);
    }
    double z = std::sqrt(2.0) * erfc_inv(2.0 * t) * (solve_lower ? -1.0 : 1.0);
    double r = std::sqrt(a);
    double z2 = z * z;
    double x = a + z * r + (z2 - 1.0) / 3.0 + z * (z2 - 7.0) / (36.0 * r) -
               (3.0 * z2 * z2 + 7.0 * z2 - 16.0) / (810.0 * a) +
               z * ((9.0 * z2 + 256.0) * z2 - 433.0) / (38880.0 * a * r);
    if (!(std::fabs(z) < 1.5 * r && x > 0)) {
        double c = 1.0 / (9.0 * a);
        double w = 1.0 - c + z * std::sqrt(c);
        x = a * w * w * w;
    }
    if (a < 1.0 || !(x > 0)) {
        if (from_lower) {
            return lower;
        }
        // Q ~ x^(a - 1) e^-x / Gamma(a).
        x = std::fmax(a, -std::log(t));
        for (int i = 0; i < 4; ++i) {
            x = -std::log(t) - (lga - std::log(a)) + (a - 1.0) * std::log(x);
            x = std::fmax(x, 1e-300);
        }
    }
    return x;
}

} // namespace

double gamma_inc(double a, double x, bool upper) {
    if (std::isnan(a) || std::isnan(x) || !(a > 0) || x < 0) {
        return kNan;
    }
    if (x == 0 || a == kInf) {
        return upper ? 1.0 : 0.0;
    }
    if (x == kInf) {
        return upper ? 0.0 : 1.0;
    }
    return to_double(gamma_pq(a, x, upper).v);
}

double gamma_inc_inv(double a, double p, bool upper) {
    if (std::isnan(a) || std::isnan(p) || !(a > 0) || p < 0 || p > 1 || a == kInf) {
        return kNan;
    }
    if (p == 0) {
        return upper ? kInf : 0.0;
    }
    if (p == 1) {
        return upper ? 0.0 : kInf;
    }
    // Solve for the smaller of P and Q, so that tails keep their relative accuracy; 1 - p is
    // exact for p >= 1/2.
    bool solve_lower = upper ? p > 0.5 : p <= 0.5;
    double t = (upper == solve_lower) ? 1.0 - p : p;
    double lga = lgamma1p_rough(a);
    double x = inverse_start(a, t, solve_lower, lga);
    // Newton's method on log F against log x, with a bracket kept in x. F comes from the float64
    // evaluation; where its error, divided by the condition |x F' / F| of the root, could exceed
    // an ULP of x, from the next step on from the evaluation with the more accurate P, and where
    // even that does not suffice the residuals near the root are double-doubles.
    Lgamma1p lg{a};
    // The condition of the root at the start (F is about t there) decides whether the float64
    // evaluation can be accurate enough.
    bool fine = kFloatError > 0x1p-53 * a * std::exp(a * std::log(x) - x - lga - std::log(t));
    double low = 0;
    double high = kInf;
    bool exact = false;
    for (int iteration = 0; iteration < 100; ++iteration) {
        Value v{{0.0, 0.0}, 1e-30};
        bool used_fine = fine || exact;
        if (exact) {
            v.v = gamma_pq_dd(a, x, !solve_lower);
        } else {
            v = gamma_pq(a, x, !solve_lower, fine, &lg);
        }
        DD f_dd = v.v;
        double f = to_double(f_dd);
        if (f == 0 || !std::isfinite(f)) {
            // F underflowed: x is too small for P and too large for Q.
            (solve_lower ? low : high) = x;
            x = solve_lower ? (std::isfinite(high) ? geometric_mean(x, high) : 2.0 * x)
                            : geometric_mean(std::fmax(low, x * 1e-6), x);
            continue;
        }
        // log(F / t) = log1p((F - t) / t) from the double-double F: a difference of two large
        // logarithms would hide the residual. Far from the root the plain difference is enough.
        double ratio = f / t;
        double g = ratio > 0.5 && ratio < 2.0 ? std::log1p(to_double((f_dd - t) / t))
                                              : std::log(f) - std::log(t);
        // x F'(x) / F(x), with F'(x) = +-x^(a - 1) e^-x / Gamma(a); a few digits are enough for
        // the step, so float64 logarithms serve.
        double derivative = a * std::exp(a * std::log(x) - x - lga - std::log(f));
        double slope = solve_lower ? derivative : -derivative;
        bool accurate = v.error <= 0x1p-53 * std::fabs(slope);
        // The residual decides the bracket only where it exceeds its error.
        bool reliable = accurate || std::fabs(g) >= 4.0 * v.error;
        if (!accurate && used_fine && std::fabs(g) < 1e-9) {
            exact = true;
        }
        fine = fine || !accurate;
        if (reliable) {
            if (g > 0) {
                (solve_lower ? high : low) = x;
            } else {
                (solve_lower ? low : high) = x;
            }
        }
        if (g == 0 || slope == 0) {
            if (accurate) {
                return x;
            }
            continue;
        }
        // The step on h(u) = log F(e^u) - log t from its Taylor polynomial of degree 4: with
        // F'' / F' = (a - 1) / x - 1, h'' = h' c with c = a - x - h', and c' = -x - h'', so every
        // derivative follows without an evaluation. The step solves the polynomial by fixed-point
        // iteration from Newton's step; the next term, h^(5) step^5 / 5!, bounds its error.
        double step = 0;
        bool polynomial = false;
        double remainder = 0;
        auto solve = [&](double s1) {
            double c0 = a - x - s1;
            double s2 = s1 * c0;
            double c1 = -x - s2;
            double s3 = s2 * c0 + s1 * c1;
            double c2 = -x - s3;
            double s4 = s3 * c0 + 2.0 * s2 * c1 + s1 * c2;
            double c3 = -x - s4;
            double s5 = s4 * c0 + 3.0 * s3 * c1 + 3.0 * s2 * c2 + s1 * c3;
            double newton = g / s1;
            step = newton;
            polynomial = std::fabs(newton) < 0.1 && std::fabs(s2 * newton) < 0.25 * std::fabs(s1);
            if (polynomial) {
                for (int k = 0; k < 4; ++k) {
                    step = (g + step * step * (s2 / 2.0 + step * (step * (s4 / 24.0) - s3 / 6.0))) /
                           s1;
                }
                polynomial = std::fabs(step - newton) <= 0.5 * std::fabs(newton);
                if (!polynomial) {
                    step = newton;
                }
            }
            double step2 = step * step;
            remainder = std::fabs(s5 * step2 * step2 * step / (120.0 * s1));
        };
        solve(slope);
        // The float64 slope carries the rounding of its exponent, which the step carries too;
        // where that alone stands in the way of the last step, the slope is taken from the
        // 70-bit prefix instead.
        double slope_error = 0x1p-52 * (std::fabs(a * std::log(x)) + x + std::fabs(lga) + 1.0);
        if (accurate && polynomial && remainder <= 0x1p-59 &&
            slope_error * std::fabs(step) > 0x1p-59) {
            DD l = a < kExtA ? log_prefix(a, x, lg.get()) : log_prefix_dd(a, x);
            double precise = a * detail::exp_ext(l - std::log(f));
            slope = solve_lower ? precise : -precise;
            solve(slope);
            slope_error = 0x1p-60;
        }
        double next = x * std::exp(-step);
        // From an accurate residual a step whose remainder and slope error stay below 2^-58 lands
        // on the root, and a converged step changes nothing.
        bool lands = polynomial && remainder + slope_error * std::fabs(step) <= 0x1p-58;
        if (accurate && (std::fabs(next - x) <= 4e-16 * x || lands)) {
            return next;
        }
        if (std::fabs(next - x) <= 4e-16 * x) {
            // Confirm with more accurate residuals; the bracket test would reject next, since x
            // has just become one of its ends.
            exact = used_fine;
            x = next;
            continue;
        }
        if (!(next > low && next < high)) {
            next =
                std::isfinite(high) ? geometric_mean(std::fmax(low, high * 1e-300), high) : 2.0 * x;
        }
        x = next;
    }
    return x;
}

void gamma_inc(const double* a, const double* x, double* y, std::int64_t n, bool upper,
               DomainCount& count) {
    if (upper) {
        detail::batch<2>(
            kDomainGammaIncUpper, [](double s, double t) { return gamma_inc(s, t, true); }, {a, x},
            y, n, count);
    } else {
        detail::batch<2>(
            kDomainGammaInc, [](double s, double t) { return gamma_inc(s, t, false); }, {a, x}, y,
            n, count);
    }
}

void gamma_inc_inv(const double* a, const double* p, double* y, std::int64_t n, bool upper,
                   DomainCount& count) {
    if (upper) {
        detail::batch<2>(
            kDomainGammaIncInvUpper, [](double s, double t) { return gamma_inc_inv(s, t, true); },
            {a, p}, y, n, count);
    } else {
        detail::batch<2>(
            kDomainGammaIncInv, [](double s, double t) { return gamma_inc_inv(s, t, false); },
            {a, p}, y, n, count);
    }
}

} // namespace pyst::special
