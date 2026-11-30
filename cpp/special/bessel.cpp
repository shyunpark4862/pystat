// SPDX-License-Identifier: MIT
/**
 * @file
 * Modified Bessel functions I and K of real order (docs/design/special.md section 11).
 */

#include <cmath>
#include <cstddef>
#include <limits>

#include "special/approx.hpp"
#include "special/batch.hpp"
#include "special/double_double.hpp"
#include "special/kernels.hpp"
#include "special/lentz.hpp"
#include "special/special.hpp"

namespace pyst::special {

namespace {

/** Orders from which the Debye expansion is used. */
constexpr double kDebyeOrder = 50.0;

/** m 2^e: a value whose exponent may exceed the float64 range. */
struct Wide {
    double m = 0;
    double e = 0;
};

Wide normalized(double m, double e) {
    if (m == 0 || !std::isfinite(m)) {
        return {m, 0};
    }
    int k = 0;
    double f = std::frexp(m, &k);
    return {f, e + k};
}

/** A Wide from a double-double logarithm. */
Wide from_log(DD l) {
    if (!std::isfinite(l.hi)) {
        return {l.hi > 0 ? kInf : 0.0, 0};
    }
    double e = std::floor(l.hi / kLn2.hi);
    return normalized(to_double(exp_dd(l - kLn2 * e)), e);
}

/** m 2^e e^(sign x) as a float64 (overflow to inf, underflow to 0). */
double expand(Wide w, double x, double sign) {
    if (w.m == 0 || !std::isfinite(w.m)) {
        return w.m;
    }
    if (x == 0) {
        return std::ldexp(w.m, static_cast<int>(std::fmax(std::fmin(w.e, 2000.0), -2200.0)));
    }
    double j = std::nearbyint(sign * x / kLn2.hi);
    DD r = DD{sign * x, 0.0} - kLn2 * j;
    double total = w.e + j;
    if (total > 2000) {
        return std::copysign(kInf, w.m);
    }
    if (total < -2200) {
        return std::copysign(0.0, w.m);
    }
    // exp_ext's 70 bits leave the product with one rounding.
    return std::ldexp(to_double(detail::exp_ext_dd(r) * w.m), static_cast<int>(total));
}

/** log |m 2^e| + sign x. */
double log_of(Wide w, double x, double sign) {
    if (w.m == 0) {
        return -kInf;
    }
    return to_double(log_dd(std::fabs(w.m)) + kLn2 * w.e + sign * x);
}

/**
 * K_mu and 2^-shift K_(mu+1) for |mu| <= 1/2 and 0 < x < 2 by Temme's series (unscaled),
 * accumulated in double-double: near x = 2 the float64 sums lose several digits. With
 * x = y 2^-shift (y = x for shift = 0), the scaled K_(mu+1) ~ Gamma(mu + 1) / 2 (2/x)^(mu+1)
 * stays in range for arguments down to the smallest subnormal.
 */
void temme_series(double mu, double x, int shift, double& k0, double& k1) {
    double half = 0.5 * x;
    double y = std::ldexp(x, shift);
    double pimu = kPiDd.hi * mu;
    double fact = std::fabs(pimu) < 1e-15 ? 1.0 : pimu / sinpi(mu);
    // -log(x/2) = (shift + 1) log 2 - log y; x / 2 itself may be inexact below the normal range.
    double d = shift == 0 ? -std::log(half) : to_double(kLn2 * (shift + 1.0) - log_dd(y));
    double e = mu * d;
    double gam1 = detail::piecewise(kTemmeGamma1, mu);
    double gam2 = detail::piecewise(kTemmeGamma2, mu);
    DD ff{0.0, 0.0};
    double ee = 0;
    if (std::fabs(e) > 1.0 && x < 0.01) {
        // The rounding of e = mu d, amplified by the exponentials, costs up to |e| ULP (370 for
        // subnormal x): below x = 0.01, where |e| can exceed 2.6, e, the exponentials and
        // f_0 = fact (gam1 cosh e + gam2 sinh e / mu) are formed in double-double.
        DD d_dd = shift == 0 ? -log_dd(half) : kLn2 * (shift + 1.0) - log_dd(y);
        DD ee_dd = exp_dd(d_dd * mu);
        DD inverse = DD{1.0, 0.0} / ee_dd;
        ee = to_double(ee_dd);
        ff = ((ee_dd + inverse) * (0.5 * gam1) + (ee_dd - inverse) * (0.5 * gam2) / mu) * fact;
    } else {
        double fact2 = std::fabs(e) < 1e-8 ? 1.0 + e * e / 6.0 : std::sinh(e) / e;
        ff = DD{fact * (gam1 * std::cosh(e) + gam2 * fact2 * d), 0.0};
        ee = std::exp(e);
    }
    DD sum = ff;
    // p = (x/2)^-mu Gamma(1 + mu) / 2, q = (x/2)^mu Gamma(1 - mu) / 2.
    DD p{0.5 * ee / reciprocal_gamma(1.0 + mu), 0.0};
    DD q{0.5 / (ee * reciprocal_gamma(1.0 - mu)), 0.0};
    DD c{1.0, 0.0};
    DD d2 = two_prod(half, half);
    DD sum1 = p;
    for (double i = 1; i < 500; ++i) {
        ff = (ff * i + p + q) / to_double(two_prod(i, i) - mu * mu);
        c = c * d2 / i;
        p = p / (i - mu);
        q = q / (i + mu);
        DD del = c * ff;
        sum = sum + del;
        sum1 = sum1 + c * (p - ff * i);
        if (std::fabs(del.hi) < 1e-20 * std::fabs(sum.hi)) {
            break;
        }
    }
    k0 = to_double(sum);
    k1 = to_double(sum1 * 2.0 / y);
}

/**
 * e^x K_mu, e^x K_(mu+1) for |mu| <= 1/2 and x >= 1 by Steed's continued fraction (Thompson and
 * Barnett's form of Temme's method) in float64. The sums of h and s are compensated (two_sum,
 * their errors added at the end), which keeps K_mu and K_(mu+1) within about 4 ULP; uncompensated
 * they drift by up to 14 ULP over the 10 to 160 steps.
 */
void steed_fraction(double mu, double x, double& k0, double& k1) {
    double b = 2.0 * (1.0 + x);
    // d_i = 1 / (b_i + a_i d_(i-1)) is the ratio B_(i-1) / B_i of the denominators of the
    // fraction, B_i = b_i B_(i-1) + a_i B_(i-2): the division then leaves the dependency chain.
    double b_prev = 1.0;
    double b_curr = b;
    double d = 1.0 / b;
    double h = d;
    double h_error = 0;
    double delh = d;
    double q1 = 0;
    double q2 = 1.0;
    double a1 = std::fma(-mu, mu, 0.25);
    double q = a1;
    double c = a1;
    double a = -a1;
    double s = std::fma(q, delh, 1.0);
    double s_error = 0;
    for (double i = 1; i < 100000; ++i) {
        a -= 2.0 * i;
        c *= -a / (i + 1.0);
        double qnew = std::fma(-b, q2, q1) * (1.0 / a);
        q1 = q2;
        q2 = qnew;
        if (std::fabs(c) > 1e100) {
            c *= 1e-100;
            q1 *= 1e100;
            q2 *= 1e100;
            qnew = q2;
        } else if (std::fabs(c) < 1e-100 && c != 0) {
            c *= 1e100;
            q1 *= 1e-100;
            q2 *= 1e-100;
            qnew = q2;
        }
        q = std::fma(c, qnew, q);
        b += 2.0;
        double b_next = std::fma(a, b_prev, b * b_curr);
        d = b_curr / b_next;
        b_prev = b_curr;
        b_curr = b_next;
        if (std::fabs(b_curr) > 1e200) {
            b_prev *= 1e-200;
            b_curr *= 1e-200;
        }
        delh = std::fma(b, d, -1.0) * delh;
        DD hs = two_sum(h, delh);
        h = hs.hi;
        h_error += hs.lo;
        double dels = q * delh;
        DD ss = two_sum(s, dels);
        s = ss.hi;
        s_error += ss.lo;
        if (std::fabs(dels) < 0x1p-60 * std::fabs(s)) {
            break;
        }
    }
    s += s_error;
    h += h_error;
    k0 = std::sqrt(kPiDd.hi / (2.0 * x)) / s;
    k1 = k0 * (((mu + 0.5) + x) - a1 * h) / x;
}

/** Arguments below which I and K come from small_argument_ik. */
constexpr double kSmallArgument = 0x1p-128;

/**
 * e^-x I_nu and e^x K_nu for 0 <= nu < 50 and 0 < x < 2^-128, where K_nu ~ Gamma(nu) / 2 (2/x)^nu
 * and the factors 2 (mu + k) / x of its recurrence leave the float64 range. With x = y 2^-s
 * (y in [1/2, 1)), the scaled values B_k = 2^(-s k) K_(mu+k) satisfy
 * B_(k+1) = (2 (mu + k) / y) B_k + 2^(-2s) B_(k-1), whose factors are of order one; K_nu is
 * B_n 2^(s n). I is its power series, whose terms after the first are below 2^-256 of it.
 */
void small_argument_ik(double nu, double x, Wide& is, Wide& ks) {
    int exponent = 0;
    double y = std::frexp(x, &exponent);
    int s = -exponent;
    double n = std::nearbyint(nu);
    double mu = nu - n;
    DD log_half = log_dd(x) - kLn2;
    is = from_log(log_half * nu - lgamma_dd(two_sum(nu, 1.0)) - x);
    double k0 = 0;
    double k1 = 0;
    temme_series(mu, x, s, k0, k1);
    if (n == 0) {
        ks = normalized(k0, 0);
        return;
    }
    DD km{k0, 0.0};
    DD kp{k1, 0.0};
    double kscale = 0;
    for (double k = 1; k < n; ++k) {
        DD next = (two_sum(mu, k) * 2.0) / y * kp + DD{std::ldexp(km.hi, -2 * s), 0.0};
        km = kp;
        kp = next;
        if (std::fabs(kp.hi) > 1e250) {
            kp = kp * 0x1p-830;
            km = km * 0x1p-830;
            kscale += 830;
        }
    }
    ks = normalized(to_double(kp), kscale + s * n);
}

/**
 * (x/2)^nu e^-x / Gamma(nu + 1) times s as a Wide value. For nu < 50 and x <= 64 the exponent is
 * below about 300 in size, so log_ext, lgamma_ext and exp_ext_dd (absolute errors near 1e-20)
 * keep it within 1e-18 relative; below nu = 7, Gamma(nu + 1) comes from its float64 polynomial
 * instead of the logarithm of a double-double product.
 */
Wide series_prefix_times(double nu, double x, DD s) {
    DD power = detail::log_ext(0.5 * x) * nu - x;
    if (nu < 7.0 && power.hi > -700.0) {
        // Gamma(nu + 1) from the polynomial on [1, 8): Gamma(1 + nu) itself below 1 (the rounding
        // of 1 + nu costs at most 0.3 ULP there), nu Gamma(nu) above, one rounding each.
        double g = nu < 1.0 ? detail::piecewise_indexed<kGammaMid>(1.0 + nu)
                            : nu * detail::piecewise_indexed<kGammaMid>(nu);
        double e = std::floor(power.hi / kLn2.hi);
        double m = to_double(detail::exp_ext_dd(power - kLn2 * e) * s) / g;
        return normalized(m, e);
    }
    DD l = power - lgamma_ext(two_sum(nu, 1.0));
    double e = std::floor(l.hi / kLn2.hi);
    DD m = detail::exp_ext_dd(l - kLn2 * e) * s;
    return normalized(to_double(m), e);
}

/**
 * e^-x I_nu for x^2 <= 4 (nu + 1): the power series (x/2)^nu / Gamma(nu + 1) sum (x^2/4)^k /
 * (k! (nu + 1)_k) has positive, fast-falling terms there, and keeps relative accuracy where the
 * recurrence loses some.
 */
Wide power_series_i(double nu, double x) {
    double quarter = 0.25 * x * x;
    double term = 1.0;
    double sum = 1.0;
    for (double k = 1; k < 200; ++k) {
        term *= quarter / (k * (nu + k));
        sum += term;
        if (term < 1e-17 * sum) {
            break;
        }
    }
    return series_prefix_times(nu, x, DD{sum, 0.0});
}

/** Arguments up to which I alone comes from its power series (wide_series_i). */
constexpr double kISeriesArgument = 64.0;

/**
 * The sum of the power series of I_nu, sum (x^2/4)^k / (k! (nu + 1)_k), for
 * x <= kISeriesArgument, in float64 with a first-order error term. Its terms are positive, so
 * it has no cancellation however far they rise (to about e^x), but each term inherits the
 * roundings of all the ratios before it. The ratio r_k = (x^2/4) / (k (nu + k)) is formed with
 * the exact errors of x^2/4, of the denominator (two_prod, two_sum) and of the quotient (the
 * residual of a fused multiply-add), and the product with its own; the absolute error e_k of the
 * k-th term then follows e_k = r_k (e_(k-1) + t_(k-1) d_k) + (product error), d_k the relative
 * error of r_k, and the sum adds sum e_k and the errors of its own additions at the end. Only the
 * product of the terms lies on the dependency chain, and each step takes one division. It stops
 * once the tail, below t rho / (1 - rho) for the next ratio rho, is under 2^-60 of the sum.
 */
double series_i_sum(double nu, double x) {
    DD quarter = two_prod(0.5 * x, 0.5 * x);
    double q = quarter.hi;
    double inverse_q = 1.0 / q;
    double q_error = quarter.lo * inverse_q;
    double term = 1.0;
    double sum = 1.0;
    double error = 0.0;
    double correction = 0.0;
    for (double k = 1; k < 1000; ++k) {
        DD p = two_prod(k, nu);
        DD d = two_sum(k * k, p.hi);
        double inverse_d = 1.0 / d.hi;
        double ratio = q * inverse_d;
        if (k > 1 && ratio < 1 && term * ratio <= 0x1p-60 * (1 - ratio) * sum) {
            break;
        }
        // Relative error of the ratio: x^2/4 rounded, the quotient, the denominator rounded.
        double relative =
            std::fma(std::fma(-ratio, d.hi, q), inverse_q, q_error) - (d.lo + p.lo) * inverse_d;
        double next = term * ratio;
        error = std::fma(ratio, std::fma(term, relative, error), std::fma(term, ratio, -next));
        term = next;
        double total = sum + term;
        correction += ((sum - total) + term) + error;
        sum = total;
    }
    return sum + correction;
}

/** e^-x I_nu by the power series (series_i_sum) for x <= kISeriesArgument. */
Wide wide_series_i(double nu, double x) {
    return series_prefix_times(nu, x, DD{series_i_sum(nu, x), 0.0});
}

/**
 * e^x K_nu from e^x K_mu and e^x K_(mu+1), nu = n + mu, by the upward recurrence
 * K_(k+1) = (2 (mu + k) / x) K_k + K_(k-1) in float64 with a first-order error term: the factor
 * 2 (mu + k) / x with the exact
 * errors of mu + k and of the quotient, and the product and sum with theirs, give the absolute
 * error of each new value, carried by the same recurrence. All terms are positive, so the result
 * stays within about 1 ULP of the recurrence in exact arithmetic.
 */
Wide upward_k(double mu, double n, double x, double k0, double k1) {
    if (n == 0) {
        return normalized(k0, 0);
    }
    double inverse_x = 1.0 / x;
    double km = k0;
    double kp = k1;
    double em = 0;
    double ep = 0;
    double kscale = 0;
    for (double k = 1; k < n; ++k) {
        DD sum = two_sum(mu, k);
        double twice = 2.0 * sum.hi;
        double f = twice * inverse_x;
        double f_error = (std::fma(-f, x, twice) + 2.0 * sum.lo) * inverse_x;
        double product = f * kp;
        double product_error = std::fma(f, kp, -product);
        DD next = two_sum(product, km);
        double error = std::fma(f, ep, em) + std::fma(f_error, kp, product_error + next.lo);
        km = kp;
        em = ep;
        kp = next.hi;
        ep = error;
        if (kp > 1e250) {
            kp *= 0x1p-830;
            km *= 0x1p-830;
            ep *= 0x1p-830;
            em *= 0x1p-830;
            kscale += 830;
        }
    }
    return normalized(kp + ep, kscale);
}

/** e^-x I_nu (if want_i) and e^x K_nu (if want_k), nu >= 0, x > 0, as Wide values. */
void scaled_ik(double nu, double x, Wide& is, Wide& ks, bool want_i, bool want_k) {
    if (nu >= kDebyeOrder) {
        // Debye's uniform expansion with z = x / nu, w = sqrt(1 + z^2), t = 1 / w,
        // eta = w + log(z / (1 + w)): I = e^(nu eta) / (sqrt(2 pi nu) w^(1/2)) sum u_k(t) / nu^k,
        // K = sqrt(pi / (2 nu)) e^(-nu eta) / w^(1/2) sum (-1)^k u_k(t) / nu^k.
        DD z = DD{x, 0.0} / nu;
        DD w = sqrt_dd(z * z + 1.0);
        double t = 1.0 / w.hi;
        double sum_i = 0;
        double sum_k = 0;
        double scale = 1.0;
        for (std::size_t k = 0; k < kDebyeU.size(); ++k) {
            const auto& u = kDebyeU[k];
            double value = u[u.size() - 1];
            for (std::size_t j = u.size() - 1; j-- > 0;) {
                value = std::fma(value, t, u[j]);
            }
            sum_i += value * scale;
            sum_k += ((k & 1U) != 0 ? -value : value) * scale;
            scale /= nu;
        }
        // nu (eta - z) = nu (1 / (w + z) + log(z / (1 + w))).
        // Below 2^-900 z may leave the normal range, and its logarithm is formed from x.
        DD log_ratio = x < 0x1p-900 ? log_dd(x) - log_dd((w + 1.0) * nu) : log_dd(z / (w + 1.0));
        DD eta_minus_z = DD{1.0, 0.0} / (w + z) + log_ratio;
        DD exponent = eta_minus_z * nu;
        DD quarter = log_dd(w) * 0.5;
        is = from_log(exponent - log_dd(2.0 * kPiDd.hi * nu) * 0.5 - quarter + std::log(sum_i));
        ks = from_log(-exponent + log_dd(kPiDd.hi / (2.0 * nu)) * 0.5 - quarter + std::log(sum_k));
        return;
    }
    if (x >= std::fmax(30.0, nu * nu)) {
        // Hankel's asymptotic expansion: e^x K ~ sqrt(pi / (2x)) sum a_k / x^k,
        // e^-x I ~ 1 / sqrt(2 pi x) sum (-1)^k a_k / x^k, a_k = prod (4 nu^2 - (2j - 1)^2) / (k!
        // 8^k).
        double mu4 = 4.0 * nu * nu;
        double term = 1.0;
        double sum_k = 1.0;
        double sum_i = 1.0;
        for (double k = 1; k < 200; ++k) {
            term *= (mu4 - (2.0 * k - 1.0) * (2.0 * k - 1.0)) / (8.0 * k * x);
            sum_k += term;
            sum_i += std::fmod(k, 2.0) != 0 ? -term : term;
            if (std::fabs(term) < 1e-18) {
                break;
            }
        }
        is = normalized(sum_i / std::sqrt(2.0 * kPiDd.hi * x), 0);
        ks = normalized(sum_k * std::sqrt(kPiDd.hi / (2.0 * x)), 0);
        return;
    }
    if (x < kSmallArgument) {
        small_argument_ik(nu, x, is, ks);
        return;
    }
    double n = std::nearbyint(nu);
    double mu = nu - n;
    bool series = x * x <= 4.0 * (nu + 1.0);
    if (series && !want_k) {
        is = power_series_i(nu, x);
        return;
    }
    if (!want_k && x <= kISeriesArgument) {
        is = wide_series_i(nu, x);
        return;
    }
    double k0 = 0;
    double k1 = 0;
    if (x < 1.0) {
        temme_series(mu, x, 0, k0, k1);
        double ex = std::exp(x);
        k0 *= ex;
        k1 *= ex;
    } else {
        steed_fraction(mu, x, k0, k1);
    }
    if (want_k) {
        ks = upward_k(mu, n, x, k0, k1);
    }
    if (!want_i) {
        return;
    }
    if (series) {
        is = power_series_i(nu, x);
        return;
    }
    // I_(nu+1) / I_nu by its continued fraction (modified Lentz, in double-double: it takes
    // about x steps).
    // Every a_k and b_k is positive: no guards.
    detail::Lentz<DD, false> fraction{
        {detail::kLentzTiny, 0.0}, {detail::kLentzTiny, 0.0}, {0.0, 0.0}};
    for (double k = 1; k < 1e6; ++k) {
        if (fraction.step({1.0, 0.0}, two_sum(nu, k) * 2.0 / x, 1e-20)) {
            break;
        }
    }
    double ratio = to_double(fraction.f); // I_(nu+1) / I_nu; Lentz absorbs the leading tiny
    // Downward recurrence I_(k-1) = (2k / x) I_k + I_(k+1) from nu to mu, starting from I_nu = 1.
    // Both recurrences run in double-double: up to 50 steps would otherwise accumulate one
    // rounding each.
    DD iv_dd{1.0, 0.0};
    DD ip_dd{ratio, 0.0};
    double rescale = 0;
    for (double k = n; k >= 1; --k) {
        DD next = (two_sum(mu, k) * 2.0) / x * iv_dd + ip_dd;
        ip_dd = iv_dd;
        iv_dd = next;
        if (std::fabs(iv_dd.hi) > 1e250) {
            iv_dd = iv_dd * 0x1p-830;
            ip_dd = ip_dd * 0x1p-830;
            rescale += 830;
        }
    }
    double iv = to_double(iv_dd);
    double f = mu / x + to_double(ip_dd / iv_dd); // I'_mu / I_mu
    // Wronskian I K' - I' K = -1/x with K' = mu K / x - K_(mu+1), in scaled form.
    double kd = mu * k0 / x - k1;
    double is_mu = (1.0 / x) / (f * k0 - kd);
    // I_nu = I_mu (I_nu / I_mu), and I_nu / I_mu = 1 / (iv 2^rescale).
    is = normalized(is_mu / iv, -rescale);
}

/** The requested form of a scaled value w (e^-|x| I or e^x K): plain, scaled, or a logarithm of
 * either. `sign` is +1 for I and -1 for K. */
double finish(Wide w, double x, double sign, bool scaled, bool log) {
    if (log) {
        return w.m < 0 ? kNan : log_of(w, scaled ? 0.0 : x, sign);
    }
    return scaled ? expand(w, 0, 1) : expand(w, x, sign);
}

[[gnu::noinline]] double bessel_i_impl(double nu, double x, bool scaled, bool log) {
    if (std::isnan(nu) || std::isnan(x)) {
        return kNan;
    }
    bool integer = nu == std::floor(nu);
    if (x < 0) {
        if (!integer) {
            return kNan;
        }
        double v = bessel_i_impl(nu, -x, scaled, log);
        bool odd = std::fmod(std::fabs(nu), 2.0) == 1.0;
        if (!odd) {
            return v;
        }
        return log ? kNan : -v;
    }
    if (x == 0) {
        // I_nu(x) ~ (x/2)^nu / Gamma(1 + nu).
        double v = nu == 0               ? 1.0
                   : (nu > 0 || integer) ? 0.0
                                         : std::copysign(kInf, reciprocal_gamma(1.0 + nu));
        return log ? std::log(v) : v;
    }
    if (x == kInf) {
        return scaled && !log ? 0.0 : (scaled ? -kInf : kInf);
    }
    double a = std::fabs(nu);
    Wide is;
    Wide ks;
    scaled_ik(a, x, is, ks, true, nu < 0 && !integer);
    if (nu < 0 && !integer) {
        // I_(-a) = I_a + (2/pi) sin(a pi) K_a; in scaled form the K term carries e^(-2x).
        // The two Wide terms are aligned on the larger exponent; e^(-2x) is applied as a float64
        // factor, the integer exponent difference by ldexp.
        double s = 2.0 * sinpi(a) / kPiDd.hi;
        double kterm = s * ks.m * std::exp(-2.0 * x);
        Wide k_part = normalized(kterm, ks.e);
        double top = std::fmax(k_part.e, is.e);
        double sum = std::ldexp(is.m, static_cast<int>(std::fmax(is.e - top, -1100.0))) +
                     std::ldexp(k_part.m, static_cast<int>(std::fmax(k_part.e - top, -1100.0)));
        is = normalized(sum, top);
    }
    return finish(is, x, 1.0, scaled, log);
}

/** Arguments up to which the float64 kernels of orders 0 and 1 give unscaled values: beyond,
 * e^x leaves the float64 range or I and K come close to its ends. */
constexpr double kOrder01Limit = 700.0;

/**
 * I_N(x) (N = 0, 1) for 0 <= x <= kOrder01Limit, scaled by e^-x when `Scaled`, in float64: the
 * fits of I_N(x) / x^N or e^-x I_N(x) / x^N in x below 8, and from 8 on sqrt(t) P(t) with
 * t = 1/x for the scaled value (times e^x for the unscaled one). Every fit is positive and the
 * rounding of t hardly moves P, so the result is within a few roundings.
 */
template <int N, bool Scaled>
double bessel_i01(double x) {
    if (x < 8.0) {
        if (Scaled) {
            return N == 0 ? detail::piecewise_indexed<kBesselI0Scaled>(x)
                          : x * detail::piecewise_indexed<kBesselI1Scaled>(x);
        }
        return N == 0 ? detail::piecewise_indexed<kBesselI0Small>(x)
                      : x * detail::piecewise_indexed<kBesselI1Small>(x);
    }
    double t = 1.0 / x;
    double p = N == 0 ? detail::piecewise_indexed<kBesselI0Large>(t)
                      : detail::piecewise_indexed<kBesselI1Large>(t);
    double s = std::sqrt(t) * p;
    return Scaled ? s : detail::exp_inline(x) * s;
}

/**
 * K_N(x) (N = 0, 1) for 0 < x <= kOrder01Limit, scaled by e^x when `Scaled`, in float64. Below
 * 1/2, with L = log(x/2) + euler = log x + (euler - log 2) < 0 (no cancellation in the sum),
 * K_0 = x^2/4 P(x^2) - L I_0(x) (two positive terms) and K_1 = 1/x + L I_1(x) - x/4 P(x^2) (the
 * negative terms stay below 0.42 of 1/x); from 1/2 on, sqrt(t) P(t) with t = 1/x for the
 * scaled value (times e^-x for the unscaled one).
 */
template <int N, bool Scaled>
double bessel_k01(double x) {
    if (x < 0.5) {
        double t = x * x;
        double l = std::log(x) + kEulerMinusLn2.hi;
        double i = bessel_i01<N, false>(x);
        double k = N == 0
                       ? std::fma(-l, i, 0.25 * t * detail::piecewise(kBesselK0Small, t))
                       : 1.0 / x + std::fma(l, i, -0.25 * x * detail::piecewise(kBesselK1Small, t));
        return Scaled ? k * detail::exp_inline(x) : k;
    }
    double t = 1.0 / x;
    double p = N == 0 ? detail::piecewise_indexed<kBesselK0Large>(t)
                      : detail::piecewise_indexed<kBesselK1Large>(t);
    double s = std::sqrt(t) * p;
    return Scaled ? s : detail::exp_inline(-x) * s;
}

/** Whether the order-0/1 kernels take (nu, x): nu = 0 or +-1 and 0 < |x| <= kOrder01Limit, or
 * |x| finite for scaled values (nan fails the comparisons). */
template <bool Scaled>
bool order01(double nu, double ax) {
    return (nu == 0 || std::fabs(nu) == 1.0) && ax > 0 &&
           (Scaled ? ax < kInf : ax <= kOrder01Limit);
}

/** I_nu(x) for order01(nu, |x|): I_(-1) = I_1, I_0 even, I_1 odd. */
template <bool Scaled>
double bessel_i_order01(double nu, double x) {
    double ax = std::fabs(x);
    if (nu == 0) {
        return bessel_i01<0, Scaled>(ax);
    }
    double v = bessel_i01<1, Scaled>(ax);
    return x < 0 ? -v : v;
}

/** K_nu(x) for order01(nu, x) and x > 0: K_(-1) = K_1. */
template <bool Scaled>
double bessel_k_order01(double nu, double x) {
    return nu == 0 ? bessel_k01<0, Scaled>(x) : bessel_k01<1, Scaled>(x);
}

/** I_nu(x) of the batched kernels: the order-0/1 kernels inline, other orders out of line. */
template <bool Scaled>
[[gnu::always_inline]] inline double bessel_i_value(double nu, double x) {
    return order01<Scaled>(nu, std::fabs(x)) ? bessel_i_order01<Scaled>(nu, x)
                                             : bessel_i_impl(nu, x, Scaled, false);
}

[[gnu::noinline]] double bessel_k_general(double nu, double x, bool scaled, bool log) {
    if (std::isnan(nu) || std::isnan(x) || x < 0) {
        return kNan;
    }
    if (x == 0) {
        return kInf;
    }
    if (x == kInf) {
        return log ? -kInf : 0.0;
    }
    Wide is;
    Wide ks;
    scaled_ik(std::fabs(nu), x, is, ks, false, true);
    return finish(ks, x, -1.0, scaled, log);
}

/** K_nu(x) of the batched kernels: the order-0/1 kernels inline, other orders out of line. */
template <bool Scaled>
[[gnu::always_inline]] inline double bessel_k_value(double nu, double x) {
    return order01<Scaled>(nu, x) ? bessel_k_order01<Scaled>(nu, x)
                                  : bessel_k_general(nu, x, Scaled, false);
}

} // namespace

double bessel_i(double nu, double x, bool scaled, bool log) {
    if (log) {
        return bessel_i_impl(nu, x, scaled, true);
    }
    return scaled ? bessel_i_value<true>(nu, x) : bessel_i_value<false>(nu, x);
}

double bessel_k(double nu, double x, bool scaled, bool log) {
    if (log) {
        return bessel_k_general(nu, x, scaled, true);
    }
    return scaled ? bessel_k_value<true>(nu, x) : bessel_k_value<false>(nu, x);
}

void bessel_i(const double* nu, const double* x, double* y, std::int64_t n, bool scaled, bool log,
              DomainCount& count) {
    if (log) {
        detail::batch<2>(
            kDomainBesselILog,
            [scaled](double a, double b) { return bessel_i(a, b, scaled, true); }, {nu, x}, y, n,
            count);
    } else if (scaled) {
        detail::batch<2>(
            kDomainBesselIScaled, [](double a, double b) { return bessel_i_value<true>(a, b); },
            {nu, x}, y, n, count);
    } else {
        detail::batch<2>(
            kDomainBesselI, [](double a, double b) { return bessel_i_value<false>(a, b); }, {nu, x},
            y, n, count);
    }
}

void bessel_k(const double* nu, const double* x, double* y, std::int64_t n, bool scaled, bool log,
              DomainCount& count) {
    if (log) {
        detail::batch<2>(
            kDomainBesselKLog,
            [scaled](double a, double b) { return bessel_k(a, b, scaled, true); }, {nu, x}, y, n,
            count);
    } else if (scaled) {
        detail::batch<2>(
            kDomainBesselKScaled, [](double a, double b) { return bessel_k_value<true>(a, b); },
            {nu, x}, y, n, count);
    } else {
        detail::batch<2>(
            kDomainBesselK, [](double a, double b) { return bessel_k_value<false>(a, b); }, {nu, x},
            y, n, count);
    }
}

} // namespace pyst::special
