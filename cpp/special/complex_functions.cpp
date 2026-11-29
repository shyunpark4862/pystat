// SPDX-License-Identifier: MIT
/**
 * @file
 * Gamma, log Gamma and the error functions of complex argument (docs/design/special.md
 * section 15).
 */

#include <cmath>
#include <complex>
#include <limits>

#include "special/approx.hpp"
#include "special/batch.hpp"
#include "special/complex_dd.hpp"
#include "special/double_double.hpp"
#include "special/special.hpp"

namespace pyst::special {

namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
const Complex kComplexNan{kNan, kNan};

ComplexDd lift(Complex z) {
    return {{z.real(), 0.0}, {z.imag(), 0.0}};
}

Complex lower(ComplexDd z) {
    return {to_double(z.re), to_double(z.im)};
}

/** m 2^e rounded once to complex float64. */
Complex lower(ComplexDd m, int e) {
    return {std::ldexp(to_double(m.re), e), std::ldexp(to_double(m.im), e)};
}

ComplexDd conj(ComplexDd z) {
    return {z.re, -z.im};
}

/** c1 w + sum c_k w^k, the series of log Gamma around 1 or 2 (|w| <= 1/4). */
template <std::size_t N>
Complex lgamma_series(Complex w, double c1, const std::array<double, N>& c) {
    Complex s = c[N - 1];
    for (std::size_t k = N - 1; k-- > 0;) {
        s = s * w + c[k];
    }
    return (s * w + c1) * w;
}

/** sinh t for t >= 0 in double-double. */
DD sinh_dd(DD t) {
    if (t.hi < 0.5) {
        DD t2 = t * t;
        DD term = t;
        DD s = t;
        for (double n = 1; n < 30; ++n) {
            term = term * t2 / ((2 * n) * (2 * n + 1));
            s = s + term;
            if (std::fabs(term.hi) < 1e-34 * std::fabs(s.hi)) {
                break;
            }
        }
        return s;
    }
    DD e = exp_dd(t);
    return (e - DD{1.0, 0.0} / e) * 0.5;
}

/** The principal log sin(pi z) for z = x + i y with y >= 0 (y = +0 gives the limit from
 * above). */
ComplexDd log_sinpi(double x, double y) {
    DD s{0.0, 0.0};
    DD c{0.0, 0.0};
    sincospi_dd(x, s, c);
    if (y == 0) {
        // sin(pi x) is real; from above, its argument is pi with the sign of cos(pi x) when it
        // is negative.
        DD arg = s.hi < 0 ? (c.hi < 0 || std::signbit(c.hi) ? -kPiDd : kPiDd) : DD{0.0, 0.0};
        return {log_dd(s.hi < 0 ? -s : s), arg};
    }
    DD t = kPiDd * y;
    if (t.hi > 30) {
        // |sin(pi z)|^2 = sin^2(pi x) + sinh^2(pi y) = sinh^2(pi y) (1 + O(e^-2 pi y)).
        return {t - kLn2, atan2_dd(c, s)};
    }
    DD sh = sinh_dd(t);
    DD ch = sqrt_dd(sh * sh + 1.0);
    // log hypot(sin, sinh), scaled by a power of two so that the squares stay normal near poles.
    int e = std::ilogb(std::fmax(std::fabs(s.hi), sh.hi));
    double down = std::ldexp(1.0, -e);
    DD sd = s * down;
    DD shd = sh * down;
    DD modulus = log_dd(sd * sd + shd * shd) * 0.5 + kLn2 * static_cast<double>(e);
    return {modulus, atan2_dd(c * sh, s * ch)};
}

ComplexDd lgamma_upper(DD x, double y);

/** log Gamma(z) for Re z >= 0.1 by Stirling's series after shifting |z| to at least 15. */
ComplexDd lgamma_stirling(DD x, double y) {
    double r = std::hypot(x.hi, y);
    double n = r < 15.0 ? std::ceil(15.0 - x.hi) : 0.0;
    ComplexDd t{x + n, {y, 0.0}};
    ComplexDd l = (t - ComplexDd{{0.5, 0.0}, {0.0, 0.0}}) * log_cdd(t) - t;
    l.re = l.re + kHalfLogTwoPi;
    // The remainder sum B_2k / (2k (2k - 1) t^(2k - 1)) is below 6e-3 and needs only float64.
    Complex u = 1.0 / lower(t);
    Complex u2 = u * u;
    Complex rem = kStirling[14];
    for (int k = 13; k >= 0; --k) {
        rem = rem * u2 + kStirling[static_cast<std::size_t>(k)];
    }
    l = l + lift(rem * u);
    if (n > 0) {
        // log Gamma(z) = log Gamma(z + n) - sum log(z + k), the sum on the principal branch of
        // each term: the logarithm of the product, corrected by the multiple of 2 pi i that the
        // float64 sum of the arguments shows.
        ComplexDd p{x, {y, 0.0}};
        double args = std::atan2(y, x.hi);
        for (double k = 1; k < n; ++k) {
            p = p * ComplexDd{x + k, {y, 0.0}};
            args += std::atan2(y, x.hi + k);
        }
        ComplexDd lp = log_cdd(p);
        double m = std::nearbyint((args - lp.im.hi) / (2.0 * kPiDd.hi));
        lp.im = lp.im + kPiDd * (2.0 * m);
        l = l - lp;
    }
    return l;
}

/** log Gamma(z) for Im z >= 0 (+0 meaning the limit from above), z not a pole. */
ComplexDd lgamma_upper(DD x, double y) {
    double xd = to_double(x);
    Complex w1((x.hi - 1.0) + x.lo, y);
    if (std::abs(w1) <= 0.25) {
        return lift(lgamma_series(w1, -kEulerDd.hi, kLgammaAroundOne));
    }
    Complex w2((x.hi - 2.0) + x.lo, y);
    if (std::abs(w2) <= 0.25) {
        double c1 = (1.0 - kEulerDd.hi) - kEulerDd.lo;
        return lift(lgamma_series(w2, c1, kLgammaAroundTwo));
    }
    if (xd >= 0.1) {
        return lgamma_stirling(x, y);
    }
    // Reflection on the principal branch (Hare):
    // log Gamma(z) = log pi + 2 pi i floor(x/2 + 1/4) - log sin(pi z) - log Gamma(1 - z),
    // with log Gamma(1 - z) = conj(log Gamma(1 - x + i y)) and 1 - x exact.
    double k = std::floor(0.5 * x.hi + 0.25);
    ComplexDd l{kLogPi, kPiDd * (2.0 * k)};
    l = l - log_sinpi(x.hi, y);
    return l - conj(lgamma_upper(DD{1.0, 0.0} - x, y));
}

bool is_pole(double x, double y) {
    return y == 0 && x <= 0 && x == std::nearbyint(x);
}

/** log Gamma(z) in double-double, with the conjugate symmetry for the lower half plane. */
ComplexDd lgamma_dd(Complex z) {
    if (std::signbit(z.imag())) {
        return conj(lgamma_upper({z.real(), 0.0}, -z.imag()));
    }
    return lgamma_upper({z.real(), 0.0}, z.imag());
}

/**
 * erf(z) by its Taylor series in double-double, summed until a term falls below `tolerance` of the
 * sum. The factor -z^2 / n of each term does not depend on the terms, so one complex product lies
 * on the dependency chain.
 */
ComplexDd erf_taylor(Complex z, double tolerance) {
    ComplexDd zd = lift(z);
    ComplexDd mz2 = -(zd * zd);
    ComplexDd t = zd;
    DDAccumulator re;
    DDAccumulator im;
    re.add(zd.re);
    im.add(zd.im);
    double size = std::norm(z);
    for (double n = 1; n < 2000; ++n) {
        // One reciprocal per divisor serves both parts; the test compares 1-norms, within a
        // factor sqrt 2 of the moduli.
        t = t * (mz2 * (DD{1.0, 0.0} / n));
        ComplexDd term = t * (DD{1.0, 0.0} / (2 * n + 1));
        re.add(term.re);
        im.add(term.im);
        if (n > size && std::fabs(term.re.hi) + std::fabs(term.im.hi) <
                            tolerance * (std::fabs(re.hi) + std::fabs(im.hi))) {
            break;
        }
    }
    return ComplexDd{re.value(), im.value()} * kTwoOverSqrtPiDd;
}

/** erf itself needs the series to float64 accuracy (the remainder is then below 1e-8 ULP); for
 * 1 - erf the series runs to double-double accuracy, since erfc cancels by e^(-2 Re z^2). */
constexpr double kErfTolerance = 1e-24;
constexpr double kErfcTolerance = 1e-34;

/** erfcx(z) for Re z >= 0 and |z| >= 3.7 by Laplace's continued fraction
 * sqrt(pi) erfcx(z) = 1 / (z + (1/2) / (z + 1 / (z + (3/2) / (z + ...)))) (modified Lentz). */
ComplexDd erfcx_fraction(Complex z) {
    ComplexDd zd = lift(z);
    ComplexDd f = zd;
    ComplexDd c = zd;
    ComplexDd d{{0.0, 0.0}, {0.0, 0.0}};
    for (double k = 1; k < 5000; ++k) {
        DD a{0.5 * k, 0.0};
        d = reciprocal(zd + d * a);
        c = zd + reciprocal(c) * a;
        ComplexDd delta = c * d;
        f = f * delta;
        if (std::fabs(delta.re.hi - 1.0) + std::fabs(delta.im.hi) < 1e-20) {
            break;
        }
    }
    return reciprocal(f) * kInvSqrtPiDd;
}

/** The Taylor series serves |z| < 8 with Re z <= 3.7: its terms reach e^|z|^2, and erfc = 1 - erf
 * cancels by about e^(-2 Re z^2), both well inside double-double. */
bool taylor_region(Complex z) {
    return std::abs(z) < 8.0 && z.real() <= 3.7;
}

/** exp(-z^2) = m 2^e with z^2 exact in double-double. */
ComplexDd exp_minus_square(Complex z, int& e) {
    DD re = two_prod(z.imag(), z.imag()) - two_prod(z.real(), z.real());
    DD im = two_prod(z.real(), z.imag()) * -2.0;
    return exp_split({re, im}, e);
}

/** erfc(z) = m 2^e for Re z >= 0. */
ComplexDd erfc_right(Complex z, int& e) {
    if (taylor_region(z)) {
        e = 0;
        return ComplexDd{{1.0, 0.0}, {0.0, 0.0}} - erf_taylor(z, kErfcTolerance);
    }
    ComplexDd m = exp_minus_square(z, e);
    return m * erfcx_fraction(z);
}

/** erfcx(z) for Re z >= 0. */
ComplexDd erfcx_right(Complex z) {
    if (!taylor_region(z)) {
        return erfcx_fraction(z);
    }
    int e = 0;
    ComplexDd m = exp_minus_square(z, e);
    ComplexDd one_minus = ComplexDd{{1.0, 0.0}, {0.0, 0.0}} - erf_taylor(z, kErfcTolerance);
    // exp(z^2) = 1 / exp(-z^2).
    ComplexDd inv = reciprocal(m);
    inv = {inv.re * std::ldexp(1.0, -e), inv.im * std::ldexp(1.0, -e)};
    return inv * one_minus;
}

/** Limits of the error functions on the real axis at +-inf; nan elsewhere. */
Complex infinite_erf(Complex z, double at_plus, double at_minus) {
    if (z.imag() == 0 && std::isinf(z.real())) {
        return {z.real() > 0 ? at_plus : at_minus, z.imag()};
    }
    return kComplexNan;
}

} // namespace

Complex log_gamma(Complex z) {
    double x = z.real();
    double y = z.imag();
    if (std::isnan(x) || std::isnan(y) || is_pole(x, y)) {
        return kComplexNan;
    }
    if (std::isinf(x) || std::isinf(y)) {
        return x == kInf && y == 0 ? Complex{kInf, y} : kComplexNan;
    }
    if (y == 0 && x > 0) {
        return {log_gamma(x), y};
    }
    if (y == 0) {
        // On the cut, from above for +0 and from below for -0: log |Gamma(x)| + i pi floor(x).
        double arg = to_double(kPiDd * std::floor(x));
        return {log_gamma(x), std::signbit(y) ? -arg : arg};
    }
    return lower(lgamma_dd(z));
}

Complex gamma(Complex z) {
    double x = z.real();
    double y = z.imag();
    if (std::isnan(x) || std::isnan(y) || is_pole(x, y)) {
        return kComplexNan;
    }
    if (std::isinf(x) || std::isinf(y)) {
        return x == kInf && y == 0 ? Complex{kInf, y} : kComplexNan;
    }
    if (y == 0) {
        return {gamma(x), y};
    }
    int e = 0;
    ComplexDd m = exp_split(lgamma_dd(z), e);
    return lower(m, e);
}

Complex erf(Complex z) {
    if (!std::isfinite(z.real()) || !std::isfinite(z.imag())) {
        return infinite_erf(z, 1.0, -1.0);
    }
    if (std::signbit(z.real())) {
        return -erf(-z);
    }
    if (taylor_region(z)) {
        return lower(erf_taylor(z, kErfTolerance));
    }
    int e = 0;
    ComplexDd m = erfc_right(z, e);
    // erf = 1 - erfc; where erfc overflows so does erf.
    Complex c = lower(m, e);
    if (!std::isfinite(c.real()) || !std::isfinite(c.imag()) || e > 900) {
        return Complex{1.0, 0.0} - c;
    }
    ComplexDd value = ComplexDd{{1.0, 0.0}, {0.0, 0.0}} -
                      ComplexDd{{std::ldexp(m.re.hi, e), std::ldexp(m.re.lo, e)},
                                {std::ldexp(m.im.hi, e), std::ldexp(m.im.lo, e)}};
    return lower(value);
}

Complex erfc(Complex z) {
    if (!std::isfinite(z.real()) || !std::isfinite(z.imag())) {
        return infinite_erf(z, 0.0, 2.0);
    }
    int e = 0;
    if (!std::signbit(z.real())) {
        return lower(erfc_right(z, e), e);
    }
    // erfc(z) = 2 - erfc(-z).
    ComplexDd m = erfc_right(-z, e);
    if (e > 900) {
        return Complex{2.0, 0.0} - lower(m, e);
    }
    ComplexDd scaled{{std::ldexp(m.re.hi, e), std::ldexp(m.re.lo, e)},
                     {std::ldexp(m.im.hi, e), std::ldexp(m.im.lo, e)}};
    return lower(ComplexDd{{2.0, 0.0}, {0.0, 0.0}} - scaled);
}

Complex erfcx(Complex z) {
    if (!std::isfinite(z.real()) || !std::isfinite(z.imag())) {
        return infinite_erf(z, 0.0, kInf);
    }
    if (!std::signbit(z.real())) {
        return lower(erfcx_right(z));
    }
    // erfcx(z) = 2 exp(z^2) - erfcx(-z).
    int e = 0;
    ComplexDd m = exp_minus_square(z, e);
    ComplexDd inv = reciprocal(m) * 2.0;
    ComplexDd rest = erfcx_right(-z);
    if (-e > 900 || -e < -900) {
        return lower(inv, -e) - lower(rest);
    }
    ComplexDd two_exp{{std::ldexp(inv.re.hi, -e), std::ldexp(inv.re.lo, -e)},
                      {std::ldexp(inv.im.hi, -e), std::ldexp(inv.im.lo, -e)}};
    return lower(two_exp - rest);
}

void gamma(const Complex* z, Complex* w, std::int64_t n, DomainCount& count) {
    detail::batch_complex(kDomainGammaComplex, [](Complex a) { return gamma(a); }, z, w, n, count);
}

void log_gamma(const Complex* z, Complex* w, std::int64_t n, DomainCount& count) {
    detail::batch_complex(
        kDomainLogGammaComplex, [](Complex a) { return log_gamma(a); }, z, w, n, count);
}

void erf(const Complex* z, Complex* w, std::int64_t n, DomainCount& count) {
    detail::batch_complex(kDomainErfComplex, [](Complex a) { return erf(a); }, z, w, n, count);
}

void erfc(const Complex* z, Complex* w, std::int64_t n, bool scaled, DomainCount& count) {
    if (scaled) {
        detail::batch_complex(
            kDomainErfcScaledComplex, [](Complex a) { return erfcx(a); }, z, w, n, count);
    } else {
        detail::batch_complex(
            kDomainErfcComplex, [](Complex a) { return erfc(a); }, z, w, n, count);
    }
}

} // namespace pyst::special
