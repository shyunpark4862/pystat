// SPDX-License-Identifier: MIT
/**
 * @file
 * Gamma, log Gamma and the error functions of complex argument (docs/design/special.md
 * section 15).
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>

#include "special/approx.hpp"
#include "special/batch.hpp"
#include "special/complex_dd.hpp"
#include "special/double_double.hpp"
#include "special/kernels.hpp"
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
    return {detail::scaled_to_double(m.re, e), detail::scaled_to_double(m.im, e)};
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

/** a b + c in complex float64, written out so that no library call handles nan and inf. */
inline void mul_add(double ar, double ai, double br, double bi, double cr, double ci, double& r,
                    double& i) {
    r = std::fma(ar, br, std::fma(-ai, bi, cr));
    i = std::fma(ar, bi, std::fma(ai, br, ci));
}

/**
 * The Taylor polynomial of `grid` at x + i y, which must lie in the grid. Its dependency chain
 * is about a quarter as long as Horner's.
 */
template <int NX, int NY, int T>
Complex taylor_grid(const TaylorGrid<NX, NY, T>& grid, double x, double y) {
    double inverse = 1.0 / grid.step;
    int i = std::min(static_cast<int>((x - grid.x0) * inverse), NX - 1);
    int j = std::min(static_cast<int>((y - grid.y0) * inverse), NY - 1);
    const auto& c = grid.cells[static_cast<std::size_t>(i) * NY + static_cast<std::size_t>(j)];
    // The centre is dyadic and the scale 2 / step a power of two, so s is exact up to the
    // rounding of the difference.
    double scale = 2.0 * inverse;
    double sr = (x - (grid.x0 + (i + 0.5) * grid.step)) * scale;
    double si = (y - (grid.y0 + (j + 0.5) * grid.step)) * scale;
    double s2r = 0;
    double s2i = 0;
    mul_add(sr, si, sr, si, 0.0, 0.0, s2r, s2i);
    double s4r = 0;
    double s4i = 0;
    mul_add(s2r, s2i, s2r, s2i, 0.0, 0.0, s4r, s4i);
    // P = c0 + s Q: the four chains of Q's coefficients c_(k+1), k mod 4, run in powers of s^4,
    // and the constant term is added last, so that the rounding of the largest partial sums
    // stays out of the result.
    std::array<double, 4> pr{};
    std::array<double, 4> pi{};
    constexpr auto kT = static_cast<std::size_t>(T);
    for (std::size_t k = 0; k < 4; ++k) {
        std::size_t top = k + 4 * ((kT - 2 - k) / 4);
        pr[k] = c[1 + top];
        pi[k] = c[kT + 1 + top];
        for (std::size_t m = top; m >= 4;) {
            m -= 4;
            mul_add(pr[k], pi[k], s4r, s4i, c[1 + m], c[kT + 1 + m], pr[k], pi[k]);
        }
    }
    // Q = (A + s^2 C) + s (B + s^2 D).
    double er = 0;
    double ei = 0;
    mul_add(pr[2], pi[2], s2r, s2i, pr[0], pi[0], er, ei);
    double odr = 0;
    double odi = 0;
    mul_add(pr[3], pi[3], s2r, s2i, pr[1], pi[1], odr, odi);
    double qr = 0;
    double qi = 0;
    mul_add(odr, odi, sr, si, er, ei, qr, qi);
    double r = 0;
    double im = 0;
    mul_add(qr, qi, sr, si, c[0], c[kT], r, im);
    return {r, im};
}

/** a b in complex float64. */
inline Complex mul(Complex a, Complex b) {
    double r = 0;
    double i = 0;
    mul_add(a.real(), a.imag(), b.real(), b.imag(), 0.0, 0.0, r, i);
    return {r, i};
}

/** 1 / a in complex float64 (Smith's form, no overflow for the moduli that occur here). */
inline Complex reciprocal_fast(Complex a) {
    double ar = a.real();
    double ai = a.imag();
    if (std::fabs(ar) >= std::fabs(ai)) {
        double t = ai / ar;
        double d = std::fma(ai, t, ar);
        return {1.0 / d, -t / d};
    }
    double t = ar / ai;
    double d = std::fma(ar, t, ai);
    return {t / d, -1.0 / d};
}

/** exp(-z^2) for |Re z^2| < 700, with z^2 exact as a double-double and the low parts applied
 * to first order. */
inline Complex exp_minus_square_fast(double x, double y) {
    DD re = two_prod(y, y) - two_prod(x, x);
    DD im = two_prod(x, y) * -2.0;
    double m = std::exp(re.hi);
    m = std::fma(m, re.lo, m);
    double s = std::sin(im.hi);
    double c = std::cos(im.hi);
    // cos(h + l) = cos h - l sin h, sin(h + l) = sin h + l cos h.
    double cr = std::fma(-im.lo, s, c);
    double ci = std::fma(im.lo, c, s);
    return {m * cr, m * ci};
}

/** Whether 0 <= x, y < 8 (the grid of erfcx). */
inline bool in_erfcx_grid(double x, double y) {
    return x < 8.0 && y < 8.0;
}

/** erfcx(z) for z = x + i y in the grid, y of either sign (erfcx(conj z) = conj erfcx(z)). */
inline Complex erfcx_grid(double x, double y) {
    Complex w = taylor_grid(kErfcxGrid, x, std::fabs(y));
    return std::signbit(y) ? std::conj(w) : w;
}

/** erf(z) for |z| < 1 from its Maclaurin series in z^2. */
inline Complex erf_maclaurin(Complex z) {
    double wr = 0;
    double wi = 0;
    mul_add(z.real(), z.imag(), z.real(), z.imag(), 0.0, 0.0, wr, wi);
    constexpr std::size_t kTerms = kErfMaclaurin.size();
    double pr = kErfMaclaurin[kTerms - 1];
    double pi = 0;
    for (std::size_t k = kTerms - 1; k-- > 0;) {
        mul_add(pr, pi, wr, wi, kErfMaclaurin[k], 0.0, pr, pi);
    }
    return mul(z, {pr, pi});
}

/** erfc(z) for Re z >= 0 in the grid: exp(-z^2) erfcx(z). */
inline Complex erfc_grid(double x, double y) {
    return mul(exp_minus_square_fast(x, y), erfcx_grid(x, y));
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
    if (x >= 0.5 && x < 8.5 && std::fabs(y) < 8.0) {
        // Gamma = 1 / (1/Gamma), the entire function from its Taylor grid.
        Complex r = reciprocal_fast(taylor_grid(kRgammaGrid, x, std::fabs(y)));
        return std::signbit(y) ? std::conj(r) : r;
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
    if (std::norm(z) < 1.0) {
        return erf_maclaurin(z);
    }
    if (in_erfcx_grid(z.real(), std::fabs(z.imag()))) {
        // 1 - erfc cancels by at most a factor of about 1.4 outside the unit disc.
        Complex c = erfc_grid(z.real(), z.imag());
        return {1.0 - c.real(), -c.imag()};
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
    double ax = std::fabs(z.real());
    double ay = std::fabs(z.imag());
    if (in_erfcx_grid(ax, ay)) {
        if (!std::signbit(z.real())) {
            return erfc_grid(z.real(), z.imag());
        }
        // erfc(z) = 2 - erfc(-z).
        Complex c = erfc_grid(-z.real(), -z.imag());
        return {2.0 - c.real(), -c.imag()};
    }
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
    double ax = std::fabs(z.real());
    double ay = std::fabs(z.imag());
    if (in_erfcx_grid(ax, ay)) {
        if (!std::signbit(z.real())) {
            return erfcx_grid(z.real(), z.imag());
        }
        // erfcx(z) = 2 exp(z^2) - erfcx(-z); exp(-(y + i x)^2) = conj(exp(z^2)).
        Complex e2 = exp_minus_square_fast(z.imag(), z.real());
        Complex rest = erfcx_grid(-z.real(), -z.imag());
        return {2.0 * e2.real() - rest.real(), -2.0 * e2.imag() - rest.imag()};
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
