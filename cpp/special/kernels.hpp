// SPDX-License-Identifier: MIT
/**
 * @file
 * Inline float64 building blocks of the kernels: branch-free evaluation of the piecewise
 * polynomials of approx.inc, a sine and cosine that inline into the element loops, and a
 * logarithm and exponential with about 70 bits, enough for a float64 result within 0.51 ULP
 * where the full double-double of exp_dd and log_dd is not needed.
 */

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "special/approx.hpp"
#include "special/double_double.hpp"

namespace pyst::special::detail {

/** A non-positive integer: a pole of Gamma, and a parameter at which a hypergeometric series
 * terminates or has a pole. */
inline bool is_pole(double x) {
    return x <= 0 && std::isfinite(x) && x == std::floor(x);
}

/**
 * The piecewise polynomial f at t in [breaks[0], breaks[K]], with the piece chosen by counting
 * break points instead of a loop that exits on a comparison: the inputs of a vector of arguments
 * fall into pieces at random, and the mispredicted exits cost more than the polynomial. Horner's
 * rule evaluates it: its rounding error is about half that of Estrin's scheme on these fits. (The
 * tails of sincos_shifted take Estrin's scheme for its shorter dependency chain: they are small
 * against the leading term, so their rounding hardly reaches the result.)
 */
template <std::size_t K, std::size_t N>
[[nodiscard]] inline double piecewise(const Piecewise<K, N>& f, double t) {
    std::size_t k = 0;
    for (std::size_t i = 1; i < K; ++i) {
        k += t >= f.breaks[i] ? 1U : 0U;
    }
    return f.pieces[k](t);
}

/**
 * The cells of piecewise_indexed: a grid of width `step` from breaks[0] over which every cell
 * lies in one piece, with the piece of each cell. `step` is the smallest gap between breaks;
 * a gap that is not a multiple of it, or more than 512 cells, leave the grid empty.
 */
template <std::size_t K, std::size_t N>
struct PieceGrid {
    double inv_step = 0;
    std::size_t cells = 0;
    std::array<std::uint8_t, 512> piece{};
};

template <std::size_t K, std::size_t N>
constexpr PieceGrid<K, N> piece_grid(const Piecewise<K, N>& f) {
    static_assert(K <= 255);
    PieceGrid<K, N> g;
    double step = f.breaks[1] - f.breaks[0];
    for (std::size_t k = 1; k < K; ++k) {
        step = std::min(step, f.breaks[k + 1] - f.breaks[k]);
    }
    double span = (f.breaks[K] - f.breaks[0]) / step;
    if (!(span <= 512.0)) {
        return g;
    }
    auto cells = static_cast<std::size_t>(span);
    for (std::size_t k = 0; k <= K; ++k) {
        double q = (f.breaks[k] - f.breaks[0]) / step;
        if (q != static_cast<double>(static_cast<std::size_t>(q))) {
            return g;
        }
    }
    std::size_t k = 0;
    for (std::size_t c = 0; c < cells; ++c) {
        while (k + 1 < K && f.breaks[0] + static_cast<double>(c) * step >= f.breaks[k + 1]) {
            ++k;
        }
        g.piece[c] = static_cast<std::uint8_t>(k);
    }
    g.inv_step = 1.0 / step;
    g.cells = cells;
    return g;
}

/** Whether the breaks of a grid are uniform from 0 with a power-of-two reciprocal width: then
 * t / width is exact and its integer part is the piece. */
template <std::size_t K, std::size_t N>
constexpr bool uniform_from_zero(const Piecewise<K, N>& f, const PieceGrid<K, N>& g) {
    if (f.breaks[0] != 0 || g.cells != K || !(g.inv_step >= 1)) {
        return false;
    }
    double p = 1;
    while (p < g.inv_step) {
        p *= 2;
    }
    return p == g.inv_step;
}

/**
 * The piece of t in F, as piecewise counts it, read from a grid instead of counting the K - 1
 * break points: the grid cell of t (rounded, so possibly a neighbour) gives a piece that one
 * comparison with each of its two break points corrects. Breaks uniform from 0 with a
 * power-of-two width need no table and no correction, so that loops of them vectorize.
 */
template <const auto& F>
[[nodiscard]] inline std::size_t piece_index(double t) {
    static constexpr auto kGrid = piece_grid(F);
    constexpr std::size_t K = F.pieces.size();
    static_assert(kGrid.cells != 0);
    double u = (t - F.breaks[0]) * kGrid.inv_step;
    u = std::fmin(std::fmax(u, 0.0), static_cast<double>(kGrid.cells - 1));
    if constexpr (uniform_from_zero(F, kGrid)) {
        return static_cast<std::size_t>(u);
    } else {
        std::size_t k = kGrid.piece[static_cast<std::size_t>(u)];
        // Both comparisons are evaluated (& instead of &&; both break points exist), so that the
        // test of k compiles to no branch: mixed pieces would mispredict it.
        k -= static_cast<std::size_t>((k > 0) & (t < F.breaks[k]));
        k += static_cast<std::size_t>((k + 1 < K) & (t >= F.breaks[k + 1]));
        return k;
    }
}

/** The evaluation schemes of a polynomial piece. */
enum class Scheme {
    /** Horner's rule. */
    Horner,
    /** Estrin's scheme (pyst::estrin): the shortest dependency chain, about twice the rounding
     * error of Horner's rule on these fits. */
    Estrin,
    /** Horner's rule on the lower and the upper half of the coefficients, the upper half times
     * s^(N/2) added last (split_horner): half the dependency chain of Horner's rule, with its
     * rounding where the terms decrease, since the upper half is then small. */
    Split,
};

/** The polynomial p at t by Scheme::Split; N / 2 is a power of two. */
template <std::size_t N>
[[nodiscard]] inline double split_horner(const Polynomial<N>& p, double t) {
    constexpr std::size_t kHalf = N / 2;
    static_assert(kHalf >= 1 && (kHalf & (kHalf - 1)) == 0);
    double s = (t - p.mid) * p.scale;
    double lo = p.c[kHalf - 1];
    for (std::size_t i = kHalf - 1; i-- > 0;) {
        lo = std::fma(lo, s, p.c[i]);
    }
    double hi = p.c[N - 1];
    for (std::size_t i = N - 1; i-- > kHalf;) {
        hi = std::fma(hi, s, p.c[i]);
    }
    double power = s;
    for (std::size_t e = 1; e < kHalf; e *= 2) {
        power *= power;
    }
    return std::fma(hi, power, lo);
}

/**
 * piecewise(F, t) with the piece from piece_index: the same piece, so the same bits with
 * Scheme::Horner. The other schemes shorten the dependency chain, which lets the elements of a
 * loop overlap, for kernels whose error budget has room for their roundings.
 */
template <const auto& F, Scheme S = Scheme::Horner>
[[nodiscard]] inline double piecewise_indexed(double t) {
    static constexpr auto kGrid = piece_grid(F);
    if constexpr (kGrid.cells == 0) {
        static_assert(S == Scheme::Horner);
        return piecewise(F, t);
    } else {
        const auto& p = F.pieces[piece_index<F>(t)];
        if constexpr (S == Scheme::Estrin) {
            return p.estrin(t);
        } else if constexpr (S == Scheme::Split) {
            return split_horner(p, t);
        } else {
            return p(t);
        }
    }
}

/** 4 / pi, the reduction factor of sincos_shifted and its variants. */
inline constexpr double kFourOverPi = 0x1.45f306dc9c883p0;
/** pi/4 = kPiOver4A + kPiOver4B + kPiOver4C: 33 bits, the remaining 20 bits of kPiDd.hi / 4, and
 * kPiDd.lo / 4. The first two are short enough that j times them is exact for |j| < 2^20. */
inline constexpr double kPiOver4A = 0x1.921fb544p-1;
inline constexpr double kPiOver4B = kPiDd.hi * 0.25 - kPiOver4A;
inline constexpr double kPiOver4C = kPiDd.lo * 0.25;
/** 2^18 pi: below it the reductions by kPiOver4A and kPiOver4B are exact. */
inline constexpr double kSincosReductionLimit = 0x1.921fb54442d18p19;

/** sin and cos of k pi/2 + r from sr = sin r and cr = cos r, by the quadrant of k. */
inline void sincos_quadrant(double k, double sr, double cr, double& s, double& c) {
    auto q = static_cast<std::int64_t>(k) & 3;
    double s0 = (q & 1) != 0 ? cr : sr;
    double c0 = (q & 1) != 0 ? sr : cr;
    s = (q & 2) != 0 ? -s0 : s0;
    c = ((q + 1) & 2) != 0 ? -c0 : c0;
}

/** sincos_shifted for large |x|, out of line to keep the reduced path short. */
[[gnu::noinline]] inline void sincos_shifted_large(double x, int m, double& s, double& c) {
    double sx = 0;
    double cx = 0;
    __sincos(x, &sx, &cx);
    double sm = 0;
    double cm = 0;
    __sincospi(0.25 * m, &sm, &cm);
    s = sx * cm - cx * sm;
    c = cx * cm + sx * sm;
}

/**
 * sin(x - m pi/4) and cos(x - m pi/4) for finite x and a small integer m, within about one ULP
 * (for |x| >= pi/2 when m is odd). Below 2^18 pi the argument is reduced by Cody and Waite's
 * method to x - m pi/4 = k pi/2 + r, r = x - (2k + m) pi/4 with |r| <= pi/4 kept as a
 * double-double (pi/4 in three parts from kPiDd, the first two short enough that 2k + m times
 * them is exact); then sin r = r + r^3 P(r^2) and cos r = 1 + r^2 Q(r^2) with the low part of r
 * applied to first order and the small parts summed before the leading term, and the quadrant
 * of k. The shift is part of the reduction, so it never rounds. Larger arguments use the
 * library's sincos of x and the angle-difference formulas.
 */
inline void sincos_shifted(double x, int m, double& s, double& c);

/** sincos_shifted for |x| < kSincosReductionLimit, without a branch, so that loops of it
 * vectorize. */
inline void sincos_reduced(double x, int m, double& s, double& c) {
    auto shift = static_cast<double>(m);
    double k = std::nearbyint((x * kFourOverPi - shift) * 0.5);
    double j = 2.0 * k + shift;
    double r1 = x - j * kPiOver4A;
    double b = -j * kPiOver4B;
    double h0 = r1 + b;
    double v = h0 - r1;
    double e = ((r1 - (h0 - v)) + (b - v)) - j * kPiOver4C;
    // j kPiOver4C reaches 1e-11: renormalize so that the low part is below half an ULP of h.
    double h = h0 + e;
    double l = e - (h - h0);
    double h2 = h * h;
    double sr = h + std::fma(h * h2, kSinTail.pieces[0].estrin(h2), std::fma(-0.5 * h2, l, l));
    double cr = 1.0 + std::fma(h2, kCosTail.pieces[0].estrin(h2), -h * l);
    sincos_quadrant(k, sr, cr, s, c);
}

inline void sincos_shifted(double x, int m, double& s, double& c) {
    if (!(std::fabs(x) < kSincosReductionLimit)) {
        sincos_shifted_large(x, m, s, c);
        return;
    }
    sincos_reduced(x, m, s, c);
}

/**
 * sin(x - m pi/4) and cos(x - m pi/4) for pi/2 <= x < kSincosReductionLimit (m = `shift`, a
 * small integer) with an absolute error of about one ulp of 1, enough where the result is
 * measured against a modulus or added to larger terms: Cody and Waite's reduction to
 * h = x - (2k + m) pi/4 with pi/4 in the three parts of sincos_shifted (the first short enough
 * that 2k + m times it is exact, so x minus that product is exact too), the later parts applied by
 * one fused multiply-add each, and its polynomials; the quadrant of k. No branch, so that loops
 * of it vectorize.
 */
inline void sincos_modulus_reduced(double x, double shift, double& s, double& c) {
    double k = std::nearbyint((x * kFourOverPi - shift) * 0.5);
    double j = 2.0 * k + shift;
    double h = std::fma(-j, kPiOver4C, std::fma(-j, kPiOver4B, x - j * kPiOver4A));
    double h2 = h * h;
    double sr = std::fma(h * h2, kSinTail.pieces[0].estrin(h2), h);
    double cr = std::fma(h2, kCosTail.pieces[0].estrin(h2), 1.0);
    sincos_quadrant(k, sr, cr, s, c);
}

/** sincos_modulus_reduced for x >= pi/2, larger x by sincos_shifted. */
inline void sincos_modulus(double x, int m, double& s, double& c) {
    if (!(x < kSincosReductionLimit)) {
        sincos_shifted(x, m, s, c);
        return;
    }
    sincos_modulus_reduced(x, static_cast<double>(m), s, c);
}

/** sin x and cos x for finite x, within about one ULP (sincos_shifted with m = 0). */
inline void sincos(double x, double& s, double& c) {
    sincos_shifted(x, 0, s, c);
}

/**
 * log x for finite x > 0 as a double-double with an absolute error below 5e-21 (relative only
 * away from x = 1). x = 2^e m with m in [1, 2); the 7 leading fraction bits of m select c, an 8-bit
 * approximation of 1/m, so that r = m c - 1 is exact and |r| < 0.0056; then
 * log x = e log 2 - log c + r + (log1p(r) - r), the last term by its Taylor series to r^9 in
 * float64 (below 2^-15, so it rounds below 4e-21).
 */
inline DD log_ext(double x) {
    double scale = 0;
    if (x < 0x1p-1022) {
        x *= 0x1p54;
        scale = -54;
    }
    auto bits = std::bit_cast<std::uint64_t>(x);
    double e = static_cast<double>(static_cast<std::int64_t>(bits >> 52U) - 1023) + scale;
    auto i = static_cast<std::size_t>((bits >> 45U) & 127U);
    double m = std::bit_cast<double>((bits & 0x000fffffffffffffULL) | 0x3ff0000000000000ULL);
    double r = std::fma(m, kLogTableC[i], -1.0);
    double q = std::fma(
        r,
        std::fma(
            r,
            std::fma(
                r,
                std::fma(r,
                         std::fma(r, std::fma(r, std::fma(r, 1.0 / 9.0, -1.0 / 8.0), 1.0 / 7.0),
                                  -1.0 / 6.0),
                         1.0 / 5.0),
                -1.0 / 4.0),
            1.0 / 3.0),
        -0.5);
    q *= r * r;
    DD a = two_prod(e, kLn2.hi);
    DD b = two_sum(a.hi, kLogTableHi[i]);
    DD u = two_sum(b.hi, r);
    double low = ((a.lo + e * kLn2.lo) + (b.lo + kLogTableLo[i])) + (u.lo + q);
    return quick_two_sum(u.hi, low);
}

/** |u| below which log1p_ext takes the series of log1p itself. */
inline constexpr double kLog1pSeries = 0x1p-9;

/**
 * The steps of log1p_ext after the sum: log s + d for a normal positive s (d to first order),
 * or, where `series` holds, the series of log1p(u) + d with no exponent or table term.
 */
inline DD log1p_sum(double s, double u, double d, bool series) {
    auto bits = std::bit_cast<std::uint64_t>(s);
    double e = static_cast<double>(static_cast<std::int64_t>(bits >> 52U) - 1023);
    auto i = static_cast<std::size_t>((bits >> 45U) & 127U);
    double m = std::bit_cast<double>((bits & 0x000fffffffffffffULL) | 0x3ff0000000000000ULL);
    double r = series ? u : std::fma(m, kLogTableC[i], -1.0);
    e = series ? 0.0 : e;
    double table_hi = series ? 0.0 : kLogTableHi[i];
    double table_lo = series ? 0.0 : kLogTableLo[i];
    double q = std::fma(
        r,
        std::fma(
            r,
            std::fma(
                r,
                std::fma(r,
                         std::fma(r, std::fma(r, std::fma(r, 1.0 / 9.0, -1.0 / 8.0), 1.0 / 7.0),
                                  -1.0 / 6.0),
                         1.0 / 5.0),
                -1.0 / 4.0),
            1.0 / 3.0),
        -0.5);
    q *= r * r;
    DD a = two_prod(e, kLn2.hi);
    DD b = two_sum(a.hi, table_hi);
    DD v = two_sum(b.hi, r);
    double low = ((a.lo + e * kLn2.lo) + (b.lo + table_lo)) + (v.lo + q);
    DD l = quick_two_sum(v.hi, low);
    return {l.hi, l.lo + d};
}

/**
 * log(1 + u) for u > -1 with 1 + u below the overflow, as a double-double of about 70 bits, in
 * the operations of log_ext: 1 + u = s + d exactly (two-sum) and log_ext's reduction of s, with
 * d / s added to first order. log_ext's error is absolute, so for |u| < 2^-9 the reduction is
 * replaced without a branch by r = u with no exponent or table term: the same polynomial is then
 * the series of log1p (its remainder below 2^-75 of the result). From 2^-9 on the absolute error
 * stays below 2^-58 of the result.
 */
inline DD log1p_ext(double u) {
    DD s = two_sum(1.0, u);
    bool series = std::fabs(u) < kLog1pSeries;
    return log1p_sum(s.hi, u, series ? 0.0 : s.lo / s.hi, series);
}

/** 64 / log 2, for the reduction of exp_ext_dd and its vector forms. */
inline constexpr double kInvLn2x64 = 0x1.71547652b82fep0 * 64.0;
/** log 2 / 64 in three parts: 33 bits, the next bits of kLn2.hi / 64 (both short enough that the
 * reduction's k times them is exact), and kLn2.lo / 64. */
inline constexpr double kLn2Over64A = 0x1.62e42fefap-7;
inline constexpr double kLn2Over64B = (kLn2.hi - 0x1.62e42fefap-1) * 0x1p-6;
inline constexpr double kLn2Over64C = kLn2.lo * 0x1p-6;

/**
 * exp(a) of a double-double, rounded to float64 once, within about 0.51 ULP for results in the
 * normal range. a = k log 2 / 64 + t + l with |t| <= log 2 / 128 (log 2 / 64 in three parts, the
 * first two short enough that k times them is exact); exp(a) = 2^(k / 64) (1 + p) with
 * p = expm1(t + l) = t + t^2 P(t) + l (1 + t), P by Taylor's series to t^7 (the remainder is below
 * 3e-20), and 2^(j / 64) as the double-double of exp_dd's table. Overflow gives inf; results below
 * the normal range are rounded twice.
 */
inline DD exp_ext_dd(DD a);

inline double exp_ext(DD a) {
    return to_double(exp_ext_dd(a));
}

/** exp_ext as the double-double before its rounding (about 70 bits), for sums such as 1 - P. */
inline DD exp_ext_dd(DD a) {
    if (!(a.hi < 709.79)) {
        return {a.hi > 0 ? std::numeric_limits<double>::infinity() : a.hi, 0.0};
    }
    if (a.hi < -745.2) {
        return {0.0, 0.0};
    }
    double kd = std::nearbyint(a.hi * kInvLn2x64);
    double rh = a.hi - kd * kLn2Over64A;
    DD r = two_sum(rh, -kd * kLn2Over64B);
    double t = r.hi;
    double l = r.lo + (a.lo - kd * kLn2Over64C);
    double poly = std::fma(
        t,
        std::fma(t,
                 std::fma(t, std::fma(t, std::fma(t, 1.0 / 5040.0, 1.0 / 720.0), 1.0 / 120.0),
                          1.0 / 24.0),
                 1.0 / 6.0),
        0.5);
    double p = t + std::fma(t * t, poly, l * (1.0 + t));
    auto k = static_cast<std::int64_t>(kd);
    auto j = static_cast<std::size_t>(k & 63);
    auto n = (k - static_cast<std::int64_t>(j)) / 64;
    double th = kExp2CoarseHi[j];
    DD y = quick_two_sum(th, std::fma(th, p, kExp2CoarseLo[j] * (1.0 + p)));
    if (n > -1000 && n < 1024) {
        double scale = std::bit_cast<double>(static_cast<std::uint64_t>(n + 1023) << 52U);
        return {y.hi * scale, y.lo * scale};
    }
    return {std::ldexp(to_double(y), static_cast<int>(n)), 0.0};
}

/** exp(t) = m 2^n as exp_inline forms it: m = 2^(j/64) e^r, rounded once, and n = k >> 6. */
struct ExpParts {
    double m;
    std::int64_t n;
};

/**
 * The parts of exp(t) for -746 <= t <= 708: t = k log 2 / 64 + r with log 2 / 64 in the three
 * parts of exp_ext_dd, e^r = 1 + q by Taylor's series to r^6 (|r| <= log 2 / 128, remainder
 * below 3e-20), and 2^(j/64) as the double-double of exp_dd's table, its low part added with q so
 * that m rounds about once. Inline and without a branch.
 */
inline ExpParts exp_parts(double t) {
    double kd = std::nearbyint(t * kInvLn2x64);
    double r = std::fma(-kd, kLn2Over64A, t);
    r = std::fma(-kd, kLn2Over64B, r);
    r = std::fma(-kd, kLn2Over64C, r);
    double poly = std::fma(
        r, std::fma(r, std::fma(r, std::fma(r, 1.0 / 720.0, 1.0 / 120.0), 1.0 / 24.0), 1.0 / 6.0),
        0.5);
    double q = std::fma(r * r, poly, r);
    auto k = static_cast<std::int64_t>(kd);
    auto j = static_cast<std::size_t>(k & 63);
    double table = kExp2CoarseHi[j];
    return {table + std::fma(table, q, kExp2CoarseLo[j]), k >> 6};
}

/** 2^n for -1022 <= n <= 1023, from its exponent bits. */
inline double pow2(std::int64_t n) {
    return std::bit_cast<double>(static_cast<std::uint64_t>(n + 1023) << 52U);
}

/**
 * exp(t) for |t| <= 708 within about 0.52 ULP, inline and without a branch, for kernels that
 * cannot afford a library call per element: m 2^n of exp_parts, 2^n a normal number in this
 * range.
 */
inline double exp_inline(double t) {
    ExpParts p = exp_parts(t);
    return p.m * pow2(p.n);
}

/**
 * exp(t) f for -746 <= t <= 708 and f within [2^-200, 2^200], inline and without a branch: m f
 * is scaled by 2^n in two halves, each a normal number, so that a result in the subnormal range
 * rounds once. In the normal range it is exp_inline(t) f, bit for bit.
 */
inline double exp_inline_times(double t, double f) {
    ExpParts p = exp_parts(t);
    std::int64_t half = p.n / 2;
    return p.m * f * pow2(half) * pow2(p.n - half);
}

/** log_ext of a double-double a > 0: the low part enters to first order. */
inline DD log_ext(DD a) {
    return log_ext(a.hi) + a.lo / a.hi;
}

/**
 * The float64 nearest to m 2^e: rounded once where 2^e is a normal number (the product of a
 * float64 and a normal power of two rounds as ldexp does), by ldexp otherwise.
 */
inline double scaled_to_double(DD m, int e) {
    double v = to_double(m);
    if (e >= -1022 && e <= 1023) {
        return v * std::bit_cast<double>(static_cast<std::uint64_t>(e + 1023) << 52U);
    }
    return std::ldexp(v, e);
}

/**
 * e^z = m 2^e for exponents beyond the float64 range, m = exp_ext_dd(z - e log 2) within about
 * 70 bits. From |e| = 2^20 on, e^z over- or underflows whatever finite factors multiply it: m is 1
 * and e is +-2^20, so that the products of m stay finite and a nan or 0 never comes from inf * 0.
 */
inline DD exp_split(DD z, int& e) {
    double k = std::nearbyint(z.hi / kLn2.hi);
    if (!(std::fabs(k) < 0x1p20)) {
        e = std::isnan(k) ? 0 : (k > 0 ? 1 << 20 : -(1 << 20));
        return {std::isnan(k) ? k : 1.0, 0.0};
    }
    e = static_cast<int>(k);
    return exp_ext_dd(z - kLn2 * k);
}

} // namespace pyst::special::detail
