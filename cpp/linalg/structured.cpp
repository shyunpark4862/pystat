// SPDX-License-Identifier: MIT
/**
 * @file
 * Matrix builders, integer powers, LDL, Cholesky updates, banded and Toeplitz systems
 * (docs/design/linalg.md section 4).
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include <Accelerate/Accelerate.h>

#include <arm_neon.h>

#include "linalg/blas.hpp"
#include "linalg/common.hpp"
#include "linalg/linalg.hpp"

namespace pyst::linalg {

using namespace detail;

namespace {

/** The C-order element pointer of a contiguous array. */
template <class T>
T* at(const NDArray& a) {
    return reinterpret_cast<T*>(a.data());
}

void need_vector(const NDArray& a, const char* function, const char* name) {
    if (a.ndim() < 1) {
        throw ValueError(std::string(function) + ": '" + name +
                         "' must have at least one axis; pass an array of shape (n,)");
    }
}

Shape batch_of_vector(const NDArray& a) {
    return Shape(a.shape().begin(), a.shape().end() - 1);
}

/** c = a b for n x n row-major matrices with leading dimensions lda, ldb and ldc. */
template <class T>
void gemm_plain(std::int64_t n, const T* a, std::int64_t lda, const T* b, std::int64_t ldb, T* c,
                std::int64_t ldc) {
    blas::gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, T(1), a, lda, b, ldb, T(0), c,
               ldc);
}

/** |re| + |im| (|x| for real), LAPACK's cabs1 for pivot comparisons. */
template <class T>
Real<T> abs1(T x) {
    return std::abs(std::real(x)) + std::abs(std::imag(x));
}

/**
 * The rotation of a Cholesky update (hyperbolic for a downdate) that zeros xk against the
 * diagonal entry lkk: r = √(lkk² ± |xk|²), c = lkk / r, s = xk / r. Returns false when the
 * diagonal is not positive (`downdated` false) or the downdate leaves the matrix indefinite
 * (`downdated` true).
 */
template <bool Down, class T>
bool rotation(Real<T> lkk, T xk, Real<T>& r, Real<T>& cs, T& sn, bool& downdated) {
    Real<T> ax = std::abs(xk);
    if (!(lkk > 0)) {
        downdated = false;
        return false;
    }
    Real<T> rr = Down ? (lkk - ax) * (lkk + ax) : lkk * lkk + ax * ax;
    if (!(rr > 0)) {
        downdated = true;
        return false;
    }
    r = std::sqrt(rr);
    cs = lkk / r;
    sn = xk / r;
    return true;
}

/** A rotation applied to an entry a of column k of L and the entry xi of x:
 * a' = c a ± s̄ xi, xi' = c xi − s a. */
template <bool Down, class T>
void rotate_pair(Real<T> cs, T sn, T& a, T& xi) {
    T na = Down ? cs * a - conj_of(sn) * xi : cs * a + conj_of(sn) * xi;
    xi = cs * xi - sn * a;
    a = na;
}

/** Columns per panel of the lower Cholesky update. */
inline constexpr std::int64_t kUpdatePanel = 64;

/**
 * Rank-one update of the lower Cholesky factor l (n x n, C order, in place) by x (destroyed).
 * Rotation k needs the rows above k only, so the columns go in panels of kUpdatePanel: the
 * rotations of a panel come from its diagonal block, then every row below applies them to its
 * contiguous stretch of the panel. Each entry sees the same operations in the same order as in
 * a plain column sweep; rows are independent, so they split over threads without changing a bit.
 */
template <bool Down, class T, class Bad>
void update_lower(T* l, std::int64_t n, T* x, bool parallel, Bad&& bad) {
    std::array<Real<T>, kUpdatePanel> cs{};
    std::array<T, kUpdatePanel> sn{};
    for (std::int64_t k0 = 0; k0 < n; k0 += kUpdatePanel) {
        std::int64_t kb = std::min(kUpdatePanel, n - k0);
        // The diagonal block: rotation k, then its effect on the block's rows below k.
        for (std::int64_t k = k0; k < k0 + kb; ++k) {
            Real<T> r = 0;
            bool downdated = false;
            auto j = static_cast<std::size_t>(k - k0);
            if (!rotation<Down>(std::real(l[k * n + k]), x[k], r, cs[j], sn[j], downdated)) {
                bad(downdated);
            }
            l[k * n + k] = T(r);
            for (std::int64_t i = k + 1; i < k0 + kb; ++i) {
                rotate_pair<Down>(cs[j], sn[j], l[i * n + k], x[i]);
            }
            x[k] = T(0);
        }
        auto rows = [&](std::int64_t lo, std::int64_t hi) {
            for (std::int64_t i = lo; i < hi; ++i) {
                T* row = l + i * n + k0;
                T xi = x[i];
                for (std::int64_t j = 0; j < kb; ++j) {
                    rotate_pair<Down>(cs[static_cast<std::size_t>(j)],
                                      sn[static_cast<std::size_t>(j)], row[j], xi);
                }
                x[i] = xi;
            }
        };
        std::int64_t first = k0 + kb;
        std::int64_t per = std::max<std::int64_t>(1, kBlockElements / kb);
        std::int64_t blocks = (n - first + per - 1) / per;
        if (parallel && blocks > 1) {
            parallel_for(blocks, [&](std::int64_t b) {
                rows(first + b * per, std::min(n, first + (b + 1) * per));
            });
        } else {
            rows(first, n);
        }
    }
}

/**
 * Rank-one update of the upper Cholesky factor u = Lᴴ (n x n, C order, in place) by x
 * (destroyed): column k of L is the conjugate of row k of u, so the column sweep reads and
 * writes contiguous rows.
 */
template <bool Down, class T, class Bad>
void update_upper(T* u, std::int64_t n, T* x, Bad&& bad) {
    for (std::int64_t k = 0; k < n; ++k) {
        Real<T> r = 0;
        Real<T> cs = 0;
        T sn{};
        bool downdated = false;
        if (!rotation<Down>(std::real(u[k * n + k]), x[k], r, cs, sn, downdated)) {
            bad(downdated);
        }
        u[k * n + k] = T(r);
        T* row = u + k * n;
        for (std::int64_t i = k + 1; i < n; ++i) {
            T a = conj_of(row[i]);
            rotate_pair<Down>(cs, sn, a, x[i]);
            row[i] = conj_of(a);
        }
        x[k] = T(0);
    }
}

/**
 * One pass over a tridiagonal band (general storage: ab[0] = du shifted, ab[1] = d, ab[2] = dl;
 * positive definite: ab[0] = d, ab[1] = the subdiagonal): `anorm` gets the 1-norm and `margin`
 * the smallest column dominance, |a[j, j]| (its real part when positive definite) minus the other
 * magnitudes of column j. Returns false when an entry, read or not, is not finite.
 *
 * A margin g > 0 bounds ||A⁻¹||₁ <= 1 / g (Varah's bound for the rows of Aᵀ), so the reciprocal
 * condition number is at least g / anorm and a solve with g >= 200 eps anorm can skip the probes:
 * their bound could not come near the threshold of `judge`.
 */
template <bool PositiveDefinite, class T>
bool tridiagonal_scan(const T* band, std::int64_t n, double& anorm, double& margin, double& sub_low,
                      double& sub_high) {
    // Column j: its diagonal entry and its two neighbours.
    const T* dg = PositiveDefinite ? band : band + n;
    const T* up = PositiveDefinite ? band + n - 1 : band;     // a[j - 1, j] at up[j]
    const T* dn = PositiveDefinite ? band + n : band + 2 * n; // a[j + 1, j] at dn[j]
    auto mag = [](T x) {
        return static_cast<double>(std::abs(x));
    };
    // nan wins in every reduction, so a non-finite entry shows in the norm.
    auto most = [](double a, double b) {
        return std::isnan(b) || b > a ? b : a;
    };
    auto fewest = [](double a, double b) {
        return std::isnan(b) || b < a ? b : a;
    };
    double best = 0;
    double least = std::numeric_limits<double>::infinity();
    double low = std::numeric_limits<double>::infinity();
    double high = 0;
    auto column = [&](std::int64_t j, double off) {
        double sum = mag(dg[j]) + off;
        double lead = PositiveDefinite ? static_cast<double>(std::real(dg[j])) : mag(dg[j]);
        best = most(best, sum);
        least = fewest(least, lead - off);
    };
    std::int64_t j = 1;
    if (n == 1) {
        column(0, 0.0);
    } else {
        column(0, mag(dn[0]));
        if constexpr (std::is_same_v<T, double>) {
            // Two columns per step; vmaxq and vminq give nan when an operand is nan.
            float64x2_t vb = vdupq_n_f64(best);
            float64x2_t vl = vdupq_n_f64(least);
            float64x2_t vlo = vdupq_n_f64(low);
            float64x2_t vhi = vdupq_n_f64(high);
            for (; j + 2 < n; j += 2) {
                float64x2_t d = vld1q_f64(dg + j);
                float64x2_t u = vabsq_f64(vld1q_f64(up + j));
                float64x2_t w = vabsq_f64(vld1q_f64(dn + j));
                float64x2_t off = vaddq_f64(u, w);
                float64x2_t ad = vabsq_f64(d);
                vb = vmaxq_f64(vb, vaddq_f64(ad, off));
                vl = vminq_f64(vl, vsubq_f64(PositiveDefinite ? d : ad, off));
                vlo = vminq_f64(vlo, w);
                vhi = vmaxq_f64(vhi, w);
            }
            best = vmaxvq_f64(vb);
            least = vminvq_f64(vl);
            low = vminvq_f64(vlo);
            high = vmaxvq_f64(vhi);
        }
        for (; j + 1 < n; ++j) {
            column(j, mag(up[j]) + mag(dn[j]));
            low = fewest(low, mag(dn[j]));
            high = most(high, mag(dn[j]));
        }
        column(n - 1, mag(up[n - 1]));
        low = fewest(low, mag(dn[0]));
        high = most(high, mag(dn[0]));
    }
    anorm = best;
    margin = least;
    sub_low = low;
    sub_high = high;
    // The stored entries no column reads.
    double unused = PositiveDefinite ? mag(band[2 * n - 1]) : mag(band[0]) + mag(band[3 * n - 1]);
    return std::isfinite(best + unused) || all_finite(band, (PositiveDefinite ? 2 : 3) * n);
}

/** Whether a dominance margin (tridiagonal_scan) proves the conditioning far from the warning
 * threshold, so that the probes can be left out. */
template <class T>
bool well_conditioned(double anorm, double margin) {
    double eps = static_cast<double>(std::numeric_limits<Real<T>>::epsilon());
    return margin > 0 && margin >= 200.0 * eps * anorm;
}

/**
 * A general tridiagonal solve in two passes (the band is ab[0] = du shifted, ab[1] = d,
 * ab[2] = dl): the forward pass factors with partial pivoting as gttrf does and eliminates the k
 * right-hand sides of b and the two probes; the backward pass writes x to `out` and sums the
 * probes. Returns 0 or the 1-based index of a zero pivot; `bound` receives the probe bound.
 */
template <bool Probes, class T>
Int tridiagonal_solve_fused(std::int64_t n, std::int64_t k, const T* band, const T* b, T* out,
                            double& bound) {
    auto d = workspace<T, kTridiagonalSlot>(n);
    auto du = workspace<T, kTridiagonalSlot + 1>(n);
    auto du2 = workspace<T, kTridiagonalSlot + 2>(n);
    auto p0 = workspace<T, kTridiagonalSlot + 3>(n);
    auto p1 = workspace<T, kTridiagonalSlot + 4>(n);
    const T* sup = band;         // sup[j] = a[j - 1, j]
    const T* diag = band + n;    // diag[j] = a[j, j]
    const T* sub = band + 2 * n; // sub[j] = a[j + 1, j]
    std::copy(b, b + n * k, out);
    double step = 1.0 / static_cast<double>(std::max<std::int64_t>(1, n - 1));
    auto alt = [&](std::int64_t i) {
        return T(static_cast<Real<T>>((i % 2 == 0 ? 1.0 : -1.0) *
                                      (1.0 + static_cast<double>(i) * step)));
    };
    // One right-hand side (One) keeps its running entry in a register; k columns go through
    // `out`. Rows are interchanged by selects, not branches: partial pivoting swaps at an
    // unpredictable half of the rows.
    auto forward = [&]<bool One>() {
        // Row i of the current reduced system: d[i] (diagonal), du[i] (next), du2[i] (fill).
        T di = diag[0];
        T dui = n > 1 ? sup[1] : T(0);
        T y = out[0];
        T q0 = T(1);
        T q1 = Probes ? alt(0) : T(0);
        for (std::int64_t i = 0; i + 1 < n; ++i) {
            T l = sub[i];
            T dn = diag[i + 1];
            T dun = i + 2 < n ? sup[i + 2] : T(0);
            bool swap = abs1(di) < abs1(l);
            T piv = swap ? l : di;
            T fact = piv != T(0) ? (swap ? di : l) / piv : T(0);
            d[static_cast<std::size_t>(i)] = piv;
            du[static_cast<std::size_t>(i)] = swap ? dn : dui;
            du2[static_cast<std::size_t>(i)] = swap ? dun : T(0);
            // Without the interchange row i + 1 loses fact times row i, with it row i loses
            // fact times row i + 1 and the two trade places.
            T ndi = (swap ? dui : dn) - fact * (swap ? dn : dui);
            T ndu = (swap ? T(0) : dun) - fact * (swap ? dun : T(0));
            if constexpr (One) {
                T bn = out[i + 1];
                out[i] = swap ? bn : y;
                y = (swap ? y : bn) - fact * (swap ? bn : y);
            } else {
                T* bi = out + i * k;
                T* bn = out + (i + 1) * k;
                for (std::int64_t c = 0; c < k; ++c) {
                    T top = bn[c];
                    T low = bi[c];
                    bi[c] = swap ? top : low;
                    bn[c] = (swap ? low : top) - fact * (swap ? top : low);
                }
            }
            if constexpr (Probes) {
                T r0 = T(1);
                T r1 = alt(i + 1);
                p0[static_cast<std::size_t>(i)] = swap ? r0 : q0;
                p1[static_cast<std::size_t>(i)] = swap ? r1 : q1;
                q0 = (swap ? q0 : r0) - fact * (swap ? r0 : q0);
                q1 = (swap ? q1 : r1) - fact * (swap ? r1 : q1);
            }
            di = ndi;
            dui = ndu;
        }
        d[static_cast<std::size_t>(n - 1)] = di;
        du[static_cast<std::size_t>(n - 1)] = T(0);
        du2[static_cast<std::size_t>(n - 1)] = T(0);
        if constexpr (One) {
            out[n - 1] = y;
        }
        if constexpr (Probes) {
            p0[static_cast<std::size_t>(n - 1)] = q0;
            p1[static_cast<std::size_t>(n - 1)] = q1;
        }
    };
    if (k == 1) {
        forward.template operator()<true>();
    } else {
        forward.template operator()<false>();
    }
    for (std::int64_t i = 0; i < n; ++i) {
        if (d[static_cast<std::size_t>(i)] == T(0)) {
            return static_cast<Int>(i + 1);
        }
    }
    // x[i] = b[i] / d[i] - (du[i] / d[i]) x[i + 1] - (du2[i] / d[i]) x[i + 2]: the quotients do
    // not wait for x, so one fused multiply-add links consecutive rows.
    double y0 = 0;
    double y1 = 0;
    T x1[2] = {T(0), T(0)}; // probes at i + 1
    T x2[2] = {T(0), T(0)}; // probes at i + 2
    auto backward = [&]<bool One>() {
        T r1 = T(0);
        T r2 = T(0);
        for (std::int64_t i = n - 1; i >= 0; --i) {
            T inv = T(1) / d[static_cast<std::size_t>(i)];
            T u1 = du[static_cast<std::size_t>(i)] * inv;
            T u2 = du2[static_cast<std::size_t>(i)] * inv;
            if constexpr (One) {
                T v = out[i] * inv - u2 * r2;
                v -= u1 * r1;
                out[i] = v;
                r2 = r1;
                r1 = v;
            } else {
                T* bi = out + i * k;
                const T* b1 = i + 1 < n ? out + (i + 1) * k : nullptr;
                const T* b2 = i + 2 < n ? out + (i + 2) * k : nullptr;
                for (std::int64_t c = 0; c < k; ++c) {
                    T v = bi[c] * inv - u2 * (b2 != nullptr ? b2[c] : T(0));
                    v -= u1 * (b1 != nullptr ? b1[c] : T(0));
                    bi[c] = v;
                }
            }
            if constexpr (Probes) {
                T v0 = p0[static_cast<std::size_t>(i)] * inv - u2 * x2[0];
                T v1 = p1[static_cast<std::size_t>(i)] * inv - u2 * x2[1];
                v0 -= u1 * x1[0];
                v1 -= u1 * x1[1];
                x2[0] = x1[0];
                x2[1] = x1[1];
                x1[0] = v0;
                x1[1] = v1;
                y0 += static_cast<double>(std::abs(v0));
                y1 += static_cast<double>(std::abs(v1));
            }
        }
    };
    if (k == 1) {
        backward.template operator()<true>();
    } else {
        backward.template operator()<false>();
    }
    if constexpr (Probes) {
        bound = std::isnan(y0 + y1) ? y0 + y1
                                    : std::max(y0 / probe_norm(n, false), y1 / probe_norm(n, true));
    }
    return 0;
}

/** A positive definite tridiagonal solve in two passes (band rows: d, then the subdiagonal):
 * L D Lᴴ as pttrf with the forward substitution of b and the probes, then D⁻¹ and Lᴴ with x
 * written to `out`. Returns 0 or the order of the first non-positive pivot. */
template <bool Probes, class T>
Int tridiagonal_pd_solve_pivots(std::int64_t n, std::int64_t k, const T* band, const T* b, T* out,
                                double& bound) {
    auto d = workspace<Real<T>, kTridiagonalSlot>(n);
    auto e = workspace<T, kTridiagonalSlot + 1>(n);
    auto p0 = workspace<T, kTridiagonalSlot + 3>(n);
    auto p1 = workspace<T, kTridiagonalSlot + 4>(n);
    std::copy(b, b + n * k, out);
    double step = 1.0 / static_cast<double>(std::max<std::int64_t>(1, n - 1));
    Real<T> di = std::real(band[0]);
    T q0 = T(1);
    T q1 = T(1);
    for (std::int64_t i = 0; i < n; ++i) {
        if (!(di > 0)) {
            return static_cast<Int>(i + 1);
        }
        d[static_cast<std::size_t>(i)] = di;
        if constexpr (Probes) {
            p0[static_cast<std::size_t>(i)] = q0;
            p1[static_cast<std::size_t>(i)] = q1;
        }
        if (i + 1 == n) {
            break;
        }
        T sub = band[n + i];
        T mult = sub / di;
        e[static_cast<std::size_t>(i)] = mult;
        di = std::real(band[i + 1]) - std::real(mult * conj_of(sub));
        T* bn = out + (i + 1) * k;
        const T* bi = out + i * k;
        for (std::int64_t c = 0; c < k; ++c) {
            bn[c] -= bi[c] * mult;
        }
        if constexpr (Probes) {
            double alt =
                ((i + 1) % 2 == 0 ? 1.0 : -1.0) * (1.0 + static_cast<double>(i + 1) * step);
            q0 = T(1) - q0 * mult;
            q1 = T(static_cast<Real<T>>(alt)) - q1 * mult;
        }
    }
    double y0 = 0;
    double y1 = 0;
    for (std::int64_t i = n - 1; i >= 0; --i) {
        Real<T> inv = Real<T>(1) / d[static_cast<std::size_t>(i)];
        T ec = i + 1 < n ? conj_of(e[static_cast<std::size_t>(i)]) : T(0);
        T* bi = out + i * k;
        const T* b1 = i + 1 < n ? out + (i + 1) * k : nullptr;
        for (std::int64_t c = 0; c < k; ++c) {
            T v = bi[c] * inv;
            if (b1 != nullptr) {
                v -= b1[c] * ec;
            }
            bi[c] = v;
        }
        if constexpr (Probes) {
            T v0 = p0[static_cast<std::size_t>(i)] * inv;
            T v1 = p1[static_cast<std::size_t>(i)] * inv;
            if (i + 1 < n) {
                v0 -= p0[static_cast<std::size_t>(i + 1)] * ec;
                v1 -= p1[static_cast<std::size_t>(i + 1)] * ec;
            }
            p0[static_cast<std::size_t>(i)] = v0;
            p1[static_cast<std::size_t>(i)] = v1;
            y0 += static_cast<double>(std::abs(v0));
            y1 += static_cast<double>(std::abs(v1));
        }
    }
    if constexpr (Probes) {
        bound = std::isnan(y0 + y1) ? y0 + y1
                                    : std::max(y0 / probe_norm(n, false), y1 / probe_norm(n, true));
    }
    return 0;
}

/**
 * The positive definite tridiagonal solve of tridiagonal_pd_solve_pivots with the pivots from the
 * leading principal minors: p(i+1) = a[i, i] p(i) − |a[i, i−1]|² p(i−1), d(i) = p(i+1) / p(i).
 * The recurrence of the pivots, d(i+1) = a[i+1, i+1] − |a[i+1, i]|² / d(i), has a division in its
 * chain of dependent operations; that of the minors has one fused multiply-add, which makes the
 * factorization about twice as fast. The rounding errors propagate as in the pivot recurrence
 * (the relative error of d(i) is that of p(i+1) minus that of p(i)). The minors are rescaled by
 * powers of two, exactly, to stay within [2⁻¹⁰⁰, 2¹⁰⁰]. When a pivot is not positive, or a minor
 * leaves the range of normal numbers, tridiagonal_pd_solve_pivots decides.
 */
template <bool Probes, class T>
Int tridiagonal_pd_solve_fused(std::int64_t n, std::int64_t k, const T* band, const T* b, T* out,
                               bool squares, double& bound) {
    using R = Real<T>;
    constexpr R kHigh = R(0x1p100);
    constexpr R kLow = R(0x1p-100);
    auto inv = workspace<R, kTridiagonalSlot>(n);
    auto e = workspace<T, kTridiagonalSlot + 1>(n);
    auto p0 = workspace<T, kTridiagonalSlot + 3>(n);
    auto p1 = workspace<T, kTridiagonalSlot + 4>(n);
    std::copy(b, b + n * k, out);
    double step = 1.0 / static_cast<double>(std::max<std::int64_t>(1, n - 1));
    // pm and p: the leading minors of orders i and i + 1, scaled alike. Returns false when p
    // is zero, subnormal or not finite.
    R pm = 1;
    R p = std::real(band[0]);
    auto rescale = [&] {
        R size = std::abs(p);
        if (!(size >= std::numeric_limits<R>::min() && size <= std::numeric_limits<R>::max())) {
            return false;
        }
        int exponent = 0;
        static_cast<void>(std::frexp(p, &exponent));
        p = std::ldexp(p, -exponent);
        pm = std::ldexp(pm, -exponent);
        return true;
    };
    T q0 = T(1);
    T q1 = T(1);
    double y0 = 0;
    double y1 = 0;
    // One right-hand side (One) or k: the loops over the columns cost more than a row.
    auto run = [&]<bool One, bool Squares>() {
        std::int64_t kk = One ? 1 : k;
        T y = out[0];
        if (!(std::abs(p) <= kHigh && std::abs(p) >= kLow) && !rescale()) {
            return false;
        }
        for (std::int64_t i = 0; i < n; ++i) {
            R rp = R(1) / p;
            R di = pm * rp; // 1 / d(i)
            if (!(di > 0)) {
                return false;
            }
            inv[static_cast<std::size_t>(i)] = di;
            if constexpr (Probes) {
                p0[static_cast<std::size_t>(i)] = q0;
                p1[static_cast<std::size_t>(i)] = q1;
            }
            if (i + 1 == n) {
                break;
            }
            T sub = band[n + i];
            T w = sub * pm;
            T mult = w * rp; // sub / d(i)
            e[static_cast<std::size_t>(i)] = mult;
            // With Squares, |sub|² pm waits for pm only, which is ready a row earlier: the
            // chain from one minor to the next is a single fused multiply-add.
            R next = Squares ? std::real(band[i + 1]) * p - std::norm(sub) * pm
                             : std::real(band[i + 1]) * p - std::real(conj_of(sub) * w);
            if constexpr (One) {
                // The running entry stays in a register, not stored and reloaded.
                y = out[i + 1] - y * mult;
                out[i + 1] = y;
            } else {
                T* bn = out + (i + 1) * kk;
                const T* bi = out + i * kk;
                for (std::int64_t c = 0; c < kk; ++c) {
                    bn[c] -= bi[c] * mult;
                }
            }
            if constexpr (Probes) {
                double alt =
                    ((i + 1) % 2 == 0 ? 1.0 : -1.0) * (1.0 + static_cast<double>(i + 1) * step);
                q0 = T(1) - q0 * mult;
                q1 = T(static_cast<Real<T>>(alt)) - q1 * mult;
            }
            pm = p;
            p = next;
            if (!(std::abs(p) <= kHigh && std::abs(p) >= kLow) && !rescale()) {
                return false;
            }
        }
        for (std::int64_t i = n - 1; i >= 0; --i) {
            R di = inv[static_cast<std::size_t>(i)];
            T* bi = out + i * kk;
            if (i + 1 == n) {
                for (std::int64_t c = 0; c < kk; ++c) {
                    bi[c] *= di;
                }
            } else {
                T ec = conj_of(e[static_cast<std::size_t>(i)]);
                const T* b1 = out + (i + 1) * kk;
                for (std::int64_t c = 0; c < kk; ++c) {
                    // One fused multiply-add after b1[c]: the chain between rows.
                    T scaled = bi[c] * di;
                    bi[c] = scaled - ec * b1[c];
                }
            }
            if constexpr (Probes) {
                T v0 = p0[static_cast<std::size_t>(i)] * di;
                T v1 = p1[static_cast<std::size_t>(i)] * di;
                if (i + 1 < n) {
                    T ec = conj_of(e[static_cast<std::size_t>(i)]);
                    v0 -= p0[static_cast<std::size_t>(i + 1)] * ec;
                    v1 -= p1[static_cast<std::size_t>(i + 1)] * ec;
                }
                p0[static_cast<std::size_t>(i)] = v0;
                p1[static_cast<std::size_t>(i)] = v1;
                y0 += static_cast<double>(std::abs(v0));
                y1 += static_cast<double>(std::abs(v1));
            }
        }
        return true;
    };
    bool done = k == 1 ? (squares ? run.template operator()<true, true>()
                                  : run.template operator()<true, false>())
                       : (squares ? run.template operator()<false, true>()
                                  : run.template operator()<false, false>());
    if (!done) {
        return tridiagonal_pd_solve_pivots<Probes>(n, k, band, b, out, bound);
    }
    if constexpr (Probes) {
        bound = std::isnan(y0 + y1) ? y0 + y1
                                    : std::max(y0 / probe_norm(n, false), y1 / probe_norm(n, true));
    }
    return 0;
}

} // namespace

NDArray cross(const NDArray& a_in, const NDArray& b_in, int axis) {
    const char* name = "cross";
    need_vector(a_in, name, "a");
    need_vector(b_in, name, "b");
    DType d = joint_dtype(a_in, b_in, name);
    Shape shape = broadcast_shapes(a_in.shape(), b_in.shape(), name);
    int nd = static_cast<int>(shape.size());
    int ax = axis < 0 ? axis + nd : axis;
    if (ax < 0 || ax >= nd) {
        throw ValueError("cross: axis " + std::to_string(axis) + " is out of range for " +
                         std::to_string(nd) + " dimensions; pass an axis in -" +
                         std::to_string(nd) + " .. " + std::to_string(nd - 1));
    }
    if (shape[static_cast<std::size_t>(ax)] != 3) {
        throw ValueError("cross: the vectors along axis " + std::to_string(axis) +
                         " must have 3 components; name the axis of length 3 with axis=");
    }
    // Move the component axis last: then every vector is three contiguous values.
    std::vector<int> order;
    for (int i = 0; i < nd; ++i) {
        if (i != ax) {
            order.push_back(i);
        }
    }
    order.push_back(ax);
    NDArray av = a_in.with_geometry(a_in.offset(), shape, broadcast_strides(a_in, shape));
    NDArray bv = b_in.with_geometry(b_in.offset(), shape, broadcast_strides(b_in, shape));
    NDArray at_ = av.transposed(order);
    NDArray bt = bv.transposed(order);
    NDArray x = contiguous(at_, at_.shape(), d);
    NDArray y = contiguous(bt, bt.shape(), d);
    NDArray out = NDArray::allocate(d, at_.shape());
    std::int64_t count = out.size() / 3;
    visit_float(d, [&]<class T>() {
        const T* p = at<T>(x);
        const T* q = at<T>(y);
        T* o = at<T>(out);
        for (std::int64_t t = 0; t < count; ++t) {
            const T* u = p + 3 * t;
            const T* v = q + 3 * t;
            T* w = o + 3 * t;
            w[0] = u[1] * v[2] - u[2] * v[1];
            w[1] = u[2] * v[0] - u[0] * v[2];
            w[2] = u[0] * v[1] - u[1] * v[0];
        }
    });
    // Back to the original axis order.
    std::vector<int> back(static_cast<std::size_t>(nd));
    for (int i = 0; i < nd; ++i) {
        back[static_cast<std::size_t>(order[static_cast<std::size_t>(i)])] = i;
    }
    return out.transposed(back).copy();
}

NDArray kron(const NDArray& a_in, const NDArray& b_in) {
    const char* name = "kron";
    need_matrix(a_in, name, "a");
    need_matrix(b_in, name, "b");
    std::int64_t m = rows(a_in);
    std::int64_t n = cols(a_in);
    std::int64_t p = rows(b_in);
    std::int64_t q = cols(b_in);
    DType d = joint_dtype(a_in, b_in, name);
    Shape batch = broadcast_shapes(batch_of(a_in, 2), batch_of(b_in, 2), name);
    NDArray a = contiguous(a_in, with_core(batch, {m, n}), d);
    NDArray b = contiguous(b_in, with_core(batch, {p, q}), d);
    NDArray out = NDArray::allocate(d, with_core(batch, {m * p, n * q}));
    std::int64_t count = shape_size(batch, name);
    visit_float(d, [&]<class T>() {
        for (std::int64_t t = 0; t < count; ++t) {
            const T* x = at<T>(a) + t * m * n;
            const T* y = at<T>(b) + t * p * q;
            T* o = at<T>(out) + t * m * p * n * q;
            for (std::int64_t i = 0; i < m; ++i) {
                for (std::int64_t k = 0; k < p; ++k) {
                    T* row = o + (i * p + k) * n * q;
                    for (std::int64_t j = 0; j < n; ++j) {
                        T xij = x[i * n + j];
                        for (std::int64_t l = 0; l < q; ++l) {
                            row[j * q + l] = xij * y[k * q + l];
                        }
                    }
                }
            }
        }
    });
    return out;
}

NDArray block_diag(const std::vector<NDArray>& blocks) {
    const char* name = "block_diag";
    if (blocks.empty()) {
        throw ValueError("block_diag: give at least one matrix; pass a non-empty list of "
                         "matrices");
    }
    DType d = DType::Bool;
    Shape batch;
    std::int64_t total_rows = 0;
    std::int64_t total_cols = 0;
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        need_matrix(blocks[i], name, "arrays");
        DType di = compute_dtype(blocks[i].dtype(), name);
        d = i == 0 ? di : promote(d, di).value();
        batch =
            i == 0 ? batch_of(blocks[i], 2) : broadcast_shapes(batch, batch_of(blocks[i], 2), name);
        total_rows += rows(blocks[i]);
        total_cols += cols(blocks[i]);
    }
    NDArray out = NDArray::allocate(d, with_core(batch, {total_rows, total_cols}), true);
    std::int64_t count = shape_size(batch, name);
    visit_float(d, [&]<class T>() {
        std::int64_t r0 = 0;
        std::int64_t c0 = 0;
        for (const NDArray& blk : blocks) {
            std::int64_t m = rows(blk);
            std::int64_t n = cols(blk);
            NDArray x = contiguous(blk, with_core(batch, {m, n}), d);
            for (std::int64_t t = 0; t < count; ++t) {
                const T* src = at<T>(x) + t * m * n;
                T* o = at<T>(out) + t * total_rows * total_cols;
                for (std::int64_t i = 0; i < m; ++i) {
                    std::copy(src + i * n, src + (i + 1) * n, o + (r0 + i) * total_cols + c0);
                }
            }
            r0 += m;
            c0 += n;
        }
    });
    return out;
}

NDArray toeplitz(const NDArray& c_in, const NDArray* r_in) {
    const char* name = "toeplitz";
    need_vector(c_in, name, "c");
    std::int64_t m = c_in.shape().back();
    DType d = compute_dtype(c_in.dtype(), name);
    Shape batch = batch_of_vector(c_in);
    std::int64_t n = m;
    if (r_in != nullptr) {
        need_vector(*r_in, name, "r");
        n = r_in->shape().back();
        d = joint_dtype(c_in, *r_in, name);
        batch = broadcast_shapes(batch, batch_of_vector(*r_in), name);
    }
    NDArray c = contiguous(c_in, with_core(batch, {m}), d);
    NDArray r;
    if (r_in != nullptr) {
        r = contiguous(*r_in, with_core(batch, {n}), d);
    }
    NDArray out = NDArray::allocate(d, with_core(batch, {m, n}));
    std::int64_t count = shape_size(batch, name);
    if (m == 0 || n == 0) {
        return out;
    }
    visit_float(d, [&]<class T>() {
        // u[x] = t_(x - (m - 1)) for x = m - 1 - i + j, so that row i of T is the contiguous
        // slice u[m - 1 - i .. m - 1 - i + n): u holds c reversed, then r[1:] (or conj(c)[1:]).
        std::vector<T> u(static_cast<std::size_t>(m + n - 1));
        for (std::int64_t t = 0; t < count; ++t) {
            const T* cc = at<T>(c) + t * m;
            const T* rr = r_in != nullptr ? at<T>(r) + t * n : nullptr;
            for (std::int64_t i = 0; i < m; ++i) {
                u[static_cast<std::size_t>(m - 1 - i)] = cc[i];
            }
            for (std::int64_t j = 1; j < n; ++j) {
                u[static_cast<std::size_t>(m - 1 + j)] = rr != nullptr ? rr[j] : conj_of(cc[j]);
            }
            T* o = at<T>(out) + t * m * n;
            for (std::int64_t i = 0; i < m; ++i) {
                std::copy(u.begin() + (m - 1 - i), u.begin() + (m - 1 - i + n), o + i * n);
            }
        }
    });
    return out;
}

NDArray circulant(const NDArray& c_in) {
    const char* name = "circulant";
    need_vector(c_in, name, "c");
    std::int64_t n = c_in.shape().back();
    DType d = compute_dtype(c_in.dtype(), name);
    Shape batch = batch_of_vector(c_in);
    NDArray c = contiguous(c_in, c_in.shape(), d);
    NDArray out = NDArray::allocate(d, with_core(batch, {n, n}));
    std::int64_t count = shape_size(batch, name);
    visit_float(d, [&]<class T>() {
        // Row i is c[i], c[i - 1], ..., c[0], c[n - 1], ...: a slice of c reversed twice over.
        std::vector<T> u(static_cast<std::size_t>(2 * std::max<std::int64_t>(n, 1)));
        for (std::int64_t t = 0; t < count; ++t) {
            const T* cc = at<T>(c) + t * n;
            for (std::int64_t x = 0; x < 2 * n; ++x) {
                u[static_cast<std::size_t>(x)] = cc[((n - 1 - x) % n + n) % n];
            }
            T* o = at<T>(out) + t * n * n;
            for (std::int64_t i = 0; i < n; ++i) {
                std::copy(u.begin() + (n - 1 - i), u.begin() + (n - 1 - i + n), o + i * n);
            }
        }
    });
    return out;
}

NDArray hankel(const NDArray& c_in, const NDArray* r_in) {
    const char* name = "hankel";
    need_vector(c_in, name, "c");
    std::int64_t m = c_in.shape().back();
    DType d = compute_dtype(c_in.dtype(), name);
    Shape batch = batch_of_vector(c_in);
    std::int64_t n = m;
    if (r_in != nullptr) {
        need_vector(*r_in, name, "r");
        n = r_in->shape().back();
        d = joint_dtype(c_in, *r_in, name);
        batch = broadcast_shapes(batch, batch_of_vector(*r_in), name);
    }
    NDArray c = contiguous(c_in, with_core(batch, {m}), d);
    NDArray r;
    if (r_in != nullptr) {
        r = contiguous(*r_in, with_core(batch, {n}), d);
    }
    NDArray out = NDArray::allocate(d, with_core(batch, {m, n}));
    std::int64_t count = shape_size(batch, name);
    if (m == 0 || n == 0) {
        return out;
    }
    visit_float(d, [&]<class T>() {
        // h = c followed by r[1:] (or zeros): row i of H is the slice h[i .. i + n).
        std::vector<T> h(static_cast<std::size_t>(m + n - 1));
        for (std::int64_t t = 0; t < count; ++t) {
            const T* cc = at<T>(c) + t * m;
            const T* rr = r_in != nullptr ? at<T>(r) + t * n : nullptr;
            std::copy(cc, cc + m, h.begin());
            for (std::int64_t j = 1; j < n; ++j) {
                h[static_cast<std::size_t>(m - 1 + j)] = rr != nullptr ? rr[j] : T(0);
            }
            T* o = at<T>(out) + t * m * n;
            for (std::int64_t i = 0; i < m; ++i) {
                std::copy(h.begin() + i, h.begin() + i + n, o + i * n);
            }
        }
    });
    return out;
}

NDArray matrix_power(const NDArray& a_in, std::int64_t power, Conditioning& conditioning) {
    const char* name = "matrix_power";
    need_square(a_in, name, "a");
    std::int64_t n = rows(a_in);
    DType d = compute_dtype(a_in.dtype(), name);
    NDArray base =
        power < 0 ? inv(a_in, Structure::General, conditioning) : contiguous(a_in, a_in.shape(), d);
    if (base.dtype() != d) {
        base = contiguous(base, base.shape(), d);
    }
    std::uint64_t e = power < 0 ? static_cast<std::uint64_t>(-(power + 1)) + 1
                                : static_cast<std::uint64_t>(power);
    Shape batch = batch_of(a_in, 2);
    NDArray out = NDArray::allocate(d, a_in.shape());
    std::int64_t count = shape_size(batch, name);
    if (n == 0) {
        // No products: gemm does not take empty operands.
        return out;
    }
    // Repeated squaring: a^e from the binary digits of e, low to high. The current square lives
    // in the input or in a scratch buffer, the product so far in the input or a scratch buffer;
    // the last product (or the last square, for a power of two) is written into the output, so
    // that no result is copied. A dry run counts the scratch buffers e needs (at most three: the
    // square, the product so far and the next one). `step(mul)` walks the digits and calls
    // mul(x, y, to) for every product, where x, y and to are buffer indices: -1 the input, -2 the
    // output, 0 and up the scratch buffers.
    auto step = [&](auto&& mul) {
        int square = -1;
        int result = -3;
        int used = 0;
        auto take = [&](int busy0, int busy1) {
            int b = 0;
            while (b == busy0 || b == busy1) {
                ++b;
            }
            used = std::max(used, b + 1);
            return b;
        };
        for (std::uint64_t k = e; k > 0; k >>= 1) {
            if ((k & 1) != 0) {
                if (result == -3) {
                    result = square;
                } else {
                    int to = k == 1 ? -2 : take(square, result);
                    mul(result, square, to);
                    result = to;
                }
            }
            if (k > 1) {
                int to = k == 2 && result == -3 ? -2 : take(square, result);
                mul(square, square, to);
                square = to;
            }
        }
        return std::pair{result, used};
    };
    int buffers = step([](int, int, int) {}).second;
    visit_float(d, [&]<class T>() {
        // Scratch columns are padded (padded_ld): gemm is up to 13% faster so at order 1024.
        std::int64_t ld = padded_ld<T>(n, true);
        std::int64_t size = ld * n * buffers;
        for_each_matrix(count, n, [&](std::int64_t lo, std::int64_t hi) {
            // Buffers beyond the workspace cap are allocated for the call without being cleared.
            bool large = size * static_cast<std::int64_t>(sizeof(T)) >
                         static_cast<std::int64_t>(kWorkspaceCap);
            std::unique_ptr<T[]> own;
            std::optional<Workspace<T, kTridiagonalSlot>> scratch;
            T* base_ptr = nullptr;
            if (large) {
                own = std::make_unique_for_overwrite<T[]>(static_cast<std::size_t>(size));
                base_ptr = own.get();
            } else {
                scratch.emplace(std::max<std::int64_t>(size, 1));
                base_ptr = scratch->data();
            }
            for (std::int64_t t = lo; t < hi; ++t) {
                T* o = at<T>(out) + t * n * n;
                const T* in = at<T>(base) + t * n * n;
                auto ptr = [&](int b) -> T* {
                    return b == -1 ? const_cast<T*>(in) : b == -2 ? o : base_ptr + b * ld * n;
                };
                auto stride = [&](int b) {
                    return b < 0 ? n : ld;
                };
                int result =
                    step([&](int x, int y, int to) {
                        gemm_plain<T>(n, ptr(x), stride(x), ptr(y), stride(y), ptr(to), stride(to));
                    }).first;
                if (result == -3) {
                    std::fill(o, o + n * n, T(0));
                    for (std::int64_t i = 0; i < n; ++i) {
                        o[i * n + i] = T(1);
                    }
                } else if (result != -2) {
                    const T* r = ptr(result);
                    for (std::int64_t i = 0; i < n; ++i) {
                        std::copy(r + i * stride(result), r + i * stride(result) + n, o + i * n);
                    }
                }
            }
        });
    });
    return out;
}

void ldl(const NDArray& a_in, bool hermitian, NDArray& l, NDArray& dmat, NDArray& perm) {
    const char* name = "ldl";
    need_square(a_in, name, "a");
    std::int64_t n = rows(a_in);
    DType d = compute_dtype(a_in.dtype(), name);
    Shape batch = batch_of(a_in, 2);
    NDArray a = contiguous(a_in, a_in.shape(), d);
    l = NDArray::allocate(d, a_in.shape());
    dmat = NDArray::allocate(d, a_in.shape());
    perm = NDArray::allocate(DType::Int64, with_core(batch, {n}));
    std::int64_t count = shape_size(batch, name);
    visit_float(d, [&]<class T>() {
        bool herm = hermitian && is_complex_v<T>;
        auto adj = [&](T v) {
            return herm ? conj_of(v) : v;
        };
        for_each_matrix(count, n, [&](std::int64_t lo_t, std::int64_t hi_t) {
            std::vector<T> w;
            std::vector<Int> ipiv(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)));
            std::vector<std::int64_t> q(static_cast<std::size_t>(n));
            for (std::int64_t t = lo_t; t < hi_t; ++t) {
                need_finite<T>(a, t, n * n, name, count);
                load(a, t, n, n, w);
                if (n > 0) {
                    lapack::sytrf<T>(herm, 'L', n, w.data(), n, ipiv.data());
                }
                // L = P(1) L(1) P(2) L(2) ...; with q the composed permutation, L[q] is unit lower
                // triangular, and its column k holds the multipliers of step k permuted by the row
                // interchanges of all later steps. Applying each interchange to the columns already
                // done gives L[q] in O(n²), and a[q][:, q] = L[q] D L[q]ᴴ.
                for (std::int64_t i = 0; i < n; ++i) {
                    q[static_cast<std::size_t>(i)] = i;
                }
                T* dout = at<T>(dmat) + t * n * n;
                std::fill(dout, dout + n * n, T(0));
                std::int64_t k = 0;
                while (k < n) {
                    bool two = ipiv[static_cast<std::size_t>(k)] < 0;
                    std::int64_t size = two ? 2 : 1;
                    std::int64_t swap_row = two ? k + 1 : k;
                    std::int64_t p = (two ? -ipiv[static_cast<std::size_t>(k + 1)]
                                          : ipiv[static_cast<std::size_t>(k)]) -
                                     1;
                    if (p != swap_row) {
                        for (std::int64_t j = 0; j < k; ++j) {
                            std::swap(w[static_cast<std::size_t>(swap_row + j * n)],
                                      w[static_cast<std::size_t>(p + j * n)]);
                        }
                        std::swap(q[static_cast<std::size_t>(swap_row)],
                                  q[static_cast<std::size_t>(p)]);
                    }
                    dout[k * n + k] = herm ? T(std::real(w[static_cast<std::size_t>(k + k * n)]))
                                           : w[static_cast<std::size_t>(k + k * n)];
                    if (two) {
                        T off = w[static_cast<std::size_t>(k + 1 + k * n)];
                        dout[(k + 1) * n + k] = off;
                        dout[k * n + k + 1] = adj(off);
                        dout[(k + 1) * n + k + 1] =
                            herm ? T(std::real(w[static_cast<std::size_t>(k + 1 + (k + 1) * n)]))
                                 : w[static_cast<std::size_t>(k + 1 + (k + 1) * n)];
                        // That entry belongs to D, not to L.
                        w[static_cast<std::size_t>(k + 1 + k * n)] = T(0);
                    }
                    k += size;
                }
                T* lo = at<T>(l) + t * n * n;
                for (std::int64_t i = 0; i < n; ++i) {
                    for (std::int64_t j = 0; j < n; ++j) {
                        lo[i * n + j] =
                            j > i ? T(0) : (j == i ? T(1) : w[static_cast<std::size_t>(i + j * n)]);
                    }
                }
                auto* po = reinterpret_cast<std::int64_t*>(perm.data()) + t * n;
                std::copy(q.begin(), q.end(), po);
            }
        });
    });
}

NDArray cholesky_update(const NDArray& c_in, const NDArray& v_in, bool downdate, bool upper) {
    const char* name = "cholesky_update";
    need_square(c_in, name, "c");
    need_vector(v_in, name, "v");
    std::int64_t n = rows(c_in);
    if (v_in.shape().back() != n) {
        throw ValueError("cholesky_update: 'v' must have " + std::to_string(n) +
                         " entries; pass one entry per row of the factor");
    }
    DType d = joint_dtype(c_in, v_in, name);
    Shape batch = broadcast_shapes(batch_of(c_in, 2), batch_of_vector(v_in), name);
    NDArray c = contiguous(c_in, with_core(batch, {n, n}), d);
    NDArray v = contiguous(v_in, with_core(batch, {n}), d);
    NDArray out = NDArray::allocate(d, with_core(batch, {n, n}));
    std::int64_t count = shape_size(batch, name);
    visit_float(d, [&]<class T>() {
        // One large factor splits its row panels over threads; the bits do not change.
        bool parallel = count == 1;
        for_each_matrix(count, n, [&](std::int64_t lo, std::int64_t hi) {
            std::vector<T> x(static_cast<std::size_t>(n));
            for (std::int64_t t = lo; t < hi; ++t) {
                const T* src = at<T>(c) + t * n * n;
                if (!all_finite(src, n * n) || !all_finite(at<T>(v) + t * n, n)) {
                    fail_not_finite(name, t, count);
                }
                T* o = at<T>(out) + t * n * n;
                std::copy(at<T>(v) + t * n, at<T>(v) + (t + 1) * n, x.begin());
                auto bad = [&](bool downdated) {
                    if (downdated) {
                        fail(name, t, count, "is not positive definite after the downdate",
                             "the downdated matrix must stay positive definite");
                    }
                    fail(name, t, count, "has a non-positive diagonal entry in its factor",
                         "pass the Cholesky factor of a positive definite matrix");
                };
                if (upper) {
                    for (std::int64_t i = 0; i < n; ++i) {
                        std::fill(o + i * n, o + i * n + i, T(0));
                        std::copy(src + i * n + i, src + (i + 1) * n, o + i * n + i);
                    }
                    if (downdate) {
                        update_upper<true>(o, n, x.data(), bad);
                    } else {
                        update_upper<false>(o, n, x.data(), bad);
                    }
                } else {
                    for (std::int64_t i = 0; i < n; ++i) {
                        std::copy(src + i * n, src + i * n + i + 1, o + i * n);
                        std::fill(o + i * n + i + 1, o + (i + 1) * n, T(0));
                    }
                    if (downdate) {
                        update_lower<true>(o, n, x.data(), parallel, bad);
                    } else {
                        update_lower<false>(o, n, x.data(), parallel, bad);
                    }
                }
            }
        });
    });
    return out;
}

NDArray solve_banded(const NDArray& ab_in, const NDArray& b_in, std::int64_t lower,
                     std::int64_t upper, bool positive_definite, Conditioning& conditioning) {
    const char* name = "solve_banded";
    need_matrix(ab_in, name, "ab");
    if (lower < 0 || upper < 0) {
        throw ValueError("solve_banded: 'lower_bandwidth' and 'upper_bandwidth' must be "
                         "non-negative; pass the number of bands below and above the diagonal");
    }
    std::int64_t bands = rows(ab_in);
    std::int64_t n = cols(ab_in);
    if (bands != lower + upper + 1) {
        throw ValueError(std::string("solve_banded: 'ab' must have ") +
                         (positive_definite ? "lower_bandwidth + 1 = "
                                            : "lower_bandwidth + upper_bandwidth + 1 = ") +
                         std::to_string(lower + upper + 1) + " rows, got " + std::to_string(bands) +
                         "; pass bandwidths that match 'ab', one row of 'ab' per band");
    }
    bool vector = false;
    NDArray b_mat = as_rhs(b_in, n, name, vector);
    std::int64_t k = cols(b_mat);
    DType d = joint_dtype(ab_in, b_mat, name);
    Shape batch = broadcast_shapes(batch_of(ab_in, 2), batch_of(b_mat, 2), name);
    NDArray ab = contiguous(ab_in, with_core(batch, {bands, n}), d);
    NDArray b = contiguous(b_mat, with_core(batch, {n, k}), d);
    NDArray out = NDArray::allocate(d, with_core(batch, {n, k}));
    std::int64_t count = shape_size(batch, name);
    if (n == 0 || k == 0) {
        return finish_rhs(out, batch, n, vector);
    }
    visit_float(d, [&]<class T>() {
        Int cols_all = k + 2;
        for_each_matrix(
            count, n, conditioning, [&](std::int64_t lo, std::int64_t hi, Conditioning& cond) {
                std::vector<T> wb;
                std::vector<T> band;
                std::vector<Int> ipiv(static_cast<std::size_t>(n));
                std::vector<T> dl;
                std::vector<T> dd;
                std::vector<T> du;
                std::vector<T> du2;
                std::vector<Real<T>> dr;
                for (std::int64_t t = lo; t < hi; ++t) {
                    const T* src = at<T>(ab) + t * bands * n;
                    // inf can give a finite but meaningless result (a zero for an infinite pivot),
                    // so the band is checked first: one pass over the stored bands, which for a
                    // tridiagonal matrix also gives the norm and the dominance margin.
                    bool tridiagonal = lower == 1 && (upper == 1 || positive_definite);
                    double anorm = 0;
                    double margin = 0;
                    double sub_low = 0;
                    double sub_high = 0;
                    bool finite =
                        !tridiagonal ? all_finite(src, bands * n)
                        : positive_definite
                            ? tridiagonal_scan<true>(src, n, anorm, margin, sub_low, sub_high)
                            : tridiagonal_scan<false>(src, n, anorm, margin, sub_low, sub_high);
                    if (!finite) {
                        fail_not_finite(name, t, count);
                    }
                    // A dominant matrix proves its conditioning: no probes.
                    bool probes = !tridiagonal || !well_conditioned<T>(anorm, margin);
                    if (!tridiagonal) {
                        load(b, t, n, k, wb);
                        append_probes(wb, n, k, cols_all);
                    }
                    // The 1-norm of the band matrix: column j holds ab[upper + i - j, j].
                    for (std::int64_t j = 0; j < n && !tridiagonal; ++j) {
                        double sum = 0;
                        for (std::int64_t r = 0; r < bands; ++r) {
                            std::int64_t i = j + r - upper;
                            if (i >= 0 && i < n) {
                                sum += static_cast<double>(std::abs(src[r * n + j]));
                            }
                        }
                        if (positive_definite) {
                            // The upper triangle mirrors the lower band: row j of the lower band.
                            for (std::int64_t r = 1; r < bands; ++r) {
                                std::int64_t jj = j - r;
                                if (jj >= 0) {
                                    sum += static_cast<double>(std::abs(src[r * n + jj]));
                                }
                            }
                        }
                        anorm = std::max(anorm, sum);
                    }
                    Int info = 0;
                    if (!positive_definite && lower == 1 && upper == 1) {
                        double bound = 0;
                        T* xo = at<T>(out) + t * n * k;
                        // Without probes, judge sees 1 / margin, an upper bound of ||A⁻¹||₁
                        // that keeps it away from the estimator.
                        bound = 1.0 / margin;
                        info = probes
                                   ? tridiagonal_solve_fused<true>(n, k, src, at<T>(b) + t * n * k,
                                                                   xo, bound)
                                   : tridiagonal_solve_fused<false>(n, k, src, at<T>(b) + t * n * k,
                                                                    xo, bound);
                        if (info > 0) {
                            fail(name, t, count,
                                 "is singular (U[" + std::to_string(info - 1) + ", " +
                                     std::to_string(info - 1) + "] is zero)",
                                 "check for linearly dependent rows or columns");
                        }
                        judge<T>(cond, anorm, bound, [&] {
                            // Near the threshold: LAPACK's factors and estimator decide.
                            dl.assign(src + 2 * n, src + 2 * n + n - 1);
                            dd.assign(src + n, src + 2 * n);
                            du.assign(src + 1, src + n);
                            du2.assign(static_cast<std::size_t>(std::max<std::int64_t>(n - 2, 1)),
                                       T(0));
                            lapack::gttrf<T>(n, dl.data(), dd.data(), du.data(), du2.data(),
                                             ipiv.data());
                            return lapack::gtcon<T>(n, dl.data(), dd.data(), du.data(), du2.data(),
                                                    ipiv.data(), static_cast<Real<T>>(anorm));
                        });
                        continue;
                    } else if (!positive_definite) {
                        Int ldab = 2 * lower + upper + 1;
                        band.assign(static_cast<std::size_t>(ldab * n), T(0));
                        for (std::int64_t r = 0; r < bands; ++r) {
                            for (std::int64_t j = 0; j < n; ++j) {
                                band[static_cast<std::size_t>(lower + r + j * ldab)] =
                                    src[r * n + j];
                            }
                        }
                        info = lapack::gbtrf<T>(n, lower, upper, band.data(), ldab, ipiv.data());
                        if (info > 0) {
                            fail(name, t, count,
                                 "is singular (U[" + std::to_string(info - 1) + ", " +
                                     std::to_string(info - 1) + "] is zero)",
                                 "check for linearly dependent rows or columns");
                        }
                        lapack::gbtrs<T>('N', n, lower, upper, cols_all, band.data(), ldab,
                                         ipiv.data(), wb.data(), n);
                        judge<T>(cond, anorm, probe_bound(wb, n, k), [&] {
                            return lapack::gbcon<T>(n, lower, upper, band.data(), ldab, ipiv.data(),
                                                    static_cast<Real<T>>(anorm));
                        });
                    } else if (lower == 1) {
                        double bound = 0;
                        bound = 1.0 / margin;
                        // |a[i + 1, i]|² neither overflows nor underflows.
                        bool squares = sub_low >= 0x1p-480 && sub_high <= 0x1p480;
                        info =
                            probes
                                ? tridiagonal_pd_solve_fused<true>(n, k, src, at<T>(b) + t * n * k,
                                                                   at<T>(out) + t * n * k, squares,
                                                                   bound)
                                : tridiagonal_pd_solve_fused<false>(n, k, src, at<T>(b) + t * n * k,
                                                                    at<T>(out) + t * n * k, squares,
                                                                    bound);
                        if (info > 0) {
                            fail(name, t, count,
                                 "is not positive definite (the leading minor of order " +
                                     std::to_string(info) + " is not positive)",
                                 "use the general structure for indefinite matrices");
                        }
                        judge<T>(cond, anorm, bound, [&] {
                            dr.resize(static_cast<std::size_t>(n));
                            for (std::int64_t j = 0; j < n; ++j) {
                                dr[static_cast<std::size_t>(j)] = std::real(src[j]);
                            }
                            dl.assign(src + n, src + n + n - 1);
                            lapack::pttrf<T>(n, dr.data(), dl.data());
                            return lapack::ptcon<T>(n, dr.data(), dl.data(),
                                                    static_cast<Real<T>>(anorm));
                        });
                        continue;
                    } else {
                        Int ldab = lower + 1;
                        band.assign(static_cast<std::size_t>(ldab * n), T(0));
                        for (std::int64_t r = 0; r < bands; ++r) {
                            for (std::int64_t j = 0; j < n; ++j) {
                                band[static_cast<std::size_t>(r + j * ldab)] = src[r * n + j];
                            }
                        }
                        info = lapack::pbtrf<T>(n, lower, band.data(), ldab);
                        if (info > 0) {
                            fail(name, t, count,
                                 "is not positive definite (the leading minor of order " +
                                     std::to_string(info) + " is not positive)",
                                 "use the general structure for indefinite matrices");
                        }
                        lapack::pbtrs<T>(n, lower, cols_all, band.data(), ldab, wb.data(), n);
                        judge<T>(cond, anorm, probe_bound(wb, n, k), [&] {
                            return lapack::pbcon<T>(n, lower, band.data(), ldab,
                                                    static_cast<Real<T>>(anorm));
                        });
                    }
                    store(wb, n, t, n, k, out);
                }
            });
    });
    return finish_rhs(out, batch, n, vector);
}

NDArray solve_toeplitz(const NDArray& c_in, const NDArray& r_in, const NDArray& b_in,
                       Conditioning& conditioning) {
    const char* name = "solve_toeplitz";
    need_vector(c_in, name, "c");
    need_vector(r_in, name, "r");
    std::int64_t n = c_in.shape().back();
    if (r_in.shape().back() != n) {
        throw ValueError("solve_toeplitz: 'c' and 'r' must have the same length; pass the "
                         "first column and the first row of the n x n matrix");
    }
    bool vector = false;
    NDArray b_mat = as_rhs(b_in, n, name, vector);
    std::int64_t k = cols(b_mat);
    DType d = promote(joint_dtype(c_in, r_in, name), compute_dtype(b_mat.dtype(), name)).value();
    Shape batch = broadcast_shapes(batch_of_vector(c_in), batch_of_vector(r_in), name);
    batch = broadcast_shapes(batch, batch_of(b_mat, 2), name);
    NDArray c = contiguous(c_in, with_core(batch, {n}), d);
    NDArray r = contiguous(r_in, with_core(batch, {n}), d);
    NDArray b = contiguous(b_mat, with_core(batch, {n, k}), d);
    NDArray out = NDArray::allocate(d, with_core(batch, {n, k}));
    std::int64_t count = shape_size(batch, name);
    visit_float(d, [&]<class T>() {
        double eps = static_cast<double>(std::numeric_limits<Real<T>>::epsilon());
        for_each_matrix(
            count, n, conditioning, [&](std::int64_t lo, std::int64_t hi, Conditioning& cond) {
                std::vector<T> f(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)));
                std::vector<T> g(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)));
                std::vector<T> nf(f.size());
                std::vector<T> ng(g.size());
                for (std::int64_t t = lo; t < hi; ++t) {
                    const T* cc = at<T>(c) + t * n;
                    const T* rr = at<T>(r) + t * n;
                    if (!all_finite(cc, n) || !all_finite(rr, n)) {
                        fail_not_finite(name, t, count);
                    }
                    const T* bb = at<T>(b) + t * n * k;
                    T* x = at<T>(out) + t * n * k;
                    if (n == 0) {
                        continue;
                    }
                    // t_m = c[m] below the diagonal, t_-m = r[m] above it.
                    auto tl = [&](std::int64_t m) {
                        return m >= 0 ? cc[m] : rr[-m];
                    };
                    if (tl(0) == T(0)) {
                        fail(name, t, count,
                             "has a singular leading minor of order 1 (c[0] is zero)",
                             "Levinson's recursion needs nonsingular leading minors; use solve on "
                             "toeplitz(c, r)");
                    }
                    // Levinson–Trench: forward f (T_m f = e_1), backward g (T_m g = e_m), solution
                    // x.
                    f[0] = g[0] = T(1) / tl(0);
                    for (std::int64_t j = 0; j < k; ++j) {
                        x[j] = bb[j] / tl(0);
                    }
                    double smallest = 1.0;
                    for (std::int64_t m = 1; m < n; ++m) {
                        T ef(0);
                        T eg(0);
                        for (std::int64_t j = 0; j < m; ++j) {
                            ef += tl(m - j) * f[static_cast<std::size_t>(j)];
                            eg += tl(-(j + 1)) * g[static_cast<std::size_t>(j)];
                        }
                        T denom = T(1) - ef * eg;
                        double size = static_cast<double>(std::abs(denom));
                        smallest = std::min(smallest, size);
                        if (denom == T(0)) {
                            fail(name, t, count,
                                 "has a singular leading minor of order " + std::to_string(m + 1),
                                 "Levinson's recursion needs nonsingular leading minors; use solve "
                                 "on "
                                 "toeplitz(c, r)");
                        }
                        for (std::int64_t j = 0; j <= m; ++j) {
                            T fj = j < m ? f[static_cast<std::size_t>(j)] : T(0);
                            T gj = j > 0 ? g[static_cast<std::size_t>(j - 1)] : T(0);
                            nf[static_cast<std::size_t>(j)] = (fj - ef * gj) / denom;
                            ng[static_cast<std::size_t>(j)] = (gj - eg * fj) / denom;
                        }
                        std::copy(nf.begin(), nf.begin() + m + 1, f.begin());
                        std::copy(ng.begin(), ng.begin() + m + 1, g.begin());
                        for (std::int64_t col = 0; col < k; ++col) {
                            T ex(0);
                            for (std::int64_t j = 0; j < m; ++j) {
                                ex += tl(m - j) * x[j * k + col];
                            }
                            T delta = bb[m * k + col] - ex;
                            x[m * k + col] = T(0);
                            for (std::int64_t j = 0; j <= m; ++j) {
                                x[j * k + col] += delta * g[static_cast<std::size_t>(j)];
                            }
                        }
                    }
                    // |1 - ef eg| is the ratio of consecutive leading minors' pivots: near zero the
                    // recursion divides by a nearly singular minor.
                    ++cond.total;
                    if (smallest < eps) {
                        ++cond.nearly_singular;
                    }
                    cond.smallest = std::min(cond.smallest, smallest);
                }
            });
    });
    return finish_rhs(out, batch, n, vector);
}

} // namespace pyst::linalg
