// SPDX-License-Identifier: MIT
/**
 * @file
 * Matrix functions: the exponential (scaling and squaring), the principal square root (blocked
 * Schur method) and the principal logarithm (inverse scaling and squaring on the Schur form)
 * (docs/design/linalg.md section 7).
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <string>
#include <vector>

#include <Accelerate/Accelerate.h>

#include "linalg/common.hpp"
#include "linalg/linalg.hpp"
#include "special/approx.hpp"

namespace pyst::linalg {

using namespace detail;

namespace {

#define PYST_LAPACK(name, ...)                                                                     \
    do {                                                                                           \
        if constexpr (std::is_same_v<T, float>) {                                                  \
            s##name##_(__VA_ARGS__);                                                               \
        } else if constexpr (std::is_same_v<T, double>) {                                          \
            d##name##_(__VA_ARGS__);                                                               \
        } else if constexpr (std::is_same_v<T, std::complex<float>>) {                             \
            c##name##_(__VA_ARGS__);                                                               \
        } else {                                                                                   \
            z##name##_(__VA_ARGS__);                                                               \
        }                                                                                          \
    } while (false)

/** A column-major n x n matrix. */
template <class T>
using Mat = std::vector<T>;

/** c = a b for column-major n x n matrices. */
template <class T>
void mul(std::int64_t n, const T* a, const T* b, T* c) {
    if constexpr (std::is_same_v<T, double>) {
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, a, n, b, n, 0.0, c, n);
    } else if constexpr (std::is_same_v<T, float>) {
        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0F, a, n, b, n, 0.0F, c,
                    n);
    } else {
        T one(1), zero(0);
        if constexpr (std::is_same_v<T, std::complex<double>>) {
            cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n, &one, a, n, b, n, &zero,
                        c, n);
        } else {
            cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n, &one, a, n, b, n, &zero,
                        c, n);
        }
    }
}

template <class T>
Mat<T> mul(std::int64_t n, const Mat<T>& a, const Mat<T>& b) {
    Mat<T> c(static_cast<std::size_t>(n * n));
    mul(n, a.data(), b.data(), c.data());
    return c;
}

template <class T>
Real<T> one_norm(std::int64_t n, const T* a) {
    Real<T> best = 0;
    for (std::int64_t j = 0; j < n; ++j) {
        Real<T> s = 0;
        for (std::int64_t i = 0; i < n; ++i) {
            s += std::abs(a[i + j * n]);
        }
        best = std::max(best, s);
    }
    return best;
}

/** sum_k c_k M_k + c_I I over column-major matrices. */
template <class T>
Mat<T> combine(std::int64_t n, std::initializer_list<std::pair<double, const Mat<T>*>> terms,
               double identity) {
    Mat<T> out(static_cast<std::size_t>(n * n), T(0));
    for (const auto& [c, m] : terms) {
        auto cc = static_cast<Real<T>>(c);
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] += cc * (*m)[i];
        }
    }
    for (std::int64_t i = 0; i < n; ++i) {
        out[static_cast<std::size_t>(i + i * n)] += T(static_cast<Real<T>>(identity));
    }
    return out;
}

/** x = q⁻¹ p for column-major n x n matrices (LU with partial pivoting). */
template <class T>
Mat<T> left_divide(std::int64_t n, Mat<T> q, Mat<T> p) {
    std::vector<Int> ipiv(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)));
    Int info = lapack::getrf<T>(n, n, q.data(), n, ipiv.data());
    if (info == 0) {
        lapack::getrs<T>('N', n, n, q.data(), n, ipiv.data(), p.data(), n);
    } else {
        std::fill(p.begin(), p.end(), T(std::numeric_limits<Real<T>>::quiet_NaN()));
    }
    return p;
}

/** y = a v or aᴴ v for a column-major n x n matrix (BLAS gemv). */
template <class T>
void gemv_cm(bool adjoint, std::int64_t n, const T* a, const T* v, T* y) {
    auto op = adjoint ? (kComplex<T> ? CblasConjTrans : CblasTrans) : CblasNoTrans;
    if constexpr (std::is_same_v<T, double>) {
        cblas_dgemv(CblasColMajor, op, n, n, 1.0, a, n, v, 1, 0.0, y, 1);
    } else if constexpr (std::is_same_v<T, float>) {
        cblas_sgemv(CblasColMajor, op, n, n, 1.0F, a, n, v, 1, 0.0F, y, 1);
    } else {
        T one(1), zero(0);
        if constexpr (std::is_same_v<T, std::complex<double>>) {
            cblas_zgemv(CblasColMajor, op, n, n, &one, a, n, v, 1, &zero, y, 1);
        } else {
            cblas_cgemv(CblasColMajor, op, n, n, &one, a, n, v, 1, &zero, y, 1);
        }
    }
}

/**
 * A lower bound of ||m1 m2 ... x||₁-type products' 1-norm, by Hager's method on the operator
 * x → a^k x given a = `base` (column-major) and k, used for the scaling decision of expm.
 */
template <class T>
double power_norm_estimate(std::int64_t n, const Mat<T>& base, int k) {
    std::vector<T> x(static_cast<std::size_t>(n),
                     T(static_cast<Real<T>>(1.0 / static_cast<double>(n))));
    std::vector<T> y(static_cast<std::size_t>(n));
    auto apply = [&](bool adjoint, std::vector<T>& v) {
        for (int r = 0; r < k; ++r) {
            gemv_cm<T>(adjoint, n, base.data(), v.data(), y.data());
            v.swap(y);
        }
    };
    double est = 0;
    std::int64_t last = -1;
    for (int it = 0; it < 5; ++it) {
        std::vector<T> v = x;
        apply(false, v);
        double e = 0;
        for (const T& t : v) {
            e += static_cast<double>(std::abs(t));
        }
        if (it > 0 && e <= est) {
            break;
        }
        est = e;
        for (T& t : v) {
            Real<T> m = std::abs(t);
            t = m > 0 ? t / m : T(1);
        }
        apply(true, v);
        std::int64_t j = 0;
        double top = -1;
        double dot = 0;
        for (std::int64_t i = 0; i < n; ++i) {
            double m = static_cast<double>(std::abs(v[static_cast<std::size_t>(i)]));
            if (m > top) {
                top = m;
                j = i;
            }
            dot += static_cast<double>(std::real(conj_of(v[static_cast<std::size_t>(i)]) *
                                                 x[static_cast<std::size_t>(i)]));
        }
        if (it > 0 && (top <= dot || j == last)) {
            break;
        }
        std::fill(x.begin(), x.end(), T(0));
        x[static_cast<std::size_t>(j)] = T(1);
        last = j;
    }
    return est;
}

/** Padé coefficients b_0 .. b_m of degree m for the exponential. */
const std::vector<double>& pade(int m) {
    static const std::vector<double> b3{120, 60, 12, 1};
    static const std::vector<double> b5{30240, 15120, 3360, 420, 30, 1};
    static const std::vector<double> b7{17297280, 8648640, 1995840, 277200, 25200, 1512, 56, 1};
    static const std::vector<double> b9{17643225600.0, 8821612800.0, 2075673600.0, 302702400.0,
                                        30270240.0,    2162160.0,    110880.0,     3960.0,
                                        90.0,          1.0};
    static const std::vector<double> b13{64764752532480000.0,
                                         32382376266240000.0,
                                         7771770303897600.0,
                                         1187353796428800.0,
                                         129060195264000.0,
                                         10559470521600.0,
                                         670442572800.0,
                                         33522128640.0,
                                         1323241920.0,
                                         40840800.0,
                                         960960.0,
                                         16380.0,
                                         182.0,
                                         1.0};
    switch (m) {
    case 3:
        return b3;
    case 5:
        return b5;
    case 7:
        return b7;
    case 9:
        return b9;
    default:
        return b13;
    }
}

/** The reciprocal |c_(2m+1)| of the leading error coefficient of degree m (Al-Mohy–Higham). */
double error_coefficient(int m) {
    switch (m) {
    case 3:
        return 100800.0;
    case 5:
        return 10059033600.0;
    case 7:
        return 4487938430976000.0;
    case 9:
        return 5914384781877411840000.0;
    default:
        return 113250775606021113483283660800000000.0;
    }
}

/**
 * ell(a, m) of Al-Mohy and Higham: extra scaling steps when |a|^(2m+1) is large relative to
 * ||a||, which signals non-normality the norm-based choice would miss. ||(|a|)^p||₁ is exact for
 * a nonnegative matrix as the largest entry of 1ᵀ |a|^p.
 */
template <class T>
int ell(std::int64_t n, const Mat<T>& a, int m) {
    std::vector<double> absa(static_cast<std::size_t>(n * n));
    for (std::size_t i = 0; i < absa.size(); ++i) {
        absa[i] = static_cast<double>(std::abs(a[i]));
    }
    double anorm = 0;
    for (std::int64_t j = 0; j < n; ++j) {
        double s = 0;
        for (std::int64_t i = 0; i < n; ++i) {
            s += absa[static_cast<std::size_t>(i + j * n)];
        }
        anorm = std::max(anorm, s);
    }
    if (anorm == 0) {
        return 0;
    }
    std::vector<double> r(static_cast<std::size_t>(n), 1.0);
    std::vector<double> next(static_cast<std::size_t>(n));
    for (int p = 0; p < 2 * m + 1; ++p) {
        // rᵀ ← rᵀ |a|, that is r ← |a|ᵀ r.
        cblas_dgemv(CblasColMajor, CblasTrans, n, n, 1.0, absa.data(), n, r.data(), 1, 0.0,
                    next.data(), 1);
        r.swap(next);
    }
    double power = *std::max_element(r.begin(), r.end());
    double u = static_cast<double>(std::numeric_limits<Real<T>>::epsilon()) / 2;
    double alpha = power / (anorm * error_coefficient(m));
    if (!(alpha > 0)) {
        return 0;
    }
    return std::max(0, static_cast<int>(std::ceil(std::log2(alpha / u) / (2 * m))));
}

/** exp(a) for one column-major n x n matrix (Al-Mohy and Higham 2009, algorithm 6.1). */
template <class T>
Mat<T> expm_one(std::int64_t n, Mat<T> a) {
    bool single = std::is_same_v<Real<T>, float>;
    // θ_m: largest ||2^-s a|| for which degree m is accurate to the unit roundoff.
    const std::array<double, 5> theta =
        single ? std::array<double, 5>{4.258730016922831e-1, 1.880152677804762, 3.925724783138660,
                                       3.925724783138660, 3.925724783138660}
               : std::array<double, 5>{1.495585217958292e-2, 2.539398330063230e-1,
                                       9.504178996162932e-1, 2.097847961257068, 4.25};
    Mat<T> a2 = mul(n, a, a);
    Mat<T> a4 = mul(n, a2, a2);
    Mat<T> a6 = mul(n, a2, a4);
    double d4 = std::pow(static_cast<double>(one_norm(n, a4.data())), 0.25);
    double d6 = std::pow(static_cast<double>(one_norm(n, a6.data())), 1.0 / 6);
    double eta1 = std::max(d4, d6);
    auto pade_low = [&](int m) {
        const auto& b = pade(m);
        Mat<T> u;
        Mat<T> v;
        if (m == 3) {
            u = combine<T>(n, {{b[3], &a2}}, b[1]);
            v = combine<T>(n, {{b[2], &a2}}, b[0]);
        } else if (m == 5) {
            u = combine<T>(n, {{b[5], &a4}, {b[3], &a2}}, b[1]);
            v = combine<T>(n, {{b[4], &a4}, {b[2], &a2}}, b[0]);
        } else if (m == 7) {
            u = combine<T>(n, {{b[7], &a6}, {b[5], &a4}, {b[3], &a2}}, b[1]);
            v = combine<T>(n, {{b[6], &a6}, {b[4], &a4}, {b[2], &a2}}, b[0]);
        } else {
            Mat<T> a8 = mul(n, a4, a4);
            u = combine<T>(n, {{b[9], &a8}, {b[7], &a6}, {b[5], &a4}, {b[3], &a2}}, b[1]);
            v = combine<T>(n, {{b[8], &a8}, {b[6], &a6}, {b[4], &a4}, {b[2], &a2}}, b[0]);
        }
        Mat<T> au = mul(n, a, u);
        Mat<T> p(static_cast<std::size_t>(n * n));
        Mat<T> q(static_cast<std::size_t>(n * n));
        for (std::size_t i = 0; i < p.size(); ++i) {
            p[i] = v[i] + au[i];
            q[i] = v[i] - au[i];
        }
        return left_divide(n, q, p);
    };
    if (eta1 <= theta[0] && ell(n, a, 3) == 0) {
        return pade_low(3);
    }
    if (eta1 <= theta[1] && ell(n, a, 5) == 0) {
        return pade_low(5);
    }
    double d8 = std::pow(power_norm_estimate(n, a4, 2), 0.125);
    double eta3 = std::max(d6, d8);
    if (eta3 <= theta[2] && ell(n, a, 7) == 0) {
        return pade_low(7);
    }
    if (!single && eta3 <= theta[3] && ell(n, a, 9) == 0) {
        return pade_low(9);
    }
    // Degree 13 (7 in single precision) with scaling by 2^-s.
    int top = single ? 7 : 13;
    double d10 = std::pow(power_norm_estimate(n, a2, 5), 0.1);
    double eta4 = std::max(d8, d10);
    double eta5 = std::min(eta3, eta4);
    double theta_top = single ? theta[2] : theta[4];
    int s = std::max(0, static_cast<int>(std::ceil(std::log2(eta5 / theta_top))));
    if (!std::isfinite(eta5)) {
        s = 0;
    }
    auto scale_by = [&](Mat<T>& m, double f) {
        auto ff = static_cast<Real<T>>(f);
        for (T& x : m) {
            x *= ff;
        }
    };
    Mat<T> as = a;
    scale_by(as, std::ldexp(1.0, -s));
    s += ell(n, as, top);
    double f = std::ldexp(1.0, -s);
    scale_by(a, f);
    scale_by(a2, f * f);
    scale_by(a4, f * f * f * f);
    scale_by(a6, f * f * f * f * f * f);
    Mat<T> r;
    if (single) {
        r = pade_low(7);
    } else {
        const auto& b = pade(13);
        Mat<T> inner_u = combine<T>(n, {{b[13], &a6}, {b[11], &a4}, {b[9], &a2}}, 0.0);
        Mat<T> u1 = mul(n, a6, inner_u);
        Mat<T> u2 = combine<T>(n, {{1.0, &u1}, {b[7], &a6}, {b[5], &a4}, {b[3], &a2}}, b[1]);
        Mat<T> u = mul(n, a, u2);
        Mat<T> inner_v = combine<T>(n, {{b[12], &a6}, {b[10], &a4}, {b[8], &a2}}, 0.0);
        Mat<T> v1 = mul(n, a6, inner_v);
        Mat<T> v = combine<T>(n, {{1.0, &v1}, {b[6], &a6}, {b[4], &a4}, {b[2], &a2}}, b[0]);
        Mat<T> p(static_cast<std::size_t>(n * n));
        Mat<T> q(static_cast<std::size_t>(n * n));
        for (std::size_t i = 0; i < p.size(); ++i) {
            p[i] = v[i] + u[i];
            q[i] = v[i] - u[i];
        }
        r = left_divide(n, q, p);
    }
    for (int k = 0; k < s; ++k) {
        r = mul(n, r, r);
    }
    return r;
}

/** Complex Schur form a = z t zᴴ (t upper triangular), column-major, in place. */
template <class C>
void complex_schur(std::int64_t n, Mat<C>& t, Mat<C>& z, const char* function, std::int64_t index,
                   std::int64_t count) {
    using T = C;
    z.assign(static_cast<std::size_t>(std::max<std::int64_t>(n * n, 1)), C(0));
    if (n == 0) {
        return;
    }
    Int nn = n;
    Int sdim = 0;
    Int info = 0;
    char jobvs = 'V';
    char sort = 'N';
    Int lwork = -1;
    C q{};
    std::vector<C> w(static_cast<std::size_t>(n));
    std::vector<Real<C>> rwork(static_cast<std::size_t>(n));
    std::vector<__LAPACK_bool> bwork(static_cast<std::size_t>(n));
    PYST_LAPACK(gees, &jobvs, &sort, nullptr, &nn, t.data(), &nn, &sdim, w.data(), z.data(), &nn,
                &q, &lwork, rwork.data(), bwork.data(), &info);
    lwork = std::max<Int>(1, static_cast<Int>(q.real()));
    std::vector<C> work(static_cast<std::size_t>(lwork));
    PYST_LAPACK(gees, &jobvs, &sort, nullptr, &nn, t.data(), &nn, &sdim, w.data(), z.data(), &nn,
                work.data(), &lwork, rwork.data(), bwork.data(), &info);
    if (info > 0) {
        fail(function, index, count, "did not converge in the Schur decomposition",
             "check the input for extreme values");
    }
}

/**
 * The principal square root of the upper triangular block t[lo:hi, lo:hi] into r (column-major
 * n x n): recursive halving, the coupling block from the Sylvester equation
 * R11 X + X R22 = T12 (trsyl), and the scalar recurrence below 64 columns.
 */
template <class C>
void sqrt_triangular(std::int64_t n, const Mat<C>& t, Mat<C>& r, std::int64_t lo, std::int64_t hi) {
    using T = C;
    std::int64_t size = hi - lo;
    if (size <= 64) {
        for (std::int64_t j = lo; j < hi; ++j) {
            r[static_cast<std::size_t>(j + j * n)] =
                std::sqrt(t[static_cast<std::size_t>(j + j * n)]);
            for (std::int64_t i = j - 1; i >= lo; --i) {
                C s = t[static_cast<std::size_t>(i + j * n)];
                for (std::int64_t k = i + 1; k < j; ++k) {
                    s -= r[static_cast<std::size_t>(i + k * n)] *
                         r[static_cast<std::size_t>(k + j * n)];
                }
                r[static_cast<std::size_t>(i + j * n)] =
                    s / (r[static_cast<std::size_t>(i + i * n)] +
                         r[static_cast<std::size_t>(j + j * n)]);
            }
        }
        return;
    }
    std::int64_t mid = lo + size / 2;
    sqrt_triangular(n, t, r, lo, mid);
    sqrt_triangular(n, t, r, mid, hi);
    Int m1 = mid - lo;
    Int m2 = hi - mid;
    Int ld = n;
    Int isgn = 1;
    Real<C> scale = 1;
    Int info = 0;
    char no = 'N';
    // X = T12 into r12, then R11 X + X R22 = scale T12.
    for (std::int64_t j = mid; j < hi; ++j) {
        for (std::int64_t i = lo; i < mid; ++i) {
            r[static_cast<std::size_t>(i + j * n)] = t[static_cast<std::size_t>(i + j * n)];
        }
    }
    PYST_LAPACK(trsyl, &no, &no, &isgn, &m1, &m2, r.data() + lo + lo * n, &ld,
                r.data() + mid + mid * n, &ld, r.data() + lo + mid * n, &ld, &scale, &info);
    if (scale != 1) {
        for (std::int64_t j = mid; j < hi; ++j) {
            for (std::int64_t i = lo; i < mid; ++i) {
                r[static_cast<std::size_t>(i + j * n)] /= scale;
            }
        }
    }
}

/** log(t) of an upper triangular t (inverse scaling and squaring with the [7/7] Padé
 * approximant of log(1 + x) as 7-point Gauss–Legendre partial fractions). */
template <class C>
Mat<C> log_triangular(std::int64_t n, Mat<C> t) {
    int s = 0;
    for (; s < 60; ++s) {
        double dist = 0;
        for (std::int64_t j = 0; j < n; ++j) {
            double col = 0;
            for (std::int64_t i = 0; i <= j; ++i) {
                C v = t[static_cast<std::size_t>(i + j * n)] - (i == j ? C(1) : C(0));
                col += static_cast<double>(std::abs(v));
            }
            dist = std::max(dist, col);
        }
        // θ_7 of Al-Mohy and Higham: ||T - I|| <= 0.288 makes the [7/7] approximant exact to the
        // unit roundoff (0.62 in single precision for the same degree is not used: 0.288 serves).
        if (dist <= 0.288) {
            break;
        }
        Mat<C> r(static_cast<std::size_t>(n * n), C(0));
        sqrt_triangular(n, t, r, 0, n);
        t.swap(r);
    }
    Mat<C> x = t;
    for (std::int64_t i = 0; i < n; ++i) {
        x[static_cast<std::size_t>(i + i * n)] -= C(1);
    }
    Mat<C> out(static_cast<std::size_t>(n * n), C(0));
    for (std::size_t k = 0; k < special::kGaussLegendre7Nodes.size(); ++k) {
        // Nodes and weights on [0, 1]: (1 + node) / 2 and weight / 2.
        auto node = static_cast<Real<C>>((1.0 + special::kGaussLegendre7Nodes[k]) / 2);
        auto weight = static_cast<Real<C>>(special::kGaussLegendre7Weights[k] / 2);
        // y = (I + node x)⁻¹ x, both triangular: a triangular solve.
        Mat<C> m(static_cast<std::size_t>(n * n));
        for (std::size_t i = 0; i < m.size(); ++i) {
            m[i] = node * x[i];
        }
        for (std::int64_t i = 0; i < n; ++i) {
            m[static_cast<std::size_t>(i + i * n)] += C(1);
        }
        Mat<C> y = x;
        lapack::trtrs<C>('U', 'N', 'N', n, n, m.data(), n, y.data(), n);
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] += weight * y[i];
        }
    }
    auto factor = static_cast<Real<C>>(std::ldexp(1.0, s));
    for (C& v : out) {
        v *= factor;
    }
    return out;
}

/** Real Schur form a = z t zᵀ (t quasi-triangular with 1 x 1 and standardized 2 x 2 blocks). */
template <class T>
void real_schur(std::int64_t n, Mat<T>& t, Mat<T>& z, const char* function, std::int64_t index,
                std::int64_t count) {
    z.assign(static_cast<std::size_t>(std::max<std::int64_t>(n * n, 1)), T(0));
    if (n == 0) {
        return;
    }
    Int nn = n;
    Int sdim = 0;
    Int info = 0;
    char jobvs = 'V';
    char sort = 'N';
    Int lwork = -1;
    T q{};
    std::vector<T> wr(static_cast<std::size_t>(n));
    std::vector<T> wi(static_cast<std::size_t>(n));
    std::vector<__LAPACK_bool> bwork(static_cast<std::size_t>(n));
    PYST_LAPACK(gees, &jobvs, &sort, nullptr, &nn, t.data(), &nn, &sdim, wr.data(), wi.data(),
                z.data(), &nn, &q, &lwork, bwork.data(), &info);
    lwork = std::max<Int>(1, static_cast<Int>(q));
    std::vector<T> work(static_cast<std::size_t>(lwork));
    PYST_LAPACK(gees, &jobvs, &sort, nullptr, &nn, t.data(), &nn, &sdim, wr.data(), wi.data(),
                z.data(), &nn, work.data(), &lwork, bwork.data(), &info);
    if (info > 0) {
        fail(function, index, count, "did not converge in the Schur decomposition",
             "check the input for extreme values");
    }
}

/** Solve r_ii x + x r_jj = c in place for blocks of the quasi-triangular r (dtrsyl). */
template <class T>
void block_sylvester(std::int64_t n, T* rii, Int p, T* rjj, Int q, T* c) {
    Int ld = n;
    Int isgn = 1;
    T scale = 1;
    Int info = 0;
    char no = 'N';
    PYST_LAPACK(trsyl, &no, &no, &isgn, &p, &q, rii, &ld, rjj, &ld, c, &ld, &scale, &info);
    if (scale != 1) {
        for (Int j = 0; j < q; ++j) {
            for (Int i = 0; i < p; ++i) {
                c[i + j * n] /= scale;
            }
        }
    }
}

/**
 * The principal square root of the quasi-triangular block t[lo:hi, lo:hi] (real Schur method of
 * Higham): 1 x 1 blocks take the square root, a 2 x 2 block with eigenvalues θ ± iμ becomes
 * αI + (B - θI) / (2α) with α = √((θ + |λ|) / 2), the coupling blocks solve small Sylvester
 * equations, and halves above 64 columns (split at block boundaries) are coupled by one dtrsyl.
 */
template <class T>
void sqrt_quasi_triangular(std::int64_t n, const Mat<T>& t, Mat<T>& r, std::int64_t lo,
                           std::int64_t hi) {
    auto at = [&](const Mat<T>& m, std::int64_t i, std::int64_t j) -> T {
        return m[static_cast<std::size_t>(i + j * n)];
    };
    std::int64_t size = hi - lo;
    if (size <= 64) {
        // Block starts and sizes of the diagonal.
        std::vector<std::int64_t> start;
        std::vector<std::int64_t> width;
        for (std::int64_t k = lo; k < hi;) {
            bool two = k + 1 < hi && at(t, k + 1, k) != T(0);
            start.push_back(k);
            width.push_back(two ? 2 : 1);
            k += two ? 2 : 1;
        }
        for (std::size_t jb = 0; jb < start.size(); ++jb) {
            std::int64_t j = start[jb];
            if (width[jb] == 1) {
                r[static_cast<std::size_t>(j + j * n)] = std::sqrt(at(t, j, j));
            } else {
                T a = at(t, j, j);
                T b = at(t, j, j + 1);
                T c = at(t, j + 1, j);
                T d = at(t, j + 1, j + 1);
                T theta = (a + d) / 2;
                T mu = std::sqrt(std::max(T(0), -((a - d) * (a - d) / 4 + b * c)));
                T alpha = std::sqrt((theta + std::hypot(theta, mu)) / 2);
                T inv = 1 / (2 * alpha);
                r[static_cast<std::size_t>(j + j * n)] = alpha + (a - theta) * inv;
                r[static_cast<std::size_t>(j + (j + 1) * n)] = b * inv;
                r[static_cast<std::size_t>(j + 1 + j * n)] = c * inv;
                r[static_cast<std::size_t>(j + 1 + (j + 1) * n)] = alpha + (d - theta) * inv;
            }
            for (std::size_t ib = jb; ib-- > 0;) {
                std::int64_t i = start[ib];
                std::int64_t p = width[ib];
                std::int64_t q = width[jb];
                // c = t_ij - sum_k r_ik r_kj over the blocks between, into r_ij.
                for (std::int64_t cj = 0; cj < q; ++cj) {
                    for (std::int64_t ci = 0; ci < p; ++ci) {
                        T sum = at(t, i + ci, j + cj);
                        for (std::int64_t k = i + p; k < j; ++k) {
                            sum -= at(r, i + ci, k) * at(r, k, j + cj);
                        }
                        r[static_cast<std::size_t>(i + ci + (j + cj) * n)] = sum;
                    }
                }
                if (p == 1 && q == 1) {
                    r[static_cast<std::size_t>(i + j * n)] /= at(r, i, i) + at(r, j, j);
                } else {
                    block_sylvester<T>(n, r.data() + i + i * n, static_cast<Int>(p),
                                       r.data() + j + j * n, static_cast<Int>(q),
                                       r.data() + i + j * n);
                }
            }
        }
        return;
    }
    std::int64_t mid = lo + size / 2;
    if (at(t, mid, mid - 1) != T(0)) {
        ++mid; // do not split a 2 x 2 block
    }
    sqrt_quasi_triangular(n, t, r, lo, mid);
    sqrt_quasi_triangular(n, t, r, mid, hi);
    for (std::int64_t j = mid; j < hi; ++j) {
        for (std::int64_t i = lo; i < mid; ++i) {
            r[static_cast<std::size_t>(i + j * n)] = at(t, i, j);
        }
    }
    block_sylvester<T>(n, r.data() + lo + lo * n, static_cast<Int>(mid - lo),
                       r.data() + mid + mid * n, static_cast<Int>(hi - mid),
                       r.data() + lo + mid * n);
}

/** z f zᵀ for real column-major matrices. */
template <class T>
Mat<T> back_transform_real(std::int64_t n, const Mat<T>& z, const Mat<T>& f) {
    Mat<T> zf = mul(n, z, f);
    Mat<T> zt(static_cast<std::size_t>(n * n));
    transpose_copy(z.data(), n, n, n, zt.data(), n);
    return mul(n, zf, zt);
}

/** z f(t) zᴴ for column-major matrices. */
template <class C>
Mat<C> back_transform(std::int64_t n, const Mat<C>& z, const Mat<C>& f) {
    Mat<C> zf = mul(n, z, f);
    Mat<C> zh(static_cast<std::size_t>(n * n));
    transpose_copy<C, true>(z.data(), n, n, n, zh.data(), n);
    return mul(n, zf, zh);
}

enum class Function { Exp, Sqrt, Log };

/** f(w) for a Hermitian matrix's real eigenvalue; nan where a real input has no real result. */
template <class T>
T apply_scalar(Function f, Real<T> w) {
    if constexpr (kComplex<T>) {
        switch (f) {
        case Function::Exp:
            return T(std::exp(w));
        case Function::Sqrt:
            return std::sqrt(T(w));
        default:
            return std::log(T(w));
        }
    } else {
        switch (f) {
        case Function::Exp:
            return std::exp(w);
        case Function::Sqrt:
            return std::sqrt(w);
        default:
            return std::log(w);
        }
    }
}

const char* function_name(Function f) {
    return f == Function::Exp ? "expm" : (f == Function::Sqrt ? "sqrtm" : "logm");
}

NDArray matrix_function(const NDArray& a_in, Function fn, bool hermitian) {
    const char* name = function_name(fn);
    need_square(a_in, name, "a");
    std::int64_t n = rows(a_in);
    DType d = compute_dtype(a_in.dtype(), name);
    Shape batch = batch_of(a_in, 2);
    NDArray a = contiguous(a_in, a_in.shape(), d);
    NDArray out = NDArray::allocate(d, a_in.shape());
    std::int64_t count = shape_size(batch, name);
    if (n == 0) {
        return out;
    }
    dispatch(d, [&]<class T>() {
        using C = std::complex<Real<T>>;
        for_each_matrix(count, n, [&](std::int64_t lo, std::int64_t hi) {
            Mat<T> w;
            for (std::int64_t t = lo; t < hi; ++t) {
                need_finite<T>(a, t, n * n, name, count);
                load(a, t, n, n, w);
                Mat<T> result;
                if (hermitian) {
                    // f on the eigenvalues of the lower triangle: v diag(f(w)) vᴴ.
                    std::vector<Real<T>> values(static_cast<std::size_t>(n));
                    Int info = lapack::syevd<T>('V', n, w.data(), n, values.data());
                    if (info > 0) {
                        fail(name, t, count, "did not converge in the eigenvalue solver",
                             "check the input for extreme values");
                    }
                    Mat<T> fv(static_cast<std::size_t>(n * n));
                    for (std::int64_t j = 0; j < n; ++j) {
                        T fj = apply_scalar<T>(fn, values[static_cast<std::size_t>(j)]);
                        for (std::int64_t i = 0; i < n; ++i) {
                            fv[static_cast<std::size_t>(i + j * n)] =
                                w[static_cast<std::size_t>(i + j * n)] * fj;
                        }
                    }
                    result.assign(static_cast<std::size_t>(n * n), T(0));
                    Mat<T> vh(static_cast<std::size_t>(n * n));
                    transpose_copy<T, true>(w.data(), n, n, n, vh.data(), n);
                    mul(n, fv.data(), vh.data(), result.data());
                } else if (fn == Function::Exp) {
                    result = expm_one<T>(n, w);
                } else if (fn == Function::Sqrt && !kComplex<T>) {
                    if constexpr (!kComplex<T>) {
                        // Real Schur method: real arithmetic throughout. A negative 1 x 1 block is
                        // a negative real eigenvalue, which has no real square root.
                        Mat<T> z;
                        real_schur(n, w, z, name, t, count);
                        bool negative = false;
                        for (std::int64_t k = 0; k < n; ++k) {
                            bool in_pair =
                                (k + 1 < n && w[static_cast<std::size_t>(k + 1 + k * n)] != T(0)) ||
                                (k > 0 && w[static_cast<std::size_t>(k + (k - 1) * n)] != T(0));
                            if (!in_pair && w[static_cast<std::size_t>(k + k * n)] < 0) {
                                negative = true;
                            }
                        }
                        if (negative) {
                            result.assign(static_cast<std::size_t>(n * n),
                                          std::numeric_limits<T>::quiet_NaN());
                        } else {
                            Mat<T> r(static_cast<std::size_t>(n * n), T(0));
                            sqrt_quasi_triangular(n, w, r, 0, n);
                            result = back_transform_real(n, z, r);
                        }
                    }
                } else {
                    // Complex Schur form, f of the triangle, back-transform; a real input keeps the
                    // real part, and has no real result with an eigenvalue on the negative real
                    // axis.
                    Mat<C> tc(w.size());
                    for (std::size_t i = 0; i < w.size(); ++i) {
                        tc[i] = C(w[i]);
                    }
                    Mat<C> z;
                    complex_schur(n, tc, z, name, t, count);
                    bool no_real_result = false;
                    if constexpr (!kComplex<T>) {
                        for (std::int64_t i = 0; i < n; ++i) {
                            C e = tc[static_cast<std::size_t>(i + i * n)];
                            double tiny =
                                64 * static_cast<double>(std::numeric_limits<Real<T>>::epsilon());
                            if (e.real() < 0 && static_cast<double>(std::abs(e.imag())) <=
                                                    tiny * static_cast<double>(std::abs(e))) {
                                no_real_result = true;
                            }
                        }
                    }
                    Mat<C> f;
                    if (fn == Function::Sqrt) {
                        f.assign(static_cast<std::size_t>(n * n), C(0));
                        sqrt_triangular(n, tc, f, 0, n);
                    } else {
                        f = log_triangular(n, tc);
                    }
                    Mat<C> back = back_transform(n, z, f);
                    result.resize(back.size());
                    for (std::size_t i = 0; i < back.size(); ++i) {
                        if constexpr (kComplex<T>) {
                            result[i] = back[i];
                        } else {
                            result[i] = no_real_result ? std::numeric_limits<T>::quiet_NaN()
                                                       : back[i].real();
                        }
                    }
                }
                store(result, n, t, n, n, out);
            }
        });
    });
    return out;
}

#undef PYST_LAPACK

} // namespace

NDArray expm(const NDArray& a, bool hermitian) {
    return matrix_function(a, Function::Exp, hermitian);
}

NDArray sqrtm(const NDArray& a, bool hermitian) {
    return matrix_function(a, Function::Sqrt, hermitian);
}

NDArray logm(const NDArray& a, bool hermitian) {
    return matrix_function(a, Function::Log, hermitian);
}

} // namespace pyst::linalg
