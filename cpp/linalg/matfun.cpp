// SPDX-License-Identifier: MIT
/**
 * @file
 * Matrix functions: the exponential (scaling and squaring with Taylor polynomials), the
 * principal square root (blocked Schur method) and the principal logarithm (inverse scaling and
 * squaring on the Schur form) (docs/design/linalg.md section 7).
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <memory>
#include <numbers>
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

/** The largest column sum of |a|; each column summed in order, four columns at a time. */
template <class T>
Real<T> one_norm(std::int64_t n, const T* a) {
    Real<T> best = 0;
    std::int64_t j = 0;
    for (; j + 4 <= n; j += 4) {
        const T* c = a + j * n;
        Real<T> s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (std::int64_t i = 0; i < n; ++i) {
            s0 += std::abs(c[i]);
            s1 += std::abs(c[i + n]);
            s2 += std::abs(c[i + 2 * n]);
            s3 += std::abs(c[i + 3 * n]);
        }
        best = std::max(best, std::max(std::max(s0, s1), std::max(s2, s3)));
    }
    for (; j < n; ++j) {
        Real<T> s = 0;
        for (std::int64_t i = 0; i < n; ++i) {
            s += std::abs(a[i + j * n]);
        }
        best = std::max(best, s);
    }
    return best;
}

/** c = a b + c for column-major n x n matrices. */
template <class T>
void mul_add(std::int64_t n, const T* a, const T* b, T* c) {
    if constexpr (std::is_same_v<T, double>) {
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, a, n, b, n, 1.0, c, n);
    } else if constexpr (std::is_same_v<T, float>) {
        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0F, a, n, b, n, 1.0F, c,
                    n);
    } else {
        T one(1);
        if constexpr (std::is_same_v<T, std::complex<double>>) {
            cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n, &one, a, n, b, n, &one,
                        c, n);
        } else {
            cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n, &one, a, n, b, n, &one,
                        c, n);
        }
    }
}

/**
 * out_j = c_j0 I + sum_k c_jk m_k for J outputs over K column-major n x n matrices, in one pass
 * over chunks that stay in the first-level cache; each sum is accumulated in the order of k.
 */
template <class T, std::size_t K, std::size_t J>
void combine(std::int64_t n, const std::array<const T*, K>& m,
             const std::array<std::array<double, K + 1>, J>& c, const std::array<T*, J>& out) {
    std::array<std::array<Real<T>, K + 1>, J> d{};
    for (std::size_t j = 0; j < J; ++j) {
        for (std::size_t k = 0; k <= K; ++k) {
            d[j][k] = static_cast<Real<T>>(c[j][k]);
        }
    }
    constexpr std::size_t kChunk = 256;
    auto size = static_cast<std::size_t>(n * n);
    for (std::size_t lo = 0; lo < size; lo += kChunk) {
        std::size_t hi = std::min(size, lo + kChunk);
        for (std::size_t j = 0; j < J; ++j) {
            T* __restrict o = out[j];
            const T* __restrict m0 = m[0];
            Real<T> d0 = d[j][1];
            for (std::size_t i = lo; i < hi; ++i) {
                o[i] = d0 * m0[i];
            }
            for (std::size_t k = 1; k < K; ++k) {
                const T* __restrict mk = m[k];
                Real<T> dk = d[j][k + 1];
                for (std::size_t i = lo; i < hi; ++i) {
                    o[i] += dk * mk[i];
                }
            }
        }
    }
    for (std::size_t j = 0; j < J; ++j) {
        for (std::int64_t i = 0; i < n; ++i) {
            out[j][static_cast<std::size_t>(i + i * n)] += T(d[j][0]);
        }
    }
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
 * A lower bound of ||m_1 m_2 ... m_k||₁ for column-major n x n matrices, by Hager's method on
 * the operator x → m_1 (m_2 (... m_k x)); used for the degree and scaling of expm.
 */
template <class T, std::size_t K>
double product_norm_estimate(std::int64_t n, const std::array<const T*, K>& factors) {
    std::vector<T> x(static_cast<std::size_t>(n),
                     T(static_cast<Real<T>>(1.0 / static_cast<double>(n))));
    std::vector<T> y(static_cast<std::size_t>(n));
    auto apply = [&](bool adjoint, std::vector<T>& v) {
        for (std::size_t r = 0; r < K; ++r) {
            const T* m = factors[adjoint ? r : K - 1 - r];
            gemv_cm<T>(adjoint, n, m, v.data(), y.data());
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

#include "linalg/expm_taylor.inc"

/** The largest order at which expm computes ||a^4|| and ||a^5|| exactly. */
constexpr std::int64_t kExactNorm = 64;

/** The buffers of expm_one, reused across the matrices of a batch. */
template <class T>
struct ExpmWork {
    /** An n x n buffer, left uninitialized. */
    struct Buffer {
        std::unique_ptr<T[]> p;
        std::size_t size = 0;
        T* data() { return p.get(); }
    };
    Buffer a2, a3, a6, b1, b3, b4, b5;

    void resize(std::int64_t n) {
        auto size = static_cast<std::size_t>(n * n);
        for (Buffer* m : {&a2, &a3, &a6, &b1, &b3, &b4, &b5}) {
            if (m->size < size) {
                m->p.reset(new T[size]);
                m->size = size;
            }
        }
    }
};

/**
 * exp(a) for one column-major n x n matrix into r, by scaling and squaring with the Taylor
 * polynomials of degree 1, 2, 4, 8, 12 and 18 evaluated in 0, 1, 2, 3, 4 and 5 products (Bader,
 * Blanes and Casas, Mathematics 7, 1174, 2019; coefficients from tools/expm_taylor.py); a is
 * overwritten.
 *
 * T_m(2^-s a)^(2^s) = exp(a + e) with ||e|| <= u ||a|| when α_p(2^-s a) <= θ_m, where
 * α_p = max(||a^p||^(1/p), ||a^(p+1)||^(1/(p+1))) for any p with p (p - 1) <= m + 1 (Al-Mohy and
 * Higham, 2009, theorem 4.2): the smallest α_p over p <= 4 sets the degree and s. ||a^p|| is
 * exact for the powers the schemes compute (a, a², a³), and for a⁴ and a⁵ up to kExactNorm
 * columns; above, Hager's estimate, taken for ||a⁵|| only when it can change the decision. float32
 * uses the single-precision θ_m and degrees up to 12.
 */
template <class T>
void expm_one(std::int64_t n, Mat<T>& a, Mat<T>& r, ExpmWork<T>& w) {
    constexpr bool single = std::is_same_v<Real<T>, float>;
    const double* theta = single ? kTaylorThetaSingle : kTaylorThetaDouble;
    const double theta12 = theta[4];
    const double theta_top = single ? theta[4] : theta[5];
    w.resize(n);
    auto size = static_cast<std::size_t>(n * n);
    r.resize(size);
    T* A = a.data();
    T* R = r.data();
    // exp(a) = e^μ exp(a - μI) with μ = tr(a)/n, the shift that minimizes ||a - μI||_F (Higham,
    // SIAM J. Matrix Anal. Appl. 26, 1179, 2005, section 4): taken when it lowers ||a||₁ and e^μ
    // is a normal number. The Taylor sums then see eigenvalues centred at zero, where the
    // cancellation of the terms of a polynomial at a negative argument (u e^(2|x|) instead of
    // u for e^x) stays small.
    T mu(0);
    for (std::int64_t i = 0; i < n; ++i) {
        mu += A[static_cast<std::size_t>(i + i * n)];
    }
    mu /= static_cast<Real<T>>(n);
    double n1 = static_cast<double>(one_norm(n, A));
    T scale(1);
    if (mu != T(0)) {
        auto limit =
            static_cast<double>(std::numeric_limits<Real<T>>::max_exponent - 4) * std::numbers::ln2;
        if (std::abs(static_cast<double>(std::real(mu))) < limit) {
            std::vector<T> diagonal(static_cast<std::size_t>(n));
            for (std::int64_t i = 0; i < n; ++i) {
                T& d = A[static_cast<std::size_t>(i + i * n)];
                diagonal[static_cast<std::size_t>(i)] = d;
                d -= mu;
            }
            double shifted = static_cast<double>(one_norm(n, A));
            if (shifted < n1) {
                n1 = shifted;
                scale = std::exp(mu);
            } else {
                for (std::int64_t i = 0; i < n; ++i) {
                    A[static_cast<std::size_t>(i + i * n)] = diagonal[static_cast<std::size_t>(i)];
                }
            }
        }
    }
    // A matrix of a huge norm is scaled first, so that its powers stay finite; those steps join
    // the squarings.
    int s0 = 0;
    if (n1 > std::ldexp(1.0, std::numeric_limits<Real<T>>::max_exponent / 8)) {
        s0 = std::ilogb(n1) + 1;
        auto f = static_cast<Real<T>>(std::ldexp(1.0, -s0));
        for (std::size_t i = 0; i < size; ++i) {
            A[i] *= f;
        }
        n1 = std::ldexp(n1, -s0);
    }
    auto square = [&](int s) {
        T* cur = R;
        T* other = w.a2.data();
        for (int k = 0; k < s; ++k) {
            mul(n, cur, cur, other);
            std::swap(cur, other);
        }
        if (cur != R) {
            std::copy(cur, cur + size, R);
        }
        if (scale != T(1)) {
            for (std::size_t i = 0; i < size; ++i) {
                R[i] *= scale;
            }
        }
    };
    if (n1 <= theta[0]) {
        combine<T, 1, 1>(n, {A}, {{{1, 1}}}, {R});
        square(s0);
        return;
    }
    T* A2 = w.a2.data();
    mul(n, A, A, A2);
    double n2 = static_cast<double>(one_norm(n, A2));
    double d2 = std::sqrt(n2);
    // α_1 and α_2 with the bound ||a³|| <= ||a|| ||a²||.
    double alpha = std::min(n1, std::max(d2, std::cbrt(n1 * n2)));
    if (alpha <= theta[1]) {
        combine<T, 2, 1>(n, {A, A2}, {{{1, 1, 0.5}}}, {R});
        square(s0);
        return;
    }
    if (alpha <= theta[2]) {
        // I + a + a² (I/2 + a/6 + a²/24).
        T* c = w.b1.data();
        combine<T, 2, 2>(n, {A, A2}, {{{1, 1, 0}, {0.5, 1.0 / 6, 1.0 / 24}}}, {R, c});
        mul_add(n, A2, c, R);
        square(s0);
        return;
    }
    if (alpha <= theta[3]) {
        // α_3 <= max(||a³||^(1/3), ||a²||^(1/2)) is not below the α above, which therefore
        // stands for degree 8.
        const double* x = kTaylor8;
        T* c = w.b1.data();
        T* a4 = w.b3.data();
        T* left = w.b4.data();
        T* right = w.b5.data();
        combine<T, 2, 1>(n, {A, A2}, {{{0, x[0], x[1]}}}, {c});
        mul(n, A2, c, a4);
        combine<T, 3, 3>(n, {A, A2, a4},
                         {{{0, 0, x[2], 1}, {x[3], x[4], x[5], x[6]}, {x[7], x[8], x[9], 0}}},
                         {left, right, R});
        mul_add(n, left, right, R);
        square(s0);
        return;
    }
    T* A3 = w.a3.data();
    mul(n, A2, A, A3);
    double n3 = static_cast<double>(one_norm(n, A3));
    double d3 = std::cbrt(n3);
    bool exact = n <= kExactNorm;
    T* scratch = w.b1.data();
    double d4 = 0;
    if (exact) {
        mul(n, A2, A2, scratch);
        d4 = std::pow(static_cast<double>(one_norm(n, scratch)), 0.25);
    } else {
        d4 = std::pow(product_norm_estimate<T, 2>(n, {A2, A2}), 0.25);
    }
    alpha = std::min({n1, std::max(d2, d3), std::max(d3, d4)});
    // The degree and the scaling steps that an α calls for.
    auto steps = [&](double x) {
        if (x <= theta12) {
            return -1;
        }
        return std::max(0, static_cast<int>(std::ceil(std::log2(x / theta_top))));
    };
    if (d4 < alpha && steps(d4) < steps(alpha)) {
        double d5 = 0;
        if (exact) {
            mul(n, A2, A3, scratch);
            d5 = std::pow(static_cast<double>(one_norm(n, scratch)), 0.2);
        } else {
            d5 = std::pow(product_norm_estimate<T, 2>(n, {A2, A3}), 0.2);
        }
        alpha = std::min(alpha, std::max(d4, d5));
    }
    int s = steps(alpha);
    int degree = s < 0 ? 12 : (single ? 12 : 18);
    s = std::max(s, 0);
    // The scaling 2^-s is carried by the coefficients, f^k on those of a^k: products by powers
    // of two are exact, so the bits are those of the scaled powers without the passes that scale
    // them. The coefficients times f^6 (f^3 for degree 12) must stay normal numbers (the
    // smallest is above 2^-20); otherwise the powers are scaled.
    double f = std::ldexp(1.0, -s);
    int top_power = degree == 18 ? 6 : 3;
    if (top_power * s > std::numeric_limits<Real<T>>::max_exponent - 24) {
        auto scale_by = [&](T* m, double g) {
            auto gg = static_cast<Real<T>>(g);
            for (std::size_t i = 0; i < size; ++i) {
                m[i] *= gg;
            }
        };
        scale_by(A, f);
        scale_by(A2, f * f);
        scale_by(A3, f * f * f);
        f = 1;
    }
    double f2 = f * f;
    double f3 = f2 * f;
    if (degree == 12) {
        // A6 = B3 + B4 B4, T12 = B1 + (B2 + A6) A6.
        std::array<std::array<double, 4>, 4> c{};
        for (std::size_t j = 0; j < 4; ++j) {
            const double* b = kTaylor12[j];
            c[j] = {b[0], b[1] * f, b[2] * f2, b[3] * f3};
        }
        T* b2 = w.b1.data();
        T* b3 = w.b3.data();
        T* b4 = w.b4.data();
        combine<T, 3, 4>(n, {A, A2, A3}, c, {R, b2, b3, b4});
        mul_add(n, b4, b4, b3);
        for (std::size_t i = 0; i < size; ++i) {
            b2[i] += b3[i];
        }
        mul_add(n, b2, b3, R);
    } else {
        // A9 = B1 B5 + B4, T18 = B2 + (B3 + A9) A9.
        T* A6 = w.a6.data();
        mul(n, A3, A3, A6);
        double f6 = f3 * f3;
        std::array<std::array<double, 5>, 5> c{};
        for (std::size_t j = 0; j < 5; ++j) {
            const double* b = kTaylor18[j];
            c[j] = {b[0], b[1] * f, b[2] * f2, b[3] * f3, b[4] * f6};
        }
        T* b1 = w.b1.data();
        T* b3 = w.b3.data();
        T* b4 = w.b4.data();
        T* b5 = w.b5.data();
        combine<T, 4, 5>(n, {A, A2, A3, A6}, c, {b1, R, b3, b4, b5});
        mul_add(n, b1, b5, b4);
        for (std::size_t i = 0; i < size; ++i) {
            b3[i] += b4[i];
        }
        mul_add(n, b3, b4, R);
    }
    square(s + s0);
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
 * Solve a x + x b = scale c in place for (quasi-)triangular a (m x m) and b (k x k) by the
 * blocked, level-3 trsyl3 (2.5 times faster than trsyl at 128, 4.4 times at 256), then divide by
 * the scale that guards against overflow.
 */
template <class T>
void triangular_sylvester(Int m, Int k, const T* a, Int lda, const T* b, Int ldb, T* c, Int ldc) {
    char no = 'N';
    Int isgn = 1;
    Int info = 0;
    Real<T> scale = 1;
    Int ldswork = -1;
    Real<T> query[2] = {0, 0};
    if constexpr (kComplex<T>) {
        PYST_LAPACK(trsyl3, &no, &no, &isgn, &m, &k, a, &lda, b, &ldb, c, &ldc, &scale, query,
                    &ldswork, &info);
        ldswork = std::max<Int>(2, static_cast<Int>(query[0]));
        std::vector<Real<T>> swork(
            static_cast<std::size_t>(ldswork * std::max<Int>(2, static_cast<Int>(query[1]))));
        PYST_LAPACK(trsyl3, &no, &no, &isgn, &m, &k, a, &lda, b, &ldb, c, &ldc, &scale,
                    swork.data(), &ldswork, &info);
    } else {
        Int liwork = -1;
        Int iquery = 0;
        PYST_LAPACK(trsyl3, &no, &no, &isgn, &m, &k, a, &lda, b, &ldb, c, &ldc, &scale, &iquery,
                    &liwork, query, &ldswork, &info);
        liwork = std::max<Int>(1, iquery);
        ldswork = std::max<Int>(2, static_cast<Int>(query[0]));
        std::vector<Int> iwork(static_cast<std::size_t>(liwork));
        std::vector<Real<T>> swork(
            static_cast<std::size_t>(ldswork * std::max<Int>(2, static_cast<Int>(query[1]))));
        PYST_LAPACK(trsyl3, &no, &no, &isgn, &m, &k, a, &lda, b, &ldb, c, &ldc, &scale,
                    iwork.data(), &liwork, swork.data(), &ldswork, &info);
    }
    if (scale != 1) {
        for (Int j = 0; j < k; ++j) {
            for (Int i = 0; i < m; ++i) {
                c[i + j * ldc] /= scale;
            }
        }
    }
}

/**
 * The principal square root of the upper triangular block t[lo:hi, lo:hi] into r (column-major
 * n x n): recursive halving, the coupling block from the Sylvester equation
 * R11 X + X R22 = T12 (trsyl3), and the scalar recurrence below 64 columns.
 */
template <class C>
void sqrt_triangular(std::int64_t n, const Mat<C>& t, Mat<C>& r, std::int64_t lo, std::int64_t hi) {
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
    // X = T12 into r12, then R11 X + X R22 = T12.
    for (std::int64_t j = mid; j < hi; ++j) {
        for (std::int64_t i = lo; i < mid; ++i) {
            r[static_cast<std::size_t>(i + j * n)] = t[static_cast<std::size_t>(i + j * n)];
        }
    }
    triangular_sylvester<C>(mid - lo, hi - mid, r.data() + lo + lo * n, n, r.data() + mid + mid * n,
                            n, r.data() + lo + mid * n, n);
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
 * equations, and halves above 64 columns (split at block boundaries) are coupled by one dtrsyl3.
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
    triangular_sylvester<T>(mid - lo, hi - mid, r.data() + lo + lo * n, n, r.data() + mid + mid * n,
                            n, r.data() + lo + mid * n, n);
}

/**
 * log(t) of a real upper quasi-triangular t whose eigenvalues are off the closed negative real
 * axis, in real arithmetic: the inverse scaling and squaring of log_triangular with the square
 * roots of sqrt_quasi_triangular. The partial fractions solve (I + β x) y = x with x = t - I
 * quasi-triangular: m = I + β x is L U, L unit lower with one entry m_(k+1,k) / m_kk under each
 * 2 x 2 block (no pivoting is needed: ||x|| <= 0.288 keeps the diagonal of m near 1), so y is
 * row operations and one triangular solve, by column blocks over the rows that can be nonzero.
 */
template <class T>
Mat<T> log_quasi_triangular(std::int64_t n, Mat<T> t) {
    auto idx = [n](std::int64_t i, std::int64_t j) {
        return static_cast<std::size_t>(i + j * n);
    };
    int s = 0;
    for (; s < 60; ++s) {
        double dist = 0;
        for (std::int64_t j = 0; j < n; ++j) {
            double col = 0;
            for (std::int64_t i = 0; i <= std::min(j + 1, n - 1); ++i) {
                col += static_cast<double>(std::abs(t[idx(i, j)] - (i == j ? T(1) : T(0))));
            }
            dist = std::max(dist, col);
        }
        if (dist <= 0.288) {
            break;
        }
        Mat<T> r(static_cast<std::size_t>(n * n), T(0));
        sqrt_quasi_triangular(n, t, r, 0, n);
        t.swap(r);
    }
    Mat<T> x = t;
    std::vector<std::int64_t> pairs;
    for (std::int64_t i = 0; i < n; ++i) {
        x[idx(i, i)] -= T(1);
        if (i + 1 < n && t[idx(i + 1, i)] != T(0)) {
            pairs.push_back(i);
        }
    }
    constexpr std::int64_t kBlock = 64;
    Mat<T> out(static_cast<std::size_t>(n * n), T(0));
    Mat<T> m(static_cast<std::size_t>(n * n));
    Mat<T> y(static_cast<std::size_t>(n * n));
    for (std::size_t k = 0; k < special::kGaussLegendre7Nodes.size(); ++k) {
        auto node = static_cast<T>((1.0 + special::kGaussLegendre7Nodes[k]) / 2);
        auto weight = static_cast<T>(special::kGaussLegendre7Weights[k] / 2);
        for (std::size_t i = 0; i < m.size(); ++i) {
            m[i] = node * x[i];
        }
        for (std::int64_t i = 0; i < n; ++i) {
            m[idx(i, i)] += T(1);
        }
        y = x;
        for (std::int64_t i : pairs) {
            T l = m[idx(i + 1, i)] / m[idx(i, i)];
            m[idx(i + 1, i)] = T(0);
            for (std::int64_t j = i + 1; j < n; ++j) {
                m[idx(i + 1, j)] -= l * m[idx(i, j)];
            }
            for (std::int64_t j = i; j < n; ++j) {
                y[idx(i + 1, j)] -= l * y[idx(i, j)];
            }
        }
        for (std::int64_t j0 = 0; j0 < n; j0 += kBlock) {
            std::int64_t cols = std::min(kBlock, n - j0);
            std::int64_t r = std::min(n, j0 + cols + 1);
            lapack::trtrs<T>('U', 'N', 'N', r, cols, m.data(), n, y.data() + j0 * n, n);
        }
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] += weight * y[i];
        }
    }
    auto factor = static_cast<T>(std::ldexp(1.0, s));
    for (T& v : out) {
        v *= factor;
    }
    return out;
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
            ExpmWork<T> work;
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
                    expm_one<T>(n, w, result, work);
                } else if (fn == Function::Log && !kComplex<T>) {
                    if constexpr (!kComplex<T>) {
                        // Real Schur form and the logarithm in real arithmetic. An eigenvalue on
                        // the negative real axis (a negative 1 x 1 block, or a 2 x 2 block whose
                        // pair is real to 64 ulp) leaves no real logarithm.
                        Mat<T> z;
                        real_schur(n, w, z, name, t, count);
                        bool no_real_result = false;
                        double tiny =
                            64 * static_cast<double>(std::numeric_limits<Real<T>>::epsilon());
                        for (std::int64_t k = 0; k < n; ++k) {
                            auto at = [&](std::int64_t i, std::int64_t j) {
                                return static_cast<double>(w[static_cast<std::size_t>(i + j * n)]);
                            };
                            if (k + 1 < n && at(k + 1, k) != 0) {
                                double re = (at(k, k) + at(k + 1, k + 1)) / 2;
                                double half = (at(k, k) - at(k + 1, k + 1)) / 2;
                                double im = std::sqrt(
                                    std::max(0.0, -(half * half + at(k, k + 1) * at(k + 1, k))));
                                if (re < 0 && im <= tiny * std::hypot(re, im)) {
                                    no_real_result = true;
                                }
                                ++k;
                            } else if (at(k, k) < 0) {
                                no_real_result = true;
                            }
                        }
                        if (no_real_result) {
                            result.assign(static_cast<std::size_t>(n * n),
                                          std::numeric_limits<T>::quiet_NaN());
                        } else {
                            result = back_transform_real(n, z, log_quasi_triangular(n, w));
                        }
                    }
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
