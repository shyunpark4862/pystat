// SPDX-License-Identifier: MIT
/**
 * @file
 * Sylvester, Lyapunov and algebraic Riccati equations (docs/design/linalg.md section 8).
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <string>
#include <vector>

#include <Accelerate/Accelerate.h>

#include "linalg/common.hpp"
#include "linalg/linalg.hpp"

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

/** A column-major rows x cols matrix. */
template <class T>
struct Dense {
    std::int64_t r = 0;
    std::int64_t c = 0;
    std::vector<T> v;

    Dense() = default;
    Dense(std::int64_t rows_, std::int64_t cols_)
        : r(rows_), c(cols_), v(static_cast<std::size_t>(rows_ * cols_), T(0)) {}
    T& operator()(std::int64_t i, std::int64_t j) { return v[static_cast<std::size_t>(i + j * r)]; }
    T operator()(std::int64_t i, std::int64_t j) const {
        return v[static_cast<std::size_t>(i + j * r)];
    }
};

/** op(a) op(b) with op 'N', 'T' or 'C' (BLAS gemm). */
template <class T>
Dense<T> gemm(const Dense<T>& a, char opa, const Dense<T>& b, char opb, T alpha = T(1)) {
    auto op = [](char o) {
        return o == 'N' ? CblasNoTrans : (o == 'T' ? CblasTrans : CblasConjTrans);
    };
    std::int64_t m = opa == 'N' ? a.r : a.c;
    std::int64_t k = opa == 'N' ? a.c : a.r;
    std::int64_t n = opb == 'N' ? b.c : b.r;
    Dense<T> out(m, n);
    if (m == 0 || n == 0 || k == 0) {
        return out;
    }
    if constexpr (std::is_same_v<T, double>) {
        cblas_dgemm(CblasColMajor, op(opa), op(opb), m, n, k, alpha, a.v.data(), a.r, b.v.data(),
                    b.r, 0.0, out.v.data(), m);
    } else if constexpr (std::is_same_v<T, float>) {
        cblas_sgemm(CblasColMajor, op(opa), op(opb), m, n, k, alpha, a.v.data(), a.r, b.v.data(),
                    b.r, 0.0F, out.v.data(), m);
    } else {
        T zero(0);
        if constexpr (std::is_same_v<T, std::complex<double>>) {
            cblas_zgemm(CblasColMajor, op(opa), op(opb), m, n, k, &alpha, a.v.data(), a.r,
                        b.v.data(), b.r, &zero, out.v.data(), m);
        } else {
            cblas_cgemm(CblasColMajor, op(opa), op(opb), m, n, k, &alpha, a.v.data(), a.r,
                        b.v.data(), b.r, &zero, out.v.data(), m);
        }
    }
    return out;
}

template <class T>
char adjoint_op() {
    return kComplex<T> ? 'C' : 'T';
}

/** Schur form a = u t uᴴ (real quasi-triangular or complex triangular) in place; returns u. */
template <class T>
Dense<T> schur_in_place(Dense<T>& a, const char* function, std::int64_t t, std::int64_t count) {
    std::int64_t n = a.r;
    Dense<T> u(n, n);
    if (n == 0) {
        return u;
    }
    Int nn = n;
    Int sdim = 0;
    Int info = 0;
    char jobvs = 'V';
    char sort = 'N';
    Int lwork = -1;
    T q{};
    std::vector<__LAPACK_bool> bwork(static_cast<std::size_t>(n));
    if constexpr (kComplex<T>) {
        std::vector<T> w(static_cast<std::size_t>(n));
        std::vector<Real<T>> rwork(static_cast<std::size_t>(n));
        PYST_LAPACK(gees, &jobvs, &sort, nullptr, &nn, a.v.data(), &nn, &sdim, w.data(), u.v.data(),
                    &nn, &q, &lwork, rwork.data(), bwork.data(), &info);
        lwork = std::max<Int>(1, static_cast<Int>(std::real(q)));
        std::vector<T> work(static_cast<std::size_t>(lwork));
        PYST_LAPACK(gees, &jobvs, &sort, nullptr, &nn, a.v.data(), &nn, &sdim, w.data(), u.v.data(),
                    &nn, work.data(), &lwork, rwork.data(), bwork.data(), &info);
    } else {
        std::vector<T> wr(static_cast<std::size_t>(n));
        std::vector<T> wi(static_cast<std::size_t>(n));
        PYST_LAPACK(gees, &jobvs, &sort, nullptr, &nn, a.v.data(), &nn, &sdim, wr.data(), wi.data(),
                    u.v.data(), &nn, &q, &lwork, bwork.data(), &info);
        lwork = std::max<Int>(1, static_cast<Int>(q));
        std::vector<T> work(static_cast<std::size_t>(lwork));
        PYST_LAPACK(gees, &jobvs, &sort, nullptr, &nn, a.v.data(), &nn, &sdim, wr.data(), wi.data(),
                    u.v.data(), &nn, work.data(), &lwork, bwork.data(), &info);
    }
    if (info > 0) {
        fail(function, t, count, "did not converge in the Schur decomposition",
             "check the input for extreme values");
    }
    return u;
}

/** The eigenvalues of a Schur form: the diagonal of a complex triangular t, or the 1 x 1 and
 * standardized 2 x 2 diagonal blocks of a real quasi-triangular one. */
template <class T>
std::vector<std::complex<double>> schur_eigenvalues(const Dense<T>& t) {
    std::int64_t n = t.r;
    std::vector<std::complex<double>> out;
    out.reserve(static_cast<std::size_t>(n));
    for (std::int64_t k = 0; k < n;) {
        if constexpr (!kComplex<T>) {
            if (k + 1 < n && t(k + 1, k) != T(0)) {
                auto a = static_cast<double>(t(k, k));
                auto b = static_cast<double>(t(k, k + 1));
                auto c = static_cast<double>(t(k + 1, k));
                auto d = static_cast<double>(t(k + 1, k + 1));
                double re = (a + d) / 2;
                double disc = (a - d) * (a - d) / 4 + b * c;
                double root = std::sqrt(std::fabs(disc));
                if (disc < 0) {
                    out.emplace_back(re, root);
                    out.emplace_back(re, -root);
                } else {
                    out.emplace_back(re + root, 0.0);
                    out.emplace_back(re - root, 0.0);
                }
                k += 2;
                continue;
            }
        }
        out.push_back(widen(t(k, k)));
        ++k;
    }
    return out;
}

/** The smallest |λ_i + μ_j| (μ conjugated with `conjugate_mu`), and the largest modulus of all,
 * as its scale. */
inline std::pair<double, double> separation(const std::vector<std::complex<double>>& lambda,
                                            const std::vector<std::complex<double>>& mu,
                                            bool conjugate_mu) {
    double sep = std::numeric_limits<double>::infinity();
    double scale = 0;
    for (const auto& x : lambda) {
        scale = std::max(scale, std::abs(x));
    }
    for (const auto& y : mu) {
        scale = std::max(scale, std::abs(y));
        std::complex<double> v = conjugate_mu ? std::conj(y) : y;
        for (const auto& x : lambda) {
            sep = std::min(sep, std::abs(x + v));
        }
    }
    return {sep, scale};
}

/** "the equation" or "equation t of the batch". */
std::string equation(std::int64_t t, std::int64_t count) {
    return count > 1 || t > 0 ? "equation " + std::to_string(t) + " of the batch" : "the equation";
}

/** LinAlgError for an exactly singular equation: a separation of exactly zero (conventions
 * section 7, singular problems). */
inline void need_nonsingular(std::pair<double, double> sep_scale, const char* function,
                             std::int64_t t, std::int64_t count, const char* singular) {
    double sep = sep_scale.first;
    if (!std::isinf(sep) && !(sep > 0)) {
        throw LinAlgError(std::string(function) + ": " + equation(t, count) + " is singular (" +
                          singular + "); it has no unique solution");
    }
}

/** Record the separation relative to the eigenvalues: below epsilon, or when trsyl perturbed
 * the Schur forms (`perturbed`), the equation is nearly singular. */
template <class T>
void record_separation(Conditioning& c, std::pair<double, double> sep_scale, bool perturbed) {
    auto [sep, scale] = sep_scale;
    if (std::isinf(sep)) {
        return; // an empty equation
    }
    double rel = sep / scale;
    ++c.total;
    if (perturbed || rel < static_cast<double>(std::numeric_limits<Real<T>>::epsilon())) {
        ++c.nearly_singular;
    }
    c.smallest = std::min(c.smallest, rel);
}

/** trsyl: op_a(ta) y + isgn y op_b(tb) = scale f, f overwritten; returns info. */
template <class T>
Int trsyl(char opa, char opb, Int isgn, const Dense<T>& ta, const Dense<T>& tb, Dense<T>& f,
          Real<T>& scale) {
    Int info = 0;
    Int m = ta.r;
    Int n = tb.r;
    if (m == 0 || n == 0) {
        scale = 1;
        return 0;
    }
    PYST_LAPACK(trsyl, &opa, &opb, &isgn, &m, &n, ta.v.data(), &m, tb.v.data(), &n, f.v.data(), &m,
                &scale, &info);
    return info;
}

template <class T>
Dense<T> take(const NDArray& stack, std::int64_t t, std::int64_t rows_, std::int64_t cols_) {
    Dense<T> d(rows_, cols_);
    load(stack, t, rows_, cols_, d.v);
    return d;
}

template <class T>
void put(const Dense<T>& d, std::int64_t t, const NDArray& out) {
    store(d.v, d.r, t, d.r, d.c, out);
}

/** a x + x aᴴ + q = 0 for column-major matrices (Schur form and trsyl); info 1 marks a
 * perturbed, nearly singular equation. */
template <class T>
Dense<T> continuous_lyapunov(Dense<T> a, const Dense<T>& q, Int& info,
                             std::pair<double, double>& sep, const char* function, std::int64_t t,
                             std::int64_t count, const char* singular) {
    Dense<T> u = schur_in_place(a, function, t, count);
    std::vector<std::complex<double>> lambda = schur_eigenvalues(a);
    sep = separation(lambda, lambda, true);
    need_nonsingular(sep, function, t, count, singular);
    Dense<T> f = gemm(gemm(u, adjoint_op<T>(), q, 'N'), 'N', u, 'N', T(-1));
    Real<T> scale = 1;
    info = trsyl<T>('N', adjoint_op<T>(), 1, a, a, f, scale);
    return gemm(gemm(u, 'N', f, 'N'), 'N', u, adjoint_op<T>(), T(Real<T>(1) / scale));
}

constexpr const char* kContinuousSingular = "a has eigenvalues with λ_i + conj(λ_j) = 0";
constexpr const char* kDiscreteSingular = "a has eigenvalues with λ_i conj(λ_j) = 1";

/** Solve m x = b in place with the LU factors of m (getrf done by the caller). */
template <class T>
void lu_apply(const Dense<T>& lu, const std::vector<Int>& ipiv, Dense<T>& b) {
    if (lu.r > 0 && b.c > 0) {
        lapack::getrs<T>('N', lu.r, b.c, lu.v.data(), lu.r, ipiv.data(), b.v.data(), b.r);
    }
}

template <class T>
Dense<T> adjoint(const Dense<T>& a) {
    Dense<T> out(a.c, a.r);
    transpose_copy<T, true>(a.v.data(), a.c, a.r, a.r, out.v.data(), a.c);
    return out;
}

/**
 * The discrete equation a x aᴴ - x + q = 0 by the bilinear map to the continuous one:
 * with m = a + I, bᴴ = m⁻¹ (a - I) and c = 2 m⁻¹ q m⁻ᴴ, bᴴ x + x b + c = 0. False when m is too
 * close to singular for the map (an eigenvalue of a near -1).
 */
template <class T>
bool bilinear_lyapunov(const Dense<T>& a, const Dense<T>& q, Dense<T>& x, Int& info,
                       std::pair<double, double>& sep, const char* function, std::int64_t t,
                       std::int64_t count) {
    std::int64_t n = a.r;
    Dense<T> m = a;
    for (std::int64_t i = 0; i < n; ++i) {
        m(i, i) += T(1);
    }
    double anorm = static_cast<double>(norm1(m.v, n, false));
    std::vector<Int> ipiv(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)));
    if (n == 0 || lapack::getrf<T>(n, n, m.v.data(), n, ipiv.data()) > 0) {
        return false;
    }
    double rc =
        static_cast<double>(lapack::gecon<T>('1', n, m.v.data(), n, static_cast<Real<T>>(anorm)));
    if (rc < std::sqrt(static_cast<double>(std::numeric_limits<Real<T>>::epsilon()))) {
        return false;
    }
    Dense<T> bh = a;
    for (std::int64_t i = 0; i < n; ++i) {
        bh(i, i) -= T(1);
    }
    lu_apply(m, ipiv, bh);
    Dense<T> y = q;
    lu_apply(m, ipiv, y);
    Dense<T> c = adjoint(y);
    lu_apply(m, ipiv, c);
    c = adjoint(c);
    for (T& v : c.v) {
        v *= Real<T>(2);
    }
    x = continuous_lyapunov(bh, c, info, sep, function, t, count, kDiscreteSingular);
    return true;
}

/**
 * One Lyapunov equation. Continuous: a x + x aᴴ = -q; with a = u t uᴴ, t y + y tᴴ = -uᴴ q u and
 * x = u y uᴴ. Discrete: the bilinear map to the continuous equation, or, when a + I is nearly
 * singular, the complex Schur form of a solved column by column from the last:
 * (conj(t_jj) t - I) y_j = -f_j - t sum_(l > j) y_l conj(t_jl), f = uᴴ q u, x = u y uᴴ.
 */
template <class T>
Dense<T> lyapunov_one(Dense<T> am, const Dense<T>& qm, bool discrete, Conditioning& cond,
                      std::int64_t t, std::int64_t count) {
    const char* name = "solve_lyapunov";
    using C = std::complex<Real<T>>;
    std::int64_t n = am.r;
    std::pair<double, double> sep;
    Int info = 0;
    if (!discrete) {
        Dense<T> x = continuous_lyapunov(am, qm, info, sep, name, t, count, kContinuousSingular);
        record_separation<T>(cond, sep, info == 1);
        return x;
    }
    {
        Dense<T> x;
        if (bilinear_lyapunov(am, qm, x, info, sep, name, t, count)) {
            record_separation<T>(cond, sep, info == 1);
            return x;
        }
    }
    Dense<C> tc(n, n);
    for (std::size_t i = 0; i < am.v.size(); ++i) {
        tc.v[i] = C(am.v[i]);
    }
    Dense<C> u = schur_in_place(tc, name, t, count);
    // The separation of the discrete equation: min |λ_i conj(λ_j) - 1| against max(1, |λ|²).
    std::vector<std::complex<double>> lambda = schur_eigenvalues(tc);
    double gap = std::numeric_limits<double>::infinity();
    double top = 1;
    for (const auto& x : lambda) {
        top = std::max(top, std::norm(x));
        for (const auto& y : lambda) {
            gap = std::min(gap, std::abs(x * std::conj(y) - 1.0));
        }
    }
    need_nonsingular({gap, top}, name, t, count, kDiscreteSingular);
    record_separation<T>(cond, {gap, top}, false);
    Dense<C> qc(n, n);
    for (std::size_t i = 0; i < qm.v.size(); ++i) {
        qc.v[i] = C(qm.v[i]);
    }
    Dense<C> f = gemm(gemm(u, 'C', qc, 'N'), 'N', u, 'N');
    Dense<C> y(n, n);
    Dense<C> mj(n, n);
    std::vector<C> g(static_cast<std::size_t>(n));
    std::vector<C> rhs(static_cast<std::size_t>(n));
    for (std::int64_t j = n - 1; j >= 0; --j) {
        std::fill(g.begin(), g.end(), C(0));
        for (std::int64_t l = j + 1; l < n; ++l) {
            C w = std::conj(tc(j, l));
            for (std::int64_t i = 0; i < n; ++i) {
                g[static_cast<std::size_t>(i)] += y(i, l) * w;
            }
        }
        for (std::int64_t i = 0; i < n; ++i) {
            C tg(0);
            for (std::int64_t k = i; k < n; ++k) {
                tg += tc(i, k) * g[static_cast<std::size_t>(k)];
            }
            rhs[static_cast<std::size_t>(i)] = -f(i, j) - tg;
        }
        C cj = std::conj(tc(j, j));
        for (std::int64_t col = 0; col < n; ++col) {
            for (std::int64_t i = 0; i <= col; ++i) {
                mj(i, col) = cj * tc(i, col) - (i == col ? C(1) : C(0));
            }
        }
        Int bad = lapack::trtrs<C>('U', 'N', 'N', n, 1, mj.v.data(), n, rhs.data(), n);
        if (bad > 0) {
            need_nonsingular({0.0, top}, name, t, count, kDiscreteSingular);
        }
        for (std::int64_t i = 0; i < n; ++i) {
            y(i, j) = rhs[static_cast<std::size_t>(i)];
        }
    }
    Dense<C> xc = gemm(gemm(u, 'N', y, 'N'), 'N', u, 'C');
    Dense<T> x(n, n);
    for (std::size_t i = 0; i < x.v.size(); ++i) {
        if constexpr (kComplex<T>) {
            x.v[i] = xc.v[i];
        } else {
            x.v[i] = xc.v[i].real();
        }
    }
    return x;
}

} // namespace

NDArray solve_sylvester(const NDArray& a_in, const NDArray& b_in, const NDArray& c_in,
                        Conditioning& conditioning) {
    const char* name = "solve_sylvester";
    need_square(a_in, name, "a");
    need_square(b_in, name, "b");
    need_matrix(c_in, name, "c");
    std::int64_t m = rows(a_in);
    std::int64_t n = rows(b_in);
    if (rows(c_in) != m || cols(c_in) != n) {
        throw ValueError("solve_sylvester: 'c' must be " + std::to_string(m) + " x " +
                         std::to_string(n) + ", got " + std::to_string(rows(c_in)) + " x " +
                         std::to_string(cols(c_in)) +
                         "; pass 'c' with the rows of 'a' and the columns of 'b'");
    }
    DType d = promote(joint_dtype(a_in, b_in, name), compute_dtype(c_in.dtype(), name)).value();
    Shape batch = broadcast_shapes(batch_of(a_in, 2), batch_of(b_in, 2), name);
    batch = broadcast_shapes(batch, batch_of(c_in, 2), name);
    NDArray a = contiguous(a_in, with_core(batch, {m, m}), d);
    NDArray b = contiguous(b_in, with_core(batch, {n, n}), d);
    NDArray c = contiguous(c_in, with_core(batch, {m, n}), d);
    NDArray out = NDArray::allocate(d, with_core(batch, {m, n}));
    std::int64_t count = shape_size(batch, name);
    dispatch(d, [&]<class T>() {
        for_each_matrix(
            count, std::max(m, n), conditioning,
            [&](std::int64_t lo, std::int64_t hi, Conditioning& cond) {
                for (std::int64_t t = lo; t < hi; ++t) {
                    need_finite<T>(a, t, m * m, name, count);
                    need_finite<T>(b, t, n * n, name, count);
                    // Bartels–Stewart: a = u ta uᴴ, b = v tb vᴴ; ta y + y tb = uᴴ c v; x = u y vᴴ.
                    Dense<T> ta = take<T>(a, t, m, m);
                    Dense<T> tb = take<T>(b, t, n, n);
                    Dense<T> u = schur_in_place(ta, name, t, count);
                    Dense<T> v = schur_in_place(tb, name, t, count);
                    std::pair<double, double> sep =
                        separation(schur_eigenvalues(ta), schur_eigenvalues(tb), false);
                    need_nonsingular(sep, name, t, count, "a and -b share an eigenvalue");
                    Dense<T> f =
                        gemm(gemm(u, adjoint_op<T>(), take<T>(c, t, m, n), 'N'), 'N', v, 'N');
                    Real<T> scale = 1;
                    // info 1: a and -b nearly share an eigenvalue, and trsyl perturbed them.
                    Int info = trsyl<T>('N', 'N', 1, ta, tb, f, scale);
                    record_separation<T>(cond, sep, info == 1);
                    Dense<T> x =
                        gemm(gemm(u, 'N', f, 'N'), 'N', v, adjoint_op<T>(), T(Real<T>(1) / scale));
                    put(x, t, out);
                }
            });
    });
    return out;
}

NDArray solve_lyapunov(const NDArray& a_in, const NDArray& q_in, bool discrete,
                       Conditioning& conditioning) {
    const char* name = "solve_lyapunov";
    need_square(a_in, name, "a");
    need_square(q_in, name, "q");
    std::int64_t n = rows(a_in);
    if (rows(q_in) != n) {
        throw ValueError("solve_lyapunov: 'a' and 'q' must have the same size; pass an n x n "
                         "'q' for an n x n 'a'");
    }
    DType d = joint_dtype(a_in, q_in, name);
    Shape batch = broadcast_shapes(batch_of(a_in, 2), batch_of(q_in, 2), name);
    NDArray a = contiguous(a_in, with_core(batch, {n, n}), d);
    NDArray q = contiguous(q_in, with_core(batch, {n, n}), d);
    NDArray out = NDArray::allocate(d, with_core(batch, {n, n}));
    std::int64_t count = shape_size(batch, name);
    dispatch(d, [&]<class T>() {
        for_each_matrix(count, n, conditioning,
                        [&](std::int64_t lo, std::int64_t hi, Conditioning& cond) {
                            for (std::int64_t t = lo; t < hi; ++t) {
                                need_finite<T>(a, t, n * n, name, count);
                                need_finite<T>(q, t, n * n, name, count);
                                put(lyapunov_one<T>(take<T>(a, t, n, n), take<T>(q, t, n, n),
                                                    discrete, cond, t, count),
                                    t, out);
                            }
                        });
    });
    return out;
}

NDArray solve_riccati(const NDArray& a_in, const NDArray& b_in, const NDArray& q_in,
                      const NDArray& r_in, bool discrete, const NDArray* s_in, const NDArray* e_in,
                      Conditioning& conditioning) {
    const char* name = "solve_riccati";
    need_square(a_in, name, "a");
    need_matrix(b_in, name, "b");
    need_square(q_in, name, "q");
    need_square(r_in, name, "r");
    std::int64_t m = rows(a_in);
    std::int64_t n = cols(b_in);
    if (rows(b_in) != m || rows(q_in) != m || rows(r_in) != n) {
        throw ValueError("solve_riccati: a and q must be m x m, b m x n and r n x n; pass "
                         "matrices of these sizes, with m the size of 'a' and n the columns of "
                         "'b'");
    }
    if (s_in != nullptr && (rows(*s_in) != m || cols(*s_in) != n)) {
        throw ValueError("solve_riccati: 's' must be m x n; pass an 's' of shape (" +
                         std::to_string(m) + ", " + std::to_string(n) + ")");
    }
    if (e_in != nullptr && (rows(*e_in) != m || cols(*e_in) != m)) {
        throw ValueError("solve_riccati: 'e' must be m x m; pass an 'e' of shape (" +
                         std::to_string(m) + ", " + std::to_string(m) + ")");
    }
    DType d = promote(joint_dtype(a_in, b_in, name), joint_dtype(q_in, r_in, name)).value();
    Shape batch = broadcast_shapes(batch_of(a_in, 2), batch_of(b_in, 2), name);
    batch = broadcast_shapes(batch, batch_of(q_in, 2), name);
    batch = broadcast_shapes(batch, batch_of(r_in, 2), name);
    if (s_in != nullptr) {
        d = promote(d, compute_dtype(s_in->dtype(), name)).value();
        batch = broadcast_shapes(batch, batch_of(*s_in, 2), name);
    }
    if (e_in != nullptr) {
        d = promote(d, compute_dtype(e_in->dtype(), name)).value();
        batch = broadcast_shapes(batch, batch_of(*e_in, 2), name);
    }
    NDArray a = contiguous(a_in, with_core(batch, {m, m}), d);
    NDArray b = contiguous(b_in, with_core(batch, {m, n}), d);
    NDArray q = contiguous(q_in, with_core(batch, {m, m}), d);
    NDArray r = contiguous(r_in, with_core(batch, {n, n}), d);
    NDArray s;
    NDArray e;
    if (s_in != nullptr) {
        s = contiguous(*s_in, with_core(batch, {m, n}), d);
    }
    if (e_in != nullptr) {
        e = contiguous(*e_in, with_core(batch, {m, m}), d);
    }
    NDArray out = NDArray::allocate(d, with_core(batch, {m, m}));
    std::int64_t count = shape_size(batch, name);
    std::int64_t big = 2 * m + n;
    if (m == 0) {
        return out;
    }
    dispatch(d, [&]<class T>() {
        for_each_matrix(
            count, big, conditioning, [&](std::int64_t lo, std::int64_t hi, Conditioning& cond) {
                for (std::int64_t t = lo; t < hi; ++t) {
                    need_finite<T>(a, t, m * m, name, count);
                    need_finite<T>(b, t, m * n, name, count);
                    need_finite<T>(q, t, m * m, name, count);
                    need_finite<T>(r, t, n * n, name, count);
                    if (s_in != nullptr) {
                        need_finite<T>(s, t, m * n, name, count);
                    }
                    if (e_in != nullptr) {
                        need_finite<T>(e, t, m * m, name, count);
                    }
                    Dense<T> am = take<T>(a, t, m, m);
                    Dense<T> bm = take<T>(b, t, m, n);
                    Dense<T> qm = take<T>(q, t, m, m);
                    Dense<T> rm = take<T>(r, t, n, n);
                    Dense<T> sm = s_in != nullptr ? take<T>(s, t, m, n) : Dense<T>(m, n);
                    Dense<T> em(m, m);
                    if (e_in != nullptr) {
                        em = take<T>(e, t, m, m);
                    } else {
                        for (std::int64_t i = 0; i < m; ++i) {
                            em(i, i) = T(1);
                        }
                    }
                    // The extended pencil (h, j) of size 2m + n (Arnold and Laub; scipy's layout).
                    Dense<T> h(big, big);
                    Dense<T> j(big, big);
                    for (std::int64_t i = 0; i < m; ++i) {
                        for (std::int64_t k = 0; k < m; ++k) {
                            h(i, k) = am(i, k);
                            h(m + i, k) = -qm(i, k);
                            j(i, k) = em(i, k);
                            if (discrete) {
                                h(m + i, m + k) = conj_of(em(k, i));
                                j(m + i, m + k) = conj_of(am(k, i));
                            } else {
                                h(m + i, m + k) = -conj_of(am(k, i));
                                j(m + i, m + k) = conj_of(em(k, i));
                            }
                        }
                        for (std::int64_t k = 0; k < n; ++k) {
                            h(i, 2 * m + k) = bm(i, k);
                            h(m + i, 2 * m + k) = -sm(i, k);
                            h(2 * m + k, i) = conj_of(sm(i, k));
                            if (discrete) {
                                j(2 * m + k, m + i) = -conj_of(bm(i, k));
                            } else {
                                h(2 * m + k, m + i) = conj_of(bm(i, k));
                            }
                        }
                    }
                    for (std::int64_t i = 0; i < n; ++i) {
                        for (std::int64_t k = 0; k < n; ++k) {
                            h(2 * m + i, 2 * m + k) = rm(i, k);
                        }
                    }
                    // Deflate to 2m x 2m with the QR factors of the last n columns of h.
                    Dense<T> tail(big, n);
                    for (std::int64_t k = 0; k < n; ++k) {
                        for (std::int64_t i = 0; i < big; ++i) {
                            tail(i, k) = h(i, 2 * m + k);
                        }
                    }
                    std::vector<T> tau(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)));
                    if (n > 0) {
                        lapack::geqrf<T>(big, n, tail.v.data(), big, tau.data());
                    }
                    Dense<T> qfull(big, big);
                    for (std::int64_t k = 0; k < n; ++k) {
                        for (std::int64_t i = 0; i < big; ++i) {
                            qfull(i, k) = tail(i, k);
                        }
                    }
                    lapack::orgqr<T>(big, big, n, qfull.v.data(), big, tau.data());
                    Dense<T> q2(big, 2 * m);
                    for (std::int64_t k = 0; k < 2 * m; ++k) {
                        for (std::int64_t i = 0; i < big; ++i) {
                            q2(i, k) = qfull(i, n + k);
                        }
                    }
                    Dense<T> hleft(big, 2 * m);
                    for (std::int64_t k = 0; k < 2 * m; ++k) {
                        for (std::int64_t i = 0; i < big; ++i) {
                            hleft(i, k) = h(i, k);
                        }
                    }
                    // The left block of j, all rows: the discrete pencil has -bᴴ in its last n
                    // rows.
                    Dense<T> jleft(big, 2 * m);
                    for (std::int64_t k = 0; k < 2 * m; ++k) {
                        for (std::int64_t i = 0; i < big; ++i) {
                            jleft(i, k) = j(i, k);
                        }
                    }
                    Dense<T> hh = gemm(q2, adjoint_op<T>(), hleft, 'N');
                    Dense<T> jj = gemm(q2, adjoint_op<T>(), jleft, 'N');
                    // Ordered QZ: the stable eigenvalues (left half plane, or inside the unit
                    // circle) first.
                    DType dt = d;
                    NDArray hn = NDArray::allocate(dt, {2 * m, 2 * m});
                    NDArray jn = NDArray::allocate(dt, {2 * m, 2 * m});
                    store(hh.v, 2 * m, 0, 2 * m, 2 * m, hn);
                    store(jj.v, 2 * m, 0, 2 * m, 2 * m, jn);
                    NDArray aa;
                    NDArray bb;
                    NDArray qq;
                    NDArray zz;
                    NDArray cnt;
                    qz(hn, jn, kComplex<T>,
                       discrete ? SchurSort::InsideUnitCircle : SchurSort::LeftHalfPlane, aa, bb,
                       qq, zz, cnt);
                    if (*reinterpret_cast<const std::int64_t*>(cnt.data()) != m) {
                        fail(
                            name, t, count,
                            discrete
                                ? "has a symplectic pencil with eigenvalues on the unit circle"
                                : "has a Hamiltonian pencil with eigenvalues on the imaginary axis",
                            "the equation has no stabilizing solution");
                    }
                    Dense<T> z = take<T>(zz, 0, 2 * m, 2 * m);
                    Dense<T> u(2 * m, m);
                    for (std::int64_t k = 0; k < m; ++k) {
                        for (std::int64_t i = 0; i < 2 * m; ++i) {
                            u(i, k) = z(i, k);
                        }
                    }
                    if (e_in != nullptr) {
                        // Re-orthonormalize [e u00; u10].
                        Dense<T> u00(m, m);
                        for (std::int64_t k = 0; k < m; ++k) {
                            for (std::int64_t i = 0; i < m; ++i) {
                                u00(i, k) = u(i, k);
                            }
                        }
                        Dense<T> eu = gemm(em, 'N', u00, 'N');
                        for (std::int64_t k = 0; k < m; ++k) {
                            for (std::int64_t i = 0; i < m; ++i) {
                                u(i, k) = eu(i, k);
                            }
                        }
                        std::vector<T> tu(static_cast<std::size_t>(std::max<std::int64_t>(m, 1)));
                        lapack::geqrf<T>(2 * m, m, u.v.data(), 2 * m, tu.data());
                        lapack::orgqr<T>(2 * m, m, m, u.v.data(), 2 * m, tu.data());
                    }
                    Dense<T> u00(m, m);
                    Dense<T> u10(m, m);
                    for (std::int64_t k = 0; k < m; ++k) {
                        for (std::int64_t i = 0; i < m; ++i) {
                            u00(i, k) = u(i, k);
                            u10(i, k) = u(m + i, k);
                        }
                    }
                    // The deviation of u00ᴴ u10 from Hermitian measures how well the subspace
                    // splits.
                    Dense<T> sym = gemm(u00, adjoint_op<T>(), u10, 'N');
                    double norm_sym = 0;
                    double dev = 0;
                    for (std::int64_t k = 0; k < m; ++k) {
                        double cs = 0;
                        double cd = 0;
                        for (std::int64_t i = 0; i < m; ++i) {
                            cs += static_cast<double>(std::abs(sym(i, k)));
                            cd += static_cast<double>(std::abs(sym(i, k) - conj_of(sym(k, i))));
                        }
                        norm_sym = std::max(norm_sym, cs);
                        dev = std::max(dev, cd);
                    }
                    double threshold =
                        std::max(1000.0 * std::numeric_limits<double>::epsilon(), 0.1 * norm_sym);
                    if (dev > threshold) {
                        fail(name, t, count,
                             discrete ? "has eigenvalues too close to the unit circle"
                                      : "has eigenvalues too close to the imaginary axis",
                             "the stable subspace cannot be separated");
                    }
                    // x = u10 u00⁻¹: u00ᴴ xᴴ = u10ᴴ.
                    Dense<T> lhs(m, m);
                    Dense<T> rhs(m, m);
                    for (std::int64_t k = 0; k < m; ++k) {
                        for (std::int64_t i = 0; i < m; ++i) {
                            lhs(i, k) = conj_of(u00(k, i));
                            rhs(i, k) = conj_of(u10(k, i));
                        }
                    }
                    std::vector<Int> ipiv(static_cast<std::size_t>(std::max<std::int64_t>(m, 1)));
                    double anorm = static_cast<double>(norm1(lhs.v, m, false));
                    Int info = lapack::getrf<T>(m, m, lhs.v.data(), m, ipiv.data());
                    if (info > 0) {
                        fail(name, t, count,
                             "has no finite solution (the stable subspace is singular)",
                             "check stabilizability and detectability");
                    }
                    // A nearly singular u00: the solution is returned with a ConditioningWarning.
                    note<T>(cond,
                            lapack::gecon<T>('1', m, lhs.v.data(), m, static_cast<Real<T>>(anorm)));
                    lapack::getrs<T>('N', m, m, lhs.v.data(), m, ipiv.data(), rhs.v.data(), m);
                    Dense<T> x(m, m);
                    for (std::int64_t k = 0; k < m; ++k) {
                        for (std::int64_t i = 0; i < m; ++i) {
                            // x = (xᴴ)ᴴ, symmetrized.
                            T xik = conj_of(rhs(k, i));
                            T xki = rhs(i, k);
                            x(i, k) = (xik + xki) / Real<T>(2);
                        }
                    }
                    put(x, t, out);
                }
            });
    });
    return out;
}

#undef PYST_LAPACK

} // namespace pyst::linalg
