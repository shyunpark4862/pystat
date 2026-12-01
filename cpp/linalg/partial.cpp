// SPDX-License-Identifier: MIT
/**
 * @file
 * Truncated eigenvalue and singular value decompositions (docs/design/linalg.md section 9).
 *
 * partial_eigh: thick-restart Lanczos (Wu and Simon 2000) with full reorthogonalization, the
 * projected matrix diagonalized by LAPACK. partial_eig: Krylov-Schur (Stewart 2001) in complex
 * arithmetic, the projected matrix in Schur form reordered by trsen. partial_svd: thick-restart
 * Golub-Kahan-Lanczos bidiagonalization (Baglama and Reichel 2005), whose residual estimates are
 * those of a itself, or randomized range finding (Halko, Martinsson and Tropp 2011).
 * A pair counts as converged when its residual estimate is at most tol times the largest Ritz
 * value in magnitude (tol = eps of the input by default). Inner products are fixed-block sums
 * and the dense kernels run serially, so results do not depend on the thread count.
 */

#include "linalg/partial.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

#include "array/cast.hpp"
#include "base/error.hpp"
#include "linalg/blas.hpp"
#include "linalg/common.hpp"
#include "linalg/krylov.hpp"
#include "random/sample.hpp"

namespace pyst::linalg {

using namespace detail;

namespace {

using C = std::complex<double>;

/**
 * The subspace sizes of the restarted methods for k wanted pairs of an operator of order n: the
 * first cycle runs to max(3k + 1, 30) vectors and the later ones to max(3k + 1, 40), both at most
 * n. A problem that converges in the first cycle pays for no more vectors than it needs, and one
 * that restarts gains from the larger subspace: from 30 to 40 vectors the products to convergence
 * fall by a third on a 2-D Laplacian of 4 * 10^4 rows (clustered largest eigenvalues) and stay
 * within 10% on random and decaying spectra.
 */
std::pair<std::int64_t, std::int64_t> subspace_sizes(std::int64_t k, std::int64_t n) {
    return {std::min<std::int64_t>(n, std::max<std::int64_t>(3 * k + 1, 30)),
            std::min<std::int64_t>(n, std::max<std::int64_t>(3 * k + 1, 40))};
}

/** Columns of an n x m basis, column-major. */
template <class T>
struct Basis {
    std::int64_t n = 0;
    std::vector<T> data;
    T* col(std::int64_t j) { return data.data() + j * n; }
    const T* col(std::int64_t j) const { return data.data() + j * n; }
};

/** The operator realized in the computation dtype T. */
template <class T>
struct Apply {
    LinearMap map;

    Apply(const Operator& o, bool adjoint) : map(o.realize(dtype_of<T>(), adjoint)) {}

    void forward(const T* x, T* y) const { map.apply(x, y); }

    void adjoint(const T* x, T* y) const { map.apply_adjoint(x, y); }
};

/** out (n x c) = v[:, 0:m] (n x m) @ s (m x c), all column-major. */
template <class T>
void rotate(const Basis<T>& v, std::int64_t m, const std::vector<T>& s, std::int64_t c, T* out) {
    if (c == 0 || v.n == 0) {
        return;
    }
    blas::gemm(CblasColMajor, CblasNoTrans, CblasNoTrans, v.n, c, m, T(1), v.data.data(), v.n,
               s.data(), m, T(0), out, v.n);
}

/**
 * Columns 0 .. c-1 of v become v[:, 0:m] @ s (s is m x c, column-major), in place: blocks of rows
 * go through gemm into a small buffer and back, so that a restart reads and writes one basis
 * instead of filling a second one (a quarter of the restart's memory traffic less).
 */
template <class T>
void rotate_in_place(Basis<T>& v, std::int64_t m, const std::vector<T>& s, std::int64_t c) {
    if (c == 0 || v.n == 0) {
        return;
    }
    constexpr std::int64_t kRows = 256;
    std::vector<T> part(u(std::min(kRows, v.n) * c));
    for (std::int64_t r0 = 0; r0 < v.n; r0 += kRows) {
        std::int64_t rows = std::min(kRows, v.n - r0);
        blas::gemm(CblasColMajor, CblasNoTrans, CblasNoTrans, rows, c, m, T(1), v.data.data() + r0,
                   v.n, s.data(), m, T(0), part.data(), rows);
        for (std::int64_t j = 0; j < c; ++j) {
            std::copy_n(part.data() + j * rows, rows, v.col(j) + r0);
        }
    }
}

/**
 * Make w orthogonal to columns 0 .. j-1 of v by classical Gram-Schmidt with matrix-vector
 * products; the coefficients go to h (j + 1 entries, the last being the norm of the remainder).
 * A second pass runs only when the first one shrinks the norm of w below 1/sqrt(2) of its size
 * (Daniel, Gragg, Kaufman and Stewart 1976): a smaller loss leaves w orthogonal to working
 * precision ("twice is enough", Giraud, Langou and Rozloznik 2005).
 */
template <class T>
void orthogonalize(Basis<T>& v, std::int64_t j, T* w, std::vector<T>& h) {
    h.assign(u(j + 1), T{});
    if (j == 0) {
        h[0] = norm2(w, v.n);
        return;
    }
    std::vector<T> c(u(j));
    double before = norm2(w, v.n);
    double after = 0;
    for (int pass = 0; pass < 2; ++pass) {
        blas::gemv(CblasColMajor, blas::adjoint_if<T>(true), v.n, j, T(1), v.data.data(), v.n, w, 1,
                   T(0), c.data(), 1);
        blas::gemv(CblasColMajor, CblasNoTrans, v.n, j, T(-1), v.data.data(), v.n, c.data(), 1,
                   T(1), w, 1);
        for (std::int64_t i = 0; i < j; ++i) {
            h[u(i)] += c[u(i)];
        }
        after = norm2(w, v.n);
        if (after >= std::sqrt(0.5) * before) {
            break;
        }
        before = after;
    }
    h[u(j)] = after;
}

template <class T>
void start_vector(const PartialOptions& o, std::int64_t n, T* v) {
    if (o.v0.buffer()) {
        if (o.v0.ndim() != 1 || o.v0.size() != n) {
            throw ValueError(std::string(o.function) + ": v0 must be one-dimensional with " +
                             std::to_string(n) + " values; pass a vector of " + std::to_string(n) +
                             " values or v0=None for a random start");
        }
        WarningFlags ignored;
        NDArray c = cast(o.v0.c_contiguous() ? o.v0 : o.v0.copy(), dtype_of<T>(), ignored);
        std::memcpy(v, c.data(), u(n) * sizeof(T));
    } else {
        std::vector<double> z(u(is_complex_v<T> ? 2 * n : n));
        random::fill_normal(o.draws, static_cast<std::int64_t>(z.size()), z.data());
        for (std::int64_t i = 0; i < n; ++i) {
            if constexpr (is_complex_v<T>) {
                v[i] = T(z[u(2 * i)], z[u(2 * i + 1)]);
            } else {
                v[i] = z[u(i)];
            }
        }
    }
    double s = norm2(v, n);
    if (s == 0) {
        throw ValueError(std::string(o.function) +
                         ": v0 must not be zero; pass a nonzero vector or v0=None for a random "
                         "start");
    }
    for (std::int64_t i = 0; i < n; ++i) {
        v[i] /= s;
    }
}

/** Eigen-decomposition of the m x m Hermitian matrix h (column-major): w ascending, s the
 * eigenvectors. */
template <class T>
void small_eigh(std::int64_t m, std::vector<T> h, std::vector<double>& w, std::vector<T>& s,
                const char* function) {
    w.assign(u(m), 0);
    Int info = lapack::syev('V', 'L', m, h.data(), m, w.data());
    if (info != 0) {
        throw LinAlgError(std::string(function) +
                          ": the projected eigenproblem did not converge; check that the "
                          "operator's products are finite");
    }
    s = std::move(h);
}

/** Priority of an eigenvalue for `which`: smaller is wanted first. */
double priority(const std::string& which, C z) {
    if (which == "largest") {
        return -z.real();
    }
    if (which == "smallest") {
        return z.real();
    }
    if (which == "largest_magnitude") {
        return -std::abs(z);
    }
    if (which == "smallest_magnitude") {
        return std::abs(z);
    }
    if (which == "largest_real") {
        return -z.real();
    }
    if (which == "smallest_real") {
        return z.real();
    }
    if (which == "largest_imag") {
        return -z.imag();
    }
    return z.imag();
}

std::vector<std::int64_t> wanted_order(const std::vector<C>& z, const std::string& which) {
    std::vector<std::int64_t> order(z.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](std::int64_t a, std::int64_t b) {
        return priority(which, z[u(a)]) < priority(which, z[u(b)]);
    });
    return order;
}

template <class T>
PartialResult lanczos(const Operator& a, const PartialOptions& o, std::string which) {
    std::int64_t n = a.rows, k = o.k;
    // The subspace sizes of the first and of the later cycles (subspace_sizes).
    auto [m1, m] = subspace_sizes(k, n);
    double tol = o.tol.value_or(epsilon_of(o.precision));
    std::int64_t max_iter = o.max_iter.value_or(std::max<std::int64_t>(1000, 10 * n));
    Apply<T> op(a, false);
    Basis<T> v{n, std::vector<T>(u(n * (m + 1)), T{})};
    start_vector<T>(o, n, v.col(0));
    std::vector<T> H(u(m * m), T{}), h, S;
    std::vector<double> theta;
    std::int64_t j0 = 0;
    bool converged = false;
    std::vector<std::int64_t> order;
    std::int64_t mm = m1;
    double beta = 0;
    // A coupling at rounding level means an invariant subspace: dividing by it would amplify
    // noise, so it is set to 0 and the basis continues with a fresh vector.
    double anorm = 0;
    auto breakdown = [&](double b) {
        anorm = std::max(anorm, b);
        return b <= 8 * std::numeric_limits<double>::epsilon() * anorm;
    };
    // An invariant subspace: continue with a fresh vector orthogonal to the basis.
    auto fresh_vector = [&](std::int64_t col, std::int64_t restart, T* w) {
        PartialOptions fresh = o;
        fresh.v0 = NDArray();
        fresh.draws.position += static_cast<std::uint64_t>(col + restart * m);
        start_vector<T>(fresh, n, w);
        orthogonalize(v, col, w, h);
        double s = std::real(h[u(col)]);
        for (std::int64_t t = 0; t < n; ++t) {
            w[t] /= s;
        }
    };
    for (std::int64_t restart = 0; restart < max_iter; ++restart) {
        mm = restart == 0 ? m1 : m;
        for (std::int64_t j = j0; j < mm; ++j) {
            T* w = v.col(j + 1);
            op.forward(v.col(j), w);
            orthogonalize(v, j + 1, w, h);
            anorm = std::max(anorm, std::abs(std::real(h[u(j)])));
            // Only alpha_j enters H: the other coefficients of the reorthogonalization are
            // rounding noise of size eps ||a||, and keeping them couples converged Ritz pairs
            // back in, which holds residual estimates above eps ||a|| (Wu and Simon 2000).
            H[u(j + j * m)] = T(std::real(h[u(j)]));
            beta = std::real(h[u(j + 1)]);
            if (breakdown(beta)) {
                beta = 0;
            }
            if (j + 1 < mm) {
                H[u(j + 1 + j * m)] = T(beta);
                H[u(j + (j + 1) * m)] = T(beta);
            }
            if (beta > 0) {
                for (std::int64_t t = 0; t < n; ++t) {
                    w[t] /= beta;
                }
            } else if (j + 1 < mm) {
                fresh_vector(j + 1, restart, w);
            }
        }
        // The projected matrix, the leading mm x mm block of H (the coupling of the last basis
        // vector is beta).
        std::vector<T> hp(u(mm * mm));
        for (std::int64_t c = 0; c < mm; ++c) {
            std::copy_n(H.data() + c * m, mm, hp.data() + c * mm);
        }
        small_eigh<T>(mm, std::move(hp), theta, S, o.function);
        std::vector<C> z(theta.begin(), theta.end());
        order = wanted_order(z, which);
        double scale = 0;
        for (double t : theta) {
            scale = std::max(scale, std::abs(t));
        }
        std::int64_t done = 0;
        for (std::int64_t i = 0; i < k; ++i) {
            std::int64_t c = order[u(i)];
            double res = std::abs(beta * S[u(mm - 1 + c * mm)]);
            if (res <= tol * scale || beta == 0) {
                ++done;
            }
        }
        if (done == k || mm == n) {
            converged = true;
            break;
        }
        if (restart + 1 == max_iter) {
            break;
        }
        // Thick restart: keep the wanted Ritz vectors and some more, then the residual vector.
        std::int64_t keep = std::min<std::int64_t>(mm - 1, k + (mm - k) / 2);
        {
            std::vector<T> sel(u(mm * keep));
            for (std::int64_t i = 0; i < keep; ++i) {
                std::copy_n(S.data() + order[u(i)] * mm, mm, sel.data() + i * mm);
            }
            rotate_in_place(v, mm, sel, keep);
        }
        std::memcpy(v.col(keep), v.col(mm), u(n) * sizeof(T));
        std::fill(H.begin(), H.end(), T{});
        for (std::int64_t i = 0; i < keep; ++i) {
            std::int64_t c = order[u(i)];
            H[u(i + i * m)] = T(theta[u(c)]);
            T b = T(beta) * S[u(mm - 1 + c * mm)];
            H[u(keep + i * m)] = b;
            H[u(i + keep * m)] = conj_of(b);
        }
        j0 = keep;
        // The first new step must also orthogonalize against the kept vectors and fill the
        // coupling, which orthogonalize() does; restore the known couplings afterwards.
        std::vector<T> coupling(u(keep));
        for (std::int64_t i = 0; i < keep; ++i) {
            coupling[u(i)] = H[u(keep + i * m)];
        }
        {
            T* w = v.col(keep + 1);
            op.forward(v.col(keep), w);
            orthogonalize(v, keep + 1, w, h);
            for (std::int64_t i = 0; i < keep; ++i) {
                H[u(keep + i * m)] = coupling[u(i)];
                H[u(i + keep * m)] = conj_of(coupling[u(i)]);
            }
            H[u(keep + keep * m)] = h[u(keep)];
            anorm = std::max(anorm, std::abs(std::real(h[u(keep)])));
            beta = std::real(h[u(keep + 1)]);
            if (breakdown(beta)) {
                beta = 0;
            }
            if (keep + 1 < m) {
                H[u(keep + 1 + keep * m)] = T(beta);
                H[u(keep + (keep + 1) * m)] = T(beta);
            }
            if (beta > 0) {
                for (std::int64_t t = 0; t < n; ++t) {
                    w[t] /= beta;
                }
            } else if (keep + 1 < m) {
                fresh_vector(keep + 1, restart + 1, w);
            }
            j0 = keep + 1;
        }
    }
    // The k wanted pairs, in ascending order of eigenvalue.
    std::vector<std::int64_t> picked(order.begin(), order.begin() + k);
    std::vector<double> vals(u(k));
    for (std::int64_t i = 0; i < k; ++i) {
        vals[u(i)] = theta[u(picked[u(i)])];
    }
    std::vector<std::int64_t> asc(u(k));
    std::iota(asc.begin(), asc.end(), 0);
    std::stable_sort(asc.begin(), asc.end(), [&](std::int64_t x, std::int64_t y) {
        double vx = vals[u(x)], vy = vals[u(y)];
        if (o.shift_invert) {
            vx = o.sigma.real() + 1 / vx;
            vy = o.sigma.real() + 1 / vy;
        }
        return vx < vy;
    });
    PartialResult out;
    out.w = NDArray::allocate(DType::Float64, {k});
    out.v = NDArray::allocate(dtype_of<T>(), {n, k});
    auto* wv = reinterpret_cast<double*>(out.w.data());
    auto* vv = reinterpret_cast<T*>(out.v.data());
    std::vector<T> y(u(n));
    for (std::int64_t q = 0; q < k; ++q) {
        std::int64_t c = picked[u(asc[u(q)])];
        double t = theta[u(c)];
        wv[q] = o.shift_invert ? o.sigma.real() + 1 / t : t;
        std::fill(y.begin(), y.end(), T{});
        for (std::int64_t r = 0; r < mm; ++r) {
            T s = S[u(r + c * mm)];
            const T* src = v.col(r);
            for (std::int64_t i = 0; i < n; ++i) {
                y[u(i)] += s * src[i];
            }
        }
        double s = norm2(y.data(), n);
        for (std::int64_t i = 0; i < n; ++i) {
            y[u(i)] /= s;
        }
        fix_phase(y.data(), n, 1);
        for (std::int64_t i = 0; i < n; ++i) {
            vv[i * k + q] = y[u(i)];
        }
    }
    out.converged = converged;
    return out;
}

} // namespace

void check_k(std::int64_t k, std::int64_t n, const char* function) {
    if (k < 1 || k > n) {
        throw ValueError(std::string(function) + ": k must be in 1 .. " + std::to_string(n) +
                         ", got " + std::to_string(k) + "; pass a k in this range");
    }
}

PartialResult partial_eigh(const Operator& a, const PartialOptions& o) {
    if (a.rows != a.cols) {
        throw ValueError("partial_eig: the operator must be square, got " + std::to_string(a.rows) +
                         " x " + std::to_string(a.cols) +
                         "; use partial_svd for a rectangular operator");
    }
    check_k(o.k, a.rows, "partial_eig");
    static const char* names[] = {"largest", "smallest", "largest_magnitude", "smallest_magnitude"};
    if (std::find(std::begin(names), std::end(names), o.which) == std::end(names)) {
        throw ValueError("partial_eig: which must be \"largest\", \"smallest\", "
                         "\"largest_magnitude\" or \"smallest_magnitude\", got \"" +
                         o.which + "\"; pass one of these");
    }
    std::string which = o.shift_invert ? "largest_magnitude" : o.which;
    bool complex = is_complex(a.dtype) || (o.v0.buffer() && is_complex(o.v0.dtype()));
    return complex ? lanczos<C>(a, o, which) : lanczos<double>(a, o, which);
}

namespace {

/** Schur form of the m x m complex matrix t (column-major) in place, z the Schur vectors. */
void small_schur(std::int64_t m, std::vector<C>& t, std::vector<C>& z) {
    Int sdim = 0;
    std::vector<C> w(u(m));
    z.assign(u(m * m), C{});
    Int info = lapack::gees('V', 'N', nullptr, m, t.data(), m, sdim, w.data(),
                            static_cast<double*>(nullptr), z.data(), m);
    if (info != 0) {
        throw LinAlgError("partial_eig: the projected Schur decomposition did not converge; "
                          "check that the operator's products are finite");
    }
}

/** Reorder the Schur form so that the selected eigenvalues come first. */
void reorder(std::int64_t m, std::vector<C>& t, std::vector<C>& z, const std::vector<int>& select) {
    std::vector<__LAPACK_bool> sel(select.begin(), select.end());
    std::vector<C> w(u(m));
    Int count = 0;
    Int info = lapack::trsen(sel.data(), m, t.data(), m, z.data(), m, w.data(), count);
    if (info != 0) {
        throw LinAlgError("partial_eig: reordering the Schur form failed");
    }
}

/** Eigenvectors of the upper triangular t (column-major): x, column-major, unit norm. */
void triangular_vectors(std::int64_t m, std::vector<C> t, std::vector<C>& x) {
    x.assign(u(m * m), C{});
    lapack::trevc(m, t.data(), m, x.data(), m);
    for (std::int64_t c = 0; c < m; ++c) {
        double s = 0;
        for (std::int64_t r = 0; r < m; ++r) {
            s += std::norm(x[u(r + c * m)]);
        }
        s = std::sqrt(s);
        for (std::int64_t r = 0; r < m; ++r) {
            x[u(r + c * m)] /= s;
        }
    }
}

} // namespace

PartialResult partial_eig(const Operator& a, const PartialOptions& o) {
    if (a.rows != a.cols) {
        throw ValueError("partial_eig: the operator must be square, got " + std::to_string(a.rows) +
                         " x " + std::to_string(a.cols) +
                         "; use partial_svd for a rectangular operator");
    }
    std::int64_t n = a.rows, k = o.k;
    check_k(k, n, "partial_eig");
    static const char* names[] = {"largest_magnitude", "smallest_magnitude", "largest_real",
                                  "smallest_real",     "largest_imag",       "smallest_imag"};
    if (std::find(std::begin(names), std::end(names), o.which) == std::end(names)) {
        throw ValueError("partial_eig: which must be \"largest_magnitude\", "
                         "\"smallest_magnitude\", \"largest_real\", \"smallest_real\", "
                         "\"largest_imag\" or \"smallest_imag\", got \"" +
                         o.which + "\"; pass one of these");
    }
    std::string which = o.shift_invert ? "largest_magnitude" : o.which;
    auto [m1, m] = subspace_sizes(k, n);
    double tol = o.tol.value_or(epsilon_of(o.precision));
    std::int64_t max_iter = o.max_iter.value_or(std::max<std::int64_t>(1000, 10 * n));
    Apply<C> op(a, false);
    Basis<C> v{n, std::vector<C>(u(n * (m + 1)), C{})};
    start_vector<C>(o, n, v.col(0));
    std::vector<C> H(u((m + 1) * m), C{}), h, t, z, x;
    std::int64_t j0 = 0;
    bool converged = false;
    std::vector<std::int64_t> order;
    std::vector<C> ritz;
    auto at = [&](std::int64_t r, std::int64_t c) -> C& {
        return H[u(r + c * (m + 1))];
    };
    double anorm = 0;
    std::int64_t mm = m1;
    for (std::int64_t restart = 0; restart < max_iter; ++restart) {
        mm = restart == 0 ? m1 : m;
        for (std::int64_t j = j0; j < mm; ++j) {
            C* w = v.col(j + 1);
            op.forward(v.col(j), w);
            orthogonalize(v, j + 1, w, h);
            for (std::int64_t i = 0; i <= j; ++i) {
                at(i, j) += h[u(i)];
                anorm = std::max(anorm, std::abs(at(i, j)));
            }
            double beta = h[u(j + 1)].real();
            anorm = std::max(anorm, beta);
            // A coupling at rounding level means an invariant subspace (see lanczos).
            if (beta <= 8 * std::numeric_limits<double>::epsilon() * anorm) {
                beta = 0;
            }
            at(j + 1, j) = beta;
            if (beta > 0) {
                for (std::int64_t q = 0; q < n; ++q) {
                    w[q] /= beta;
                }
            } else {
                PartialOptions fresh = o;
                fresh.v0 = NDArray();
                fresh.draws.position += static_cast<std::uint64_t>(j + 1 + restart * m);
                start_vector<C>(fresh, n, w);
                orthogonalize(v, j + 1, w, h);
                double s = h[u(j + 1)].real();
                for (std::int64_t q = 0; q < n; ++q) {
                    w[q] /= s;
                }
            }
        }
        // Schur form of the leading mm x mm block; the residual row is row mm of H.
        t.assign(u(mm * mm), C{});
        for (std::int64_t c = 0; c < mm; ++c) {
            for (std::int64_t r = 0; r < mm; ++r) {
                t[u(r + c * mm)] = at(r, c);
            }
        }
        small_schur(mm, t, z);
        ritz.resize(u(mm));
        for (std::int64_t i = 0; i < mm; ++i) {
            ritz[u(i)] = t[u(i + i * mm)];
        }
        order = wanted_order(ritz, which);
        std::vector<int> select(u(mm), 0);
        std::int64_t keep = std::min<std::int64_t>(mm - 1, k + (mm - k) / 2);
        if (mm == n) {
            keep = mm;
        }
        // trsen keeps the relative order of what it moves, so the k wanted values go first in
        // one pass and the other kept ones follow in a second.
        for (std::int64_t i = 0; i < k; ++i) {
            select[u(order[u(i)])] = 1;
        }
        reorder(mm, t, z, select);
        if (keep > k) {
            std::vector<C> diag(u(mm));
            for (std::int64_t i = 0; i < mm; ++i) {
                diag[u(i)] = t[u(i + i * mm)];
            }
            std::vector<std::int64_t> next = wanted_order(diag, which);
            std::fill(select.begin(), select.end(), 0);
            for (std::int64_t i = 0; i < k; ++i) {
                select[u(i)] = 1;
            }
            std::int64_t added = 0;
            for (std::int64_t i = 0; i < mm && added < keep - k; ++i) {
                if (next[u(i)] >= k) {
                    select[u(next[u(i)])] = 1;
                    ++added;
                }
            }
            reorder(mm, t, z, select);
        }
        // Residuals of the leading k Ritz pairs: |b^T z x| with b the residual row.
        std::vector<C> brow(u(mm), C{});
        for (std::int64_t c = 0; c < mm; ++c) {
            for (std::int64_t r = 0; r < mm; ++r) {
                brow[u(c)] += at(mm, r) * z[u(r + c * mm)];
            }
        }
        triangular_vectors(mm, t, x);
        double scale = 0;
        for (std::int64_t i = 0; i < mm; ++i) {
            scale = std::max(scale, std::abs(t[u(i + i * mm)]));
        }
        std::int64_t done = 0;
        for (std::int64_t i = 0; i < k; ++i) {
            C r{};
            for (std::int64_t q = 0; q <= i; ++q) {
                r += brow[u(q)] * x[u(q + i * mm)];
            }
            if (std::abs(r) <= tol * scale) {
                ++done;
            }
        }
        if (done == k || mm == n) {
            converged = true;
            // The basis rotated by z, for the eigenvectors.
            break;
        }
        if (restart + 1 == max_iter) {
            break;
        }
        // Krylov-Schur restart: keep the leading `keep` Schur vectors.
        rotate_in_place(v, mm, z, keep);
        std::memcpy(v.col(keep), v.col(mm), u(n) * sizeof(C));
        std::fill(H.begin(), H.end(), C{});
        for (std::int64_t c = 0; c < keep; ++c) {
            for (std::int64_t r = 0; r <= c; ++r) {
                at(r, c) = t[u(r + c * mm)];
            }
            at(keep, c) = brow[u(c)];
        }
        j0 = keep;
    }
    // Eigenvectors: V z x for the leading k (wanted first after the reordering).
    std::vector<std::int64_t> picked(u(k));
    std::iota(picked.begin(), picked.end(), 0);
    std::vector<C> lead(u(k));
    for (std::int64_t i = 0; i < k; ++i) {
        lead[u(i)] = t[u(i + i * mm)];
    }
    std::vector<std::int64_t> rank = wanted_order(lead, which);
    PartialResult out;
    out.w = NDArray::allocate(DType::Complex128, {k});
    out.v = NDArray::allocate(DType::Complex128, {n, k});
    auto* wv = reinterpret_cast<C*>(out.w.data());
    auto* vv = reinterpret_cast<C*>(out.v.data());
    std::vector<C> zx(u(m)), y(u(n));
    for (std::int64_t q = 0; q < k; ++q) {
        std::int64_t c = rank[u(q)];
        C lam = t[u(c + c * mm)];
        wv[q] = o.shift_invert ? o.sigma + C(1) / lam : lam;
        std::fill(zx.begin(), zx.end(), C{});
        for (std::int64_t r = 0; r < mm; ++r) {
            for (std::int64_t s = 0; s <= c; ++s) {
                zx[u(r)] += z[u(r + s * mm)] * x[u(s + c * mm)];
            }
        }
        std::fill(y.begin(), y.end(), C{});
        for (std::int64_t r = 0; r < mm; ++r) {
            const C* src = v.col(r);
            for (std::int64_t i = 0; i < n; ++i) {
                y[u(i)] += zx[u(r)] * src[i];
            }
        }
        double s = norm2(y.data(), n);
        for (std::int64_t i = 0; i < n; ++i) {
            y[u(i)] /= s;
        }
        fix_phase(y.data(), n, 1);
        for (std::int64_t i = 0; i < n; ++i) {
            vv[i * k + q] = y[u(i)];
        }
    }
    out.converged = converged;
    return out;
}

namespace {

/** The k largest singular triplets: u (rows x k) and v (cols x k) column-major, s descending. */
template <class T>
struct Triplets {
    std::vector<T> u, v;
    std::vector<double> s;
    bool converged = false;
};

/**
 * Thick-restart Golub-Kahan-Lanczos bidiagonalization with full reorthogonalization of both
 * bases: a P = Q B and a^H Q = P B^H + beta p e^T, where B is upper bidiagonal apart from the
 * restart's arrow. A restart keeps the wanted Ritz triplets and half of the rest; the residual
 * estimate of a triplet is |beta| times the last entry of its left vector of B.
 */
template <class T>
Triplets<T> bidiagonalization(const Operator& a, const PartialOptions& o) {
    std::int64_t rows = a.rows, cols = a.cols, k = o.k;
    auto [m1, m] = subspace_sizes(k, std::min(rows, cols));
    double tol = o.tol.value_or(epsilon_of(o.precision));
    std::int64_t max_iter = o.max_iter.value_or(std::max<std::int64_t>(1000, 10 * (rows + cols)));
    Apply<T> op(a, true);
    Basis<T> p{cols, std::vector<T>(u(cols * (m + 1)), T{})};
    Basis<T> q{rows, std::vector<T>(u(rows * m), T{})};
    start_vector<T>(o, cols, p.col(0));
    std::vector<T> B(u(m * m), T{}), h, ub, vt;
    std::vector<double> sigma(u(m));
    double anorm = 0, beta = 0;
    auto breakdown = [&](double b) {
        anorm = std::max(anorm, b);
        return b <= 8 * std::numeric_limits<double>::epsilon() * anorm;
    };
    // An invariant subspace: continue with a fresh vector orthogonal to the basis.
    std::uint64_t fresh_count = 0;
    auto fresh_vector = [&](Basis<T>& basis, std::int64_t col, T* w) {
        PartialOptions fresh = o;
        fresh.v0 = NDArray();
        fresh.draws.position += ++fresh_count;
        start_vector<T>(fresh, basis.n, w);
        orthogonalize(basis, col, w, h);
        double s = std::real(h[u(col)]);
        for (std::int64_t t = 0; t < basis.n; ++t) {
            w[t] /= s;
        }
    };
    auto scale = [](T* w, std::int64_t len, double s) {
        for (std::int64_t t = 0; t < len; ++t) {
            w[t] /= s;
        }
    };
    std::int64_t j0 = 0, mm = m1, mc = m1;
    bool converged = false;
    for (std::int64_t restart = 0; restart < max_iter; ++restart) {
        mm = restart == 0 ? m1 : m;
        for (std::int64_t j = j0; j < mm; ++j) {
            // a p_j = sum_i B[i, j] q_i + alpha_j q_j: the column of B above the diagonal (beta
            // of the step before, or the restart's arrow) is subtracted first, so that the
            // reorthogonalization only removes rounding errors and one pass mostly suffices.
            T* qj = q.col(j);
            op.forward(p.col(j), qj);
            for (std::int64_t i = 0; i < j; ++i) {
                T bij = B[u(i + j * m)];
                if (bij != T{}) {
                    const T* qi = q.col(i);
                    for (std::int64_t t = 0; t < rows; ++t) {
                        qj[t] -= bij * qi[t];
                    }
                }
            }
            orthogonalize(q, j, qj, h);
            double alpha = std::real(h[u(j)]);
            if (breakdown(alpha)) {
                alpha = 0;
                fresh_vector(q, j, qj);
            } else {
                scale(qj, rows, alpha);
            }
            B[u(j + j * m)] = T(alpha);
            T* pj = p.col(j + 1);
            // a^H q_j = alpha_j p_j + beta_j p_{j+1}.
            op.adjoint(qj, pj);
            if (alpha != 0) {
                const T* pc = p.col(j);
                for (std::int64_t t = 0; t < cols; ++t) {
                    pj[t] -= alpha * pc[t];
                }
            }
            orthogonalize(p, j + 1, pj, h);
            beta = std::real(h[u(j + 1)]);
            if (breakdown(beta)) {
                beta = 0;
            }
            if (j + 1 < mm) {
                B[u(j + (j + 1) * m)] = T(beta);
            }
            if (beta > 0) {
                scale(pj, cols, beta);
            } else if (j + 1 < mm) {
                fresh_vector(p, j + 1, pj);
            }
        }
        // The SVD of the projected matrix: B = ub diag(sigma) vt, sigma descending. Once Q spans
        // all rows, a^H = (P B^H + beta p e^T) Q^H exactly, so B gains the column beta e_m and P
        // its last vector.
        mc = mm == rows ? mm + 1 : mm;
        std::vector<T> work(u(mm * mc), T{});
        for (std::int64_t c = 0; c < mm; ++c) {
            std::copy_n(B.data() + c * m, mm, work.data() + c * mm);
        }
        if (mc > mm) {
            work[u(mm - 1 + mm * mm)] = T(beta);
        }
        ub.assign(u(mm * mm), T{});
        vt.assign(u(mc * mc), T{});
        if (lapack::gesdd<T>('A', mm, mc, work.data(), mm, sigma.data(), ub.data(), mm, vt.data(),
                             mc) != 0) {
            throw LinAlgError("partial_svd: the projected SVD did not converge; check that the "
                              "operator's products are finite");
        }
        std::int64_t done = 0;
        for (std::int64_t i = 0; i < k; ++i) {
            if (std::abs(beta * ub[u(mm - 1 + i * mm)]) <= tol * sigma[0] || beta == 0) {
                ++done;
            }
        }
        if (done == k || mm == std::min(rows, cols)) {
            converged = true;
            break;
        }
        if (restart + 1 == max_iter) {
            break;
        }
        // Thick restart: P <- [P V_keep, p_m], Q <- Q U_keep, and B <- [diag(sigma) rho].
        std::int64_t keep = std::min<std::int64_t>(mm - 1, k + (mm - k) / 2);
        {
            std::vector<T> sel(u(mm * keep));
            for (std::int64_t i = 0; i < keep; ++i) {
                for (std::int64_t r = 0; r < mm; ++r) {
                    sel[u(r + i * mm)] = conj_of(vt[u(i + r * mc)]);
                }
            }
            rotate_in_place(p, mm, sel, keep);
            rotate_in_place(q, mm, ub, keep);
        }
        std::memcpy(p.col(keep), p.col(mm), u(cols) * sizeof(T));
        std::fill(B.begin(), B.end(), T{});
        for (std::int64_t i = 0; i < keep; ++i) {
            B[u(i + i * m)] = T(sigma[u(i)]);
            B[u(i + keep * m)] = T(beta) * conj_of(ub[u(mm - 1 + i * mm)]);
        }
        j0 = keep;
    }
    Triplets<T> out;
    out.converged = converged;
    out.s.assign(sigma.begin(), sigma.begin() + k);
    out.u.assign(u(rows * k), T{});
    out.v.assign(u(cols * k), T{});
    std::vector<T> sel(u(mc * k));
    for (std::int64_t i = 0; i < k; ++i) {
        for (std::int64_t r = 0; r < mc; ++r) {
            sel[u(r + i * mc)] = conj_of(vt[u(i + r * mc)]);
        }
    }
    rotate(p, mc, sel, k, out.v.data());
    rotate(q, mm, ub, k, out.u.data());
    return out;
}

} // namespace

PartialResult partial_svd(const Operator& a, const PartialOptions& o, const std::string& method,
                          std::int64_t oversamples, std::int64_t power_iterations) {
    std::int64_t rows = a.rows, cols = a.cols, k = o.k;
    check_k(k, std::min(rows, cols), "partial_svd");
    if (method != "lanczos" && method != "randomized") {
        throw ValueError("partial_svd: method must be \"lanczos\" or \"randomized\", got \"" +
                         method + "\"; pass one of these");
    }
    if (!a.has_adjoint) {
        throw TypeError("partial_svd: the operator needs its adjoint (rmatvec); give the "
                        "LinearOperator an rmatvec, or pass a matrix");
    }
    bool complex = is_complex(a.dtype);
    PartialResult out;
    auto finish = [&]<class T>(std::vector<T>& uu, std::vector<double>& s, std::vector<T>& vv) {
        // uu: rows x k column-major, vv: cols x k column-major, s descending.
        for (std::int64_t q = 0; q < k; ++q) {
            T* uc = uu.data() + q * rows;
            T* vc = vv.data() + q * cols;
            // The sign rule on u; v follows.
            T f = fix_phase(uc, rows, 1);
            for (std::int64_t i = 0; i < cols; ++i) {
                vc[i] *= f;
            }
        }
        out.u = NDArray::allocate(dtype_of<T>(), {rows, k});
        out.v = NDArray::allocate(dtype_of<T>(), {k, cols});
        out.w = NDArray::allocate(DType::Float64, {k});
        auto* ou = reinterpret_cast<T*>(out.u.data());
        auto* ov = reinterpret_cast<T*>(out.v.data());
        auto* ow = reinterpret_cast<double*>(out.w.data());
        for (std::int64_t q = 0; q < k; ++q) {
            ow[q] = s[u(q)];
            for (std::int64_t i = 0; i < rows; ++i) {
                ou[i * k + q] = uu[u(i + q * rows)];
            }
            for (std::int64_t i = 0; i < cols; ++i) {
                ov[q * cols + i] = conj_of(vv[u(i + q * cols)]); // vh = v^H
            }
        }
    };
    if (method == "lanczos") {
        bool cx = complex || (o.v0.buffer() && is_complex(o.v0.dtype()));
        auto run = [&]<class T>() {
            Triplets<T> t = bidiagonalization<T>(a, o);
            finish.template operator()<T>(t.u, t.s, t.v);
            out.converged = t.converged;
        };
        if (cx) {
            run.template operator()<C>();
        } else {
            run.template operator()<double>();
        }
        return out;
    }
    // Randomized range finding with power iterations, re-orthonormalized by QR.
    std::int64_t l = std::min(std::min(rows, cols), k + std::max<std::int64_t>(0, oversamples));
    if (oversamples < 0 || power_iterations < 0) {
        throw ValueError("partial_svd: oversamples and power_iterations must not be negative; "
                         "pass values >= 0");
    }
    auto run = [&]<class T>() {
        // A dense matrix (C order, in T) is applied to all l vectors by one gemm; other
        // operators one vector at a time.
        NDArray dense;
        std::optional<Apply<T>> op;
        if (a.dense.buffer()) {
            dense = contiguous(a.dense, a.dense.shape(), dtype_of<T>());
        } else {
            op.emplace(a, true);
        }
        const T* da = dense.buffer() ? reinterpret_cast<const T*>(dense.data()) : nullptr;
        // y (rows x l) = a x, x (cols x l), both column-major.
        auto forward = [&](const T* x, T* y) {
            if (da == nullptr) {
                for (std::int64_t c = 0; c < l; ++c) {
                    op->forward(x + c * cols, y + c * rows);
                }
                return;
            }
            // a in C order is aᵀ column-major (cols x rows).
            blas::gemm(CblasColMajor, CblasTrans, CblasNoTrans, rows, l, cols, T(1), da, cols, x,
                       cols, T(0), y, rows);
        };
        // x (cols x l) = aᴴ y; for complex aᴴ y = conj(aᵀ conj(y)), aᵀ being a column-major.
        std::vector<T> conj_y;
        auto adjoint = [&](const T* y, T* x) {
            if (da == nullptr) {
                for (std::int64_t c = 0; c < l; ++c) {
                    op->adjoint(y + c * rows, x + c * cols);
                }
                return;
            }
            const T* src = y;
            if constexpr (is_complex_v<T>) {
                conj_y.resize(u(rows * l));
                for (std::int64_t i = 0; i < rows * l; ++i) {
                    conj_y[u(i)] = std::conj(y[i]);
                }
                src = conj_y.data();
            }
            blas::gemm(CblasColMajor, CblasNoTrans, CblasNoTrans, cols, l, rows, T(1), da, cols,
                       src, rows, T(0), x, cols);
            if constexpr (is_complex_v<T>) {
                for (std::int64_t i = 0; i < cols * l; ++i) {
                    x[i] = std::conj(x[i]);
                }
            }
        };
        auto qr_in_place = [](std::int64_t m, std::int64_t c, std::vector<T>& y) {
            std::vector<T> tau(u(c));
            lapack::geqrf(m, c, y.data(), m, tau.data());
            lapack::orgqr(m, c, c, y.data(), m, tau.data());
        };
        std::vector<double> z(u(is_complex_v<T> ? 2 * cols * l : cols * l));
        random::fill_normal(o.draws, static_cast<std::int64_t>(z.size()), z.data());
        std::vector<T> omega(u(cols * l));
        for (std::int64_t i = 0; i < cols * l; ++i) {
            if constexpr (is_complex_v<T>) {
                omega[u(i)] = T(z[u(2 * i)], z[u(2 * i + 1)]);
            } else {
                omega[u(i)] = z[u(i)];
            }
        }
        std::vector<T> y(u(rows * l)), w(u(cols * l));
        forward(omega.data(), y.data());
        qr_in_place(rows, l, y);
        for (std::int64_t it = 0; it < power_iterations; ++it) {
            adjoint(y.data(), w.data());
            qr_in_place(cols, l, w);
            forward(w.data(), y.data());
            qr_in_place(rows, l, y);
        }
        // B^H = a^H Q (cols x l); svd of B^H = W S Z^H gives a ~ Q Z S W^H.
        adjoint(y.data(), w.data());
        std::vector<double> s(u(l));
        std::vector<T> uw(u(cols * l)), vz(u(l * l));
        Int info =
            lapack::gesdd('S', cols, l, w.data(), cols, s.data(), uw.data(), cols, vz.data(), l);
        if (info != 0) {
            throw LinAlgError("partial_svd: the projected SVD did not converge; check that the "
                              "operator's products are finite");
        }
        // a's right singular vectors are uw (cols x l); left ones are Q (vz^H)^... : B = Z S W^H
        // with Z = vz^H, so u = Q Z.
        std::vector<T> uu(u(rows * k), T{}), vv(u(cols * k));
        for (std::int64_t q2 = 0; q2 < k; ++q2) {
            for (std::int64_t r = 0; r < l; ++r) {
                T zc = conj_of(vz[u(q2 + r * l)]); // (vz^H)[r, q2]
                for (std::int64_t i = 0; i < rows; ++i) {
                    uu[u(i + q2 * rows)] += y[u(i + r * rows)] * zc;
                }
            }
            for (std::int64_t i = 0; i < cols; ++i) {
                vv[u(i + q2 * cols)] = uw[u(i + q2 * cols)];
            }
        }
        std::vector<double> sk(s.begin(), s.begin() + k);
        finish.template operator()<T>(uu, sk, vv);
    };
    if (complex) {
        run.template operator()<C>();
    } else {
        run.template operator()<double>();
    }
    out.converged = true;
    return out;
}

} // namespace pyst::linalg
