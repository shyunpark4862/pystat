// SPDX-License-Identifier: MIT
/**
 * @file
 * Truncated eigenvalue and singular value decompositions (docs/design/linalg.md section 9).
 *
 * partial_eigh: thick-restart Lanczos (Wu and Simon 2000) with full reorthogonalization, the
 * projected matrix diagonalized by LAPACK. partial_eig: Krylov-Schur (Stewart 2001) in complex
 * arithmetic, the projected matrix in Schur form reordered by trsen. partial_svd: Lanczos on the
 * Hermitian dilation [[0, a], [a^H, 0]], whose positive eigenvalues are a's singular values with
 * the backward error of a itself, or randomized range finding (Halko, Martinsson and Tropp 2011).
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
#include <numeric>
#include <vector>

#include <Accelerate/Accelerate.h>

#include "array/cast.hpp"
#include "base/error.hpp"
#include "base/thread_pool.hpp"
#include "linalg/lapack.hpp"
#include "random/sample.hpp"
#include "sparse/matrix.hpp"

namespace pyst::linalg {

namespace {

using C = std::complex<double>;
using lapack::Int;

auto u(std::int64_t i) {
    return static_cast<std::size_t>(i);
}

template <class T>
constexpr bool kCx = !std::is_same_v<T, double>;

template <class T>
T cj(T v) {
    if constexpr (kCx<T>) {
        return std::conj(v);
    } else {
        return v;
    }
}

template <class T>
DType dtype_of() {
    return kCx<T> ? DType::Complex128 : DType::Float64;
}

/** Columns of an n x m basis, column-major. */
template <class T>
struct Basis {
    std::int64_t n = 0;
    std::vector<T> data;
    T* col(std::int64_t j) { return data.data() + j * n; }
    const T* col(std::int64_t j) const { return data.data() + j * n; }
};

constexpr std::int64_t kBlock = std::int64_t{1} << 14;

template <class T>
T dot(const T* x, const T* y, std::int64_t n) {
    std::int64_t blocks = (n + kBlock - 1) / kBlock;
    std::vector<T> part(u(std::max<std::int64_t>(blocks, 1)), T{});
    auto block = [&](std::int64_t b) {
        std::int64_t lo = b * kBlock, hi = std::min(n, lo + kBlock);
        T acc[4] = {};
        std::int64_t i = lo;
        for (; i + 4 <= hi; i += 4) {
            for (int l = 0; l < 4; ++l) {
                acc[l] += cj(x[i + l]) * y[i + l];
            }
        }
        for (; i < hi; ++i) {
            acc[0] += cj(x[i]) * y[i];
        }
        part[u(b)] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    };
    if (blocks >= 16) {
        parallel_for(blocks, block);
    } else {
        for (std::int64_t b = 0; b < blocks; ++b) {
            block(b);
        }
    }
    T s{};
    for (const T& v : part) {
        s += v;
    }
    return s;
}

template <class T>
double norm(const T* x, std::int64_t n) {
    return std::sqrt(std::max(0.0, std::real(dot(x, x, n))));
}

/** The operator on raw vectors of type T, with the inline sparse product when available. */
template <class T>
struct Apply {
    const sparse::Operator& op;
    std::optional<sparse::SparseMatrix> csr;
    std::optional<sparse::SparseMatrix> csr_t;

    Apply(const sparse::Operator& o, bool adjoint) : op(o) {
        if (o.matrix) {
            WarningFlags ignored;
            auto prep = [&](sparse::SparseMatrix m) {
                if (!m.csr) {
                    m = sparse::asformat(m, true);
                }
                if (m.dtype() != dtype_of<T>()) {
                    m = sparse::astype(m, dtype_of<T>(), ignored);
                }
                return m;
            };
            csr = prep(*o.matrix);
            if (adjoint) {
                csr_t = prep(o.matrix->transposed());
            }
        }
    }

    static void spmv(const sparse::SparseMatrix& a, const T* x, T* y, bool conjugate) {
        const std::int64_t* p = a.ptr();
        const std::int32_t* ix = a.idx();
        const T* v = reinterpret_cast<const T*>(a.data.data());
        auto rows = [&](std::int64_t lo, std::int64_t hi) {
            for (std::int64_t i = lo; i < hi; ++i) {
                T s{};
                for (std::int64_t t = p[i]; t < p[i + 1]; ++t) {
                    s += (conjugate ? cj(v[t]) : v[t]) * x[ix[t]];
                }
                y[i] = s;
            }
        };
        std::int64_t work = a.nnz() + a.rows;
        if (work < (std::int64_t{1} << 16)) {
            rows(0, a.rows);
            return;
        }
        std::int64_t per = std::max<std::int64_t>(1, (std::int64_t{1} << 15) * a.rows / work);
        parallel_for((a.rows + per - 1) / per,
                     [&](std::int64_t b) { rows(b * per, std::min(a.rows, (b + 1) * per)); });
    }

    void through(const std::function<NDArray(const NDArray&)>& f, const T* x, std::int64_t nx, T* y,
                 std::int64_t ny) const {
        NDArray in = NDArray::allocate(dtype_of<T>(), {nx});
        std::memcpy(in.data(), x, u(nx) * sizeof(T));
        NDArray r = f(in);
        if (r.ndim() != 1 || r.size() != ny) {
            throw ValueError("the operator returned " + std::to_string(r.size()) +
                             " values; expected " + std::to_string(ny));
        }
        if (!kCx<T> && (r.dtype() == DType::Complex64 || r.dtype() == DType::Complex128)) {
            throw TypeError("the operator returned complex values for a real problem");
        }
        WarningFlags ignored;
        NDArray c =
            r.dtype() == dtype_of<T>() && r.c_contiguous() ? r : cast(r, dtype_of<T>(), ignored);
        std::memcpy(y, c.data(), u(ny) * sizeof(T));
    }

    void forward(const T* x, T* y) const {
        if (csr) {
            spmv(*csr, x, y, false);
        } else {
            through(op.apply, x, op.cols, y, op.rows);
        }
    }

    void adjoint(const T* x, T* y) const {
        if (csr_t) {
            spmv(*csr_t, x, y, true);
        } else {
            through(op.adjoint, x, op.rows, y, op.cols);
        }
    }
};

/** out (n x c) = v[:, 0:m] (n x m) @ s (m x c), all column-major. */
template <class T>
void rotate(const Basis<T>& v, std::int64_t m, const std::vector<T>& s, std::int64_t c, T* out) {
    auto N = static_cast<int>(v.n), M = static_cast<int>(m), K = static_cast<int>(c);
    if (c == 0 || v.n == 0) {
        return;
    }
    if constexpr (kCx<T>) {
        T one(1), zero(0);
        cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, N, K, M, &one, v.data.data(), N,
                    s.data(), M, &zero, out, N);
    } else {
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, N, K, M, 1.0, v.data.data(), N,
                    s.data(), M, 0.0, out, N);
    }
}

/** Make w orthogonal to columns 0 .. j-1 of v (two passes of classical Gram-Schmidt with
 * matrix-vector products); the coefficients go to h (j + 1 entries, the last being the norm of
 * the remainder). */
template <class T>
void orthogonalize(Basis<T>& v, std::int64_t j, T* w, std::vector<T>& h) {
    auto n = static_cast<int>(v.n), jj = static_cast<int>(j);
    h.assign(u(j + 1), T{});
    std::vector<T> c(u(std::max<std::int64_t>(j, 1)));
    for (int pass = 0; pass < 2 && j > 0; ++pass) {
        if constexpr (kCx<T>) {
            T one(1), zero(0), minus(-1);
            cblas_zgemv(CblasColMajor, CblasConjTrans, n, jj, &one, v.data.data(), n, w, 1, &zero,
                        c.data(), 1);
            cblas_zgemv(CblasColMajor, CblasNoTrans, n, jj, &minus, v.data.data(), n, c.data(), 1,
                        &one, w, 1);
        } else {
            cblas_dgemv(CblasColMajor, CblasTrans, n, jj, 1.0, v.data.data(), n, w, 1, 0.0,
                        c.data(), 1);
            cblas_dgemv(CblasColMajor, CblasNoTrans, n, jj, -1.0, v.data.data(), n, c.data(), 1,
                        1.0, w, 1);
        }
        for (std::int64_t i = 0; i < j; ++i) {
            h[u(i)] += c[u(i)];
        }
    }
    h[u(j)] = norm(w, v.n);
}

template <class T>
void start_vector(const PartialOptions& o, std::int64_t n, T* v) {
    if (o.v0.buffer()) {
        if (o.v0.ndim() != 1 || o.v0.size() != n) {
            throw ValueError("v0 must be one-dimensional with " + std::to_string(n) + " values");
        }
        WarningFlags ignored;
        NDArray c = cast(o.v0.c_contiguous() ? o.v0 : o.v0.copy(), dtype_of<T>(), ignored);
        std::memcpy(v, c.data(), u(n) * sizeof(T));
    } else {
        std::vector<double> z(u(kCx<T> ? 2 * n : n));
        random::fill_normal(o.draws, static_cast<std::int64_t>(z.size()), z.data());
        for (std::int64_t i = 0; i < n; ++i) {
            if constexpr (kCx<T>) {
                v[i] = T(z[u(2 * i)], z[u(2 * i + 1)]);
            } else {
                v[i] = z[u(i)];
            }
        }
    }
    double s = norm(v, n);
    if (s == 0) {
        throw ValueError("v0 must not be zero");
    }
    for (std::int64_t i = 0; i < n; ++i) {
        v[i] /= s;
    }
}

/** Eigen-decomposition of the m x m Hermitian matrix h (column-major): w ascending, s the
 * eigenvectors. */
template <class T>
void small_eigh(std::int64_t m, std::vector<T> h, std::vector<double>& w, std::vector<T>& s) {
    Int nn = static_cast<Int>(m), info = 0, lwork = -1;
    w.assign(u(m), 0);
    char jobz = 'V', uplo = 'L';
    T q{};
    if constexpr (kCx<T>) {
        std::vector<double> rwork(u(std::max<std::int64_t>(1, 3 * m - 2)));
        zheev_(&jobz, &uplo, &nn, h.data(), &nn, w.data(), &q, &lwork, rwork.data(), &info);
        lwork = std::max<Int>(1, static_cast<Int>(q.real()));
        std::vector<T> work(u(lwork));
        zheev_(&jobz, &uplo, &nn, h.data(), &nn, w.data(), work.data(), &lwork, rwork.data(),
               &info);
    } else {
        dsyev_(&jobz, &uplo, &nn, h.data(), &nn, w.data(), &q, &lwork, &info);
        lwork = std::max<Int>(1, static_cast<Int>(q));
        std::vector<T> work(u(lwork));
        dsyev_(&jobz, &uplo, &nn, h.data(), &nn, w.data(), work.data(), &lwork, &info);
    }
    if (info != 0) {
        throw LinAlgError("partial_eigh: the projected eigenproblem did not converge");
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

/** The sign rule: the entry of largest magnitude of each vector is real and positive. */
template <class T>
void normalize_sign(T* v, std::int64_t n) {
    std::int64_t best = 0;
    double m = -1;
    for (std::int64_t i = 0; i < n; ++i) {
        double a = std::abs(v[i]);
        if (a > m * (1 + 1e-14)) {
            m = a;
            best = i;
        }
    }
    if (m <= 0) {
        return;
    }
    T phase = v[best] / T(m);
    T scale = cj(phase);
    for (std::int64_t i = 0; i < n; ++i) {
        v[i] *= scale;
    }
}

double default_tol(DType precision) {
    return precision == DType::Float32 || precision == DType::Complex64
               ? static_cast<double>(std::numeric_limits<float>::epsilon())
               : std::numeric_limits<double>::epsilon();
}

template <class T>
PartialResult lanczos(const sparse::Operator& a, const PartialOptions& o, std::string which) {
    std::int64_t n = a.rows, k = o.k;
    // The subspace: max(3k + 1, 30) vectors; on 2-D Laplacians (clustered, double eigenvalues)
    // this needs about as many products as ARPACK's 2k + 1 with implicit restarts.
    std::int64_t m = std::min<std::int64_t>(n, std::max<std::int64_t>(3 * k + 1, 30));
    double tol = o.tol.value_or(default_tol(o.precision));
    std::int64_t max_iter = o.max_iter.value_or(std::max<std::int64_t>(1000, 10 * n));
    Apply<T> op(a, false);
    Basis<T> v{n, std::vector<T>(u(n * (m + 1)), T{})};
    start_vector<T>(o, n, v.col(0));
    std::vector<T> H(u(m * m), T{}), h, S;
    std::vector<double> theta;
    std::int64_t j0 = 0;
    bool converged = false;
    std::vector<std::int64_t> order;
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
        for (std::int64_t j = j0; j < m; ++j) {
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
            if (j + 1 < m) {
                H[u(j + 1 + j * m)] = T(beta);
                H[u(j + (j + 1) * m)] = T(beta);
            }
            if (beta > 0) {
                for (std::int64_t t = 0; t < n; ++t) {
                    w[t] /= beta;
                }
            } else if (j + 1 < m) {
                fresh_vector(j + 1, restart, w);
            }
        }
        // The projected matrix (the coupling of the last basis vector is beta).
        small_eigh<T>(m, H, theta, S);
        std::vector<C> z(theta.begin(), theta.end());
        order = wanted_order(z, which);
        double scale = 0;
        for (double t : theta) {
            scale = std::max(scale, std::abs(t));
        }
        std::int64_t done = 0;
        for (std::int64_t i = 0; i < k; ++i) {
            std::int64_t c = order[u(i)];
            double res = std::abs(beta * S[u(m - 1 + c * m)]);
            if (res <= tol * scale || beta == 0) {
                ++done;
            }
        }
        if (done == k || m == n) {
            converged = true;
            break;
        }
        if (restart + 1 == max_iter) {
            break;
        }
        // Thick restart: keep the wanted Ritz vectors and some more, then the residual vector.
        std::int64_t keep = std::min<std::int64_t>(m - 1, k + (m - k) / 2);
        Basis<T> nv{n, std::vector<T>(u(n * (m + 1)), T{})};
        {
            std::vector<T> sel(u(m * keep));
            for (std::int64_t i = 0; i < keep; ++i) {
                std::copy_n(S.data() + order[u(i)] * m, m, sel.data() + i * m);
            }
            rotate(v, m, sel, keep, nv.col(0));
        }
        std::memcpy(nv.col(keep), v.col(m), u(n) * sizeof(T));
        std::fill(H.begin(), H.end(), T{});
        for (std::int64_t i = 0; i < keep; ++i) {
            std::int64_t c = order[u(i)];
            H[u(i + i * m)] = T(theta[u(c)]);
            T b = T(beta) * S[u(m - 1 + c * m)];
            H[u(keep + i * m)] = b;
            H[u(i + keep * m)] = cj(b);
        }
        v = std::move(nv);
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
                H[u(i + keep * m)] = cj(coupling[u(i)]);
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
        for (std::int64_t r = 0; r < m; ++r) {
            T s = S[u(r + c * m)];
            const T* src = v.col(r);
            for (std::int64_t i = 0; i < n; ++i) {
                y[u(i)] += s * src[i];
            }
        }
        double s = norm(y.data(), n);
        for (std::int64_t i = 0; i < n; ++i) {
            y[u(i)] /= s;
        }
        normalize_sign(y.data(), n);
        for (std::int64_t i = 0; i < n; ++i) {
            vv[i * k + q] = y[u(i)];
        }
    }
    out.converged = converged;
    return out;
}

bool complex_dtype(DType d) {
    return d == DType::Complex64 || d == DType::Complex128;
}

void check_k(std::int64_t k, std::int64_t n, const char* function) {
    if (k < 1 || k > n) {
        throw ValueError(std::string(function) + ": k must be in 1 .. " + std::to_string(n) +
                         ", got " + std::to_string(k));
    }
}

} // namespace

PartialResult partial_eigh(const sparse::Operator& a, const PartialOptions& o) {
    if (a.rows != a.cols) {
        throw ValueError("partial_eigh: the operator must be square");
    }
    check_k(o.k, a.rows, "partial_eigh");
    static const char* names[] = {"largest", "smallest", "largest_magnitude", "smallest_magnitude"};
    if (std::find(std::begin(names), std::end(names), o.which) == std::end(names)) {
        throw ValueError("partial_eigh: which must be \"largest\", \"smallest\", "
                         "\"largest_magnitude\" or \"smallest_magnitude\", got \"" +
                         o.which + "\"");
    }
    std::string which = o.shift_invert ? "largest_magnitude" : o.which;
    bool complex = complex_dtype(a.dtype) || (o.v0.buffer() && complex_dtype(o.v0.dtype()));
    return complex ? lanczos<C>(a, o, which) : lanczos<double>(a, o, which);
}

namespace {

/** Schur form of the m x m complex matrix t (column-major) in place, z the Schur vectors. */
void small_schur(std::int64_t m, std::vector<C>& t, std::vector<C>& z) {
    Int nn = static_cast<Int>(m), sdim = 0, info = 0, lwork = -1;
    char jobvs = 'V', sort = 'N';
    std::vector<C> w(u(m)), q(1);
    std::vector<double> rwork(u(m));
    z.assign(u(m * m), C{});
    zgees_(&jobvs, &sort, nullptr, &nn, t.data(), &nn, &sdim, w.data(), z.data(), &nn, q.data(),
           &lwork, rwork.data(), nullptr, &info);
    lwork = std::max<Int>(1, static_cast<Int>(q[0].real()));
    std::vector<C> work(u(lwork));
    zgees_(&jobvs, &sort, nullptr, &nn, t.data(), &nn, &sdim, w.data(), z.data(), &nn, work.data(),
           &lwork, rwork.data(), nullptr, &info);
    if (info != 0) {
        throw LinAlgError("partial_eig: the projected Schur decomposition did not converge");
    }
}

/** Reorder the Schur form so that the selected eigenvalues come first. */
void reorder(std::int64_t m, std::vector<C>& t, std::vector<C>& z, const std::vector<int>& select) {
    Int nn = static_cast<Int>(m), mm = 0, info = 0, lwork = std::max<Int>(1, nn);
    char job = 'N', compq = 'V';
    std::vector<__LAPACK_bool> sel(select.begin(), select.end());
    std::vector<C> w(u(m)), work(u(lwork));
    double s = 0, sep = 0;
    ztrsen_(&job, &compq, sel.data(), &nn, t.data(), &nn, z.data(), &nn, w.data(), &mm, &s, &sep,
            work.data(), &lwork, &info);
    if (info != 0) {
        throw LinAlgError("partial_eig: reordering the Schur form failed");
    }
}

/** Eigenvectors of the upper triangular t (column-major): x, column-major, unit norm. */
void triangular_vectors(std::int64_t m, std::vector<C> t, std::vector<C>& x) {
    Int nn = static_cast<Int>(m), mm = 0, info = 0;
    char side = 'R', howmny = 'A';
    x.assign(u(m * m), C{});
    std::vector<C> work(u(2 * m));
    std::vector<double> rwork(u(m));
    ztrevc_(&side, &howmny, nullptr, &nn, t.data(), &nn, nullptr, &nn, x.data(), &nn, &nn, &mm,
            work.data(), rwork.data(), &info);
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

PartialResult partial_eig(const sparse::Operator& a, const PartialOptions& o) {
    if (a.rows != a.cols) {
        throw ValueError("partial_eig: the operator must be square");
    }
    std::int64_t n = a.rows, k = o.k;
    check_k(k, n, "partial_eig");
    static const char* names[] = {"largest_magnitude", "smallest_magnitude", "largest_real",
                                  "smallest_real",     "largest_imag",       "smallest_imag"};
    if (std::find(std::begin(names), std::end(names), o.which) == std::end(names)) {
        throw ValueError("partial_eig: which must be \"largest_magnitude\", "
                         "\"smallest_magnitude\", \"largest_real\", \"smallest_real\", "
                         "\"largest_imag\" or \"smallest_imag\", got \"" +
                         o.which + "\"");
    }
    std::string which = o.shift_invert ? "largest_magnitude" : o.which;
    // The subspace: max(3k + 1, 30) vectors (measured on 2-D Laplacians to need no more
    // products than ARPACK's 2k + 1 with implicit restarts).
    std::int64_t m = std::min<std::int64_t>(n, std::max<std::int64_t>(3 * k + 1, 30));
    double tol = o.tol.value_or(default_tol(o.precision));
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
    for (std::int64_t restart = 0; restart < max_iter; ++restart) {
        for (std::int64_t j = j0; j < m; ++j) {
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
        // Schur form of the leading m x m block; the residual row is row m of H.
        t.assign(u(m * m), C{});
        for (std::int64_t c = 0; c < m; ++c) {
            for (std::int64_t r = 0; r < m; ++r) {
                t[u(r + c * m)] = at(r, c);
            }
        }
        small_schur(m, t, z);
        ritz.resize(u(m));
        for (std::int64_t i = 0; i < m; ++i) {
            ritz[u(i)] = t[u(i + i * m)];
        }
        order = wanted_order(ritz, which);
        std::vector<int> select(u(m), 0);
        std::int64_t keep = std::min<std::int64_t>(m - 1, k + (m - k) / 2);
        if (m == n) {
            keep = m;
        }
        // trsen keeps the relative order of what it moves, so the k wanted values go first in
        // one pass and the other kept ones follow in a second.
        for (std::int64_t i = 0; i < k; ++i) {
            select[u(order[u(i)])] = 1;
        }
        reorder(m, t, z, select);
        if (keep > k) {
            std::vector<C> diag(u(m));
            for (std::int64_t i = 0; i < m; ++i) {
                diag[u(i)] = t[u(i + i * m)];
            }
            std::vector<std::int64_t> next = wanted_order(diag, which);
            std::fill(select.begin(), select.end(), 0);
            for (std::int64_t i = 0; i < k; ++i) {
                select[u(i)] = 1;
            }
            std::int64_t added = 0;
            for (std::int64_t i = 0; i < m && added < keep - k; ++i) {
                if (next[u(i)] >= k) {
                    select[u(next[u(i)])] = 1;
                    ++added;
                }
            }
            reorder(m, t, z, select);
        }
        // Residuals of the leading k Ritz pairs: |b^T z x| with b the residual row.
        std::vector<C> brow(u(m), C{});
        for (std::int64_t c = 0; c < m; ++c) {
            for (std::int64_t r = 0; r < m; ++r) {
                brow[u(c)] += at(m, r) * z[u(r + c * m)];
            }
        }
        triangular_vectors(m, t, x);
        double scale = 0;
        for (std::int64_t i = 0; i < m; ++i) {
            scale = std::max(scale, std::abs(t[u(i + i * m)]));
        }
        std::int64_t done = 0;
        for (std::int64_t i = 0; i < k; ++i) {
            C r{};
            for (std::int64_t q = 0; q <= i; ++q) {
                r += brow[u(q)] * x[u(q + i * m)];
            }
            if (std::abs(r) <= tol * scale) {
                ++done;
            }
        }
        if (done == k || m == n) {
            converged = true;
            // The basis rotated by z, for the eigenvectors.
            break;
        }
        if (restart + 1 == max_iter) {
            break;
        }
        // Krylov-Schur restart: keep the leading `keep` Schur vectors.
        Basis<C> nv{n, std::vector<C>(u(n * (m + 1)), C{})};
        rotate(v, m, z, keep, nv.col(0));
        std::memcpy(nv.col(keep), v.col(m), u(n) * sizeof(C));
        std::fill(H.begin(), H.end(), C{});
        for (std::int64_t c = 0; c < keep; ++c) {
            for (std::int64_t r = 0; r <= c; ++r) {
                at(r, c) = t[u(r + c * m)];
            }
            at(keep, c) = brow[u(c)];
        }
        v = std::move(nv);
        j0 = keep;
    }
    // Eigenvectors: V z x for the leading k (wanted first after the reordering).
    std::vector<std::int64_t> picked(u(k));
    std::iota(picked.begin(), picked.end(), 0);
    std::vector<C> lead(u(k));
    for (std::int64_t i = 0; i < k; ++i) {
        lead[u(i)] = t[u(i + i * m)];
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
        C lam = t[u(c + c * m)];
        wv[q] = o.shift_invert ? o.sigma + C(1) / lam : lam;
        std::fill(zx.begin(), zx.end(), C{});
        for (std::int64_t r = 0; r < m; ++r) {
            for (std::int64_t s = 0; s <= c; ++s) {
                zx[u(r)] += z[u(r + s * m)] * x[u(s + c * m)];
            }
        }
        std::fill(y.begin(), y.end(), C{});
        for (std::int64_t r = 0; r < m; ++r) {
            const C* src = v.col(r);
            for (std::int64_t i = 0; i < n; ++i) {
                y[u(i)] += zx[u(r)] * src[i];
            }
        }
        double s = norm(y.data(), n);
        for (std::int64_t i = 0; i < n; ++i) {
            y[u(i)] /= s;
        }
        normalize_sign(y.data(), n);
        for (std::int64_t i = 0; i < n; ++i) {
            vv[i * k + q] = y[u(i)];
        }
    }
    out.converged = converged;
    return out;
}

PartialResult partial_svd(const sparse::Operator& a, const PartialOptions& o,
                          const std::string& method, std::int64_t oversamples,
                          std::int64_t power_iterations) {
    std::int64_t rows = a.rows, cols = a.cols, k = o.k;
    check_k(k, std::min(rows, cols), "partial_svd");
    if (method != "lanczos" && method != "randomized") {
        throw ValueError("partial_svd: method must be \"lanczos\" or \"randomized\", got \"" +
                         method + "\"");
    }
    if (!a.adjoint) {
        throw TypeError("partial_svd: the operator needs its adjoint (rmatvec)");
    }
    bool complex = complex_dtype(a.dtype);
    PartialResult out;
    auto finish = [&]<class T>(std::vector<T>& uu, std::vector<double>& s, std::vector<T>& vv) {
        // uu: rows x k column-major, vv: cols x k column-major, s descending.
        for (std::int64_t q = 0; q < k; ++q) {
            T* uc = uu.data() + q * rows;
            T* vc = vv.data() + q * cols;
            // The sign rule on u; v follows.
            std::int64_t best = 0;
            double mbest = -1;
            for (std::int64_t i = 0; i < rows; ++i) {
                double m = std::abs(uc[i]);
                if (m > mbest * (1 + 1e-14)) {
                    mbest = m;
                    best = i;
                }
            }
            if (mbest > 0) {
                T phase = cj(uc[best] / T(mbest));
                for (std::int64_t i = 0; i < rows; ++i) {
                    uc[i] *= phase;
                }
                for (std::int64_t i = 0; i < cols; ++i) {
                    vc[i] *= phase;
                }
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
                ov[q * cols + i] = cj(vv[u(i + q * cols)]); // vh = v^H
            }
        }
    };
    if (method == "lanczos") {
        // The dilation [[0, a], [a^H, 0]] of size rows + cols.
        sparse::Operator dil;
        dil.rows = dil.cols = rows + cols;
        dil.dtype = complex ? DType::Complex128 : DType::Float64;
        dil.apply = [&a, rows, cols](const NDArray& x) {
            NDArray top = x.with_geometry(x.offset(), {rows}, {x.strides()[0]}).copy();
            NDArray bot =
                x.with_geometry(x.offset() + rows * x.strides()[0], {cols}, {x.strides()[0]})
                    .copy();
            NDArray y1 = a.apply(bot);
            NDArray y2 = a.adjoint(top);
            WarningFlags ignored;
            NDArray out = NDArray::allocate(x.dtype(), {rows + cols});
            NDArray o1 = out.with_geometry(out.offset(), {rows}, {out.strides()[0]});
            NDArray o2 = out.with_geometry(out.offset() + rows * out.strides()[0], {cols},
                                           {out.strides()[0]});
            cast_into(y1, o1, ignored);
            cast_into(y2, o2, ignored);
            return out;
        };
        dil.adjoint = dil.apply;
        PartialOptions eo = o;
        eo.which = "largest";
        if (o.v0.buffer()) {
            if (o.v0.ndim() != 1 || o.v0.size() != cols) {
                throw ValueError("partial_svd: v0 must have " + std::to_string(cols) + " values");
            }
            NDArray start = NDArray::allocate(eo.v0.dtype(), {rows + cols}, true);
            WarningFlags ignored;
            cast_into(o.v0,
                      start.with_geometry(start.offset() + rows * start.itemsize(), {cols},
                                          {start.itemsize()}),
                      ignored);
            eo.v0 = start;
        }
        PartialResult e = partial_eigh(dil, eo);
        // Columns of e.v are [u; v] / sqrt(2), ascending in w: take them in descending order.
        auto run = [&]<class T>() {
            std::vector<T> uu(u(rows * k)), vv(u(cols * k));
            std::vector<double> s(u(k));
            const T* ev = reinterpret_cast<const T*>(e.v.data());
            const double* ew = reinterpret_cast<const double*>(e.w.data());
            for (std::int64_t q = 0; q < k; ++q) {
                std::int64_t c = k - 1 - q;
                s[u(q)] = ew[c];
                double nu = 0, nv = 0;
                for (std::int64_t i = 0; i < rows; ++i) {
                    nu += std::norm(ev[i * k + c]);
                }
                for (std::int64_t i = 0; i < cols; ++i) {
                    nv += std::norm(ev[(rows + i) * k + c]);
                }
                nu = std::sqrt(nu);
                nv = std::sqrt(nv);
                for (std::int64_t i = 0; i < rows; ++i) {
                    uu[u(i + q * rows)] = nu > 0 ? ev[i * k + c] / T(nu) : T{};
                }
                for (std::int64_t i = 0; i < cols; ++i) {
                    vv[u(i + q * cols)] = nv > 0 ? ev[(rows + i) * k + c] / T(nv) : T{};
                }
            }
            // For a zero singular value the dilation's eigenvectors mix [u; 0] and [0; v], so the
            // halves need not be orthonormal: orthonormalize each set (Gram-Schmidt, twice), and
            // complete a half that vanishes with the coordinate direction least in the span.
            auto orthonormal = [&](std::vector<T>& x, std::int64_t len) {
                for (std::int64_t q = 0; q < k; ++q) {
                    T* xq = x.data() + q * len;
                    for (int pass = 0; pass < 2; ++pass) {
                        for (std::int64_t p = 0; p < q; ++p) {
                            const T* xp = x.data() + p * len;
                            T d{};
                            for (std::int64_t i = 0; i < len; ++i) {
                                d += cj(xp[i]) * xq[i];
                            }
                            for (std::int64_t i = 0; i < len; ++i) {
                                xq[i] -= d * xp[i];
                            }
                        }
                    }
                    double r = norm(xq, len);
                    if (r < 0.5) {
                        // Collapsed: the coordinate vector with the smallest projection onto
                        // the previous vectors, orthogonalized against them.
                        std::int64_t best = 0;
                        double least = 2;
                        for (std::int64_t i = 0; i < len; ++i) {
                            double w = 0;
                            for (std::int64_t p = 0; p < q; ++p) {
                                w += std::norm(x[u(i + p * len)]);
                            }
                            if (w < least) {
                                least = w;
                                best = i;
                            }
                        }
                        std::fill(xq, xq + len, T{});
                        xq[best] = T(1);
                        for (int pass = 0; pass < 2; ++pass) {
                            for (std::int64_t p = 0; p < q; ++p) {
                                const T* xp = x.data() + p * len;
                                T d = cj(xp[best]);
                                if (pass == 1) {
                                    d = T{};
                                    for (std::int64_t i = 0; i < len; ++i) {
                                        d += cj(xp[i]) * xq[i];
                                    }
                                }
                                for (std::int64_t i = 0; i < len; ++i) {
                                    xq[i] -= d * xp[i];
                                }
                            }
                        }
                        r = norm(xq, len);
                    }
                    for (std::int64_t i = 0; i < len; ++i) {
                        xq[i] /= T(r);
                    }
                }
            };
            orthonormal(uu, rows);
            orthonormal(vv, cols);
            finish.template operator()<T>(uu, s, vv);
        };
        if (complex) {
            run.template operator()<C>();
        } else {
            run.template operator()<double>();
        }
        out.converged = e.converged;
        return out;
    }
    // Randomized range finding with power iterations, re-orthonormalized by QR.
    std::int64_t l = std::min(std::min(rows, cols), k + std::max<std::int64_t>(0, oversamples));
    if (oversamples < 0 || power_iterations < 0) {
        throw ValueError("partial_svd: oversamples and power_iterations must not be negative");
    }
    auto run = [&]<class T>() {
        Apply<T> op(a, true);
        auto qr_in_place = [](std::int64_t m, std::int64_t c, std::vector<T>& y) {
            Int mm = static_cast<Int>(m), cc = static_cast<Int>(c);
            std::vector<T> tau(u(c));
            lapack::geqrf(mm, cc, y.data(), mm, tau.data());
            lapack::orgqr(mm, cc, cc, y.data(), mm, tau.data());
        };
        std::vector<double> z(u(kCx<T> ? 2 * cols * l : cols * l));
        random::fill_normal(o.draws, static_cast<std::int64_t>(z.size()), z.data());
        std::vector<T> omega(u(cols * l));
        for (std::int64_t i = 0; i < cols * l; ++i) {
            if constexpr (kCx<T>) {
                omega[u(i)] = T(z[u(2 * i)], z[u(2 * i + 1)]);
            } else {
                omega[u(i)] = z[u(i)];
            }
        }
        std::vector<T> y(u(rows * l)), w(u(cols * l));
        for (std::int64_t c = 0; c < l; ++c) {
            op.forward(omega.data() + c * cols, y.data() + c * rows);
        }
        qr_in_place(rows, l, y);
        for (std::int64_t it = 0; it < power_iterations; ++it) {
            for (std::int64_t c = 0; c < l; ++c) {
                op.adjoint(y.data() + c * rows, w.data() + c * cols);
            }
            qr_in_place(cols, l, w);
            for (std::int64_t c = 0; c < l; ++c) {
                op.forward(w.data() + c * cols, y.data() + c * rows);
            }
            qr_in_place(rows, l, y);
        }
        // B^H = a^H Q (cols x l); svd of B^H = W S Z^H gives a ~ Q Z S W^H.
        for (std::int64_t c = 0; c < l; ++c) {
            op.adjoint(y.data() + c * rows, w.data() + c * cols);
        }
        Int mm = static_cast<Int>(cols), cc = static_cast<Int>(l), info = 0, lwork = -1;
        std::vector<double> s(u(l));
        std::vector<T> uw(u(cols * l)), vz(u(l * l));
        char jobz = 'S';
        T q{};
        std::vector<Int> iwork(u(8 * l));
        if constexpr (kCx<T>) {
            std::vector<double> rwork(u(std::max<std::int64_t>(1, 5 * l * l + 7 * l)));
            zgesdd_(&jobz, &mm, &cc, w.data(), &mm, s.data(), uw.data(), &mm, vz.data(), &cc, &q,
                    &lwork, rwork.data(), iwork.data(), &info);
            lwork = std::max<Int>(1, static_cast<Int>(q.real()));
            std::vector<T> work(u(lwork));
            zgesdd_(&jobz, &mm, &cc, w.data(), &mm, s.data(), uw.data(), &mm, vz.data(), &cc,
                    work.data(), &lwork, rwork.data(), iwork.data(), &info);
        } else {
            dgesdd_(&jobz, &mm, &cc, w.data(), &mm, s.data(), uw.data(), &mm, vz.data(), &cc, &q,
                    &lwork, iwork.data(), &info);
            lwork = std::max<Int>(1, static_cast<Int>(q));
            std::vector<T> work(u(lwork));
            dgesdd_(&jobz, &mm, &cc, w.data(), &mm, s.data(), uw.data(), &mm, vz.data(), &cc,
                    work.data(), &lwork, iwork.data(), &info);
        }
        if (info != 0) {
            throw LinAlgError("partial_svd: the projected SVD did not converge");
        }
        // a's right singular vectors are uw (cols x l); left ones are Q (vz^H)^... : B = Z S W^H
        // with Z = vz^H, so u = Q Z.
        std::vector<T> uu(u(rows * k), T{}), vv(u(cols * k));
        for (std::int64_t q2 = 0; q2 < k; ++q2) {
            for (std::int64_t r = 0; r < l; ++r) {
                T zc = cj(vz[u(q2 + r * l)]); // (vz^H)[r, q2]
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
