// SPDX-License-Identifier: MIT
/**
 * @file
 * Updates of QR factorizations by Givens rotations: rank-one updates, inserted and deleted rows
 * and columns, for complete and thin factors (docs/design/linalg.md section 5).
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

/** A rotation G = [c s; -conj(s) c] with c real and G [a; b] = [rho; 0] (as LAPACK's lartg). */
template <class T>
struct Givens {
    Real<T> c = 1;
    T s = T(0);
};

/**
 * A factorization being updated: q (m x kq) column-major, so that rotations of its columns are
 * contiguous (BLAS rot) and appended columns go at the end, and r (kq x n) in C order, whose rows
 * rotate. Thin factors have kq < m (then kq = n); complete ones kq = m.
 */
template <class T>
struct Factor {
    std::int64_t m = 0;
    std::int64_t kq = 0;
    std::int64_t n = 0;
    std::vector<T> q;
    std::vector<T> r;

    T& Q(std::int64_t i, std::int64_t j) { return q[static_cast<std::size_t>(i + j * m)]; }
    T& R(std::int64_t i, std::int64_t j) { return r[static_cast<std::size_t>(i * n + j)]; }
};

/** x' = c x + s y, y' = c y - conj(s) x over n contiguous entries (BLAS drot, LAPACK zrot). */
template <class T>
void rot(std::int64_t n, T* x, T* y, Real<T> c, T s) {
    if (n <= 0) {
        return;
    }
    if constexpr (std::is_same_v<T, double>) {
        cblas_drot(n, x, 1, y, 1, c, s);
    } else if constexpr (std::is_same_v<T, float>) {
        cblas_srot(n, x, 1, y, 1, c, s);
    } else {
        lapack::Int len = n;
        lapack::Int one = 1;
        if constexpr (std::is_same_v<T, std::complex<double>>) {
            zrot_(&len, x, &one, y, &one, &c, &s);
        } else {
            crot_(&len, x, &one, y, &one, &c, &s);
        }
    }
}

template <class T>
Givens<T> rotation(T a, T b) {
    Givens<T> g;
    if (b == T(0)) {
        return g;
    }
    Real<T> nb = std::abs(b);
    if (a == T(0)) {
        g.c = 0;
        g.s = conj_of(b) / nb;
        return g;
    }
    Real<T> na = std::abs(a);
    Real<T> norm = std::hypot(na, nb);
    T alpha = a / na;
    g.c = na / norm;
    g.s = alpha * conj_of(b) / norm;
    return g;
}

/** Apply G to rows i and j of r (columns from `from` on). */
template <class T>
void rotate_rows(Factor<T>& f, std::int64_t i, std::int64_t j, const Givens<T>& g,
                 std::int64_t from = 0) {
    rot(f.n - from, f.r.data() + i * f.n + from, f.r.data() + j * f.n + from, g.c, g.s);
}

/** Q ← Q Gᴴ on columns i and j, so that Q R is unchanged: x' = c x + s̄ y, y' = c y - s x. */
template <class T>
void rotate_columns(Factor<T>& f, std::int64_t i, std::int64_t j, const Givens<T>& g) {
    rot(f.m, f.q.data() + i * f.m, f.q.data() + j * f.m, g.c, conj_of(g.s));
}

/** Zero r[j, col] against r[i, col] (i above j) and keep q r. */
template <class T>
void annihilate(Factor<T>& f, std::int64_t i, std::int64_t j, std::int64_t col) {
    Givens<T> g = rotation(f.R(i, col), f.R(j, col));
    rotate_rows(f, i, j, g);
    f.R(j, col) = T(0);
    rotate_columns(f, i, j, g);
}

/** y = alpha op(Q) x + beta y with BLAS gemv; op is Qᴴ when `adjoint`. */
template <class T>
void gemv(Factor<T>& f, bool adjoint, T alpha, const T* x, T beta, T* y) {
    auto op = adjoint ? (kComplex<T> ? CblasConjTrans : CblasTrans) : CblasNoTrans;
    if constexpr (std::is_same_v<T, double>) {
        cblas_dgemv(CblasColMajor, op, f.m, f.kq, alpha, f.q.data(), f.m, x, 1, beta, y, 1);
    } else if constexpr (std::is_same_v<T, float>) {
        cblas_sgemv(CblasColMajor, op, f.m, f.kq, alpha, f.q.data(), f.m, x, 1, beta, y, 1);
    } else if constexpr (std::is_same_v<T, std::complex<double>>) {
        cblas_zgemv(CblasColMajor, op, f.m, f.kq, &alpha, f.q.data(), f.m, x, 1, &beta, y, 1);
    } else {
        cblas_cgemv(CblasColMajor, op, f.m, f.kq, &alpha, f.q.data(), f.m, x, 1, &beta, y, 1);
    }
}

/** w = Qᴴ x (kq entries). */
template <class T>
std::vector<T> project(Factor<T>& f, const std::vector<T>& x) {
    std::vector<T> w(static_cast<std::size_t>(f.kq), T(0));
    if (f.kq > 0 && f.m > 0) {
        gemv(f, true, T(1), x.data(), T(0), w.data());
    }
    return w;
}

/** x ← x - Q w. */
template <class T>
void subtract(Factor<T>& f, std::vector<T>& x, const std::vector<T>& w) {
    if (f.kq > 0 && f.m > 0) {
        gemv(f, false, T(-1), w.data(), T(1), x.data());
    }
}

double norm2(const std::vector<double>& v) {
    double s = 0;
    for (double x : v) {
        s = std::hypot(s, x);
    }
    return s;
}

template <class T>
double norm2(const std::vector<T>& v) {
    double s = 0;
    for (const T& x : v) {
        s = std::hypot(s, static_cast<double>(std::abs(x)));
    }
    return s;
}

/**
 * Orthogonalize x against the columns of Q twice ("twice is enough"): w gets the coefficients,
 * x the residual.
 */
template <class T>
std::vector<T> orthogonalize(Factor<T>& f, std::vector<T>& x) {
    std::vector<T> w = project(f, x);
    subtract(f, x, w);
    std::vector<T> w2 = project(f, x);
    subtract(f, x, w2);
    for (std::size_t j = 0; j < w.size(); ++j) {
        w[j] += w2[j];
    }
    return w;
}

/** A unit vector orthogonal to the columns of Q, and to e_avoid when avoid >= 0. */
template <class T>
std::vector<T> complement(Factor<T>& f, std::int64_t avoid) {
    // Rows of Q of small norm give unit vectors far from the column space.
    std::vector<double> rownorm(static_cast<std::size_t>(f.m), 0);
    for (std::int64_t i = 0; i < f.m; ++i) {
        for (std::int64_t j = 0; j < f.kq; ++j) {
            rownorm[static_cast<std::size_t>(i)] += static_cast<double>(std::norm(f.Q(i, j)));
        }
    }
    std::vector<std::int64_t> order(static_cast<std::size_t>(f.m));
    for (std::int64_t i = 0; i < f.m; ++i) {
        order[static_cast<std::size_t>(i)] = i;
    }
    std::stable_sort(order.begin(), order.end(), [&](std::int64_t a, std::int64_t b) {
        return rownorm[static_cast<std::size_t>(a)] < rownorm[static_cast<std::size_t>(b)];
    });
    for (std::int64_t e : order) {
        if (e == avoid) {
            continue;
        }
        std::vector<T> x(static_cast<std::size_t>(f.m), T(0));
        x[static_cast<std::size_t>(e)] = T(1);
        orthogonalize(f, x);
        if (avoid >= 0) {
            x[static_cast<std::size_t>(avoid)] = T(0);
            orthogonalize(f, x);
            x[static_cast<std::size_t>(avoid)] = T(0);
        }
        double size = norm2(x);
        if (size > 0.5) {
            for (T& v : x) {
                v /= static_cast<Real<T>>(size);
            }
            return x;
        }
    }
    return std::vector<T>(static_cast<std::size_t>(f.m), T(0));
}

/** Append column `col` to Q and a zero row to R (thin factors grow by one). */
template <class T>
void append_column(Factor<T>& f, const std::vector<T>& col) {
    f.q.insert(f.q.end(), col.begin(), col.end());
    f.r.resize(static_cast<std::size_t>((f.kq + 1) * f.n), T(0));
    std::fill(f.r.begin() + f.kq * f.n, f.r.end(), T(0));
    ++f.kq;
}

/** Drop the last column of Q and the last row of R. */
template <class T>
void drop_last(Factor<T>& f) {
    --f.kq;
    f.q.resize(static_cast<std::size_t>(f.m * f.kq));
    f.r.resize(static_cast<std::size_t>(f.kq * f.n));
}

template <class T>
double tiny_relative(double size) {
    return 10.0 * static_cast<double>(std::numeric_limits<Real<T>>::epsilon()) * size;
}

/**
 * Extend a thin factor by the normalized residual of x (or a complement when x lies in the
 * column space) so that x = Q w exactly; returns w (kq entries, the last the residual norm).
 */
template <class T>
std::vector<T> extend_with(Factor<T>& f, std::vector<T> x) {
    double size = norm2(x);
    std::vector<T> w = orthogonalize(f, x);
    double beta = norm2(x);
    std::vector<T> col;
    T coefficient(0);
    if (beta > tiny_relative<T>(size)) {
        col = x;
        for (T& v : col) {
            v /= static_cast<Real<T>>(beta);
        }
        coefficient = T(static_cast<Real<T>>(beta));
    } else {
        col = complement(f, -1);
    }
    append_column(f, col);
    w.push_back(coefficient);
    return w;
}

/** A + u vᴴ. */
template <class T>
void update_one(Factor<T>& f, const std::vector<T>& u, const std::vector<T>& v) {
    bool thin = f.kq < f.m;
    std::vector<T> w = thin ? extend_with(f, u) : project(f, u);
    std::int64_t k = f.kq;
    // Rotations from the bottom bring w to a multiple of e_1 and make r upper Hessenberg.
    for (std::int64_t i = k - 1; i >= 1; --i) {
        Givens<T> g = rotation(w[static_cast<std::size_t>(i - 1)], w[static_cast<std::size_t>(i)]);
        T a = w[static_cast<std::size_t>(i - 1)];
        T b = w[static_cast<std::size_t>(i)];
        w[static_cast<std::size_t>(i - 1)] = g.c * a + g.s * b;
        w[static_cast<std::size_t>(i)] = T(0);
        rotate_rows(f, i - 1, i, g);
        rotate_columns(f, i - 1, i, g);
    }
    for (std::int64_t col = 0; col < f.n; ++col) {
        f.R(0, col) += w[0] * conj_of(v[static_cast<std::size_t>(col)]);
    }
    // Rotations from the top restore the triangle.
    for (std::int64_t i = 0; i + 1 < k && i < f.n; ++i) {
        annihilate(f, i, i + 1, i);
    }
    if (thin) {
        drop_last(f);
    }
}

/** Insert column x before column `at`. */
template <class T>
void insert_column(Factor<T>& f, const std::vector<T>& x, std::int64_t at) {
    bool grow = f.kq < f.m;
    std::vector<T> w = grow ? extend_with(f, x) : project(f, x);
    std::vector<T> r(static_cast<std::size_t>(f.kq * (f.n + 1)));
    for (std::int64_t i = 0; i < f.kq; ++i) {
        for (std::int64_t j = 0; j <= f.n; ++j) {
            T v = j < at ? f.R(i, j) : (j == at ? w[static_cast<std::size_t>(i)] : f.R(i, j - 1));
            r[static_cast<std::size_t>(i * (f.n + 1) + j)] = v;
        }
    }
    f.r.swap(r);
    ++f.n;
    for (std::int64_t i = f.kq - 1; i > at; --i) {
        annihilate(f, i - 1, i, at);
    }
}

/** Insert row x (n entries) before row `at`. */
template <class T>
void insert_row(Factor<T>& f, const std::vector<T>& x, std::int64_t at) {
    bool thin = f.kq < f.m;
    // [a; x] = [[q, 0], [0, 1]] [r; x]: Q gains a row and a column, R the row x.
    // A new row at `at` in every column, and a new last column e_at.
    std::vector<T> q(static_cast<std::size_t>((f.m + 1) * (f.kq + 1)), T(0));
    for (std::int64_t j = 0; j < f.kq; ++j) {
        const T* src = f.q.data() + j * f.m;
        T* dst = q.data() + j * (f.m + 1);
        std::copy(src, src + at, dst);
        std::copy(src + at, src + f.m, dst + at + 1);
    }
    q[static_cast<std::size_t>(at + f.kq * (f.m + 1))] = T(1);
    f.q.swap(q);
    ++f.m;
    f.r.resize(static_cast<std::size_t>((f.kq + 1) * f.n));
    std::copy(x.begin(), x.end(), f.r.begin() + f.kq * f.n);
    ++f.kq;
    std::int64_t last = f.kq - 1;
    for (std::int64_t j = 0; j < std::min(last, f.n); ++j) {
        annihilate(f, j, last, j);
    }
    if (thin) {
        drop_last(f);
    }
}

/** Delete column `at`. */
template <class T>
void delete_column(Factor<T>& f, std::int64_t at) {
    std::vector<T> r(static_cast<std::size_t>(f.kq * (f.n - 1)));
    for (std::int64_t i = 0; i < f.kq; ++i) {
        for (std::int64_t j = 0, d = 0; j < f.n; ++j) {
            if (j != at) {
                r[static_cast<std::size_t>(i * (f.n - 1) + d++)] = f.R(i, j);
            }
        }
    }
    f.r.swap(r);
    --f.n;
    for (std::int64_t c = at; c < f.n && c + 1 < f.kq; ++c) {
        annihilate(f, c, c + 1, c);
    }
    if (f.kq < f.m && f.kq > f.n) {
        drop_last(f);
    }
}

/** Delete row `at`. */
template <class T>
void delete_row(Factor<T>& f, std::int64_t at) {
    bool thin = f.kq < f.m;
    if (thin) {
        // Complete row `at` of Q to unit norm with a column orthogonal to Q.
        double rest = 0;
        for (std::int64_t j = 0; j < f.kq; ++j) {
            rest += static_cast<double>(std::norm(f.Q(at, j)));
        }
        double beta = std::sqrt(std::max(0.0, 1.0 - rest));
        std::vector<T> x(static_cast<std::size_t>(f.m), T(0));
        x[static_cast<std::size_t>(at)] = T(1);
        orthogonalize(f, x);
        double size = norm2(x);
        if (size > tiny_relative<T>(1.0) && beta > tiny_relative<T>(1.0)) {
            for (T& v : x) {
                v /= static_cast<Real<T>>(size);
            }
        } else {
            x = complement(f, at);
        }
        append_column(f, x);
    }
    // Rotations between each column and the last gather row `at` of Q into the last column,
    // which then equals ±e_at; r stays upper triangular in its other rows.
    std::int64_t last = f.kq - 1;
    for (std::int64_t j = last - 1; j >= 0; --j) {
        // Q ← Q Gᴴ acts on the row of Q as (x, y) → (c x + s̄ y, -s x + c y), which is
        // conj(G) [x; y]: the rotation of the conjugates zeros y.
        Givens<T> g = rotation(conj_of(f.Q(at, last)), conj_of(f.Q(at, j)));
        rotate_rows(f, last, j, g);
        rotate_columns(f, last, j, g);
        f.Q(at, j) = T(0);
    }
    // Remove row `at` and the last column of Q, and the last row of R.
    std::vector<T> q(static_cast<std::size_t>((f.m - 1) * last));
    for (std::int64_t j = 0; j < last; ++j) {
        const T* src = f.q.data() + j * f.m;
        T* dst = q.data() + j * (f.m - 1);
        std::copy(src, src + at, dst);
        std::copy(src + at + 1, src + f.m, dst + at);
    }
    f.q.swap(q);
    --f.m;
    f.kq = last;
    f.r.resize(static_cast<std::size_t>(last * f.n));
}

/** Validate q (..., m, kq) and r (..., kq, n) and the dtype and batch they share. */
void check_factors(const NDArray& q, const NDArray& r, const char* function) {
    need_matrix(q, function, "q");
    need_matrix(r, function, "r");
    std::int64_t m = rows(q);
    std::int64_t kq = cols(q);
    std::int64_t n = cols(r);
    if (rows(r) != kq || kq > m || (kq < m && kq != n)) {
        throw ValueError(std::string(function) +
                         ": q and r must be the factors of qr(a) (mode \"reduced\" or "
                         "\"complete\"): q is " +
                         std::to_string(m) + " x " + std::to_string(kq) + ", r " +
                         std::to_string(rows(r)) + " x " + std::to_string(n) +
                         "; pass the q and r that qr returned");
    }
}

/** Run `op` on each factorization of the batch and return the updated (q, r); `rows_out`,
 * `kq_out` and `n_out` are the extents of the changed factors (the shapes of an empty batch). */
template <class Op>
void run(const char* function, const NDArray& q_in, const NDArray& r_in, DType d,
         const Shape& batch, std::int64_t rows_out, std::int64_t kq_out, std::int64_t n_out,
         NDArray& q_out, NDArray& r_out, Op op) {
    std::int64_t m = rows(q_in);
    std::int64_t kq = cols(q_in);
    std::int64_t n = cols(r_in);
    NDArray q = contiguous(q_in, with_core(batch, {m, kq}), d);
    NDArray r = contiguous(r_in, with_core(batch, {kq, n}), d);
    std::int64_t count = shape_size(batch, function);
    dispatch(d, [&]<class T>() {
        std::vector<Factor<T>> done(static_cast<std::size_t>(count));
        for_each_matrix(count, std::max(m, n), [&](std::int64_t lo, std::int64_t hi) {
            for (std::int64_t t = lo; t < hi; ++t) {
                Factor<T>& f = done[static_cast<std::size_t>(t)];
                f.m = m;
                f.kq = kq;
                f.n = n;
                const T* qs = reinterpret_cast<const T*>(q.data()) + t * m * kq;
                const T* rs = reinterpret_cast<const T*>(r.data()) + t * kq * n;
                f.q.resize(static_cast<std::size_t>(m * kq));
                transpose_copy(qs, m, kq, kq, f.q.data(), m);
                f.r.assign(rs, rs + kq * n);
                op(f, t);
            }
        });
        if (count == 0) {
            q_out = NDArray::allocate(d, with_core(batch, {rows_out, kq_out}));
            r_out = NDArray::allocate(d, with_core(batch, {kq_out, n_out}));
            return;
        }
        const Factor<T>& f0 = done[0];
        q_out = NDArray::allocate(d, with_core(batch, {f0.m, f0.kq}));
        r_out = NDArray::allocate(d, with_core(batch, {f0.kq, f0.n}));
        for (std::int64_t t = 0; t < count; ++t) {
            const Factor<T>& f = done[static_cast<std::size_t>(t)];
            transpose_copy(f.q.data(), f.kq, f.m, f.m,
                           reinterpret_cast<T*>(q_out.data()) + t * f.m * f.kq, f.kq);
            std::copy(f.r.begin(), f.r.end(), reinterpret_cast<T*>(r_out.data()) + t * f.kq * f.n);
        }
    });
}

template <class T>
std::vector<T> slice(const NDArray& a, std::int64_t offset, std::int64_t length) {
    const T* p = reinterpret_cast<const T*>(a.data()) + offset;
    return std::vector<T>(p, p + length);
}

} // namespace

void qr_update(const NDArray& q_in, const NDArray& r_in, const NDArray& u_in, const NDArray& v_in,
               NDArray& q_out, NDArray& r_out) {
    const char* name = "qr_update";
    check_factors(q_in, r_in, name);
    std::int64_t m = rows(q_in);
    std::int64_t n = cols(r_in);
    if (u_in.ndim() < 1 || u_in.shape().back() != m || v_in.ndim() < 1 ||
        v_in.shape().back() != n) {
        throw ValueError("qr_update: 'u' must have " + std::to_string(m) + " and 'v' " +
                         std::to_string(n) +
                         " entries in their last axis; pass 'u' with one entry per row of q and "
                         "'v' with one per column of r");
    }
    DType d = promote(joint_dtype(q_in, r_in, name), joint_dtype(u_in, v_in, name)).value();
    Shape batch = broadcast_shapes(batch_of(q_in, 2), batch_of(r_in, 2), name);
    batch = broadcast_shapes(batch, batch_of(u_in, 1), name);
    batch = broadcast_shapes(batch, batch_of(v_in, 1), name);
    NDArray u = contiguous(u_in, with_core(batch, {m}), d);
    NDArray v = contiguous(v_in, with_core(batch, {n}), d);
    run(name, q_in, r_in, d, batch, m, cols(q_in), n, q_out, r_out,
        [&]<class T>(Factor<T>& f, std::int64_t t) {
            update_one(f, slice<T>(u, t * m, m), slice<T>(v, t * n, n));
        });
}

void qr_insert(const NDArray& q_in, const NDArray& r_in, const NDArray& x_in, std::int64_t k,
               int axis, NDArray& q_out, NDArray& r_out) {
    const char* name = "qr_insert";
    check_factors(q_in, r_in, name);
    std::int64_t m = rows(q_in);
    std::int64_t n = cols(r_in);
    if (axis != 0 && axis != 1) {
        throw ValueError("qr_insert: axis must be 0 (rows) or 1 (columns); pass axis=0 or "
                         "axis=1");
    }
    std::int64_t limit = axis == 0 ? m : n;
    if (k < 0 || k > limit) {
        throw ValueError("qr_insert: k must lie in 0 .. " + std::to_string(limit) +
                         "; pass a k in this range");
    }
    // x: one row (n,) or column (m,), or a stack (p, n) of rows / (m, p) of columns.
    std::int64_t length = axis == 0 ? n : m;
    bool single = x_in.ndim() == 1;
    NDArray x = x_in;
    if (single) {
        x = axis == 0 ? x_in.reshaped({1, length}) : x_in.reshaped({length, 1});
    }
    if (x.ndim() < 2 || (axis == 0 ? cols(x) : rows(x)) != length) {
        throw ValueError(
            std::string("qr_insert: 'x' must hold ") + (axis == 0 ? "rows of " : "columns of ") +
            std::to_string(length) + " entries; pass " +
            (axis == 0 ? "a row (n,) or rows (p, n)" : "a column (m,) or columns (m, p)") +
            " that match the factored matrix");
    }
    std::int64_t p = axis == 0 ? rows(x) : cols(x);
    DType d = promote(joint_dtype(q_in, r_in, name), compute_dtype(x.dtype(), name)).value();
    Shape batch = broadcast_shapes(batch_of(q_in, 2), batch_of(r_in, 2), name);
    batch = broadcast_shapes(batch, batch_of(x, 2), name);
    Shape xs = axis == 0 ? with_core(batch, {p, n}) : with_core(batch, {m, p});
    NDArray xc = contiguous(x, xs, d);
    bool complete = cols(q_in) == m;
    std::int64_t rows_out = axis == 0 ? m + p : m;
    std::int64_t n_out = axis == 0 ? n : n + p;
    run(name, q_in, r_in, d, batch, rows_out, complete ? rows_out : n_out, n_out, q_out, r_out,
        [&]<class T>(Factor<T>& f, std::int64_t t) {
            const T* base = reinterpret_cast<const T*>(xc.data()) + t * p * length;
            for (std::int64_t j = 0; j < p; ++j) {
                std::vector<T> v(static_cast<std::size_t>(length));
                for (std::int64_t i = 0; i < length; ++i) {
                    v[static_cast<std::size_t>(i)] = axis == 0 ? base[j * n + i] : base[i * p + j];
                }
                if (axis == 0) {
                    insert_row(f, v, k + j);
                } else {
                    insert_column(f, v, k + j);
                }
            }
        });
}

void qr_delete(const NDArray& q_in, const NDArray& r_in, std::int64_t k, std::int64_t count,
               int axis, NDArray& q_out, NDArray& r_out) {
    const char* name = "qr_delete";
    check_factors(q_in, r_in, name);
    std::int64_t m = rows(q_in);
    std::int64_t n = cols(r_in);
    if (axis != 0 && axis != 1) {
        throw ValueError("qr_delete: axis must be 0 (rows) or 1 (columns); pass axis=0 or "
                         "axis=1");
    }
    std::int64_t limit = axis == 0 ? m : n;
    if (count < 1 || k < 0 || k + count > limit) {
        throw ValueError("qr_delete: rows or columns k .. k + count - 1 must exist (0 .. " +
                         std::to_string(limit - 1) +
                         "); pass count >= 1 and k with k + count <= " + std::to_string(limit));
    }
    DType d = joint_dtype(q_in, r_in, name);
    Shape batch = broadcast_shapes(batch_of(q_in, 2), batch_of(r_in, 2), name);
    bool complete = cols(q_in) == m;
    std::int64_t rows_out = axis == 0 ? m - count : m;
    std::int64_t n_out = axis == 0 ? n : n - count;
    run(name, q_in, r_in, d, batch, rows_out, complete ? rows_out : n_out, n_out, q_out, r_out,
        [&]<class T>(Factor<T>& f, std::int64_t) {
            for (std::int64_t j = 0; j < count; ++j) {
                if (axis == 0) {
                    delete_row(f, k);
                } else {
                    delete_column(f, k);
                }
            }
        });
}

} // namespace pyst::linalg
