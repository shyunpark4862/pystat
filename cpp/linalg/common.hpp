// SPDX-License-Identifier: MIT
/**
 * @file
 * Helpers shared by the linear-algebra kernels: argument checks, dtypes, column-major buffers,
 * norms and error messages (docs/design/linalg.md section 1). Internal to cpp/linalg.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <string>
#include <vector>

#include "array/cast.hpp"
#include "array/ndarray.hpp"
#include "base/error.hpp"
#include "linalg/lapack.hpp"
#include "linalg/linalg.hpp"

namespace pyst::linalg::detail {

using lapack::Int;
using lapack::kComplex;
using lapack::Real;

/** The computation dtype of a linear-algebra argument: bool and integers widen to float64. */
inline DType compute_dtype(DType d, const char* function) {
    switch (d) {
    case DType::Float32:
    case DType::Float64:
    case DType::Complex64:
    case DType::Complex128:
        return d;
    case DType::String:
        throw TypeError(std::string(function) + ": linear algebra is not defined for strings");
    default:
        return DType::Float64;
    }
}

inline DType joint_dtype(const NDArray& a, const NDArray& b, const char* function) {
    DType da = compute_dtype(a.dtype(), function);
    DType db = compute_dtype(b.dtype(), function);
    return promote(da, db).value();
}

inline void need_matrix(const NDArray& a, const char* function, const char* name) {
    if (a.ndim() < 2) {
        throw ValueError(std::string(function) + ": '" + name +
                         "' must have at least two dimensions (a matrix or a stack of matrices), "
                         "got " +
                         std::to_string(a.ndim()));
    }
}

inline std::int64_t rows(const NDArray& a) {
    return a.shape()[static_cast<std::size_t>(a.ndim() - 2)];
}

inline std::int64_t cols(const NDArray& a) {
    return a.shape()[static_cast<std::size_t>(a.ndim() - 1)];
}

inline void need_square(const NDArray& a, const char* function, const char* name) {
    need_matrix(a, function, name);
    if (rows(a) != cols(a)) {
        throw ValueError(std::string(function) + ": '" + name + "' must be square, got " +
                         std::to_string(rows(a)) + " x " + std::to_string(cols(a)));
    }
}

inline Shape batch_of(const NDArray& a, int core) {
    return Shape(a.shape().begin(), a.shape().end() - core);
}

inline Shape with_core(Shape batch, std::initializer_list<std::int64_t> core) {
    batch.insert(batch.end(), core);
    return batch;
}

/** A C-contiguous copy of `x` broadcast to `shape` in dtype `d` (no copy when already so). */
inline NDArray contiguous(const NDArray& x, const Shape& shape, DType d) {
    NDArray view = x.with_geometry(x.offset(), shape, broadcast_strides(x, shape));
    if (view.dtype() == d && view.c_contiguous() && view.shape() == x.shape()) {
        return view;
    }
    WarningFlags ignored;
    NDArray out = NDArray::allocate(d, shape);
    cast_into(view, out, ignored);
    return out;
}

/** Call f.template operator()<T>() for the element type of a floating dtype. */
template <class F>
void dispatch(DType d, F&& f) {
    switch (d) {
    case DType::Float32:
        f.template operator()<float>();
        break;
    case DType::Float64:
        f.template operator()<double>();
        break;
    case DType::Complex64:
        f.template operator()<std::complex<float>>();
        break;
    default:
        f.template operator()<std::complex<double>>();
        break;
    }
}

/** Matrix t of a C-contiguous stack of m x n matrices, copied to a column-major buffer. */
template <class T>
void load(const NDArray& stack, std::int64_t t, std::int64_t m, std::int64_t n, std::vector<T>& w) {
    const T* src = reinterpret_cast<const T*>(stack.data()) + t * m * n;
    w.resize(static_cast<std::size_t>(m * n));
    for (std::int64_t i = 0; i < m; ++i) {
        for (std::int64_t j = 0; j < n; ++j) {
            w[static_cast<std::size_t>(i + j * m)] = src[i * n + j];
        }
    }
}

/** Matrix t of a C-contiguous stack of n x n matrices, copied as it is: read column-major it is
 * the transpose. */
template <class T>
void load_transposed(const NDArray& stack, std::int64_t t, std::int64_t n, std::vector<T>& w) {
    const T* src = reinterpret_cast<const T*>(stack.data()) + t * n * n;
    w.assign(src, src + n * n);
}

/** A per-thread buffer of n zeros for row sums. */
template <class R>
std::vector<R>& row_sums(std::int64_t n) {
    thread_local std::vector<R> sums;
    sums.assign(static_cast<std::size_t>(std::max<std::int64_t>(n, 1)), R(0));
    return sums;
}

/** Infinity norm (largest row sum) of a column-major n x n matrix. */
template <class T>
Real<T> norm_inf(const T* w, std::int64_t n) {
    // Row sums accumulated column by column, reading memory in order.
    std::vector<Real<T>>& sums = row_sums<Real<T>>(n);
    for (std::int64_t j = 0; j < n; ++j) {
        const T* col = w + j * n;
        for (std::int64_t i = 0; i < n; ++i) {
            sums[static_cast<std::size_t>(i)] += std::abs(col[i]);
        }
    }
    return *std::max_element(sums.begin(), sums.end());
}

template <class T>
Real<T> norm_inf(const std::vector<T>& w, std::int64_t n) {
    return norm_inf(w.data(), n);
}

/** 1-norm of the triangular matrix (or of its transpose: the infinity norm) held in the named
 * triangle of a column-major n x n buffer. */
template <class T>
Real<T> triangle_norm(const std::vector<T>& w, std::int64_t n, char uplo, bool unit,
                      bool transpose) {
    std::vector<Real<T>> sums(static_cast<std::size_t>(n), 0);
    for (std::int64_t j = 0; j < n; ++j) {
        for (std::int64_t i = 0; i < n; ++i) {
            bool inside = uplo == 'L' ? i >= j : i <= j;
            if (!inside) {
                continue;
            }
            Real<T> v =
                i == j && unit ? Real<T>(1) : std::abs(w[static_cast<std::size_t>(i + j * n)]);
            sums[static_cast<std::size_t>(transpose ? i : j)] += v;
        }
    }
    Real<T> best = 0;
    for (Real<T> v : sums) {
        best = std::max(best, v);
    }
    return best;
}

/** The column-major m x n buffer w (leading dimension ld) into matrix t of a C-order stack. */
template <class T>
void store(const std::vector<T>& w, std::int64_t ld, std::int64_t t, std::int64_t m, std::int64_t n,
           const NDArray& stack) {
    T* dst = reinterpret_cast<T*>(stack.data()) + t * m * n;
    for (std::int64_t i = 0; i < m; ++i) {
        for (std::int64_t j = 0; j < n; ++j) {
            dst[i * n + j] = w[static_cast<std::size_t>(i + j * ld)];
        }
    }
}

/** v as a complex double, without implicit widening. */
template <class T>
std::complex<double> widen(T v) {
    if constexpr (kComplex<T>) {
        return {static_cast<double>(v.real()), static_cast<double>(v.imag())};
    } else {
        return {static_cast<double>(v), 0.0};
    }
}

template <class T>
T conj_of(T v) {
    if constexpr (kComplex<T>) {
        return std::conj(v);
    } else {
        return v;
    }
}

/** 1-norm of a column-major n x n matrix; `lower_only` mirrors the lower triangle
 * (`hermitian` with conjugation, which does not change the norm). */
template <class T>
Real<T> norm1(const std::vector<T>& w, std::int64_t n, bool lower_only) {
    Real<T> best = 0;
    for (std::int64_t j = 0; j < n; ++j) {
        Real<T> s = 0;
        for (std::int64_t i = 0; i < n; ++i) {
            std::int64_t r = lower_only ? std::max(i, j) : i;
            std::int64_t c = lower_only ? std::min(i, j) : j;
            s += std::abs(w[static_cast<std::size_t>(r + c * n)]);
        }
        best = std::max(best, s);
    }
    return best;
}

inline std::string position(std::int64_t t, std::int64_t count) {
    return count > 1 || t > 0 ? "matrix " + std::to_string(t) + " of the batch" : "the matrix";
}

[[noreturn]] inline void fail(const char* function, std::int64_t t, std::int64_t count,
                              const std::string& what, const std::string& fix) {
    throw LinAlgError(std::string(function) + ": " + position(t, count) + " " + what + "; " + fix);
}

template <class T>
void note(Conditioning& c, Real<T> rcond) {
    ++c.total;
    auto r = static_cast<double>(rcond);
    if (r < static_cast<double>(std::numeric_limits<Real<T>>::epsilon())) {
        ++c.nearly_singular;
    }
    c.smallest = std::min(c.smallest, r);
}

/** Mirror the lower triangle of a column-major n x n matrix to the upper one. */
template <class T>
void mirror_lower(std::vector<T>& w, std::int64_t n, bool hermitian) {
    for (std::int64_t j = 0; j < n; ++j) {
        for (std::int64_t i = 0; i < j; ++i) {
            T v = w[static_cast<std::size_t>(j + i * n)];
            w[static_cast<std::size_t>(i + j * n)] = hermitian ? conj_of(v) : v;
        }
        if (hermitian) {
            auto& d = w[static_cast<std::size_t>(j + j * n)];
            d = T(std::real(d));
        }
    }
}

/** Zero the strictly upper (or lower) triangle of a column-major n x n matrix. */
template <class T>
void zero_triangle(std::vector<T>& w, std::int64_t n, bool upper_part) {
    for (std::int64_t j = 0; j < n; ++j) {
        for (std::int64_t i = 0; i < n; ++i) {
            if (upper_part ? i < j : i > j) {
                w[static_cast<std::size_t>(i + j * n)] = T(0);
            }
        }
    }
}

inline bool hermitian_structure(Structure s) {
    return s == Structure::Hermitian;
}

inline char trans_flag(bool transpose, bool complex) {
    return !transpose ? 'N' : (complex ? 'C' : 'T');
}

/** Right-hand side b as a stack (..., M, K); `vector` when b has one dimension. */
inline NDArray as_rhs(const NDArray& b, std::int64_t m, const char* function, bool& vector) {
    if (b.ndim() == 0) {
        throw ValueError(std::string(function) + ": 'b' must have at least one dimension");
    }
    vector = b.ndim() == 1;
    NDArray r = vector ? b.reshaped({b.shape()[0], 1}) : b;
    if (rows(r) != m) {
        throw ValueError(std::string(function) + ": 'b' has " + std::to_string(rows(r)) +
                         " rows where 'a' has " + std::to_string(m));
    }
    return r;
}

inline NDArray finish_rhs(const NDArray& out, const Shape& batch, std::int64_t m, bool vector) {
    return vector ? out.reshaped(with_core(batch, {m})) : out;
}

/** Two probe columns appended to a right-hand side: all ones and Higham's alternating vector
 * (-1)^i (1 + i / (m - 1)). Solving with them costs no extra pass over the factor, and
 * ||A⁻¹ x||₁ / ||x||₁ is a lower bound of ||A⁻¹||₁. */
template <class T>
void append_probes(std::vector<T>& wb, std::int64_t m, std::int64_t k, std::int64_t total) {
    wb.resize(static_cast<std::size_t>(m * total));
    std::fill(wb.begin() + m * (k + 2), wb.end(), T(0));
    double step = 1.0 / static_cast<double>(std::max<std::int64_t>(1, m - 1));
    for (std::int64_t i = 0; i < m; ++i) {
        double alt = (i % 2 == 0 ? 1.0 : -1.0) * (1.0 + static_cast<double>(i) * step);
        wb[static_cast<std::size_t>(i + k * m)] = T(1);
        wb[static_cast<std::size_t>(i + (k + 1) * m)] = T(static_cast<Real<T>>(alt));
    }
}

/** ||x||₁ of the two probes: m for the ones, sum (1 + i / (m - 1)) = 3m/2 for the other. */
inline double probe_norm(std::int64_t m, bool alternating) {
    if (!alternating || m <= 1) {
        return static_cast<double>(m);
    }
    return 1.5 * static_cast<double>(m);
}

/** The lower bound of ||A⁻¹||₁ from the solved probe columns k and k + 1 (column-major, m
 * rows). */
template <class T>
double probe_bound(const std::vector<T>& wb, std::int64_t m, std::int64_t k) {
    double best = 0;
    for (std::int64_t c = k; c < k + 2; ++c) {
        double y = 0;
        for (std::int64_t i = 0; i < m; ++i) {
            y += static_cast<double>(std::abs(wb[static_cast<std::size_t>(i + c * m)]));
        }
        best = std::max(best, y / probe_norm(m, c > k));
    }
    return best;
}

/**
 * Record the conditioning of one solve (docs/design/linalg.md section 1): the probe bound gives
 * an upper bound of the reciprocal condition number; only when it lies within a factor 100 of
 * the machine epsilon does `exact` (the LAPACK estimator) decide.
 */
template <class T, class Exact>
void judge(Conditioning& c, double anorm, double bound, Exact exact) {
    double eps = static_cast<double>(std::numeric_limits<Real<T>>::epsilon());
    double upper = anorm * bound > 0 ? 1.0 / (anorm * bound) : 0.0;
    if (!(upper >= 100.0 * eps)) {
        note<T>(c, exact());
        return;
    }
    ++c.total;
    c.smallest = std::min(c.smallest, upper);
}

} // namespace pyst::linalg::detail
