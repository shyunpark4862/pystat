// SPDX-License-Identifier: MIT
/**
 * @file
 * Square systems, inverses, determinants and the LU and Cholesky factors (docs/design/linalg.md
 * sections 1 and 2).
 */

#include <cmath>
#include <complex>
#include <string>
#include <vector>

#include "array/cast.hpp"
#include "base/error.hpp"
#include "linalg/lapack.hpp"
#include "linalg/linalg.hpp"

namespace pyst::linalg {

namespace {

using lapack::Int;
using lapack::kComplex;
using lapack::Real;

/** The computation dtype of a linear-algebra argument: bool and integers widen to float64. */
DType compute_dtype(DType d, const char* function) {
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

DType joint_dtype(const NDArray& a, const NDArray& b, const char* function) {
    DType da = compute_dtype(a.dtype(), function);
    DType db = compute_dtype(b.dtype(), function);
    return promote(da, db).value();
}

void need_matrix(const NDArray& a, const char* function, const char* name) {
    if (a.ndim() < 2) {
        throw ValueError(std::string(function) + ": '" + name +
                         "' must have at least two dimensions (a matrix or a stack of matrices), "
                         "got " +
                         std::to_string(a.ndim()));
    }
}

std::int64_t rows(const NDArray& a) {
    return a.shape()[static_cast<std::size_t>(a.ndim() - 2)];
}

std::int64_t cols(const NDArray& a) {
    return a.shape()[static_cast<std::size_t>(a.ndim() - 1)];
}

void need_square(const NDArray& a, const char* function, const char* name) {
    need_matrix(a, function, name);
    if (rows(a) != cols(a)) {
        throw ValueError(std::string(function) + ": '" + name + "' must be square, got " +
                         std::to_string(rows(a)) + " x " + std::to_string(cols(a)));
    }
}

Shape batch_of(const NDArray& a, int core) {
    return Shape(a.shape().begin(), a.shape().end() - core);
}

Shape with_core(Shape batch, std::initializer_list<std::int64_t> core) {
    batch.insert(batch.end(), core);
    return batch;
}

/** A C-contiguous copy of `x` broadcast to `shape` in dtype `d` (no copy when already so). */
NDArray contiguous(const NDArray& x, const Shape& shape, DType d) {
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

std::string position(std::int64_t t, std::int64_t count) {
    return count > 1 || t > 0 ? "matrix " + std::to_string(t) + " of the batch" : "the matrix";
}

[[noreturn]] void fail(const char* function, std::int64_t t, std::int64_t count,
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

bool hermitian_structure(Structure s) {
    return s == Structure::Hermitian;
}

char trans_flag(bool transpose, bool complex) {
    return !transpose ? 'N' : (complex ? 'C' : 'T');
}

/** Right-hand side b as a stack (..., M, K); `vector` when b has one dimension. */
NDArray as_rhs(const NDArray& b, std::int64_t m, const char* function, bool& vector) {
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

NDArray finish_rhs(const NDArray& out, const Shape& batch, std::int64_t m, bool vector) {
    return vector ? out.reshaped(with_core(batch, {m})) : out;
}

} // namespace

Structure parse_structure(const std::string& name, const char* function) {
    if (name == "general") {
        return Structure::General;
    }
    if (name == "symmetric") {
        return Structure::Symmetric;
    }
    if (name == "hermitian") {
        return Structure::Hermitian;
    }
    if (name == "positive_definite") {
        return Structure::PositiveDefinite;
    }
    if (name == "lower") {
        return Structure::Lower;
    }
    if (name == "upper") {
        return Structure::Upper;
    }
    throw ValueError(std::string(function) + ": unknown structure '" + name +
                     "'; use \"general\", \"symmetric\", \"hermitian\", \"positive_definite\", "
                     "\"lower\" or \"upper\"");
}

namespace {

/** Two probe columns appended to a right-hand side: all ones and Higham's alternating vector
 * (-1)^i (1 + i / (m - 1)). Solving with them costs no extra pass over the factor, and
 * ||A⁻¹ x||₁ / ||x||₁ is a lower bound of ||A⁻¹||₁. */
template <class T>
void append_probes(std::vector<T>& wb, std::int64_t m, std::int64_t k, std::int64_t total) {
    wb.resize(static_cast<std::size_t>(m * total));
    std::fill(wb.begin() + m * (k + 2), wb.end(), T(0));
    for (std::int64_t i = 0; i < m; ++i) {
        double alt =
            (i % 2 == 0 ? 1.0 : -1.0) *
            (1.0 + static_cast<double>(i) / static_cast<double>(std::max<std::int64_t>(1, m - 1)));
        wb[static_cast<std::size_t>(i + k * m)] = T(1);
        wb[static_cast<std::size_t>(i + (k + 1) * m)] = T(static_cast<Real<T>>(alt));
    }
}

/** The lower bound of ||A⁻¹||₁ from the solved probe columns. */
template <class T>
double probe_bound(const std::vector<T>& wb, std::int64_t m, std::int64_t k) {
    double best = 0;
    for (std::int64_t c = k; c < k + 2; ++c) {
        double y = 0;
        double x = 0;
        for (std::int64_t i = 0; i < m; ++i) {
            y += static_cast<double>(std::abs(wb[static_cast<std::size_t>(i + c * m)]));
            x += c == k ? 1.0
                        : 1.0 + static_cast<double>(i) /
                                    static_cast<double>(std::max<std::int64_t>(1, m - 1));
        }
        best = std::max(best, y / x);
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

} // namespace

NDArray solve(const NDArray& a_in, const NDArray& b_in, Structure structure, bool transpose,
              bool unit_diagonal, Conditioning& conditioning) {
    const char* name = "solve";
    need_square(a_in, name, "a");
    if (unit_diagonal && structure != Structure::Lower && structure != Structure::Upper) {
        throw ValueError("solve: unit_diagonal=True needs structure=\"lower\" or \"upper\"");
    }
    std::int64_t m = rows(a_in);
    bool vector = false;
    NDArray b_mat = as_rhs(b_in, m, name, vector);
    std::int64_t k = cols(b_mat);
    DType d = joint_dtype(a_in, b_mat, name);
    Shape batch = broadcast_shapes(batch_of(a_in, 2), batch_of(b_mat, 2), name);
    NDArray a = contiguous(a_in, with_core(batch, {m, m}), d);
    NDArray b = contiguous(b_mat, with_core(batch, {m, k}), d);
    NDArray out = NDArray::allocate(d, with_core(batch, {m, k}));
    std::int64_t count = shape_size(batch, name);
    if (m == 0 || k == 0) {
        return finish_rhs(out, batch, m, vector);
    }
    dispatch(d, [&]<class T>() {
        std::vector<T> wa;
        std::vector<T> wb;
        std::vector<Int> ipiv(static_cast<std::size_t>(m));
        bool complex = kComplex<T>;
        // Accelerate's triangular solves take a much faster path from 8 right-hand sides on
        // (three times faster at n = 1000), so the probes are padded with zero columns to 8.
        Int cols_all = std::max<Int>(k + 2, 8);
        for (std::int64_t t = 0; t < count; ++t) {
            load(b, t, m, k, wb);
            append_probes(wb, m, k, cols_all);
            Int info = 0;
            switch (structure) {
            case Structure::General: {
                // The C-order matrix read column-major is F = aᵀ: factor it without a transpose.
                // a x = b is Fᵀ x = b; aᵀ x = b is F x = b; aᴴ x = b is F conj(x) = conj(b).
                // The 1-norm of the operator solved with is the infinity norm (a) or the 1-norm
                // (aᵀ) of F.
                load_transposed(a, t, m, wa);
                double anorm =
                    static_cast<double>(transpose ? norm1(wa, m, false) : norm_inf(wa, m));
                info = lapack::getrf<T>(m, m, wa.data(), m, ipiv.data());
                if (info > 0) {
                    fail(name, t, count,
                         "is singular (U[" + std::to_string(info - 1) + ", " +
                             std::to_string(info - 1) + "] is zero)",
                         "check for linearly dependent rows or columns");
                }
                bool flip = transpose && complex;
                if (flip) {
                    for (T& v : wb) {
                        v = conj_of(v);
                    }
                }
                lapack::getrs<T>(transpose ? 'N' : 'T', m, cols_all, wa.data(), m, ipiv.data(),
                                 wb.data(), m);
                if (flip) {
                    for (T& v : wb) {
                        v = conj_of(v);
                    }
                }
                judge<T>(conditioning, anorm, probe_bound(wb, m, k), [&] {
                    return lapack::gecon<T>(transpose ? '1' : 'I', m, wa.data(), m,
                                            static_cast<Real<T>>(anorm));
                });
                break;
            }
            case Structure::Symmetric:
            case Structure::Hermitian: {
                load(a, t, m, m, wa);
                bool herm = hermitian_structure(structure);
                Real<T> anorm = norm1(wa, m, true);
                info = lapack::sytrf<T>(herm, 'L', m, wa.data(), m, ipiv.data());
                if (info > 0) {
                    fail(name, t, count,
                         "is singular (D[" + std::to_string(info - 1) + ", " +
                             std::to_string(info - 1) + "] is zero)",
                         "check for linearly dependent rows or columns");
                }
                // A complex symmetric matrix solved with its conjugate transpose: conj(A) x = b.
                bool flip = transpose && complex && !herm;
                if (flip) {
                    for (T& v : wb) {
                        v = conj_of(v);
                    }
                }
                lapack::sytrs<T>(herm, 'L', m, cols_all, wa.data(), m, ipiv.data(), wb.data(), m);
                if (flip) {
                    for (T& v : wb) {
                        v = conj_of(v);
                    }
                }
                judge<T>(conditioning, static_cast<double>(anorm), probe_bound(wb, m, k), [&] {
                    return lapack::sycon<T>(herm, 'L', m, wa.data(), m, ipiv.data(), anorm);
                });
                break;
            }
            case Structure::PositiveDefinite: {
                load(a, t, m, m, wa);
                Real<T> anorm = norm1(wa, m, true);
                info = lapack::potrf<T>('L', m, wa.data(), m);
                if (info > 0) {
                    fail(name, t, count,
                         "is not positive definite (the leading minor of order " +
                             std::to_string(info) + " is not positive)",
                         "use structure=\"symmetric\" for indefinite matrices");
                }
                lapack::potrs<T>('L', m, cols_all, wa.data(), m, wb.data(), m);
                judge<T>(conditioning, static_cast<double>(anorm), probe_bound(wb, m, k),
                         [&] { return lapack::pocon<T>('L', m, wa.data(), m, anorm); });
                break;
            }
            case Structure::Lower:
            case Structure::Upper: {
                load(a, t, m, m, wa);
                char uplo = structure == Structure::Lower ? 'L' : 'U';
                char diag = unit_diagonal ? 'U' : 'N';
                info = lapack::trtrs<T>(uplo, trans_flag(transpose, complex), diag, m, cols_all,
                                        wa.data(), m, wb.data(), m);
                if (info > 0) {
                    fail(name, t, count,
                         "is singular (a[" + std::to_string(info - 1) + ", " +
                             std::to_string(info - 1) + "] is zero)",
                         "a triangular matrix needs a nonzero diagonal");
                }
                double anorm =
                    static_cast<double>(triangle_norm(wa, m, uplo, unit_diagonal, transpose));
                judge<T>(conditioning, anorm, probe_bound(wb, m, k), [&] {
                    return lapack::trcon<T>(transpose ? 'I' : '1', uplo, diag, m, wa.data(), m);
                });
                break;
            }
            }
            store(wb, m, t, m, k, out);
        }
    });
    return finish_rhs(out, batch, m, vector);
}

NDArray inv(const NDArray& a_in, Structure structure, Conditioning& conditioning) {
    const char* name = "inv";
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
        std::vector<T> w;
        std::vector<Int> ipiv(static_cast<std::size_t>(n));
        for (std::int64_t t = 0; t < count; ++t) {
            Int info = 0;
            Real<T> anorm = 0;
            if (structure == Structure::General) {
                // F = aᵀ is the C-order matrix read column-major; F⁻¹ = (a⁻¹)ᵀ read back in C
                // order is a⁻¹. The inverse comes from solving with the identity.
                load_transposed(a, t, n, w);
                anorm = norm_inf(w, n);
                info = lapack::getrf<T>(n, n, w.data(), n, ipiv.data());
                if (info > 0) {
                    fail(name, t, count,
                         "is singular (U[" + std::to_string(info - 1) + ", " +
                             std::to_string(info - 1) + "] is zero)",
                         "check for linearly dependent rows or columns");
                }
                T* dst = reinterpret_cast<T*>(out.data()) + t * n * n;
                std::fill(dst, dst + n * n, T(0));
                for (std::int64_t i = 0; i < n; ++i) {
                    dst[i + i * n] = T(1);
                }
                lapack::getrs<T>('N', n, n, w.data(), n, ipiv.data(), dst, n);
                // ‖a⁻¹‖₁ = ‖F⁻¹‖_∞, F⁻¹ being the column-major matrix in dst.
                note<T>(conditioning, Real<T>(1) / (anorm * norm_inf(dst, n)));
                continue;
            }
            load(a, t, n, n, w);
            switch (structure) {
            case Structure::General:
                break;
            case Structure::Symmetric:
            case Structure::Hermitian: {
                bool herm = hermitian_structure(structure);
                anorm = norm1(w, n, true);
                info = lapack::sytrf<T>(herm, 'L', n, w.data(), n, ipiv.data());
                if (info > 0) {
                    fail(name, t, count,
                         "is singular (D[" + std::to_string(info - 1) + ", " +
                             std::to_string(info - 1) + "] is zero)",
                         "check for linearly dependent rows or columns");
                }
                note<T>(conditioning,
                        lapack::sycon<T>(herm, 'L', n, w.data(), n, ipiv.data(), anorm));
                lapack::sytri<T>(herm, 'L', n, w.data(), n, ipiv.data());
                mirror_lower(w, n, herm && kComplex<T>);
                break;
            }
            case Structure::PositiveDefinite: {
                anorm = norm1(w, n, true);
                info = lapack::potrf<T>('L', n, w.data(), n);
                if (info > 0) {
                    fail(name, t, count,
                         "is not positive definite (the leading minor of order " +
                             std::to_string(info) + " is not positive)",
                         "use structure=\"symmetric\" for indefinite matrices");
                }
                lapack::potri<T>('L', n, w.data(), n);
                mirror_lower(w, n, kComplex<T>);
                break;
            }
            case Structure::Lower:
            case Structure::Upper: {
                char uplo = structure == Structure::Lower ? 'L' : 'U';
                zero_triangle(w, n, structure == Structure::Lower);
                anorm = norm1(w, n, false);
                info = lapack::trtri<T>(uplo, 'N', n, w.data(), n);
                if (info > 0) {
                    fail(name, t, count,
                         "is singular (a[" + std::to_string(info - 1) + ", " +
                             std::to_string(info - 1) + "] is zero)",
                         "a triangular matrix needs a nonzero diagonal");
                }
                break;
            }
            }
            // The inverse gives the exact 1-norm condition number in O(n²).
            note<T>(conditioning, Real<T>(1) / (anorm * norm1(w, n, false)));
            store(w, n, t, n, n, out);
        }
    });
    return out;
}

namespace {

/** Run getrf on every matrix and pass (t, factor, ipiv) to `f`. With `transposed` (square
 * matrices whose result does not change under transposition, such as the determinant) the C-order
 * matrix is factored as it lies, which is its transpose. */
template <class T, class F>
void each_lu(const NDArray& a, std::int64_t count, std::int64_t m, std::int64_t n, F&& f,
             bool transposed = false) {
    std::vector<T> w;
    std::vector<Int> ipiv(static_cast<std::size_t>(std::min(m, n)));
    for (std::int64_t t = 0; t < count; ++t) {
        if (transposed) {
            load_transposed(a, t, n, w);
        } else {
            load(a, t, m, n, w);
        }
        Int info = m == 0 || n == 0 ? 0 : lapack::getrf<T>(m, n, w.data(), m, ipiv.data());
        f(t, w, ipiv, info);
    }
}

/** (-1)^(number of row swaps). */
double permutation_sign(const std::vector<Int>& ipiv) {
    double s = 1.0;
    for (std::size_t i = 0; i < ipiv.size(); ++i) {
        if (ipiv[i] != static_cast<Int>(i) + 1) {
            s = -s;
        }
    }
    return s;
}

} // namespace

NDArray det(const NDArray& a_in) {
    const char* name = "det";
    need_square(a_in, name, "a");
    std::int64_t n = rows(a_in);
    DType d = compute_dtype(a_in.dtype(), name);
    Shape batch = batch_of(a_in, 2);
    NDArray a = contiguous(a_in, a_in.shape(), d);
    NDArray out = NDArray::allocate(d, batch);
    std::int64_t count = shape_size(batch, name);
    dispatch(d, [&]<class T>() {
        T* o = reinterpret_cast<T*>(out.data());
        each_lu<T>(a, count, n, n,
                   [&](std::int64_t t, std::vector<T>& w, std::vector<Int>& ipiv, Int info) {
                       if (info > 0) {
                           o[t] = T(0);
                           return;
                       }
                       // Mantissa and binary exponent, renormalized after every factor.
                       std::complex<double> mant = permutation_sign(ipiv);
                       long exponent = 0;
                       for (std::int64_t i = 0; i < n; ++i) {
                           mant *= widen(w[static_cast<std::size_t>(i + i * n)]);
                           double size = std::max(std::fabs(mant.real()), std::fabs(mant.imag()));
                           int e = size == 0 ? 0 : std::ilogb(size);
                           mant = {std::ldexp(mant.real(), -e), std::ldexp(mant.imag(), -e)};
                           exponent += e;
                       }
                       auto ex = static_cast<int>(std::clamp<long>(exponent, -20000, 20000));
                       std::complex<double> v{std::ldexp(mant.real(), ex),
                                              std::ldexp(mant.imag(), ex)};
                       if constexpr (kComplex<T>) {
                           o[t] = T(static_cast<Real<T>>(v.real()), static_cast<Real<T>>(v.imag()));
                       } else {
                           o[t] = static_cast<T>(v.real());
                       }
                   });
    });
    return out;
}

void logdet(const NDArray& a_in, NDArray& sign, NDArray& logabsdet) {
    const char* name = "logdet";
    need_square(a_in, name, "a");
    std::int64_t n = rows(a_in);
    DType d = compute_dtype(a_in.dtype(), name);
    DType real =
        d == DType::Complex64 ? DType::Float32 : (d == DType::Complex128 ? DType::Float64 : d);
    Shape batch = batch_of(a_in, 2);
    NDArray a = contiguous(a_in, a_in.shape(), d);
    sign = NDArray::allocate(d, batch);
    logabsdet = NDArray::allocate(real, batch);
    std::int64_t count = shape_size(batch, name);
    dispatch(d, [&]<class T>() {
        T* s = reinterpret_cast<T*>(sign.data());
        auto* l = reinterpret_cast<Real<T>*>(logabsdet.data());
        each_lu<T>(a, count, n, n,
                   [&](std::int64_t t, std::vector<T>& w, std::vector<Int>& ipiv, Int info) {
                       if (info > 0) {
                           s[t] = T(0);
                           l[t] = -std::numeric_limits<Real<T>>::infinity();
                           return;
                       }
                       std::complex<double> phase = permutation_sign(ipiv);
                       double sum = 0;
                       for (std::int64_t i = 0; i < n; ++i) {
                           std::complex<double> u = widen(w[static_cast<std::size_t>(i + i * n)]);
                           double mag = std::abs(u);
                           sum += std::log(mag);
                           phase *= u / mag;
                       }
                       l[t] = static_cast<Real<T>>(sum);
                       if constexpr (kComplex<T>) {
                           phase /= std::abs(phase);
                           s[t] = T(static_cast<Real<T>>(phase.real()),
                                    static_cast<Real<T>>(phase.imag()));
                       } else {
                           s[t] = static_cast<T>(phase.real() < 0 ? -1.0 : 1.0);
                       }
                   });
    });
}

void lu(const NDArray& a_in, bool packed, NDArray& l, NDArray& u, NDArray& perm) {
    const char* name = "lu";
    need_matrix(a_in, name, "a");
    std::int64_t m = rows(a_in);
    std::int64_t n = cols(a_in);
    std::int64_t k = std::min(m, n);
    DType d = compute_dtype(a_in.dtype(), name);
    Shape batch = batch_of(a_in, 2);
    NDArray a = contiguous(a_in, a_in.shape(), d);
    perm = NDArray::allocate(DType::Int64, with_core(batch, {m}));
    if (packed) {
        l = NDArray::allocate(d, a_in.shape());
    } else {
        l = NDArray::allocate(d, with_core(batch, {m, k}));
        u = NDArray::allocate(d, with_core(batch, {k, n}));
    }
    std::int64_t count = shape_size(batch, name);
    dispatch(d, [&]<class T>() {
        auto* p = reinterpret_cast<std::int64_t*>(perm.data());
        each_lu<T>(
            a, count, m, n, [&](std::int64_t t, std::vector<T>& w, std::vector<Int>& ipiv, Int) {
                std::int64_t* row = p + t * m;
                for (std::int64_t i = 0; i < m; ++i) {
                    row[i] = i;
                }
                for (std::int64_t i = 0; i < k; ++i) {
                    std::swap(row[i], row[ipiv[static_cast<std::size_t>(i)] - 1]);
                }
                if (packed) {
                    store(w, m, t, m, n, l);
                    return;
                }
                T* lo = reinterpret_cast<T*>(l.data()) + t * m * k;
                T* up = reinterpret_cast<T*>(u.data()) + t * k * n;
                for (std::int64_t i = 0; i < m; ++i) {
                    for (std::int64_t j = 0; j < k; ++j) {
                        lo[i * k + j] =
                            i > j ? w[static_cast<std::size_t>(i + j * m)] : T(i == j ? 1 : 0);
                    }
                }
                for (std::int64_t i = 0; i < k; ++i) {
                    for (std::int64_t j = 0; j < n; ++j) {
                        up[i * n + j] = i <= j ? w[static_cast<std::size_t>(i + j * m)] : T(0);
                    }
                }
            });
    });
}

NDArray lu_solve(const NDArray& lu_in, const NDArray& perm_in, const NDArray& b_in,
                 bool transpose) {
    const char* name = "lu_solve";
    need_square(lu_in, name, "lu");
    std::int64_t m = rows(lu_in);
    DType pd = perm_in.dtype();
    if (pd != DType::Int64 && pd != DType::Int32 && pd != DType::UInt8) {
        throw TypeError("lu_solve: 'perm' must be an integer array, as returned by lu");
    }
    if (perm_in.ndim() < 1 || perm_in.shape().back() != m) {
        throw ValueError("lu_solve: 'perm' must have " + std::to_string(m) +
                         " entries in its last axis");
    }
    bool vector = false;
    NDArray b_mat = as_rhs(b_in, m, name, vector);
    std::int64_t k = cols(b_mat);
    DType d = joint_dtype(lu_in, b_mat, name);
    Shape batch = broadcast_shapes(batch_of(lu_in, 2), batch_of(b_mat, 2), name);
    batch = broadcast_shapes(batch, batch_of(perm_in, 1), name);
    NDArray f = contiguous(lu_in, with_core(batch, {m, m}), d);
    NDArray b = contiguous(b_mat, with_core(batch, {m, k}), d);
    NDArray p = contiguous(perm_in, with_core(batch, {m}), DType::Int64);
    NDArray out = NDArray::allocate(d, with_core(batch, {m, k}));
    std::int64_t count = shape_size(batch, name);
    dispatch(d, [&]<class T>() {
        std::vector<T> wf;
        std::vector<T> wb;
        std::vector<T> wx(static_cast<std::size_t>(m * k));
        std::vector<char> seen(static_cast<std::size_t>(m));
        char trans = trans_flag(transpose, kComplex<T>);
        for (std::int64_t t = 0; t < count; ++t) {
            const std::int64_t* row = reinterpret_cast<const std::int64_t*>(p.data()) + t * m;
            std::fill(seen.begin(), seen.end(), 0);
            for (std::int64_t i = 0; i < m; ++i) {
                if (row[i] < 0 || row[i] >= m || seen[static_cast<std::size_t>(row[i])] != 0) {
                    throw ValueError("lu_solve: 'perm' is not a permutation of 0 .. " +
                                     std::to_string(m - 1));
                }
                seen[static_cast<std::size_t>(row[i])] = 1;
            }
            load(f, t, m, m, wf);
            load(b, t, m, k, wb);
            // a[perm] = L U, so a x = b is L U x = b[perm]; with the transpose,
            // Uᵀ Lᵀ y = b and x[perm] = y.
            if (!transpose) {
                for (std::int64_t i = 0; i < m; ++i) {
                    for (std::int64_t j = 0; j < k; ++j) {
                        wx[static_cast<std::size_t>(i + j * m)] =
                            wb[static_cast<std::size_t>(row[i] + j * m)];
                    }
                }
                lapack::trtrs<T>('L', 'N', 'U', m, k, wf.data(), m, wx.data(), m);
                Int info = lapack::trtrs<T>('U', 'N', 'N', m, k, wf.data(), m, wx.data(), m);
                if (info > 0) {
                    fail(name, t, count, "has a zero pivot in U",
                         "the factored matrix is singular");
                }
            } else {
                wx = wb;
                Int info = lapack::trtrs<T>('U', trans, 'N', m, k, wf.data(), m, wx.data(), m);
                if (info > 0) {
                    fail(name, t, count, "has a zero pivot in U",
                         "the factored matrix is singular");
                }
                lapack::trtrs<T>('L', trans, 'U', m, k, wf.data(), m, wx.data(), m);
                std::vector<T> y = wx;
                for (std::int64_t i = 0; i < m; ++i) {
                    for (std::int64_t j = 0; j < k; ++j) {
                        wx[static_cast<std::size_t>(row[i] + j * m)] =
                            y[static_cast<std::size_t>(i + j * m)];
                    }
                }
            }
            store(wx, m, t, m, k, out);
        }
    });
    return finish_rhs(out, batch, m, vector);
}

namespace {

/** Conjugate transpose of a column-major n x n matrix, in place. */
template <class T>
void conj_transpose(std::vector<T>& w, std::int64_t n) {
    for (std::int64_t j = 0; j < n; ++j) {
        for (std::int64_t i = 0; i <= j; ++i) {
            T x = w[static_cast<std::size_t>(i + j * n)];
            T y = w[static_cast<std::size_t>(j + i * n)];
            w[static_cast<std::size_t>(i + j * n)] = conj_of(y);
            w[static_cast<std::size_t>(j + i * n)] = conj_of(x);
        }
    }
}

} // namespace

NDArray cholesky(const NDArray& a_in, bool upper) {
    const char* name = "cholesky";
    need_square(a_in, name, "a");
    std::int64_t n = rows(a_in);
    DType d = compute_dtype(a_in.dtype(), name);
    Shape batch = batch_of(a_in, 2);
    NDArray a = contiguous(a_in, a_in.shape(), d);
    NDArray out = NDArray::allocate(d, a_in.shape());
    std::int64_t count = shape_size(batch, name);
    dispatch(d, [&]<class T>() {
        std::vector<T> w;
        for (std::int64_t t = 0; t < count; ++t) {
            // Read column-major, the C-order matrix holds the lower triangle of a in its upper
            // triangle, as conj(a): potrf('U') gives conj(a) = Uᴴ U, so a = Uᵀ conj(U) and the
            // lower factor Uᵀ is U read back in C order. No transposition is needed.
            load_transposed(a, t, n, w);
            Int info = n == 0 ? 0 : lapack::potrf<T>('U', n, w.data(), n);
            if (info > 0) {
                fail(name, t, count,
                     "is not positive definite (the leading minor of order " +
                         std::to_string(info) + " is not positive)",
                     "use pivoting=True for positive semidefinite matrices");
            }
            zero_triangle(w, n, false);
            T* dst = reinterpret_cast<T*>(out.data()) + t * n * n;
            if (!upper) {
                std::copy(w.begin(), w.end(), dst);
                continue;
            }
            // The upper factor Uᵀᴴ = conj(U), read in C order from the transposed buffer.
            for (std::int64_t i = 0; i < n; ++i) {
                for (std::int64_t j = 0; j < n; ++j) {
                    dst[i * n + j] = conj_of(w[static_cast<std::size_t>(i + j * n)]);
                }
            }
        }
    });
    return out;
}

void cholesky_pivoted(const NDArray& a_in, bool upper, NDArray& c, NDArray& perm, NDArray& rank) {
    const char* name = "cholesky";
    need_square(a_in, name, "a");
    std::int64_t n = rows(a_in);
    DType d = compute_dtype(a_in.dtype(), name);
    Shape batch = batch_of(a_in, 2);
    NDArray a = contiguous(a_in, a_in.shape(), d);
    c = NDArray::allocate(d, a_in.shape());
    perm = NDArray::allocate(DType::Int64, with_core(batch, {n}));
    rank = NDArray::allocate(DType::Int64, batch);
    std::int64_t count = shape_size(batch, name);
    dispatch(d, [&]<class T>() {
        std::vector<T> w;
        std::vector<Int> piv(static_cast<std::size_t>(n));
        auto* p = reinterpret_cast<std::int64_t*>(perm.data());
        auto* r = reinterpret_cast<std::int64_t*>(rank.data());
        for (std::int64_t t = 0; t < count; ++t) {
            load(a, t, n, n, w);
            Int got = 0;
            Int info = n == 0 ? 0 : lapack::pstrf<T>('L', n, w.data(), n, piv.data(), got, -1);
            if (info < 0) {
                fail(name, t, count, "could not be factored", "check the input for nan");
            }
            zero_triangle(w, n, true);
            // Columns from the rank on are not part of the factor.
            for (std::int64_t j = got; j < n; ++j) {
                for (std::int64_t i = 0; i < n; ++i) {
                    w[static_cast<std::size_t>(i + j * n)] = T(0);
                }
            }
            if (upper) {
                conj_transpose(w, n);
            }
            store(w, n, t, n, n, c);
            for (std::int64_t i = 0; i < n; ++i) {
                p[t * n + i] = piv[static_cast<std::size_t>(i)] - 1;
            }
            r[t] = got;
        }
    });
}

NDArray cholesky_solve(const NDArray& c_in, const NDArray& b_in, bool upper) {
    const char* name = "cholesky_solve";
    need_square(c_in, name, "c");
    std::int64_t m = rows(c_in);
    bool vector = false;
    NDArray b_mat = as_rhs(b_in, m, name, vector);
    std::int64_t k = cols(b_mat);
    DType d = joint_dtype(c_in, b_mat, name);
    Shape batch = broadcast_shapes(batch_of(c_in, 2), batch_of(b_mat, 2), name);
    NDArray c = contiguous(c_in, with_core(batch, {m, m}), d);
    NDArray b = contiguous(b_mat, with_core(batch, {m, k}), d);
    NDArray out = NDArray::allocate(d, with_core(batch, {m, k}));
    std::int64_t count = shape_size(batch, name);
    if (m == 0 || k == 0) {
        return finish_rhs(out, batch, m, vector);
    }
    dispatch(d, [&]<class T>() {
        std::vector<T> wc;
        std::vector<T> wb;
        for (std::int64_t t = 0; t < count; ++t) {
            load(c, t, m, m, wc);
            load(b, t, m, k, wb);
            for (std::int64_t i = 0; i < m; ++i) {
                if (wc[static_cast<std::size_t>(i + i * m)] == T(0)) {
                    fail(name, t, count, "has a zero on the diagonal of its factor",
                         "the factored matrix is singular");
                }
            }
            lapack::potrs<T>(upper ? 'U' : 'L', m, k, wc.data(), m, wb.data(), m);
            store(wb, m, t, m, k, out);
        }
    });
    return finish_rhs(out, batch, m, vector);
}

NDArray trace(const NDArray& a_in, std::int64_t offset) {
    const char* name = "trace";
    need_matrix(a_in, name, "a");
    std::int64_t m = rows(a_in);
    std::int64_t n = cols(a_in);
    DType d = compute_dtype(a_in.dtype(), name);
    Shape batch = batch_of(a_in, 2);
    NDArray a = contiguous(a_in, a_in.shape(), d);
    NDArray out = NDArray::allocate(d, batch);
    std::int64_t count = shape_size(batch, name);
    dispatch(d, [&]<class T>() {
        const T* src = reinterpret_cast<const T*>(a.data());
        T* o = reinterpret_cast<T*>(out.data());
        for (std::int64_t t = 0; t < count; ++t) {
            // Summed in index order, in double precision for float32.
            std::complex<double> s = 0;
            for (std::int64_t i = std::max<std::int64_t>(0, -offset); i < m && i + offset < n;
                 ++i) {
                s += widen(src[t * m * n + i * n + i + offset]);
            }
            if constexpr (kComplex<T>) {
                o[t] = T(static_cast<Real<T>>(s.real()), static_cast<Real<T>>(s.imag()));
            } else {
                o[t] = static_cast<T>(s.real());
            }
        }
    });
    return out;
}

} // namespace pyst::linalg
