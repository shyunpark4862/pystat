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
#include "linalg/common.hpp"
#include "linalg/lapack.hpp"
#include "linalg/linalg.hpp"

namespace pyst::linalg {

using namespace detail;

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

/** Matrix t of a C-contiguous stack of n x n matrices. */
template <class T>
const T* matrix_at(const NDArray& stack, std::int64_t t, std::int64_t n) {
    return reinterpret_cast<const T*>(stack.data()) + t * n * n;
}

/** Whether the upper (or lower) triangle of a column-major n x n matrix is finite. */
template <class T>
bool triangle_finite(const T* w, std::int64_t n, bool upper) {
    for (std::int64_t j = 0; j < n; ++j) {
        const T* col = w + j * n;
        bool ok = upper ? all_finite(col, j + 1) : all_finite(col + j, n - j);
        if (!ok) {
            return false;
        }
    }
    return true;
}

[[noreturn]] void fail_zero_pivot(const char* name, std::int64_t t, std::int64_t count,
                                  const char* factor, Int info, const char* fix) {
    fail(name, t, count,
         std::string("is singular (") + factor + "[" + std::to_string(info - 1) + ", " +
             std::to_string(info - 1) + "] is zero)",
         fix);
}

[[noreturn]] void fail_not_positive_definite(const char* name, std::int64_t t, std::int64_t count,
                                             Int info, const char* fix) {
    fail(name, t, count,
         "is not positive definite (the leading minor of order " + std::to_string(info) +
             " is not positive)",
         fix);
}

constexpr const char* kDependent = "check for linearly dependent rows or columns";

/** From this order on, positive definite solves factor the upper triangle of F = aᵀ in place
 * (faster than the transposed copy and the lower factor from about n = 1500, measured). */
constexpr std::int64_t kUpperCholeskyOrder = 1024;

/**
 * Solve with matrix t of the stack `a` (m x m, C order) on the column-major right-hand sides wb
 * (m x cols_all, the k columns of b, then the probes), in place.
 *
 * The C-order matrix read column-major is F = aᵀ, so every structure works on F as it lies:
 * - general: LU of F; a x = b is Fᵀ x = b, aᵀ x = b is F x = b and aᴴ x = b is
 *   F conj(x) = conj(b).
 * - symmetric, Hermitian, positive definite: the lower triangle of a is the upper triangle of F,
 *   which as a symmetric matrix is a (real or complex symmetric input) or conj(a) (Hermitian
 *   input); then a x = b is F conj(x) = conj(b), and so is aᴴ x = b for complex symmetric a.
 * - lower, upper: the named triangle of a is the other triangle of F, used in place without a
 *   copy; a x = b is Fᵀ x = b, aᵀ x = b is F x = b and aᴴ x = b is F conj(x) = conj(b).
 *
 * The part of a that is read must be finite: inf can give a finite but meaningless result (a
 * zero for an infinite pivot), so it is checked before the factorization, which costs a fraction
 * of a pass over the triangle.
 */
template <class T>
void solve_one(const NDArray& a, std::int64_t t, std::int64_t count, std::int64_t m, std::int64_t k,
               Int cols_all, Structure structure, bool transpose, bool unit, std::vector<T>& wa,
               std::vector<T>& wb, std::vector<Int>& ipiv, Conditioning& c) {
    const char* name = "solve";
    constexpr bool complex = is_complex_v<T>;
    const T* src = matrix_at<T>(a, t, m);
    std::int64_t size = m * cols_all;
    bool whole = structure == Structure::General;
    if (!(whole ? all_finite(src, m * m)
                : triangle_finite(src, m, structure != Structure::Upper))) {
        fail_not_finite(name, t, count);
    }
    auto finish = [&](bool, bool, double anorm, auto exact) {
        double bound = probe_bound(wb, m, k);
        judge<T>(c, anorm, bound, exact);
    };
    switch (structure) {
    case Structure::General: {
        load_transposed(a, t, m, wa);
        // The 1-norm of the operator solved with: the infinity norm (Fᵀ) or the 1-norm (F) of F.
        double anorm = static_cast<double>(transpose ? norm1(wa, m, false) : norm_inf(wa, m));
        Int info = lapack::getrf<T>(m, m, wa.data(), m, ipiv.data());
        if (info > 0) {
            if (!all_finite(src, m * m)) {
                fail_not_finite(name, t, count);
            }
            fail_zero_pivot(name, t, count, "U", info, kDependent);
        }
        bool flip = transpose && complex;
        if (flip) {
            conjugate(wb.data(), size);
        }
        lapack::getrs<T>(transpose ? 'N' : 'T', m, cols_all, wa.data(), m, ipiv.data(), wb.data(),
                         m);
        if (flip) {
            conjugate(wb.data(), size);
        }
        finish(false, true, anorm, [&] {
            return lapack::gecon<T>(transpose ? '1' : 'I', m, wa.data(), m,
                                    static_cast<Real<T>>(anorm));
        });
        return;
    }
    case Structure::PositiveDefinite:
        if (m < kUpperCholeskyOrder) {
            // Accelerate's lower Cholesky is faster below this order (by 2x at n = 16 and 20%
            // at n = 500, measured), more than the transposed copy costs.
            Real<T> anorm = upper_symmetric_norm(src, m);
            load(a, t, m, m, wa);
            Int info = lapack::potrf<T>('L', m, wa.data(), m);
            if (info > 0) {
                if (!triangle_finite(src, m, true)) {
                    fail_not_finite(name, t, count);
                }
                fail_not_positive_definite(name, t, count, info,
                                           "use structure=\"symmetric\" for indefinite matrices");
            }
            lapack::potrs<T>('L', m, cols_all, wa.data(), m, wb.data(), m);
            finish(true, false, static_cast<double>(anorm),
                   [&] { return lapack::pocon<T>('L', m, wa.data(), m, anorm); });
            return;
        }
        [[fallthrough]];
    case Structure::Symmetric:
    case Structure::Hermitian: {
        load_transposed(a, t, m, wa);
        bool pd = structure == Structure::PositiveDefinite;
        bool herm = complex && structure != Structure::Symmetric;
        Real<T> anorm = upper_symmetric_norm(wa.data(), m);
        Int info = pd ? lapack::potrf<T>('U', m, wa.data(), m)
                      : lapack::sytrf<T>(herm, 'U', m, wa.data(), m, ipiv.data());
        if (info > 0) {
            if (!triangle_finite(src, m, true)) {
                fail_not_finite(name, t, count);
            }
            if (pd) {
                fail_not_positive_definite(name, t, count, info,
                                           "use structure=\"symmetric\" for indefinite matrices");
            }
            fail_zero_pivot(name, t, count, "D", info, kDependent);
        }
        bool flip = complex && (herm || transpose);
        if (flip) {
            conjugate(wb.data(), size);
        }
        if (pd) {
            lapack::potrs<T>('U', m, cols_all, wa.data(), m, wb.data(), m);
        } else {
            lapack::sytrs<T>(herm, 'U', m, cols_all, wa.data(), m, ipiv.data(), wb.data(), m);
        }
        if (flip) {
            conjugate(wb.data(), size);
        }
        finish(true, false, static_cast<double>(anorm), [&] {
            return pd ? lapack::pocon<T>('U', m, wa.data(), m, anorm)
                      : lapack::sycon<T>(herm, 'U', m, wa.data(), m, ipiv.data(), anorm);
        });
        return;
    }
    case Structure::Lower:
    case Structure::Upper: {
        // The lower triangle of a is the upper triangle of F, and the reverse.
        bool upper_f = structure == Structure::Lower;
        char uplo = upper_f ? 'U' : 'L';
        char diag = unit ? 'U' : 'N';
        bool flip = transpose && complex;
        if (flip) {
            conjugate(wb.data(), size);
        }
        Int info =
            lapack::trtrs<T>(uplo, transpose ? 'N' : 'T', diag, m, cols_all, src, m, wb.data(), m);
        if (info > 0) {
            if (!triangle_finite(src, m, upper_f)) {
                fail_not_finite(name, t, count);
            }
            fail_zero_pivot(name, t, count, "a", info,
                            "a triangular matrix needs a nonzero diagonal");
        }
        if (flip) {
            conjugate(wb.data(), size);
        }
        // ||Fᵀ||₁ = ||F||_∞ for a x = b, ||F||₁ for the transposed systems.
        double anorm = static_cast<double>(triangle_norm(src, m, upper_f, unit, !transpose));
        finish(upper_f, false, anorm,
               [&] { return lapack::trcon<T>(transpose ? '1' : 'I', uplo, diag, m, src, m); });
        return;
    }
    }
}

/**
 * The inverse of matrix t of the stack `a` into dst (C order). As in solve_one, F = aᵀ is
 * factored as it lies: the general inverse solves F with the identity, and F⁻¹ = (a⁻¹)ᵀ read
 * back in C order is a⁻¹. The structured inverses of F (symmetric, Hermitian and positive
 * definite ones mirrored from their upper triangle, triangular ones from the other triangle) read
 * back in C order are a⁻¹ as well, so the result is copied without a transposition. The inverse
 * gives the exact 1-norm condition number in O(n²): ||a||₁ = ||F||_∞ and ||a⁻¹||₁ = ||F⁻¹||_∞.
 */
template <class T>
void inv_one(const NDArray& a, std::int64_t t, std::int64_t count, std::int64_t n,
             Structure structure, std::vector<T>& w, std::vector<Int>& ipiv, T* dst,
             Conditioning& c) {
    const char* name = "inv";
    constexpr bool complex = is_complex_v<T>;
    const T* src = matrix_at<T>(a, t, n);
    load_transposed(a, t, n, w);
    Real<T> anorm = 0;
    // The part of a that is read, for the check of non-finite input after a failure.
    bool whole = structure == Structure::General;
    bool upper_f = structure != Structure::Upper;
    auto failed = [&] {
        if (!(whole ? all_finite(src, n * n) : triangle_finite(src, n, upper_f))) {
            fail_not_finite(name, t, count);
        }
    };
    // inf can give a finite inverse (a zero for an infinite pivot): checked first.
    failed();
    T* result = w.data();
    switch (structure) {
    case Structure::General: {
        anorm = norm_inf(w, n);
        Int info = lapack::getrf<T>(n, n, w.data(), n, ipiv.data());
        if (info > 0) {
            failed();
            fail_zero_pivot(name, t, count, "U", info, kDependent);
        }
        std::fill(dst, dst + n * n, T(0));
        for (std::int64_t i = 0; i < n; ++i) {
            dst[i + i * n] = T(1);
        }
        lapack::getrs<T>('N', n, n, w.data(), n, ipiv.data(), dst, n);
        result = dst;
        break;
    }
    case Structure::Symmetric:
    case Structure::Hermitian: {
        bool herm = complex && structure == Structure::Hermitian;
        anorm = upper_symmetric_norm(w.data(), n);
        Int info = lapack::sytrf<T>(herm, 'U', n, w.data(), n, ipiv.data());
        if (info > 0) {
            failed();
            fail_zero_pivot(name, t, count, "D", info, kDependent);
        }
        lapack::sytri<T>(herm, 'U', n, w.data(), n, ipiv.data());
        mirror_upper(w.data(), n, herm);
        break;
    }
    case Structure::PositiveDefinite: {
        anorm = upper_symmetric_norm(w.data(), n);
        Int info = lapack::potrf<T>('U', n, w.data(), n);
        if (info > 0) {
            failed();
            fail_not_positive_definite(name, t, count, info,
                                       "use structure=\"symmetric\" for indefinite matrices");
        }
        lapack::potri<T>('U', n, w.data(), n);
        mirror_upper(w.data(), n, complex);
        break;
    }
    case Structure::Lower:
    case Structure::Upper: {
        zero_triangle(w.data(), n, upper_f);
        anorm = norm_inf(w, n);
        Int info = lapack::trtri<T>(upper_f ? 'U' : 'L', 'N', n, w.data(), n);
        if (info > 0) {
            failed();
            fail_zero_pivot(name, t, count, "a", info,
                            "a triangular matrix needs a nonzero diagonal");
        }
        break;
    }
    }
    Real<T> inverse_norm = norm_inf(result, n);
    if (!std::isfinite(static_cast<double>(inverse_norm))) {
        failed();
    }
    note<T>(c, Real<T>(1) / (anorm * inverse_norm));
    if (result != dst) {
        std::copy(result, result + n * n, dst);
    }
}

} // namespace

NDArray solve(const NDArray& a_in, const NDArray& b_in, Structure structure, bool transpose,
              bool unit_diagonal, Conditioning& conditioning) {
    const char* name = "solve";
    need_square(a_in, name, "a");
    if (unit_diagonal && structure != Structure::Lower && structure != Structure::Upper) {
        throw ValueError("solve: unit_diagonal=True needs structure=\"lower\" or \"upper\"; "
                         "pass one of these or omit unit_diagonal");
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
    visit_float(d, [&]<class T>() {
        // Accelerate's triangular solves take a much faster path from 8 right-hand sides on
        // (three times faster at n = 1000), so the probes are padded with zero columns to 8.
        Int cols_all = std::max<Int>(k + 2, 8);
        // The block size follows the larger side: Accelerate may thread a solve with many
        // right-hand sides, which must then not run inside a parallel batch.
        for_each_matrix(count, std::max(m, k), conditioning,
                        [&](std::int64_t lo, std::int64_t hi, Conditioning& c) {
                            std::vector<T> wa;
                            std::vector<T> wb;
                            std::vector<Int> ipiv(static_cast<std::size_t>(m));
                            for (std::int64_t t = lo; t < hi; ++t) {
                                load(b, t, m, k, wb);
                                append_probes(wb, m, k, cols_all);
                                solve_one<T>(a, t, count, m, k, cols_all, structure, transpose,
                                             unit_diagonal, wa, wb, ipiv, c);
                                store(wb, m, t, m, k, out);
                            }
                        });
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
    visit_float(d, [&]<class T>() {
        for_each_matrix(count, n, conditioning,
                        [&](std::int64_t lo, std::int64_t hi, Conditioning& c) {
                            std::vector<T> w;
                            std::vector<Int> ipiv(static_cast<std::size_t>(n));
                            for (std::int64_t t = lo; t < hi; ++t) {
                                inv_one<T>(a, t, count, n, structure, w, ipiv,
                                           reinterpret_cast<T*>(out.data()) + t * n * n, c);
                            }
                        });
    });
    return out;
}

namespace {

/** Run getrf on every matrix and pass (t, factor, ipiv) to `f`. With `transposed` (square
 * matrices whose result does not change under transposition, such as the determinant) the C-order
 * matrix is factored as it lies, which is its transpose. */
template <class T, class F>
void each_lu(const char* name, const NDArray& a, std::int64_t count, std::int64_t m, std::int64_t n,
             F&& f, bool transposed = false) {
    for_each_matrix(count, std::max(m, n), [&](std::int64_t lo, std::int64_t hi) {
        std::vector<T> w;
        std::vector<Int> ipiv(static_cast<std::size_t>(std::min(m, n)));
        for (std::int64_t t = lo; t < hi; ++t) {
            need_finite<T>(a, t, m * n, name, count);
            if (transposed) {
                load_transposed(a, t, n, w);
            } else {
                load(a, t, m, n, w);
            }
            Int info = m == 0 || n == 0 ? 0 : lapack::getrf<T>(m, n, w.data(), m, ipiv.data());
            f(t, w, ipiv, info);
        }
    });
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
    visit_float(d, [&]<class T>() {
        T* o = reinterpret_cast<T*>(out.data());
        each_lu<T>(
            name, a, count, n, n,
            [&](std::int64_t t, std::vector<T>& w, std::vector<Int>& ipiv, Int info) {
                if (info > 0) {
                    o[t] = T(0);
                    return;
                }
                // Mantissa and binary exponent, renormalized after every factor.
                std::complex<double> mant = permutation_sign(ipiv);
                long exponent = 0;
                for (std::int64_t i = 0; i < n; ++i) {
                    mant *= widen<std::complex<double>>(w[static_cast<std::size_t>(i + i * n)]);
                    double size = std::max(std::fabs(mant.real()), std::fabs(mant.imag()));
                    int e = size == 0 ? 0 : std::ilogb(size);
                    mant = {std::ldexp(mant.real(), -e), std::ldexp(mant.imag(), -e)};
                    exponent += e;
                }
                auto ex = static_cast<int>(std::clamp<long>(exponent, -20000, 20000));
                std::complex<double> v{std::ldexp(mant.real(), ex), std::ldexp(mant.imag(), ex)};
                if constexpr (is_complex_v<T>) {
                    o[t] = T(static_cast<Real<T>>(v.real()), static_cast<Real<T>>(v.imag()));
                } else {
                    o[t] = static_cast<T>(v.real());
                }
            },
            true);
    });
    return out;
}

void logdet(const NDArray& a_in, NDArray& sign, NDArray& log_abs_det) {
    const char* name = "logdet";
    need_square(a_in, name, "a");
    std::int64_t n = rows(a_in);
    DType d = compute_dtype(a_in.dtype(), name);
    DType real = real_dtype(d);
    Shape batch = batch_of(a_in, 2);
    NDArray a = contiguous(a_in, a_in.shape(), d);
    sign = NDArray::allocate(d, batch);
    log_abs_det = NDArray::allocate(real, batch);
    std::int64_t count = shape_size(batch, name);
    visit_float(d, [&]<class T>() {
        T* s = reinterpret_cast<T*>(sign.data());
        auto* l = reinterpret_cast<Real<T>*>(log_abs_det.data());
        each_lu<T>(
            name, a, count, n, n,
            [&](std::int64_t t, std::vector<T>& w, std::vector<Int>& ipiv, Int info) {
                if (info > 0) {
                    s[t] = T(0);
                    l[t] = -std::numeric_limits<Real<T>>::infinity();
                    return;
                }
                std::complex<double> phase = permutation_sign(ipiv);
                double sum = 0;
                for (std::int64_t i = 0; i < n; ++i) {
                    std::complex<double> u =
                        widen<std::complex<double>>(w[static_cast<std::size_t>(i + i * n)]);
                    double mag = std::abs(u);
                    sum += std::log(mag);
                    phase *= u / mag;
                }
                l[t] = static_cast<Real<T>>(sum);
                if constexpr (is_complex_v<T>) {
                    phase /= std::abs(phase);
                    s[t] =
                        T(static_cast<Real<T>>(phase.real()), static_cast<Real<T>>(phase.imag()));
                } else {
                    s[t] = static_cast<T>(phase.real() < 0 ? -1.0 : 1.0);
                }
            },
            true);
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
    visit_float(d, [&]<class T>() {
        auto* p = reinterpret_cast<std::int64_t*>(perm.data());
        each_lu<T>(name, a, count, m, n,
                   [&](std::int64_t t, std::vector<T>& w, std::vector<Int>& ipiv, Int) {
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
                               lo[i * k + j] = i > j ? w[static_cast<std::size_t>(i + j * m)]
                                                     : T(i == j ? 1 : 0);
                           }
                       }
                       for (std::int64_t i = 0; i < k; ++i) {
                           for (std::int64_t j = 0; j < n; ++j) {
                               up[i * n + j] =
                                   i <= j ? w[static_cast<std::size_t>(i + j * m)] : T(0);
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
        throw TypeError("lu_solve: 'permutation' must be an integer array; pass the "
                        "permutation that lu returned");
    }
    if (perm_in.ndim() < 1 || perm_in.shape().back() != m) {
        throw ValueError("lu_solve: 'permutation' must have " + std::to_string(m) +
                         " entries in its last axis; pass the permutation that lu returned");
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
    if (m == 0 || k == 0) {
        return finish_rhs(out, batch, m, vector);
    }
    visit_float(d, [&]<class T>() {
        for_each_matrix(count, std::max(m, k), [&](std::int64_t lo, std::int64_t hi) {
            // Zero columns pad the right-hand sides to 8, where Accelerate's triangular solves
            // take their faster path (as in solve).
            Int kp = std::max<Int>(k, 8);
            std::vector<T> wb;
            std::vector<T> wx(static_cast<std::size_t>(m * kp), T(0));
            std::vector<char> seen(static_cast<std::size_t>(m));
            for (std::int64_t t = lo; t < hi; ++t) {
                const std::int64_t* row = reinterpret_cast<const std::int64_t*>(p.data()) + t * m;
                std::fill(seen.begin(), seen.end(), 0);
                for (std::int64_t i = 0; i < m; ++i) {
                    if (row[i] < 0 || row[i] >= m || seen[static_cast<std::size_t>(row[i])] != 0) {
                        throw ValueError("lu_solve: 'permutation' is not a permutation of 0 .. " +
                                         std::to_string(m - 1) +
                                         "; pass the permutation that lu returned");
                    }
                    seen[static_cast<std::size_t>(row[i])] = 1;
                }
                // The packed C-order factor read column-major is F = (l + u - I)ᵀ: its strict
                // upper triangle is lᵀ (unit diagonal) and its lower triangle uᵀ, used in place.
                // a[perm] = l u, so a x = b is l u x = b[perm]; aᵀ x = b is uᵀ lᵀ y = b with
                // x[perm] = y, and aᴴ x = b the same on conjugates.
                const T* fp = matrix_at<T>(f, t, m);
                load(b, t, m, k, wb);
                wb.resize(static_cast<std::size_t>(m * kp), T(0));
                Int info = 0;
                if (!transpose) {
                    for (std::int64_t j = 0; j < k; ++j) {
                        for (std::int64_t i = 0; i < m; ++i) {
                            wx[static_cast<std::size_t>(i + j * m)] =
                                wb[static_cast<std::size_t>(row[i] + j * m)];
                        }
                    }
                    lapack::trtrs<T>('U', 'T', 'U', m, kp, fp, m, wx.data(), m);
                    info = lapack::trtrs<T>('L', 'T', 'N', m, kp, fp, m, wx.data(), m);
                } else {
                    conjugate(wb.data(), m * k);
                    info = lapack::trtrs<T>('L', 'N', 'N', m, kp, fp, m, wb.data(), m);
                    lapack::trtrs<T>('U', 'N', 'U', m, kp, fp, m, wb.data(), m);
                    conjugate(wb.data(), m * k);
                    for (std::int64_t j = 0; j < k; ++j) {
                        for (std::int64_t i = 0; i < m; ++i) {
                            wx[static_cast<std::size_t>(row[i] + j * m)] =
                                wb[static_cast<std::size_t>(i + j * m)];
                        }
                    }
                }
                if (info > 0) {
                    fail(name, t, count, "has a zero pivot in U",
                         "the factored matrix is singular");
                }
                store(wx, m, t, m, k, out);
            }
        });
    });
    return finish_rhs(out, batch, m, vector);
}

namespace {

/** The largest order factored by small_cholesky instead of LAPACK. */
constexpr std::int64_t kSmallCholesky = 8;

/**
 * The Cholesky factor of the real n x n matrix in the lower triangle of the C-order a, into the
 * C-order c (lower, or its transpose when `upper`), row by row with dot products in order of
 * the column index. Returns 0, or the order of the first leading minor that is not positive.
 */
template <class T>
std::int64_t small_cholesky(const T* a, std::int64_t n, T* c, bool upper) {
    T l[kSmallCholesky][kSmallCholesky] = {};
    for (std::int64_t i = 0; i < n; ++i) {
        for (std::int64_t j = 0; j < i; ++j) {
            T s = a[i * n + j];
            for (std::int64_t k = 0; k < j; ++k) {
                s -= l[i][k] * l[j][k];
            }
            l[i][j] = s / l[j][j];
        }
        T s = a[i * n + i];
        for (std::int64_t k = 0; k < i; ++k) {
            s -= l[i][k] * l[i][k];
        }
        if (!(s > T(0))) {
            return i + 1;
        }
        l[i][i] = std::sqrt(s);
    }
    for (std::int64_t i = 0; i < n; ++i) {
        for (std::int64_t j = 0; j < n; ++j) {
            c[i * n + j] = upper ? l[j][i] : l[i][j];
        }
    }
    return 0;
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
    visit_float(d, [&]<class T>() {
        if constexpr (!is_complex_v<T>) {
            if (n <= kSmallCholesky) {
                for_each_matrix(count, n, [&](std::int64_t lo, std::int64_t hi) {
                    for (std::int64_t t = lo; t < hi; ++t) {
                        const T* src = matrix_at<T>(a, t, n);
                        if (!triangle_finite(src, n, true)) {
                            fail_not_finite(name, t, count);
                        }
                        T* dst = reinterpret_cast<T*>(out.data()) + t * n * n;
                        std::int64_t info = small_cholesky(src, n, dst, upper);
                        if (info > 0) {
                            fail_not_positive_definite(
                                name, t, count, static_cast<Int>(info),
                                "use pivoting=True for positive semidefinite matrices");
                        }
                    }
                });
                return;
            }
        }
        for_each_matrix(count, n, [&](std::int64_t lo, std::int64_t hi) {
            std::vector<T> w;
            for (std::int64_t t = lo; t < hi; ++t) {
                // Read column-major, the C-order matrix holds the lower triangle of a in its
                // upper triangle, as conj(a): potrf('U') gives conj(a) = Uᴴ U, so a = Uᵀ conj(U)
                // and the lower factor Uᵀ is U read back in C order. No transposition is needed.
                if (!triangle_finite(matrix_at<T>(a, t, n), n, true)) {
                    fail_not_finite(name, t, count);
                }
                load_transposed(a, t, n, w);
                Int info = n == 0 ? 0 : lapack::potrf<T>('U', n, w.data(), n);
                if (info > 0) {
                    fail_not_positive_definite(
                        name, t, count, info,
                        "use pivoting=True for positive semidefinite matrices");
                }
                zero_triangle(w.data(), n, true);
                T* dst = reinterpret_cast<T*>(out.data()) + t * n * n;
                if (!upper) {
                    std::copy(w.begin(), w.end(), dst);
                    continue;
                }
                // The upper factor (Uᵀ)ᴴ = conj(U): U read column-major, conjugated.
                transpose_copy<T, true>(w.data(), n, n, n, dst, n);
            }
        });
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
    visit_float(d, [&]<class T>() {
        auto* p = reinterpret_cast<std::int64_t*>(perm.data());
        auto* r = reinterpret_cast<std::int64_t*>(rank.data());
        for_each_matrix(count, n, [&](std::int64_t lo, std::int64_t hi) {
            std::vector<T> w;
            std::vector<Int> piv(static_cast<std::size_t>(n));
            for (std::int64_t t = lo; t < hi; ++t) {
                if (!triangle_finite(matrix_at<T>(a, t, n), n, true)) {
                    fail_not_finite(name, t, count);
                }
                load(a, t, n, n, w);
                Int got = 0;
                Int info = n == 0 ? 0 : lapack::pstrf<T>('L', n, w.data(), n, piv.data(), got, -1);
                if (info < 0) {
                    fail(name, t, count, "could not be factored", "check the input for nan");
                }
                zero_triangle(w.data(), n, false);
                // Columns from the rank on are not part of the factor.
                std::fill(w.begin() + got * n, w.end(), T(0));
                T* dst = reinterpret_cast<T*>(c.data()) + t * n * n;
                if (upper) {
                    // The upper factor is the conjugate transpose of the lower one, which the
                    // column-major buffer read in C order already transposes.
                    std::copy(w.begin(), w.end(), dst);
                    conjugate(dst, n * n);
                } else {
                    store(w, n, t, n, n, c);
                }
                for (std::int64_t i = 0; i < n; ++i) {
                    p[t * n + i] = piv[static_cast<std::size_t>(i)] - 1;
                }
                r[t] = got;
            }
        });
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
    visit_float(d, [&]<class T>() {
        for_each_matrix(count, std::max(m, k), [&](std::int64_t lo, std::int64_t hi) {
            std::vector<T> wb;
            for (std::int64_t t = lo; t < hi; ++t) {
                // The C-order factor read column-major is F = cᵀ, used in place: for a lower c
                // (a = c cᴴ) F is upper and Fᴴ F = conj(a); for an upper c (a = cᴴ c) F is
                // lower and F Fᴴ = conj(a). So a x = b is solved as conj(a) conj(x) = conj(b).
                const T* fp = matrix_at<T>(c, t, m);
                for (std::int64_t i = 0; i < m; ++i) {
                    if (fp[i + i * m] == T(0)) {
                        fail(name, t, count, "has a zero on the diagonal of its factor",
                             "the factored matrix is singular");
                    }
                }
                load(b, t, m, k, wb);
                conjugate(wb.data(), m * k);
                lapack::potrs<T>(upper ? 'L' : 'U', m, k, fp, m, wb.data(), m);
                conjugate(wb.data(), m * k);
                store(wb, m, t, m, k, out);
            }
        });
    });
    return finish_rhs(out, batch, m, vector);
}

NDArray trace(const NDArray& a_in, std::int64_t k) {
    const char* name = "trace";
    need_matrix(a_in, name, "a");
    std::int64_t m = rows(a_in);
    std::int64_t n = cols(a_in);
    DType d = compute_dtype(a_in.dtype(), name);
    Shape batch = batch_of(a_in, 2);
    NDArray a = contiguous(a_in, a_in.shape(), d);
    NDArray out = NDArray::allocate(d, batch);
    std::int64_t count = shape_size(batch, name);
    visit_float(d, [&]<class T>() {
        const T* src = reinterpret_cast<const T*>(a.data());
        T* o = reinterpret_cast<T*>(out.data());
        for (std::int64_t t = 0; t < count; ++t) {
            // Summed in index order, in double precision for float32.
            std::complex<double> s = 0;
            for (std::int64_t i = std::max<std::int64_t>(0, -k); i < m && i + k < n; ++i) {
                s += widen<std::complex<double>>(src[t * m * n + i * n + i + k]);
            }
            if constexpr (is_complex_v<T>) {
                o[t] = T(static_cast<Real<T>>(s.real()), static_cast<Real<T>>(s.imag()));
            } else {
                o[t] = static_cast<T>(s.real());
            }
        }
    });
    return out;
}

} // namespace pyst::linalg
