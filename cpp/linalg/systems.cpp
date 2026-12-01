// SPDX-License-Identifier: MIT
/**
 * @file
 * Square systems, inverses, determinants and the LU and Cholesky factors (docs/design/linalg.md
 * sections 1 and 2).
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include <arm_neon.h>

#include "array/cast.hpp"
#include "base/error.hpp"
#include "linalg/blas.hpp"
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

/** Rows of a triangular solve handled together, so that each load of x serves four rows. */
constexpr std::int64_t kTriangleRows = 4;

/** Sum of the two lanes. */
inline double lanes(float64x2_t v) {
    return vgetq_lane_f64(v, 0) + vgetq_lane_f64(v, 1);
}

/**
 * Forward (lower) or backward (upper) substitution for a x = b with the triangle of a (n x n, C
 * order) on three columns of x (column-major, n rows, in place), by dot products along the rows,
 * four rows at a time; sums[j] collects the column sums of the magnitudes of the triangle.
 */
inline void dot_solve(const double* a, std::int64_t n, bool lower, bool unit, double* x,
                      double* sums, Int& zero) {
    double* x1 = x + n;
    double* x2 = x + 2 * n;
    for (std::int64_t done = 0; done < n; done += kTriangleRows) {
        std::int64_t rows = std::min(kTriangleRows, n - done);
        // The block's rows [i0, i0 + rows) and the columns [lo, hi) all of them share.
        std::int64_t i0 = lower ? done : n - done - rows;
        std::int64_t lo = lower ? 0 : i0 + rows;
        std::int64_t hi = lower ? i0 : n;
        double v[kTriangleRows][3] = {};
        if (rows == kTriangleRows) {
            float64x2_t acc[kTriangleRows][3];
            for (auto& q : acc) {
                for (auto& c : q) {
                    c = vdupq_n_f64(0.0);
                }
            }
            const double* r[kTriangleRows];
            for (std::int64_t q = 0; q < kTriangleRows; ++q) {
                r[q] = a + (i0 + q) * n;
            }
            std::int64_t j = lo;
            for (; j + 2 <= hi; j += 2) {
                float64x2_t c0 = vld1q_f64(x + j);
                float64x2_t c1 = vld1q_f64(x1 + j);
                float64x2_t c2 = vld1q_f64(x2 + j);
                float64x2_t s = vld1q_f64(sums + j);
                for (std::int64_t q = 0; q < kTriangleRows; ++q) {
                    float64x2_t rv = vld1q_f64(r[q] + j);
                    acc[q][0] = vfmaq_f64(acc[q][0], rv, c0);
                    acc[q][1] = vfmaq_f64(acc[q][1], rv, c1);
                    acc[q][2] = vfmaq_f64(acc[q][2], rv, c2);
                    s = vaddq_f64(s, vabsq_f64(rv));
                }
                vst1q_f64(sums + j, s);
            }
            for (std::int64_t q = 0; q < kTriangleRows; ++q) {
                for (int c = 0; c < 3; ++c) {
                    v[q][c] = lanes(acc[q][c]);
                }
            }
            for (; j < hi; ++j) {
                for (std::int64_t q = 0; q < kTriangleRows; ++q) {
                    double rj = r[q][j];
                    v[q][0] += rj * x[j];
                    v[q][1] += rj * x1[j];
                    v[q][2] += rj * x2[j];
                    sums[j] += std::abs(rj);
                }
            }
        } else {
            for (std::int64_t q = 0; q < rows; ++q) {
                const double* r = a + (i0 + q) * n;
                for (std::int64_t j = lo; j < hi; ++j) {
                    v[q][0] += r[j] * x[j];
                    v[q][1] += r[j] * x1[j];
                    v[q][2] += r[j] * x2[j];
                    sums[j] += std::abs(r[j]);
                }
            }
        }
        // The triangle inside the block, in the order of the substitution.
        for (std::int64_t step = 0; step < rows; ++step) {
            std::int64_t q = lower ? step : rows - 1 - step;
            std::int64_t i = i0 + q;
            const double* r = a + i * n;
            std::int64_t plo = lower ? i0 : i + 1;
            std::int64_t phi = lower ? i : i0 + rows;
            double y0 = x[i] - v[q][0];
            double y1 = x1[i] - v[q][1];
            double y2 = x2[i] - v[q][2];
            for (std::int64_t p = plo; p < phi; ++p) {
                y0 -= r[p] * x[p];
                y1 -= r[p] * x1[p];
                y2 -= r[p] * x2[p];
                sums[p] += std::abs(r[p]);
            }
            if (unit) {
                sums[i] += 1.0;
            } else {
                double d = r[i];
                sums[i] += std::abs(d);
                if (d == 0.0 && zero == 0) {
                    zero = static_cast<Int>(i + 1);
                }
                y0 /= d;
                y1 /= d;
                y2 /= d;
            }
            x[i] = y0;
            x1[i] = y1;
            x2[i] = y2;
        }
    }
}

/**
 * Substitution for aᵀ x = b with the triangle of a (n x n, C order) on three columns of x
 * (column-major, n rows, in place): row j of a is column j of aᵀ, so once x[j] is final it
 * updates the entries it reaches, four rows at a time (backward for a lower triangle, forward for
 * an upper one). Returns the largest row sum of the magnitudes of the triangle.
 */
inline double axpy_solve(const double* a, std::int64_t n, bool lower, bool unit, double* x,
                         Int& zero, bool& finite) {
    double* x1 = x + n;
    double* x2 = x + 2 * n;
    double best = 0;
    for (std::int64_t done = 0; done < n; done += kTriangleRows) {
        std::int64_t rows = std::min(kTriangleRows, n - done);
        std::int64_t j0 = lower ? n - done - rows : done;
        // The rows of the block first: each final x[j] updates the block's later rows.
        double row[kTriangleRows] = {};
        for (std::int64_t step = 0; step < rows; ++step) {
            std::int64_t q = lower ? rows - 1 - step : step;
            std::int64_t j = j0 + q;
            const double* r = a + j * n;
            if (unit) {
                row[q] += 1.0;
            } else {
                double d = r[j];
                row[q] += std::abs(d);
                if (d == 0.0 && zero == 0) {
                    zero = static_cast<Int>(j + 1);
                }
                x[j] /= d;
                x1[j] /= d;
                x2[j] /= d;
            }
            std::int64_t plo = lower ? j0 : j + 1;
            std::int64_t phi = lower ? j : j0 + rows;
            for (std::int64_t p = plo; p < phi; ++p) {
                x[p] -= r[p] * x[j];
                x1[p] -= r[p] * x1[j];
                x2[p] -= r[p] * x2[j];
                row[q] += std::abs(r[p]);
            }
        }
        // The entries outside the block: [0, j0) for a lower triangle, [j0 + rows, n) otherwise.
        std::int64_t lo = lower ? 0 : j0 + rows;
        std::int64_t hi = lower ? j0 : n;
        if (rows == kTriangleRows) {
            const double* r[kTriangleRows];
            float64x2_t y[kTriangleRows][3];
            float64x2_t s[kTriangleRows];
            for (std::int64_t q = 0; q < kTriangleRows; ++q) {
                std::int64_t j = j0 + q;
                r[q] = a + j * n;
                y[q][0] = vdupq_n_f64(x[j]);
                y[q][1] = vdupq_n_f64(x1[j]);
                y[q][2] = vdupq_n_f64(x2[j]);
                s[q] = vdupq_n_f64(0.0);
            }
            std::int64_t i = lo;
            for (; i + 2 <= hi; i += 2) {
                float64x2_t c0 = vld1q_f64(x + i);
                float64x2_t c1 = vld1q_f64(x1 + i);
                float64x2_t c2 = vld1q_f64(x2 + i);
                for (std::int64_t q = 0; q < kTriangleRows; ++q) {
                    float64x2_t rv = vld1q_f64(r[q] + i);
                    c0 = vfmsq_f64(c0, rv, y[q][0]);
                    c1 = vfmsq_f64(c1, rv, y[q][1]);
                    c2 = vfmsq_f64(c2, rv, y[q][2]);
                    s[q] = vaddq_f64(s[q], vabsq_f64(rv));
                }
                vst1q_f64(x + i, c0);
                vst1q_f64(x1 + i, c1);
                vst1q_f64(x2 + i, c2);
            }
            for (std::int64_t q = 0; q < kTriangleRows; ++q) {
                row[q] += lanes(s[q]);
            }
            for (; i < hi; ++i) {
                for (std::int64_t q = 0; q < kTriangleRows; ++q) {
                    std::int64_t j = j0 + q;
                    x[i] -= r[q][i] * x[j];
                    x1[i] -= r[q][i] * x1[j];
                    x2[i] -= r[q][i] * x2[j];
                    row[q] += std::abs(r[q][i]);
                }
            }
        } else {
            for (std::int64_t q = 0; q < rows; ++q) {
                std::int64_t j = j0 + q;
                const double* r = a + j * n;
                for (std::int64_t i = lo; i < hi; ++i) {
                    x[i] -= r[i] * x[j];
                    x1[i] -= r[i] * x1[j];
                    x2[i] -= r[i] * x2[j];
                    row[q] += std::abs(r[i]);
                }
            }
        }
        for (std::int64_t q = 0; q < rows; ++q) {
            finite = finite && std::isfinite(row[q]);
            best = std::max(best, row[q]);
        }
    }
    return best;
}

/**
 * A triangular solve of one right-hand side and the two probes (the first three columns of x,
 * column-major with n rows, in place) with the named triangle of a (n x n, C order), which is
 * read once: Accelerate's trtrs reads it once too, but the separate passes for the norm and the
 * finiteness check cost as much again. The same pass gives the 1-norm of the operator (column
 * sums of the triangle for a, row sums for aᵀ; the diagonal counts 1 when `unit`) and the
 * finiteness of the part read: `anorm` is nan when an entry read is not finite. Returns the
 * 1-based index of the first zero diagonal entry, or 0.
 */
inline Int triangular_three(const double* a, std::int64_t n, bool lower, bool transpose, bool unit,
                            double* x, double& anorm) {
    Int zero = 0;
    bool finite = true;
    double best = 0;
    if (!transpose) {
        auto sums = row_sums<double>(n);
        std::fill_n(sums.data(), n, 0.0);
        dot_solve(a, n, lower, unit, x, sums.data(), zero);
        for (std::int64_t j = 0; j < n; ++j) {
            double v = sums[static_cast<std::size_t>(j)];
            finite = finite && std::isfinite(v);
            best = std::max(best, v);
        }
    } else {
        best = axpy_solve(a, n, lower, unit, x, zero, finite);
    }
    if (unit) {
        // The diagonal is not read by the solve but belongs to the checked triangle.
        for (std::int64_t i = 0; i < n && finite; ++i) {
            finite = std::isfinite(a[i * n + i]);
        }
    }
    anorm = finite ? best : std::numeric_limits<double>::quiet_NaN();
    return zero;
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

/**
 * The largest column sum (`columns`) or row sum of the magnitudes of a column-major n x n matrix,
 * in memory order with independent accumulators; nan when an entry is not finite (or a sum
 * overflows), so that the norm doubles as the finiteness check of the matrix. A complex
 * magnitude is √(re² + im²), without hypot's scaling (several times faster): the caller
 * recomputes the norm when this overflows on finite input. With `copy`, each column is also
 * copied there (leading dimension `ld`, or n) while it is in cache, which saves a pass over the
 * matrix.
 */
template <class T>
double general_norm(const T* w, std::int64_t n, bool columns, T* copy = nullptr,
                    std::int64_t ld = 0) {
    using R = Real<T>;
    auto mag = [](T x) {
        if constexpr (is_complex_v<T>) {
            return std::sqrt(std::norm(x));
        } else {
            return std::abs(x);
        }
    };
    auto sums = row_sums<R>(n);
    std::fill_n(sums.data(), std::max<std::int64_t>(n, 1), R(0));
    for (std::int64_t j = 0; j < n; ++j) {
        const T* col = w + j * n;
        if (columns) {
            R acc[8] = {};
            std::int64_t i = 0;
            for (; i + 8 <= n; i += 8) {
                for (int l = 0; l < 8; ++l) {
                    acc[l] += mag(col[i + l]);
                }
            }
            R s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
            for (; i < n; ++i) {
                s += mag(col[i]);
            }
            sums[static_cast<std::size_t>(j)] = s;
        } else {
            for (std::int64_t i = 0; i < n; ++i) {
                sums[static_cast<std::size_t>(i)] += mag(col[i]);
            }
        }
        if (copy != nullptr) {
            std::copy(col, col + n, copy + j * (ld > 0 ? ld : n));
        }
    }
    double best = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        auto v = static_cast<double>(sums[static_cast<std::size_t>(i)]);
        if (!(v <= std::numeric_limits<double>::max())) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        best = std::max(best, v);
    }
    return best;
}

/**
 * The columns of a block of k right-hand sides of order m, padded with zero columns to 8 where
 * Accelerate's triangular solves take their faster path from 8 columns on: always for float64
 * (three times faster at n = 1000), from order 512 for float32 and complex128, never for
 * complex64 (measured with getrs; below those orders 8 columns cost more than 3, by 2.5 times
 * for complex128 at n = 64).
 */
template <class T>
Int padded_columns(std::int64_t m, std::int64_t k) {
    bool pad = std::is_same_v<T, double> ||
               ((std::is_same_v<T, float> || std::is_same_v<T, std::complex<double>>) && m >= 512);
    return static_cast<Int>(pad ? std::max<std::int64_t>(k, 8) : k);
}

/** Workspace slot of the LU factor of a general solve, and of det, logdet and lu. */
constexpr int kSolveSlot = 15;

/** From this order on, Cholesky factorizations of the upper triangle run recursive_potrf
 * (measured against potrf: 1.05 to 1.6 times faster for real matrices from order 1024 at one
 * thread, and for complex ones from order 1024 at ten threads; complex ones are 4 % slower at one
 * thread at orders 1024 and 2048). */
constexpr std::int64_t kRecursiveCholesky = 1024;

/** The order up to which recursive_potrf hands a block to potrf. */
constexpr Int kCholeskyLeaf = 256;

/**
 * Cholesky factorization conj(a) = Uᴴ U of the upper triangle of the column-major n x n a, in
 * place, by recursion on halves: U₁₁ of the leading block, U₁₂ = U₁₁⁻ᴴ A₁₂ by one triangular
 * solve, the trailing block updated by A₂₂ − U₁₂ᴴ U₁₂ in one rank-k update, then U₂₂ (Gustavson,
 * Recursive leads to automatic variable blocking for dense linear-algebra algorithms, 1997). The
 * work lands in a few large trsm and syrk/herk calls, which run near the speed of gemm. Leaves
 * are factored by potrf. Returns potrf's info: 0, or the order of the first leading minor that is
 * not positive.
 */
template <class T>
Int recursive_potrf(Int n, T* a, Int lda) {
    if (n <= kCholeskyLeaf) {
        return lapack::potrf<T>('U', n, a, lda);
    }
    // The leading half rounded to a multiple of 64 keeps the blocks aligned for the BLAS kernels.
    Int n1 = std::max<Int>(64, (n / 2 + 32) / 64 * 64);
    Int n2 = n - n1;
    Int info = recursive_potrf(n1, a, lda);
    if (info > 0) {
        return info;
    }
    T* a12 = a + n1 * lda;
    T* a22 = a12 + n1;
    blas::trsm<T>(CblasColMajor, CblasLeft, CblasUpper, blas::adjoint_if<T>(true), CblasNonUnit, n1,
                  n2, T(1), a, lda, a12, lda);
    blas::herk<T>(CblasColMajor, CblasUpper, blas::adjoint_if<T>(true), n2, n1, Real<T>(-1), a12,
                  lda, Real<T>(1), a22, lda);
    info = recursive_potrf(n2, a22, lda);
    return info > 0 ? info + n1 : 0;
}

/** Cholesky factorization of the upper triangle of the column-major n x n a (lda = n): potrf
 * below kRecursiveCholesky, recursive_potrf from it on. */
template <class T>
Int potrf_upper(Int n, T* a) {
    return n >= kRecursiveCholesky ? recursive_potrf<T>(n, a, n) : lapack::potrf<T>('U', n, a, n);
}

/** From this order on, positive definite solves factor the upper triangle of F = aᵀ in place
 * (faster than the transposed copy and the lower factor from about n = 1500, measured). */
constexpr std::int64_t kUpperCholeskyOrder = 1024;

/** Below this order a column-major positive definite matrix is factored as it lies, by potrf on
 * its lower triangle; from it on it is transposed to C order and factored as F = aᵀ by
 * recursive_potrf on the upper triangle (measured at 2048 and 4096: potrf('L') and a lower
 * recursive variant are up to 40% slower at one or ten threads). */
constexpr std::int64_t kColumnsCholeskyOrder = 2048;

/** Whether a column-major matrix of order n and this structure is solved or inverted as it
 * lies: every structure except positive definite ones from kColumnsCholeskyOrder. */
bool columns_as_lie(Structure structure, std::int64_t n) {
    return structure != Structure::PositiveDefinite || n < kColumnsCholeskyOrder;
}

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
 * With `columns` the stack holds a column-major (column_major), so F = a itself, factored as it
 * lies in the same way: general: LU of a, solved with a, aᵀ or aᴴ; symmetric, Hermitian and
 * positive definite: the lower triangle of a, as given (aᴴ x = b of complex symmetric a is
 * a conj(x) = conj(b)); lower and upper: the named triangle, solved with a, aᵀ or aᴴ. It may
 * round differently from the C-order copy (conventions section 8).
 *
 * The part of a that is read must be finite: inf can give a finite but meaningless result (a
 * zero for an infinite pivot), so it is checked before the factorization, which costs a fraction
 * of a pass over the triangle.
 */
template <class T>
void solve_one(const NDArray& a, std::int64_t t, std::int64_t count, std::int64_t m, std::int64_t k,
               Int cols_all, Structure structure, bool transpose, bool unit, bool columns,
               std::vector<T>& wa, std::vector<T>& wb, std::vector<Int>& ipiv, Conditioning& c) {
    const char* name = "solve";
    constexpr bool complex = is_complex_v<T>;
    const T* src = matrix_at<T>(a, t, m);
    std::int64_t size = m * cols_all;
    bool whole = structure == Structure::General;
    bool triangular = structure == Structure::Lower || structure == Structure::Upper;
    // Triangular solves check their triangle themselves, general ones with their norm.
    if (!triangular && !whole && !triangle_finite(src, m, true)) {
        fail_not_finite(name, t, count);
    }
    auto finish = [&](bool, bool, double anorm, auto exact) {
        double bound = probe_bound(wb, m, k);
        judge<T>(c, anorm, bound, exact);
    };
    switch (structure) {
    case Structure::General: {
        // The workspace (not cleared when it grows) holds F, the matrix read column-major: aᵀ
        // for C order, a for a column-major stack. `along` says whether the system is solved
        // with F itself (aᵀ x = b, or a x = b with `columns`) or with Fᵀ or Fᴴ.
        std::int64_t ld = padded_ld<T>(m);
        auto fw = workspace<T, kSolveSlot>(ld * m);
        bool along = transpose != columns;
        // The 1-norm of the operator solved with: the 1-norm of F or its infinity norm,
        // computed while the matrix is copied. It is nan for non-finite input, which must be
        // caught before the factorization.
        double anorm = general_norm(src, m, along, fw.data(), ld);
        if (std::isnan(anorm)) {
            if (!all_finite(src, m * m)) {
                fail_not_finite(name, t, count);
            }
            anorm = static_cast<double>(along ? norm1(src, m, false) : norm_inf(src, m));
        }
        Int info = lapack::getrf<T>(m, m, fw, ld, ipiv.data());
        if (info > 0) {
            fail_zero_pivot(name, t, count, "U", info, kDependent);
        }
        // With C order, aᴴ x = b is F conj(x) = conj(b); a column-major a is solved with Fᴴ.
        bool flip = transpose && complex && !columns;
        char trans = along ? 'N' : (columns && complex ? 'C' : 'T');
        if (flip) {
            conjugate(wb.data(), size);
        }
        lapack::getrs<T>(trans, m, cols_all, fw, ld, ipiv.data(), wb.data(), m);
        if (flip) {
            conjugate(wb.data(), size);
        }
        finish(false, true, anorm, [&] {
            return lapack::gecon<T>(along ? '1' : 'I', m, fw, ld, static_cast<Real<T>>(anorm));
        });
        return;
    }
    case Structure::PositiveDefinite:
        if (columns) {
            // The lower triangle of a as it lies (below kColumnsCholeskyOrder). a is Hermitian,
            // so aᴴ x = b is a x = b.
            Real<T> anorm = lower_symmetric_norm(src, m);
            load_transposed(a, t, m, m, wa);
            Int info = lapack::potrf<T>('L', m, wa.data(), m);
            if (info > 0) {
                if (!triangle_finite(src, m, false)) {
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
        load_transposed(a, t, m, m, wa);
        bool pd = structure == Structure::PositiveDefinite;
        bool herm = complex && structure != Structure::Symmetric;
        // F = aᵀ holds the lower triangle of a in its upper triangle (as conj(a) for Hermitian
        // input); a column-major a holds it as it is.
        char uplo = columns ? 'L' : 'U';
        Real<T> anorm =
            columns ? lower_symmetric_norm(wa.data(), m) : upper_symmetric_norm(wa.data(), m);
        Int info = pd ? potrf_upper<T>(m, wa.data())
                      : lapack::sytrf<T>(herm, uplo, m, wa.data(), m, ipiv.data());
        if (info > 0) {
            if (!triangle_finite(src, m, !columns)) {
                fail_not_finite(name, t, count);
            }
            if (pd) {
                fail_not_positive_definite(name, t, count, info,
                                           "use structure=\"symmetric\" for indefinite matrices");
            }
            fail_zero_pivot(name, t, count, "D", info, kDependent);
        }
        // Solved with conj(a) on conjugated right-hand sides: Hermitian a from F = conj(a), and
        // aᴴ x = b of complex symmetric a in either layout.
        bool flip = complex && (columns ? transpose && !herm : herm || transpose);
        if (flip) {
            conjugate(wb.data(), size);
        }
        if (pd) {
            lapack::potrs<T>('U', m, cols_all, wa.data(), m, wb.data(), m);
        } else {
            lapack::sytrs<T>(herm, uplo, m, cols_all, wa.data(), m, ipiv.data(), wb.data(), m);
        }
        if (flip) {
            conjugate(wb.data(), size);
        }
        finish(true, false, static_cast<double>(anorm), [&] {
            return pd ? lapack::pocon<T>('U', m, wa.data(), m, anorm)
                      : lapack::sycon<T>(herm, uplo, m, wa.data(), m, ipiv.data(), anorm);
        });
        return;
    }
    case Structure::Lower:
    case Structure::Upper: {
        // The lower triangle of a is the upper triangle of F = aᵀ, and the reverse; a
        // column-major a holds its triangle as it is.
        bool upper_f = (structure == Structure::Lower) != columns;
        char uplo = upper_f ? 'U' : 'L';
        char diag = unit ? 'U' : 'N';
        // Whether the operator is F itself, whose 1-norm is then that of F.
        bool along = transpose != columns;
        bool flip = transpose && complex && !columns;
        if (flip) {
            conjugate(wb.data(), size);
        }
        if (std::is_same_v<T, double> && k == 1) {
            // One right-hand side: pystat's kernel, one pass over the triangle for the solve,
            // the norm and the finiteness check. It reads a C-order matrix: a column-major a is
            // the C-order aᵀ, whose other triangle is solved with the other operator.
            double tnorm = 0;
            Int zero = 0;
            if constexpr (std::is_same_v<T, double>) {
                zero = triangular_three(src, m, upper_f, along, unit, wb.data(), tnorm);
            }
            if (!std::isfinite(static_cast<double>(tnorm)) && !triangle_finite(src, m, upper_f)) {
                fail_not_finite(name, t, count);
            }
            if (zero > 0) {
                fail_zero_pivot(name, t, count, "a", zero,
                                "a triangular matrix needs a nonzero diagonal");
            }
            if (flip) {
                conjugate(wb.data(), size);
            }
            finish(upper_f, false, static_cast<double>(tnorm),
                   [&] { return lapack::trcon<T>(along ? '1' : 'I', uplo, diag, m, src, m); });
            return;
        }
        if (!triangle_finite(src, m, upper_f)) {
            fail_not_finite(name, t, count);
        }
        char trans = along ? 'N' : (columns && complex ? 'C' : 'T');
        Int info = lapack::trtrs<T>(uplo, trans, diag, m, cols_all, src, m, wb.data(), m);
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
        // ||F||₁ when solving with F, ||Fᵀ||₁ = ||F||_∞ otherwise.
        double anorm = static_cast<double>(triangle_norm(src, m, upper_f, unit, !along));
        finish(upper_f, false, anorm,
               [&] { return lapack::trcon<T>(along ? '1' : 'I', uplo, diag, m, src, m); });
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
 *
 * With `columns` (general, symmetric, Hermitian and positive definite structures) the stack
 * holds a column-major, F = a: the general inverse solves aᵀ X = I, whose X = (a⁻¹)ᵀ read back
 * in C order is a⁻¹; the others factor and invert the lower triangle of a and mirror it, a
 * symmetric inverse whose C-order reading is a⁻¹, or conj(a⁻¹) for Hermitian input, which is
 * conjugated.
 */
template <class T>
void inv_one(const NDArray& a, std::int64_t t, std::int64_t count, std::int64_t n,
             Structure structure, bool columns, std::vector<T>& w, std::vector<Int>& ipiv, T* dst,
             Conditioning& c) {
    const char* name = "inv";
    constexpr bool complex = is_complex_v<T>;
    const T* src = matrix_at<T>(a, t, n);
    Real<T> anorm = 0;
    // The part of a that is read, for the check of non-finite input after a failure.
    bool whole = structure == Structure::General;
    bool upper_f = structure != Structure::Upper && !columns;
    char uplo = columns ? 'L' : 'U';
    auto failed = [&] {
        if (!(whole ? all_finite(src, n * n) : triangle_finite(src, n, upper_f))) {
            fail_not_finite(name, t, count);
        }
    };
    // inf can give a finite inverse (a zero for an infinite pivot): checked first, for the
    // general inverse while the matrix is copied into the factor's workspace.
    if (!whole) {
        load_transposed(a, t, n, n, w);
        failed();
    }
    T* result = w.data();
    switch (structure) {
    case Structure::General: {
        std::int64_t ld = padded_ld<T>(n);
        auto fw = workspace<T, kSolveSlot>(ld * n);
        if (!copy_finite(src, n, n, fw.data(), ld)) {
            fail_not_finite(name, t, count);
        }
        anorm = columns ? norm1(src, n, false) : norm_inf(src, n);
        Int info = lapack::getrf<T>(n, n, fw, ld, ipiv.data());
        if (info > 0) {
            fail_zero_pivot(name, t, count, "U", info, kDependent);
        }
        std::fill(dst, dst + n * n, T(0));
        for (std::int64_t i = 0; i < n; ++i) {
            dst[i + i * n] = T(1);
        }
        lapack::getrs<T>(columns ? 'T' : 'N', n, n, fw, ld, ipiv.data(), dst, n);
        result = dst;
        break;
    }
    case Structure::Symmetric:
    case Structure::Hermitian: {
        bool herm = complex && structure == Structure::Hermitian;
        anorm = columns ? lower_symmetric_norm(w.data(), n) : upper_symmetric_norm(w.data(), n);
        Int info = lapack::sytrf<T>(herm, uplo, n, w.data(), n, ipiv.data());
        if (info > 0) {
            failed();
            fail_zero_pivot(name, t, count, "D", info, kDependent);
        }
        lapack::sytri<T>(herm, uplo, n, w.data(), n, ipiv.data());
        if (columns) {
            mirror_lower(w.data(), n, herm);
            if (herm) {
                conjugate(w.data(), n * n);
            }
        } else {
            mirror_upper(w.data(), n, herm);
        }
        break;
    }
    case Structure::PositiveDefinite: {
        anorm = columns ? lower_symmetric_norm(w.data(), n) : upper_symmetric_norm(w.data(), n);
        Int info = columns ? lapack::potrf<T>('L', n, w.data(), n) : potrf_upper<T>(n, w.data());
        if (info > 0) {
            failed();
            fail_not_positive_definite(name, t, count, info,
                                       "use structure=\"symmetric\" for indefinite matrices");
        }
        lapack::potri<T>(uplo, n, w.data(), n);
        if (columns) {
            mirror_lower(w.data(), n, complex);
            if (complex) {
                conjugate(w.data(), n * n);
            }
        } else {
            mirror_upper(w.data(), n, complex);
        }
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
    // A column-major stack of the computation dtype, not broadcast, is factored as it lies.
    Shape full = with_core(batch, {m, m});
    bool columns = columns_as_lie(structure, m) && column_major(a_in, full, d);
    NDArray a = columns ? a_in : contiguous(a_in, full, d);
    NDArray b = contiguous(b_mat, with_core(batch, {m, k}), d);
    NDArray out = NDArray::allocate(d, with_core(batch, {m, k}));
    std::int64_t count = shape_size(batch, name);
    if (m == 0 || k == 0) {
        return finish_rhs(out, batch, m, vector);
    }
    visit_float(d, [&]<class T>() {
        Int cols_all = padded_columns<T>(m, k + 2);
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
                                             unit_diagonal, columns, wa, wb, ipiv, c);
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
    // A column-major stack is factored as it lies, except for triangular inverses, whose result
    // would then need a transposition.
    bool columns = structure != Structure::Lower && structure != Structure::Upper &&
                   columns_as_lie(structure, n) && column_major(a_in, a_in.shape(), d);
    NDArray a = columns ? a_in : contiguous(a_in, a_in.shape(), d);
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
                                inv_one<T>(a, t, count, n, structure, columns, w, ipiv,
                                           reinterpret_cast<T*>(out.data()) + t * n * n, c);
                            }
                        });
    });
    return out;
}

namespace {

/** The largest order whose determinant is factored by small_lu instead of getrf: up to 32 it is
 * 1.1 to 2.5 times as fast per matrix of a batch, from 48 on slower (measured at 4 to 64). */
constexpr std::int64_t kSmallLu = 32;

/** |re| + |im|, the magnitude by which LAPACK's pivot search (i?amax) compares entries. */
template <class T>
Real<T> pivot_size(T x) {
    if constexpr (is_complex_v<T>) {
        return std::fabs(x.real()) + std::fabs(x.imag());
    } else {
        return std::fabs(x);
    }
}

/**
 * LU factorization with partial pivoting of the n x n column-major w (leading dimension ld) in
 * place, as getrf defines it (ipiv 1-based, the first largest pivot candidate, info the first
 * zero pivot): the unblocked right-looking elimination, one rank-1 update of the trailing columns
 * per step. Small matrices do not pay LAPACK's per-call overhead.
 */
template <class T>
Int small_lu(std::int64_t n, T* w, std::int64_t ld, Int* ipiv) {
    Int info = 0;
    for (std::int64_t k = 0; k < n; ++k) {
        T* ck = w + k * ld;
        std::int64_t p = k;
        Real<T> best = pivot_size(ck[k]);
        for (std::int64_t i = k + 1; i < n; ++i) {
            Real<T> size = pivot_size(ck[i]);
            if (size > best) {
                best = size;
                p = i;
            }
        }
        ipiv[k] = static_cast<Int>(p + 1);
        if (ck[p] == T(0)) {
            if (info == 0) {
                info = static_cast<Int>(k + 1);
            }
            continue;
        }
        if (p != k) {
            for (std::int64_t j = 0; j < n; ++j) {
                std::swap(w[k + j * ld], w[p + j * ld]);
            }
        }
        // The reciprocal, unless it would overflow (getf2's rule).
        if (std::abs(ck[k]) >= std::numeric_limits<Real<T>>::min()) {
            T r = T(1) / ck[k];
            for (std::int64_t i = k + 1; i < n; ++i) {
                ck[i] *= r;
            }
        } else {
            for (std::int64_t i = k + 1; i < n; ++i) {
                ck[i] /= ck[k];
            }
        }
        for (std::int64_t j = k + 1; j < n; ++j) {
            T* cj = w + j * ld;
            T f = cj[k];
            for (std::int64_t i = k + 1; i < n; ++i) {
                cj[i] -= ck[i] * f;
            }
        }
    }
    return info;
}

/** Run getrf on every matrix and pass (t, factor, ld, ipiv, info) to `f`, the factor column-major
 * in the calling thread's workspace with leading dimension ld (padded_ld). With `as_lies` the
 * matrix is factored as it lies: a column-major stack (column_major) itself, or a C-order square
 * matrix whose result does not change under transposition (such as the determinant) as its
 * transpose; it is then checked for nan and inf while it is copied.
 */
template <class T, class F>
void each_lu(const char* name, const NDArray& a, std::int64_t count, std::int64_t m, std::int64_t n,
             F&& f, bool as_lies = false) {
    std::int64_t ld = padded_ld<T>(m);
    for_each_matrix(count, std::max(m, n), [&](std::int64_t lo, std::int64_t hi) {
        auto w = workspace<T, kSolveSlot>(ld * n);
        std::vector<Int> ipiv(static_cast<std::size_t>(std::min(m, n)));
        for (std::int64_t t = lo; t < hi; ++t) {
            const T* src = reinterpret_cast<const T*>(a.data()) + t * m * n;
            if (as_lies || m == 1 || n == 1) {
                if (!copy_finite(src, m, n, w.data(), ld)) {
                    fail_not_finite(name, t, count);
                }
            } else {
                need_finite<T>(a, t, m * n, name, count);
                transpose_copy(src, m, n, n, w.data(), ld);
            }
            Int info = m == 0 || n == 0 ? 0
                       : as_lies && m == n && n <= kSmallLu
                           ? small_lu(n, w.data(), ld, ipiv.data())
                           : lapack::getrf<T>(m, n, w.data(), ld, ipiv.data());
            f(t, static_cast<const T*>(w.data()), ld, ipiv, info);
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
    // det(aᵀ) = det(a): either layout is factored as it lies.
    bool columns = column_major(a_in, a_in.shape(), d);
    NDArray a = columns ? a_in : contiguous(a_in, a_in.shape(), d);
    NDArray out = NDArray::allocate(d, batch);
    std::int64_t count = shape_size(batch, name);
    visit_float(d, [&]<class T>() {
        T* o = reinterpret_cast<T*>(out.data());
        each_lu<T>(
            name, a, count, n, n,
            [&](std::int64_t t, const T* w, std::int64_t ld, std::vector<Int>& ipiv, Int info) {
                if (info > 0) {
                    o[t] = T(0);
                    return;
                }
                // Mantissa and binary exponent, renormalized after every factor.
                std::complex<double> mant = permutation_sign(ipiv);
                long exponent = 0;
                for (std::int64_t i = 0; i < n; ++i) {
                    mant *= widen<std::complex<double>>(w[static_cast<std::size_t>(i + i * ld)]);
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
    bool columns = column_major(a_in, a_in.shape(), d);
    NDArray a = columns ? a_in : contiguous(a_in, a_in.shape(), d);
    sign = NDArray::allocate(d, batch);
    log_abs_det = NDArray::allocate(real, batch);
    std::int64_t count = shape_size(batch, name);
    visit_float(d, [&]<class T>() {
        T* s = reinterpret_cast<T*>(sign.data());
        auto* l = reinterpret_cast<Real<T>*>(log_abs_det.data());
        each_lu<T>(
            name, a, count, n, n,
            [&](std::int64_t t, const T* w, std::int64_t ld, std::vector<Int>& ipiv, Int info) {
                if (info > 0) {
                    s[t] = T(0);
                    l[t] = -std::numeric_limits<Real<T>>::infinity();
                    return;
                }
                std::complex<double> phase = permutation_sign(ipiv);
                double sum = 0;
                for (std::int64_t i = 0; i < n; ++i) {
                    std::complex<double> u =
                        widen<std::complex<double>>(w[static_cast<std::size_t>(i + i * ld)]);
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
    // A column-major stack is copied as it lies: the same column-major matrix as from C order.
    bool columns = column_major(a_in, a_in.shape(), d);
    NDArray a = columns ? a_in : contiguous(a_in, a_in.shape(), d);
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
        each_lu<T>(
            name, a, count, m, n,
            [&](std::int64_t t, const T* w, std::int64_t ld, std::vector<Int>& ipiv, Int) {
                std::int64_t* row = p + t * m;
                for (std::int64_t i = 0; i < m; ++i) {
                    row[i] = i;
                }
                for (std::int64_t i = 0; i < k; ++i) {
                    std::swap(row[i], row[ipiv[static_cast<std::size_t>(i)] - 1]);
                }
                if (packed) {
                    store(w, ld, t, m, n, l);
                    return;
                }
                // The packed factor in C order (m x n) is moved by the tiled transpose into
                // whichever of l (m x k) and u (k x n) has its shape; the other is copied from it
                // row by row, and the triangles are set.
                T* lo = reinterpret_cast<T*>(l.data()) + t * m * k;
                T* up = reinterpret_cast<T*>(u.data()) + t * k * n;
                if (k == 0) {
                    return;
                }
                bool tall = m >= n;
                T* full = tall ? lo : up;
                if (m == 1 || n == 1) {
                    std::copy(w, w + m * n, full);
                } else {
                    transpose_copy(w, n, m, ld, full, n);
                }
                for (std::int64_t i = 0; i < k; ++i) {
                    T* lr = lo + i * k;
                    T* ur = up + i * n;
                    if (tall) {
                        std::fill(ur, ur + i, T(0));
                        std::copy(lr + i, lr + n, ur + i);
                    } else {
                        std::copy(ur, ur + i, lr);
                        std::fill(ur, ur + i, T(0));
                    }
                    lr[i] = T(1);
                    std::fill(lr + i + 1, lr + k, T(0));
                }
            },
            columns);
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
            Int kp = padded_columns<T>(m, k);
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

/** The largest order factored by small_cholesky_columns instead of LAPACK. */
constexpr std::int64_t kSmallCholeskyColumns = 16;

/**
 * The Cholesky factor of a real n x n matrix (kSmallCholesky < n <= kSmallCholeskyColumns) from
 * the lower triangle of the C-order a into the C-order c (lower, or its transpose when `upper`),
 * right-looking as potf2: column k is scaled by the reciprocal of its pivot and updates the
 * columns after it, whose entries are contiguous (in a local column-major copy), so the updates
 * vectorize and the chain of dependent operations is one pivot per column. Returns 0, or the
 * order of the first leading minor that is not positive.
 */
template <class T>
std::int64_t small_cholesky_columns(const T* a, std::int64_t n, T* c, bool upper) {
    constexpr std::int64_t m = kSmallCholeskyColumns;
    T l[m][m]; // l[j][i]: entry (i, j), i >= j
    for (std::int64_t i = 0; i < n; ++i) {
        for (std::int64_t j = 0; j <= i; ++j) {
            l[j][i] = a[i * n + j];
        }
    }
    for (std::int64_t k = 0; k < n; ++k) {
        T s = l[k][k];
        if (!(s > T(0))) {
            return k + 1;
        }
        T d = std::sqrt(s);
        T r = T(1) / d;
        l[k][k] = d;
        for (std::int64_t i = k + 1; i < n; ++i) {
            l[k][i] *= r;
        }
        for (std::int64_t j = k + 1; j < n; ++j) {
            T t = l[k][j];
            for (std::int64_t i = j; i < n; ++i) {
                l[j][i] -= l[k][i] * t;
            }
        }
    }
    for (std::int64_t i = 0; i < n; ++i) {
        for (std::int64_t j = 0; j < n; ++j) {
            T lower = j <= i ? l[j][i] : T(0);
            T other = i <= j ? l[i][j] : T(0);
            c[i * n + j] = upper ? other : lower;
        }
    }
    return 0;
}

/**
 * Run f(i) for every row i of an n x n matrix: in parallel blocks of 32 rows above
 * kParallelTransposeElements entries, which is safe for work whose rows are independent (copies,
 * checks), since its results do not depend on the split.
 */
template <class F>
void for_rows(std::int64_t n, F&& f) {
    constexpr std::int64_t kRows = 32;
    std::int64_t blocks = (n + kRows - 1) / kRows;
    auto block = [&](std::int64_t b) {
        for (std::int64_t i = b * kRows; i < std::min(n, (b + 1) * kRows); ++i) {
            f(i);
        }
    };
    if (n * n >= kParallelTransposeElements && blocks > 1) {
        parallel_for(blocks, block);
    } else {
        for (std::int64_t b = 0; b < blocks; ++b) {
            block(b);
        }
    }
}

/**
 * Copy the C-order n x n src into dst (unless they are the same) and check its lower triangle for
 * nan and inf in the same pass. Returns whether the triangle is finite.
 */
template <class T>
bool copy_lower_checked(const T* src, std::int64_t n, T* dst) {
    auto row_ok = [&](std::int64_t i) {
        const T* row = src + i * n;
        if (row != dst + i * n) {
            std::copy(row, row + n, dst + i * n);
        }
        return all_finite(row, i + 1);
    };
    if (n * n < kParallelTransposeElements) {
        bool finite = true;
        for (std::int64_t i = 0; i < n; ++i) {
            finite = row_ok(i) && finite;
        }
        return finite;
    }
    std::vector<unsigned char> ok(static_cast<std::size_t>(n), 1);
    for_rows(n, [&](std::int64_t i) { ok[static_cast<std::size_t>(i)] = row_ok(i) ? 1 : 0; });
    return std::all_of(ok.begin(), ok.end(), [](unsigned char x) { return x != 0; });
}

} // namespace

NDArray cholesky(const NDArray& a_in, bool upper) {
    const char* name = "cholesky";
    need_square(a_in, name, "a");
    std::int64_t n = rows(a_in);
    DType d = compute_dtype(a_in.dtype(), name);
    Shape batch = batch_of(a_in, 2);
    // A column-major stack of the computation dtype (column_major) is moved into the output,
    // where it is factored, instead of a strided conversion to C order and a copy: for the lower
    // factor by the tiled transpose (the bits of the C-order copy), for the upper factor below
    // kColumnsCholeskyOrder as it lies, factored as the lower triangle of a.
    bool f_order = n > kSmallCholeskyColumns && column_major(a_in, a_in.shape(), d);
    NDArray a = f_order ? a_in : contiguous(a_in, a_in.shape(), d);
    NDArray out = NDArray::allocate(d, a_in.shape());
    std::int64_t count = shape_size(batch, name);
    visit_float(d, [&]<class T>() {
        if constexpr (!is_complex_v<T>) {
            if (n <= kSmallCholeskyColumns) {
                for_each_matrix(count, n, [&](std::int64_t lo, std::int64_t hi) {
                    for (std::int64_t t = lo; t < hi; ++t) {
                        const T* src = matrix_at<T>(a, t, n);
                        if (!triangle_finite(src, n, true)) {
                            fail_not_finite(name, t, count);
                        }
                        T* dst = reinterpret_cast<T*>(out.data()) + t * n * n;
                        std::int64_t info = n <= kSmallCholesky
                                                ? small_cholesky(src, n, dst, upper)
                                                : small_cholesky_columns(src, n, dst, upper);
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
        auto failed = [&](std::int64_t t, Int info) {
            if (info > 0) {
                fail_not_positive_definite(name, t, count, info,
                                           "use pivoting=True for positive semidefinite matrices");
            }
        };
        for_each_matrix(count, n, [&](std::int64_t lo, std::int64_t hi) {
            std::vector<T> w;
            for (std::int64_t t = lo; t < hi; ++t) {
                T* dst = reinterpret_cast<T*>(out.data()) + t * n * n;
                if (f_order && upper && n < kColumnsCholeskyOrder) {
                    // The column-major a holds its lower triangle as it is: potrf('L') gives
                    // a = L Lᴴ, and L read back in C order is Lᵀ, the upper factor Lᴴ up to a
                    // conjugation. The strictly upper triangle of L (column-major) is cleared.
                    const T* src = matrix_at<T>(a, t, n);
                    std::copy(src, src + n * n, dst);
                    if (!triangle_finite(dst, n, false)) {
                        fail_not_finite(name, t, count);
                    }
                    failed(t, lapack::potrf<T>('L', n, dst, n));
                    for_rows(n, [&](std::int64_t j) {
                        T* col = dst + j * n;
                        std::fill(col, col + j, T(0));
                        if constexpr (is_complex_v<T>) {
                            conjugate(col + j, n - j);
                        }
                    });
                    continue;
                }
                const T* src = f_order ? dst : matrix_at<T>(a, t, n);
                if (f_order) {
                    // The F-order data read as C order is aᵀ: one tiled transposed copy.
                    transpose_copy(matrix_at<T>(a, t, n), n, n, n, dst, n);
                }
                // Read column-major, the C-order matrix holds the lower triangle of a in its
                // upper triangle, as conj(a): potrf('U') gives conj(a) = Uᴴ U, so a = Uᵀ conj(U)
                // and the lower factor Uᵀ is U read back in C order. It is formed in place in the
                // output, without a transposition. Accelerate's potrf may write the other
                // triangle, which is set to zero afterwards.
                if (!copy_lower_checked(src, n, dst)) {
                    fail_not_finite(name, t, count);
                }
                failed(t, n == 0 ? 0 : potrf_upper<T>(n, dst));
                for_rows(n, [&](std::int64_t i) {
                    std::fill(dst + i * n + i + 1, dst + (i + 1) * n, T(0));
                });
                if (upper) {
                    // The upper factor (Uᵀ)ᴴ = conj(U): U read column-major, conjugated.
                    w.assign(dst, dst + n * n);
                    transpose_copy<T, true>(w.data(), n, n, n, dst, n);
                }
            }
        });
    });
    return out;
}

namespace {

/** The largest real order factored by pivoted_cholesky_rows instead of pstrf (measured: from
 * order 32 on pstrf is faster). */
constexpr std::int64_t kRowPivotedCholesky = 16;

/** Workspace slot of the pivoted Cholesky factorizations. */
constexpr int kPivotedCholeskySlot = 14;

/** Up to this order pivoted factorizations run pstrf on the upper triangle of F = aᵀ in place,
 * which saves two transpositions; above it pstrf on the upper triangle is the slower one (twice
 * as slow at order 256, measured). */
constexpr std::int64_t kUpperPivotedCholesky = 64;

/**
 * Pivoted Cholesky factorization of the real positive semidefinite n x n matrix whose lower
 * triangle the C-order a holds: Pᵀ a P = L Lᵀ. Row i of L (columns 0 .. rank-1) is left in row
 * perm[i] of the C-order n x n workspace w, so that no row or column is ever moved; perm is the
 * permutation and d (n entries) the updated diagonal in the order of perm.
 *
 * Left-looking with complete (diagonal) pivoting as LAPACK's pstf2 (Higham, Accuracy and Stability
 * of Numerical Algorithms, 2002, section 10.3): step k takes the largest remaining diagonal entry
 * (the first on ties) and stops when it is at most n u max(diag a), u the unit roundoff, the
 * tolerance pstrf uses by default. Each entry of column k is a dot product of two contiguous rows
 * of w.
 *
 * @return The rank: the number of steps taken.
 */
template <class T>
std::int64_t pivoted_cholesky_rows(const T* a, std::int64_t n, T* w, T* d, std::int64_t* perm) {
    for (std::int64_t i = 0; i < n; ++i) {
        d[i] = a[i * n + i];
        perm[i] = i;
    }
    T stop = 0;
    for (std::int64_t k = 0; k < n; ++k) {
        std::int64_t p = k;
        for (std::int64_t i = k + 1; i < n; ++i) {
            if (d[i] > d[p]) {
                p = i;
            }
        }
        T ajj = d[p];
        if (k == 0) {
            if (!(ajj > T(0))) {
                return 0;
            }
            stop = static_cast<T>(n) * (std::numeric_limits<T>::epsilon() / 2) * ajj;
        } else if (!(ajj > stop)) {
            return k;
        }
        std::swap(d[k], d[p]);
        std::swap(perm[k], perm[p]);
        std::int64_t q = perm[k];
        T r = std::sqrt(ajj);
        T inv = T(1) / r;
        const T* lk = w + q * n;
        w[q * n + k] = r;
        for (std::int64_t i = k + 1; i < n; ++i) {
            std::int64_t o = perm[i];
            T* ri = w + o * n;
            T t = 0;
            for (std::int64_t j = 0; j < k; ++j) {
                t += ri[j] * lk[j];
            }
            // Entry (o, q) of a from its lower triangle.
            T x = ((o > q ? a[o * n + q] : a[q * n + o]) - t) * inv;
            ri[k] = x;
            d[i] -= x * x;
        }
    }
    return n;
}

} // namespace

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
            std::vector<Int> piv(static_cast<std::size_t>(n));
            auto w = workspace<T, kPivotedCholeskySlot>(n * n + n);
            for (std::int64_t t = lo; t < hi; ++t) {
                const T* src = matrix_at<T>(a, t, n);
                if (!triangle_finite(src, n, true)) {
                    fail_not_finite(name, t, count);
                }
                T* dst = reinterpret_cast<T*>(c.data()) + t * n * n;
                if constexpr (!is_complex_v<T>) {
                    if (n <= kRowPivotedCholesky) {
                        // Row i of the factor is row p[i] of the workspace.
                        std::int64_t* pt = p + t * n;
                        std::int64_t got = pivoted_cholesky_rows(src, n, w.data(), w + n * n, pt);
                        for (std::int64_t i = 0; i < n; ++i) {
                            const T* row = w + pt[i] * n;
                            std::int64_t width = std::min(i + 1, got);
                            for (std::int64_t j = 0; j < n; ++j) {
                                dst[upper ? j * n + i : i * n + j] = j < width ? row[j] : T(0);
                            }
                        }
                        r[t] = got;
                        continue;
                    }
                }
                if (n <= kUpperPivotedCholesky) {
                    // Read column-major, the C-order matrix holds the lower triangle of a in its
                    // upper triangle, as conj(a): pstrf('U') gives Pᵀ conj(a) P = Uᴴ U, so the
                    // lower factor of a is Uᵀ, which is U read back in C order. It is formed in
                    // place in the output, without a transposition.
                    std::copy(src, src + n * n, dst);
                    Int got = 0;
                    Int info = lapack::pstrf<T>('U', n, dst, n, piv.data(), got, -1);
                    if (info < 0) {
                        fail(name, t, count, "could not be factored", "check the input for nan");
                    }
                    for (std::int64_t i = 0; i < n; ++i) {
                        std::fill(dst + i * n + std::min<std::int64_t>(i + 1, got),
                                  dst + (i + 1) * n, T(0));
                    }
                    if (upper) {
                        // The upper factor (Uᵀ)ᴴ = conj(U): U read column-major, conjugated.
                        std::copy(dst, dst + n * n, w.data());
                        transpose_copy<T, true>(w.data(), n, n, n, dst, n);
                    }
                    for (std::int64_t i = 0; i < n; ++i) {
                        p[t * n + i] = piv[static_cast<std::size_t>(i)] - 1;
                    }
                    r[t] = got;
                    continue;
                }
                if (n > 1) {
                    transpose_copy(src, n, n, n, w.data(), n);
                } else {
                    std::copy_n(src, n, w.data());
                }
                Int got = 0;
                Int info = n == 0 ? 0 : lapack::pstrf<T>('L', n, w, n, piv.data(), got, -1);
                if (info < 0) {
                    fail(name, t, count, "could not be factored", "check the input for nan");
                }
                // Read in C order, the column-major lower factor is its transpose: the upper
                // factor after conjugation, the lower one after a transposition. Entries outside
                // the triangle and in the columns from the rank on are not part of the factor.
                if (upper) {
                    for (std::int64_t i = 0; i < n; ++i) {
                        std::int64_t from = i < got ? i : n;
                        std::fill(dst + i * n, dst + i * n + from, T(0));
                        std::copy(w + i * n + from, w + (i + 1) * n, dst + i * n + from);
                    }
                    conjugate(dst, n * n);
                } else {
                    if (n > 1) {
                        transpose_copy(w.data(), n, n, n, dst, n);
                    } else {
                        std::copy_n(w.data(), n, dst);
                    }
                    for (std::int64_t i = 0; i < n; ++i) {
                        std::fill(dst + i * n + std::min<std::int64_t>(i + 1, got),
                                  dst + (i + 1) * n, T(0));
                    }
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
