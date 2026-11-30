// SPDX-License-Identifier: MIT
/**
 * @file
 * Typed wrappers over Accelerate's CBLAS for float, double and their complex types. Sizes and
 * strides are lapack::Int (64-bit with ACCELERATE_LAPACK_ILP64), so no caller narrows them.
 */

#pragma once

#include <complex>
#include <type_traits>

#include <Accelerate/Accelerate.h>

#include "linalg/lapack.hpp"

namespace pyst::linalg::blas {

using lapack::Int;
using lapack::Real;

/** op(x) = x (`transpose` false), else xᵀ for real T and xᴴ for complex T. */
template <class T>
CBLAS_TRANSPOSE adjoint_if(bool transpose) {
    if (!transpose) {
        return CblasNoTrans;
    }
    return is_complex_v<T> ? CblasConjTrans : CblasTrans;
}

/** c = alpha op_a(a) op_b(b) + beta c, c of m x n and the inner dimension k. */
template <class T>
void gemm(CBLAS_ORDER order, CBLAS_TRANSPOSE ta, CBLAS_TRANSPOSE tb, Int m, Int n, Int k, T alpha,
          const T* a, Int lda, const T* b, Int ldb, T beta, T* c, Int ldc) {
    if constexpr (std::is_same_v<T, double>) {
        cblas_dgemm(order, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    } else if constexpr (std::is_same_v<T, float>) {
        cblas_sgemm(order, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    } else if constexpr (std::is_same_v<T, std::complex<double>>) {
        cblas_zgemm(order, ta, tb, m, n, k, &alpha, a, lda, b, ldb, &beta, c, ldc);
    } else {
        cblas_cgemm(order, ta, tb, m, n, k, &alpha, a, lda, b, ldb, &beta, c, ldc);
    }
}

/** y = alpha op(a) x + beta y for an m x n matrix a. */
template <class T>
void gemv(CBLAS_ORDER order, CBLAS_TRANSPOSE t, Int m, Int n, T alpha, const T* a, Int lda,
          const T* x, Int incx, T beta, T* y, Int incy) {
    if constexpr (std::is_same_v<T, double>) {
        cblas_dgemv(order, t, m, n, alpha, a, lda, x, incx, beta, y, incy);
    } else if constexpr (std::is_same_v<T, float>) {
        cblas_sgemv(order, t, m, n, alpha, a, lda, x, incx, beta, y, incy);
    } else if constexpr (std::is_same_v<T, std::complex<double>>) {
        cblas_zgemv(order, t, m, n, &alpha, a, lda, x, incx, &beta, y, incy);
    } else {
        cblas_cgemv(order, t, m, n, &alpha, a, lda, x, incx, &beta, y, incy);
    }
}

/** b = alpha op(a)⁻¹ b (side left) or alpha b op(a)⁻¹ (side right) for triangular a; b is
 * m x n. */
template <class T>
void trsm(CBLAS_ORDER order, CBLAS_SIDE side, CBLAS_UPLO uplo, CBLAS_TRANSPOSE t, CBLAS_DIAG diag,
          Int m, Int n, T alpha, const T* a, Int lda, T* b, Int ldb) {
    if constexpr (std::is_same_v<T, double>) {
        cblas_dtrsm(order, side, uplo, t, diag, m, n, alpha, a, lda, b, ldb);
    } else if constexpr (std::is_same_v<T, float>) {
        cblas_strsm(order, side, uplo, t, diag, m, n, alpha, a, lda, b, ldb);
    } else if constexpr (std::is_same_v<T, std::complex<double>>) {
        cblas_ztrsm(order, side, uplo, t, diag, m, n, &alpha, a, lda, b, ldb);
    } else {
        cblas_ctrsm(order, side, uplo, t, diag, m, n, &alpha, a, lda, b, ldb);
    }
}

/** c = alpha op(a) op(a)ᴴ + beta c on the `uplo` triangle of the n x n c, the inner dimension
 * k: syrk for real T, herk (real alpha and beta) for complex T. */
template <class T>
void herk(CBLAS_ORDER order, CBLAS_UPLO uplo, CBLAS_TRANSPOSE t, Int n, Int k, Real<T> alpha,
          const T* a, Int lda, Real<T> beta, T* c, Int ldc) {
    if constexpr (std::is_same_v<T, double>) {
        cblas_dsyrk(order, uplo, t, n, k, alpha, a, lda, beta, c, ldc);
    } else if constexpr (std::is_same_v<T, float>) {
        cblas_ssyrk(order, uplo, t, n, k, alpha, a, lda, beta, c, ldc);
    } else if constexpr (std::is_same_v<T, std::complex<double>>) {
        cblas_zherk(order, uplo, t, n, k, alpha, a, lda, beta, c, ldc);
    } else {
        cblas_cherk(order, uplo, t, n, k, alpha, a, lda, beta, c, ldc);
    }
}

/** x' = c x + s y, y' = c y - conj(s) x over n entries (BLAS rot; LAPACK's for complex s). */
template <class T>
void rot(Int n, T* x, Int incx, T* y, Int incy, Real<T> c, T s) {
    if constexpr (std::is_same_v<T, double>) {
        cblas_drot(n, x, incx, y, incy, c, s);
    } else if constexpr (std::is_same_v<T, float>) {
        cblas_srot(n, x, incx, y, incy, c, s);
    } else if constexpr (std::is_same_v<T, std::complex<double>>) {
        zrot_(&n, x, &incx, y, &incy, &c, &s);
    } else {
        crot_(&n, x, &incx, y, &incy, &c, &s);
    }
}

} // namespace pyst::linalg::blas
