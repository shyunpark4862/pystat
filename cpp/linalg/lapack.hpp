// SPDX-License-Identifier: MIT
/**
 * @file
 * Typed wrappers over Accelerate's LAPACK for float, double and their complex types, with the
 * workspace of each call allocated inside. Matrices are column-major with leading dimension lda.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include <Accelerate/Accelerate.h>

#include "base/dtype.hpp"
#include "base/workspace.hpp"

namespace pyst::linalg::lapack {

using Int = __LAPACK_int;

template <class T>
struct RealOf {
    using type = T;
};
template <class T>
struct RealOf<std::complex<T>> {
    using type = T;
};
template <class T>
using Real = typename RealOf<T>::type;

// Call the s, d, c or z variant of a LAPACK routine with the same arguments.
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

// The same for routines that exist only for real types (sy...) and only for complex ones (he...).
#define PYST_LAPACK_SYHE(sy, he, ...)                                                              \
    do {                                                                                           \
        if constexpr (std::is_same_v<T, float>) {                                                  \
            s##sy##_(__VA_ARGS__);                                                                 \
        } else if constexpr (std::is_same_v<T, double>) {                                          \
            d##sy##_(__VA_ARGS__);                                                                 \
        } else if constexpr (std::is_same_v<T, std::complex<float>>) {                             \
            c##he##_(__VA_ARGS__);                                                                 \
        } else {                                                                                   \
            z##he##_(__VA_ARGS__);                                                                 \
        }                                                                                          \
    } while (false)

/** LU with partial pivoting; ipiv has min(m, n) entries (1-based row swaps). */
template <class T>
Int getrf(Int m, Int n, T* a, Int lda, Int* ipiv) {
    Int info = 0;
    PYST_LAPACK(getrf, &m, &n, a, &lda, ipiv, &info);
    return info;
}

template <class T>
Int getrs(char trans, Int n, Int nrhs, const T* a, Int lda, const Int* ipiv, T* b, Int ldb) {
    Int info = 0;
    PYST_LAPACK(getrs, &trans, &n, &nrhs, a, &lda, ipiv, b, &ldb, &info);
    return info;
}

template <class T>
Int getri(Int n, T* a, Int lda, const Int* ipiv) {
    Int info = 0;
    Int lwork = -1;
    T query{};
    PYST_LAPACK(getri, &n, a, &lda, ipiv, &query, &lwork, &info);
    lwork = std::max<Int>(1, static_cast<Int>(std::real(query)));
    auto work = workspace<T, 1>(lwork);
    PYST_LAPACK(getri, &n, a, &lda, ipiv, work, &lwork, &info);
    return info;
}

/** Cholesky of the lower ('L') or upper ('U') triangle. */
template <class T>
Int potrf(char uplo, Int n, T* a, Int lda) {
    Int info = 0;
    PYST_LAPACK(potrf, &uplo, &n, a, &lda, &info);
    return info;
}

template <class T>
Int potrs(char uplo, Int n, Int nrhs, const T* a, Int lda, T* b, Int ldb) {
    Int info = 0;
    PYST_LAPACK(potrs, &uplo, &n, &nrhs, a, &lda, b, &ldb, &info);
    return info;
}

template <class T>
Int potri(char uplo, Int n, T* a, Int lda) {
    Int info = 0;
    PYST_LAPACK(potri, &uplo, &n, a, &lda, &info);
    return info;
}

/** Pivoted Cholesky of a positive semidefinite matrix. */
template <class T>
Int pstrf(char uplo, Int n, T* a, Int lda, Int* piv, Int& rank, Real<T> tol) {
    Int info = 0;
    auto work = workspace<Real<T>, 4>(2 * n);
    PYST_LAPACK(pstrf, &uplo, &n, a, &lda, piv, &rank, &tol, work, &info);
    return info;
}

/** Bunch–Kaufman: Hermitian (hetrf) when `hermitian` and T is complex, else symmetric (sytrf). */
template <class T>
Int sytrf(bool hermitian, char uplo, Int n, T* a, Int lda, Int* ipiv) {
    Int info = 0;
    Int lwork = -1;
    T query{};
    auto call = [&](T* work) {
        if (is_complex_v<T> && hermitian) {
            PYST_LAPACK_SYHE(sytrf, hetrf, &uplo, &n, a, &lda, ipiv, work, &lwork, &info);
        } else {
            PYST_LAPACK(sytrf, &uplo, &n, a, &lda, ipiv, work, &lwork, &info);
        }
    };
    call(&query);
    lwork = std::max<Int>(1, static_cast<Int>(std::real(query)));
    auto work = workspace<T, 1>(lwork);
    call(work);
    return info;
}

template <class T>
Int sytrs(bool hermitian, char uplo, Int n, Int nrhs, const T* a, Int lda, const Int* ipiv, T* b,
          Int ldb) {
    Int info = 0;
    if (is_complex_v<T> && hermitian) {
        PYST_LAPACK_SYHE(sytrs, hetrs, &uplo, &n, &nrhs, a, &lda, ipiv, b, &ldb, &info);
    } else {
        PYST_LAPACK(sytrs, &uplo, &n, &nrhs, a, &lda, ipiv, b, &ldb, &info);
    }
    return info;
}

template <class T>
Int sytri(bool hermitian, char uplo, Int n, T* a, Int lda, const Int* ipiv) {
    Int info = 0;
    auto work = workspace<T, 1>(std::max<Int>(1, 2 * n));
    if (is_complex_v<T> && hermitian) {
        PYST_LAPACK_SYHE(sytri, hetri, &uplo, &n, a, &lda, ipiv, work, &info);
    } else {
        PYST_LAPACK(sytri, &uplo, &n, a, &lda, ipiv, work, &info);
    }
    return info;
}

template <class T>
Int trtrs(char uplo, char trans, char diag, Int n, Int nrhs, const T* a, Int lda, T* b, Int ldb) {
    Int info = 0;
    PYST_LAPACK(trtrs, &uplo, &trans, &diag, &n, &nrhs, a, &lda, b, &ldb, &info);
    return info;
}

template <class T>
Int trtri(char uplo, char diag, Int n, T* a, Int lda) {
    Int info = 0;
    PYST_LAPACK(trtri, &uplo, &diag, &n, a, &lda, &info);
    return info;
}

/** Reciprocal condition number after getrf in the 1-norm ('1') or the infinity norm ('I'),
 * given that norm of the matrix. */
template <class T>
Real<T> gecon(char norm, Int n, const T* a, Int lda, Real<T> anorm) {
    Int info = 0;
    Real<T> rcond = 0;
    if constexpr (is_complex_v<T>) {
        auto work = workspace<T, 1>(2 * n);
        auto rwork = workspace<Real<T>, 2>(2 * n);
        PYST_LAPACK(gecon, &norm, &n, a, &lda, &anorm, &rcond, work, rwork, &info);
    } else {
        auto work = workspace<T, 1>(4 * n);
        auto iwork = workspace<Int, 3>(n);
        PYST_LAPACK(gecon, &norm, &n, a, &lda, &anorm, &rcond, work, iwork, &info);
    }
    return rcond;
}

/** The same after potrf. */
template <class T>
Real<T> pocon(char uplo, Int n, const T* a, Int lda, Real<T> anorm) {
    Int info = 0;
    Real<T> rcond = 0;
    if constexpr (is_complex_v<T>) {
        auto work = workspace<T, 1>(2 * n);
        auto rwork = workspace<Real<T>, 2>(n);
        PYST_LAPACK(pocon, &uplo, &n, a, &lda, &anorm, &rcond, work, rwork, &info);
    } else {
        auto work = workspace<T, 1>(3 * n);
        auto iwork = workspace<Int, 3>(n);
        PYST_LAPACK(pocon, &uplo, &n, a, &lda, &anorm, &rcond, work, iwork, &info);
    }
    return rcond;
}

/** The same after sytrf or hetrf. */
template <class T>
Real<T> sycon(bool hermitian, char uplo, Int n, const T* a, Int lda, const Int* ipiv,
              Real<T> anorm) {
    Int info = 0;
    Real<T> rcond = 0;
    if constexpr (is_complex_v<T>) {
        auto work = workspace<T, 1>(2 * n);
        if (hermitian) {
            PYST_LAPACK_SYHE(sycon, hecon, &uplo, &n, a, &lda, ipiv, &anorm, &rcond, work, &info);
        } else {
            PYST_LAPACK(sycon, &uplo, &n, a, &lda, ipiv, &anorm, &rcond, work, &info);
        }
    } else {
        auto work = workspace<T, 1>(2 * n);
        auto iwork = workspace<Int, 3>(n);
        PYST_LAPACK(sycon, &uplo, &n, a, &lda, ipiv, &anorm, &rcond, work, iwork, &info);
    }
    return rcond;
}

/** Reciprocal condition number of a triangular matrix in the 1-norm ('1') or infinity norm
 * ('I'). */
template <class T>
Real<T> trcon(char norm, char uplo, char diag, Int n, const T* a, Int lda) {
    Int info = 0;
    Real<T> rcond = 0;
    if constexpr (is_complex_v<T>) {
        auto work = workspace<T, 1>(2 * n);
        auto rwork = workspace<Real<T>, 2>(n);
        PYST_LAPACK(trcon, &norm, &uplo, &diag, &n, a, &lda, &rcond, work, rwork, &info);
    } else {
        auto work = workspace<T, 1>(3 * n);
        auto iwork = workspace<Int, 3>(n);
        PYST_LAPACK(trcon, &norm, &uplo, &diag, &n, a, &lda, &rcond, work, iwork, &info);
    }
    return rcond;
}

/** Size of the optimal workspace that a query (lwork = -1) wrote to `query`. */
template <class T>
Int query_size(T query) {
    return std::max<Int>(1, static_cast<Int>(std::real(query)));
}

/**
 * The widest column block that Accelerate's sgeqrf and dgeqrf keep in their internal scratch
 * buffer: 160 columns of double, 320 of float (the buffer they allocate holds about m times
 * min(n, width) elements).
 */
template <class T>
inline constexpr Int kGeqrfWidth = std::is_same_v<T, double> ? 160 : 320;

/**
 * Whether Accelerate's sgeqrf or dgeqrf would write past the end of its own scratch buffer for an
 * m x n matrix, corrupting the heap (an Accelerate defect; the complex routines, gelqf, geqp3,
 * orgqr and gesdd do not have it). The overrun, up to hundreds of kilobytes, needs n above
 * kGeqrfWidth, where the buffer stops growing, and m in a band above that width. Measured by
 * placing every allocation of Accelerate against a guard page (libgmalloc) and by canary bytes
 * after its blocks, over m and n up to 2048 (double) and 1800 (float): the faults lie in
 * 160 <= m <= 926 for double and 322 <= m <= 1246 for float, never with n at or below the
 * width. The band reaches down to half the width and up to the next multiple of 256 above the
 * largest faulting m, with room to spare.
 */
template <class T>
bool geqrf_overruns(Int m, Int n) {
    if constexpr (is_complex_v<T>) {
        return false;
    } else {
        constexpr Int top = std::is_same_v<T, double> ? 1024 : 1536;
        return n > kGeqrfWidth<T> && m > kGeqrfWidth<T> / 2 && m < top;
    }
}

/**
 * Householder QR; tau has min(m, n) entries.
 *
 * Where Accelerate's geqrf would overrun its scratch (geqrf_overruns), the factorization runs by
 * blocks of 128 columns, below kGeqrfWidth: geqrf factors each panel, larft forms its block
 * reflector and larfb applies that to the columns on the right (the blocked algorithm of
 * LAPACK's reference geqrf). The reflectors and tau have geqrf's form; the panels round
 * differently from one call on the whole matrix. Measured in the band at 0.86 to 1.1 times the
 * speed of the single call. The triangular factor and larfb's work lie in workspace 2 (the real
 * workspace of the complex routines, free for real T).
 */
template <class T>
Int geqrf(Int m, Int n, T* a, Int lda, T* tau) {
    Int info = 0;
    if (geqrf_overruns<T>(m, n)) {
        constexpr Int nb = 128;
        static_assert(nb < kGeqrfWidth<T>);
        Int k = std::min(m, n);
        auto scratch = workspace<T, 2>(nb * nb + n * nb);
        T* t = scratch.data();
        T* work = t + nb * nb;
        char side = 'L';
        char trans = 'T';
        char direct = 'F';
        char store = 'C';
        Int ldt = nb;
        for (Int j = 0; j < k; j += nb) {
            Int jb = std::min(nb, k - j);
            Int rows = m - j;
            T* panel = a + j + j * lda;
            geqrf<T>(rows, jb, panel, lda, tau + j);
            Int rest = n - j - jb;
            if (rest > 0) {
                PYST_LAPACK(larft, &direct, &store, &rows, &jb, panel, &lda, tau + j, t, &ldt);
                PYST_LAPACK(larfb, &side, &trans, &direct, &store, &rows, &rest, &jb, panel, &lda,
                            t, &ldt, panel + jb * lda, &lda, work, &rest);
            }
        }
        return info;
    }
    Int lwork = -1;
    T q{};
    PYST_LAPACK(geqrf, &m, &n, a, &lda, tau, &q, &lwork, &info);
    lwork = query_size(q);
    auto work = workspace<T, 1>(lwork);
    PYST_LAPACK(geqrf, &m, &n, a, &lda, tau, work, &lwork, &info);
    return info;
}

/** Column-pivoted QR; jpvt must be zero on entry (all columns free). */
template <class T>
Int geqp3(Int m, Int n, T* a, Int lda, Int* jpvt, T* tau) {
    Int info = 0;
    Int lwork = -1;
    T q{};
    if constexpr (is_complex_v<T>) {
        auto rwork = workspace<Real<T>, 2>(2 * n);
        PYST_LAPACK(geqp3, &m, &n, a, &lda, jpvt, tau, &q, &lwork, rwork, &info);
        lwork = query_size(q);
        auto work = workspace<T, 1>(lwork);
        PYST_LAPACK(geqp3, &m, &n, a, &lda, jpvt, tau, work, &lwork, rwork, &info);
    } else {
        PYST_LAPACK(geqp3, &m, &n, a, &lda, jpvt, tau, &q, &lwork, &info);
        lwork = query_size(q);
        auto work = workspace<T, 1>(lwork);
        PYST_LAPACK(geqp3, &m, &n, a, &lda, jpvt, tau, work, &lwork, &info);
    }
    return info;
}

/** The first n columns of Q from k reflectors (orgqr, or ungqr for complex). */
template <class T>
Int orgqr(Int m, Int n, Int k, T* a, Int lda, const T* tau) {
    Int info = 0;
    Int lwork = -1;
    T q{};
    auto call = [&](T* work) {
        if constexpr (std::is_same_v<T, float>) {
            sorgqr_(&m, &n, &k, a, &lda, tau, work, &lwork, &info);
        } else if constexpr (std::is_same_v<T, double>) {
            dorgqr_(&m, &n, &k, a, &lda, tau, work, &lwork, &info);
        } else if constexpr (std::is_same_v<T, std::complex<float>>) {
            cungqr_(&m, &n, &k, a, &lda, tau, work, &lwork, &info);
        } else {
            zungqr_(&m, &n, &k, a, &lda, tau, work, &lwork, &info);
        }
    };
    call(&q);
    lwork = query_size(q);
    call(workspace<T, 1>(lwork));
    return info;
}

/** SVD by divide and conquer; jobz 'N' (values), 'S' (thin) or 'A' (full). */
template <class T>
Int gesdd(char jobz, Int m, Int n, T* a, Int lda, Real<T>* s, T* u, Int ldu, T* vt, Int ldvt) {
    Int info = 0;
    Int lwork = -1;
    Int mn = std::min(m, n);
    auto iwork = workspace<Int, 3>(8 * mn);
    T q{};
    // The workspace query costs as much as a small SVD: reuse its answer for the same problem
    // shape, as in a batch.
    thread_local Int last_m = -1;
    thread_local Int last_n = -1;
    thread_local char last_job = 0;
    thread_local Int last_lwork = 0;
    bool known = last_m == m && last_n == n && last_job == jobz && lda == m;
    if constexpr (is_complex_v<T>) {
        Int mx = std::max(m, n);
        Int lrwork =
            jobz == 'N' ? 7 * mn : std::max(5 * mn * mn + 5 * mn, 2 * mx * mn + 2 * mn * mn + mn);
        auto rwork = workspace<Real<T>, 2>(std::max<Int>(1, lrwork));
        if (known) {
            lwork = last_lwork;
        } else {
            PYST_LAPACK(gesdd, &jobz, &m, &n, a, &lda, s, u, &ldu, vt, &ldvt, &q, &lwork, rwork,
                        iwork, &info);
            lwork = query_size(q);
        }
        auto work = workspace<T, 1>(lwork);
        PYST_LAPACK(gesdd, &jobz, &m, &n, a, &lda, s, u, &ldu, vt, &ldvt, work, &lwork, rwork,
                    iwork, &info);
    } else {
        if (known) {
            lwork = last_lwork;
        } else {
            PYST_LAPACK(gesdd, &jobz, &m, &n, a, &lda, s, u, &ldu, vt, &ldvt, &q, &lwork, iwork,
                        &info);
            lwork = query_size(q);
        }
        auto work = workspace<T, 1>(lwork);
        PYST_LAPACK(gesdd, &jobz, &m, &n, a, &lda, s, u, &ldu, vt, &ldvt, work, &lwork, iwork,
                    &info);
    }
    last_m = m;
    last_n = n;
    last_job = jobz;
    last_lwork = lwork;
    return info;
}

/** SVD by QR iteration, the fallback when divide and conquer does not converge. */
template <class T>
Int gesvd(char job, Int m, Int n, T* a, Int lda, Real<T>* s, T* u, Int ldu, T* vt, Int ldvt) {
    Int info = 0;
    Int lwork = -1;
    T q{};
    if constexpr (is_complex_v<T>) {
        auto rwork = workspace<Real<T>, 2>(5 * std::min(m, n));
        PYST_LAPACK(gesvd, &job, &job, &m, &n, a, &lda, s, u, &ldu, vt, &ldvt, &q, &lwork, rwork,
                    &info);
        lwork = query_size(q);
        auto work = workspace<T, 1>(lwork);
        PYST_LAPACK(gesvd, &job, &job, &m, &n, a, &lda, s, u, &ldu, vt, &ldvt, work, &lwork, rwork,
                    &info);
    } else {
        PYST_LAPACK(gesvd, &job, &job, &m, &n, a, &lda, s, u, &ldu, vt, &ldvt, &q, &lwork, &info);
        lwork = query_size(q);
        auto work = workspace<T, 1>(lwork);
        PYST_LAPACK(gesvd, &job, &job, &m, &n, a, &lda, s, u, &ldu, vt, &ldvt, work, &lwork, &info);
    }
    return info;
}

/** Hermitian eigenproblem by relatively robust representations (syevr / heevr) on the lower
 * triangle; range 'A', 'V' (vl < w <= vu) or 'I' (il..iu, 1-based). Returns the count in found. */
template <class T>
Int syevr(char jobz, char range, Int n, T* a, Int lda, Real<T> vl, Real<T> vu, Int il, Int iu,
          Int& found, Real<T>* w, T* z, Int ldz) {
    Int info = 0;
    char uplo = 'L';
    Real<T> abstol = 0;
    auto isuppz = workspace<Int, 4>(2 * std::max<Int>(1, n));
    Int lwork = -1;
    Int liwork = -1;
    T q{};
    Int iq = 0;
    if constexpr (is_complex_v<T>) {
        Int lrwork = -1;
        Real<T> rq = 0;
        PYST_LAPACK_SYHE(syevr, heevr, &jobz, &range, &uplo, &n, a, &lda, &vl, &vu, &il, &iu,
                         &abstol, &found, w, z, &ldz, isuppz, &q, &lwork, &rq, &lrwork, &iq,
                         &liwork, &info);
        lwork = query_size(q);
        lrwork = std::max<Int>(1, static_cast<Int>(rq));
        liwork = std::max<Int>(1, iq);
        auto work = workspace<T, 1>(lwork);
        auto rwork = workspace<Real<T>, 2>(lrwork);
        auto iwork = workspace<Int, 3>(liwork);
        PYST_LAPACK_SYHE(syevr, heevr, &jobz, &range, &uplo, &n, a, &lda, &vl, &vu, &il, &iu,
                         &abstol, &found, w, z, &ldz, isuppz, work, &lwork, rwork, &lrwork, iwork,
                         &liwork, &info);
    } else {
        PYST_LAPACK(syevr, &jobz, &range, &uplo, &n, a, &lda, &vl, &vu, &il, &iu, &abstol, &found,
                    w, z, &ldz, isuppz, &q, &lwork, &iq, &liwork, &info);
        lwork = query_size(q);
        liwork = std::max<Int>(1, iq);
        auto work = workspace<T, 1>(lwork);
        auto iwork = workspace<Int, 3>(liwork);
        PYST_LAPACK(syevr, &jobz, &range, &uplo, &n, a, &lda, &vl, &vu, &il, &iu, &abstol, &found,
                    w, z, &ldz, isuppz, work, &lwork, iwork, &liwork, &info);
    }
    return info;
}

/** Generalized Hermitian-definite problem a v = w b v (sygvd / hegvd), lower triangles. */
template <class T>
Int sygvd(char jobz, Int n, T* a, Int lda, T* b, Int ldb, Real<T>* w) {
    Int info = 0;
    Int itype = 1;
    char uplo = 'L';
    Int lwork = -1;
    Int liwork = -1;
    T q{};
    Int iq = 0;
    if constexpr (is_complex_v<T>) {
        Int lrwork = -1;
        Real<T> rq = 0;
        PYST_LAPACK_SYHE(sygvd, hegvd, &itype, &jobz, &uplo, &n, a, &lda, b, &ldb, w, &q, &lwork,
                         &rq, &lrwork, &iq, &liwork, &info);
        lwork = query_size(q);
        lrwork = std::max<Int>(1, static_cast<Int>(rq));
        liwork = std::max<Int>(1, iq);
        auto work = workspace<T, 1>(lwork);
        auto rwork = workspace<Real<T>, 2>(lrwork);
        auto iwork = workspace<Int, 3>(liwork);
        PYST_LAPACK_SYHE(sygvd, hegvd, &itype, &jobz, &uplo, &n, a, &lda, b, &ldb, w, work, &lwork,
                         rwork, &lrwork, iwork, &liwork, &info);
    } else {
        PYST_LAPACK(sygvd, &itype, &jobz, &uplo, &n, a, &lda, b, &ldb, w, &q, &lwork, &iq, &liwork,
                    &info);
        lwork = query_size(q);
        liwork = std::max<Int>(1, iq);
        auto work = workspace<T, 1>(lwork);
        auto iwork = workspace<Int, 3>(liwork);
        PYST_LAPACK(sygvd, &itype, &jobz, &uplo, &n, a, &lda, b, &ldb, w, work, &lwork, iwork,
                    &liwork, &info);
    }
    return info;
}

/** Nonsymmetric eigenproblem (geev), right vectors only. For real T the eigenvalues come as
 * wr + i wi and complex pairs of vectors share two columns of vr. */
template <class T>
Int geev(char jobvr, Int n, T* a, Int lda, T* w_or_wr, Real<T>* wi, T* vr, Int ldvr) {
    Int info = 0;
    char jobvl = 'N';
    Int ldvl = 1;
    T vl{};
    Int lwork = -1;
    T q{};
    if constexpr (is_complex_v<T>) {
        auto rwork = workspace<Real<T>, 2>(2 * n);
        PYST_LAPACK(geev, &jobvl, &jobvr, &n, a, &lda, w_or_wr, &vl, &ldvl, vr, &ldvr, &q, &lwork,
                    rwork, &info);
        lwork = query_size(q);
        auto work = workspace<T, 1>(lwork);
        PYST_LAPACK(geev, &jobvl, &jobvr, &n, a, &lda, w_or_wr, &vl, &ldvl, vr, &ldvr, work, &lwork,
                    rwork, &info);
    } else {
        PYST_LAPACK(geev, &jobvl, &jobvr, &n, a, &lda, w_or_wr, wi, &vl, &ldvl, vr, &ldvr, &q,
                    &lwork, &info);
        lwork = query_size(q);
        auto work = workspace<T, 1>(lwork);
        PYST_LAPACK(geev, &jobvl, &jobvr, &n, a, &lda, w_or_wr, wi, &vl, &ldvl, vr, &ldvr, work,
                    &lwork, &info);
    }
    return info;
}

/** Generalized nonsymmetric eigenproblem (ggev): eigenvalues alpha / beta. For real T,
 * alpha = alphar + i alphai. */
template <class T>
Int ggev(char jobvr, Int n, T* a, Int lda, T* b, Int ldb, T* alpha, Real<T>* alphai, T* beta, T* vr,
         Int ldvr) {
    Int info = 0;
    char jobvl = 'N';
    Int ldvl = 1;
    T vl{};
    Int lwork = -1;
    T q{};
    if constexpr (is_complex_v<T>) {
        auto rwork = workspace<Real<T>, 2>(8 * n);
        PYST_LAPACK(ggev, &jobvl, &jobvr, &n, a, &lda, b, &ldb, alpha, beta, &vl, &ldvl, vr, &ldvr,
                    &q, &lwork, rwork, &info);
        lwork = query_size(q);
        auto work = workspace<T, 1>(lwork);
        PYST_LAPACK(ggev, &jobvl, &jobvr, &n, a, &lda, b, &ldb, alpha, beta, &vl, &ldvl, vr, &ldvr,
                    work, &lwork, rwork, &info);
    } else {
        PYST_LAPACK(ggev, &jobvl, &jobvr, &n, a, &lda, b, &ldb, alpha, alphai, beta, &vl, &ldvl, vr,
                    &ldvr, &q, &lwork, &info);
        lwork = query_size(q);
        auto work = workspace<T, 1>(lwork);
        PYST_LAPACK(ggev, &jobvl, &jobvr, &n, a, &lda, b, &ldb, alpha, alphai, beta, &vl, &ldvl, vr,
                    &ldvr, work, &lwork, &info);
    }
    return info;
}

/** Least squares by complete orthogonal factorization with column pivoting (gelsy); b has
 * max(m, n) rows. */
template <class T>
Int gelsy(Int m, Int n, Int nrhs, T* a, Int lda, T* b, Int ldb, Int* jpvt, Real<T> rcond,
          Int& rank) {
    Int info = 0;
    Int lwork = -1;
    T q{};
    if constexpr (is_complex_v<T>) {
        auto rwork = workspace<Real<T>, 2>(2 * n);
        PYST_LAPACK(gelsy, &m, &n, &nrhs, a, &lda, b, &ldb, jpvt, &rcond, &rank, &q, &lwork, rwork,
                    &info);
        lwork = query_size(q);
        auto work = workspace<T, 1>(lwork);
        PYST_LAPACK(gelsy, &m, &n, &nrhs, a, &lda, b, &ldb, jpvt, &rcond, &rank, work, &lwork,
                    rwork, &info);
    } else {
        PYST_LAPACK(gelsy, &m, &n, &nrhs, a, &lda, b, &ldb, jpvt, &rcond, &rank, &q, &lwork, &info);
        lwork = query_size(q);
        auto work = workspace<T, 1>(lwork);
        PYST_LAPACK(gelsy, &m, &n, &nrhs, a, &lda, b, &ldb, jpvt, &rcond, &rank, work, &lwork,
                    &info);
    }
    return info;
}

/** Least squares by the SVD (gelsd). */
template <class T>
Int gelsd(Int m, Int n, Int nrhs, T* a, Int lda, T* b, Int ldb, Real<T>* s, Real<T> rcond,
          Int& rank) {
    Int info = 0;
    Int lwork = -1;
    T q{};
    Int iq = 0;
    if constexpr (is_complex_v<T>) {
        Real<T> rq = 0;
        PYST_LAPACK(gelsd, &m, &n, &nrhs, a, &lda, b, &ldb, s, &rcond, &rank, &q, &lwork, &rq, &iq,
                    &info);
        lwork = query_size(q);
        auto rwork = workspace<Real<T>, 2>(std::max<Int>(1, static_cast<Int>(rq)));
        auto iwork = workspace<Int, 3>(std::max<Int>(1, iq));
        auto work = workspace<T, 1>(lwork);
        PYST_LAPACK(gelsd, &m, &n, &nrhs, a, &lda, b, &ldb, s, &rcond, &rank, work, &lwork, rwork,
                    iwork, &info);
    } else {
        PYST_LAPACK(gelsd, &m, &n, &nrhs, a, &lda, b, &ldb, s, &rcond, &rank, &q, &lwork, &iq,
                    &info);
        lwork = query_size(q);
        auto iwork = workspace<Int, 3>(std::max<Int>(1, iq));
        auto work = workspace<T, 1>(lwork);
        PYST_LAPACK(gelsd, &m, &n, &nrhs, a, &lda, b, &ldb, s, &rcond, &rank, work, &lwork, iwork,
                    &info);
    }
    return info;
}

/** Symmetric tridiagonal eigenproblem, the whole spectrum, by divide and conquer (stevd); d
 * gets the eigenvalues, e (n - 1 entries) is destroyed. */
template <class T>
Int stevd(char jobz, Int n, T* d, T* e, T* z, Int ldz) {
    static_assert(!is_complex_v<T>, "stevd takes a real tridiagonal matrix");
    Int info = 0;
    Int lwork = -1;
    Int liwork = -1;
    T q{};
    Int iq = 0;
    PYST_LAPACK(stevd, &jobz, &n, d, e, z, &ldz, &q, &lwork, &iq, &liwork, &info);
    lwork = query_size(q);
    liwork = std::max<Int>(1, iq);
    auto work = workspace<T, 1>(lwork);
    auto iwork = workspace<Int, 3>(liwork);
    PYST_LAPACK(stevd, &jobz, &n, d, e, z, &ldz, work, &lwork, iwork, &liwork, &info);
    return info;
}

/** Order from which heevd_split replaces heevd (measured: 1.1 times faster at 64, 3.3 times at
 * 1024). */
inline constexpr Int kSplitHeevd = 32;

/**
 * Complex Hermitian eigenproblem with vectors, lower triangle, in the three steps of heevd with
 * the tridiagonal one done in real arithmetic: hetrd to a real tridiagonal matrix, its real
 * eigenvectors by divide and conquer (stevd), and the reflectors applied to them (unmtr).
 * Accelerate's heevd spends most of its time in the complex tridiagonal step. The matrix is
 * scaled into the safe range first, as heevd does. The vectors overwrite a.
 */
template <class T>
Int heevd_split(Int n, T* a, Int lda, Real<T>* w) {
    using R = Real<T>;
    Int info = 0;
    char lower = 'L';
    // heevd's scaling: the largest magnitude of the lower triangle within [rmin, rmax].
    R anrm = 0;
    for (Int j = 0; j < n; ++j) {
        for (Int i = j; i < n; ++i) {
            R v = std::abs(a[i + j * lda]);
            anrm = v > anrm || v != v ? v : anrm;
        }
    }
    const R safmin = std::numeric_limits<R>::min();
    const R eps = std::numeric_limits<R>::epsilon() / 2;
    const R rmin = std::sqrt(safmin / eps);
    const R rmax = std::sqrt(1 / (safmin / eps));
    R sigma = 1;
    if (anrm > 0 && anrm < rmin) {
        sigma = rmin / anrm;
    } else if (anrm > rmax) {
        sigma = rmax / anrm;
    }
    if (sigma != 1) {
        for (Int j = 0; j < n; ++j) {
            for (Int i = j; i < n; ++i) {
                a[i + j * lda] *= sigma;
            }
        }
    }
    std::vector<R> d(static_cast<std::size_t>(n));
    std::vector<R> e(static_cast<std::size_t>(std::max<Int>(1, n - 1)));
    std::vector<T> tau(static_cast<std::size_t>(std::max<Int>(1, n - 1)));
    Int lwork = -1;
    T q{};
    PYST_LAPACK_SYHE(sytrd, hetrd, &lower, &n, a, &lda, d.data(), e.data(), tau.data(), &q, &lwork,
                     &info);
    lwork = query_size(q);
    PYST_LAPACK_SYHE(sytrd, hetrd, &lower, &n, a, &lda, d.data(), e.data(), tau.data(),
                     workspace<T, 1>(lwork), &lwork, &info);
    std::vector<R> zr(static_cast<std::size_t>(n) * static_cast<std::size_t>(n));
    info = stevd<R>('V', n, d.data(), e.data(), zr.data(), n);
    if (info > 0) {
        return info;
    }
    // The real vectors as complex columns of c, then c = Q c.
    std::vector<T> c(zr.size());
    for (std::size_t i = 0; i < zr.size(); ++i) {
        c[i] = T(zr[i]);
    }
    char left = 'L';
    char none = 'N';
    lwork = -1;
    PYST_LAPACK_SYHE(ormtr, unmtr, &left, &lower, &none, &n, &n, a, &lda, tau.data(), c.data(), &n,
                     &q, &lwork, &info);
    lwork = query_size(q);
    PYST_LAPACK_SYHE(ormtr, unmtr, &left, &lower, &none, &n, &n, a, &lda, tau.data(), c.data(), &n,
                     workspace<T, 1>(lwork), &lwork, &info);
    for (Int j = 0; j < n; ++j) {
        std::copy(c.begin() + static_cast<std::ptrdiff_t>(j) * n,
                  c.begin() + static_cast<std::ptrdiff_t>(j + 1) * n, a + j * lda);
    }
    for (Int i = 0; i < n; ++i) {
        w[i] = d[static_cast<std::size_t>(i)] / sigma;
    }
    return 0;
}

/** Hermitian eigenproblem, the whole spectrum, by divide and conquer (syevd / heevd) on the
 * lower triangle; with jobz 'V' the vectors overwrite a. */
template <class T>
Int syevd(char jobz, Int n, T* a, Int lda, Real<T>* w) {
    Int info = 0;
    char uplo = 'L';
    Int lwork = -1;
    Int liwork = -1;
    Int lrwork = -1;
    T q{};
    Int iq = 0;
    Real<T> rq = 0;
    // The workspace query costs a fifth of a 16 x 16 problem: its answer is reused for the same
    // problem shape, as in a batch.
    thread_local Int last_n = -1;
    thread_local Int last_lda = -1;
    thread_local char last_job = 0;
    thread_local Int last_lwork = 0;
    thread_local Int last_liwork = 0;
    thread_local Int last_lrwork = 0;
    bool known = last_n == n && last_lda == lda && last_job == jobz;
    if constexpr (is_complex_v<T>) {
        if (jobz == 'V' && n >= kSplitHeevd) {
            return heevd_split(n, a, lda, w);
        }
        if (!known) {
            PYST_LAPACK_SYHE(syevd, heevd, &jobz, &uplo, &n, a, &lda, w, &q, &lwork, &rq, &lrwork,
                             &iq, &liwork, &info);
            last_lwork = query_size(q);
            last_lrwork = std::max<Int>(1, static_cast<Int>(rq));
            last_liwork = std::max<Int>(1, iq);
        }
    } else if (!known) {
        PYST_LAPACK(syevd, &jobz, &uplo, &n, a, &lda, w, &q, &lwork, &iq, &liwork, &info);
        last_lwork = query_size(q);
        last_liwork = std::max<Int>(1, iq);
    }
    last_n = n;
    last_lda = lda;
    last_job = jobz;
    lwork = last_lwork;
    liwork = last_liwork;
    lrwork = last_lrwork;
    auto work = workspace<T, 1>(lwork);
    auto iwork = workspace<Int, 3>(liwork);
    if constexpr (is_complex_v<T>) {
        auto rwork = workspace<Real<T>, 2>(lrwork);
        PYST_LAPACK_SYHE(syevd, heevd, &jobz, &uplo, &n, a, &lda, w, work, &lwork, rwork, &lrwork,
                         iwork, &liwork, &info);
    } else {
        PYST_LAPACK(syevd, &jobz, &uplo, &n, a, &lda, w, work, &lwork, iwork, &liwork, &info);
    }
    return info;
}

/** Banded LU; ab holds 2 kl + ku + 1 rows (the first kl are workspace). */
template <class T>
Int gbtrf(Int n, Int kl, Int ku, T* ab, Int ldab, Int* ipiv) {
    Int info = 0;
    PYST_LAPACK(gbtrf, &n, &n, &kl, &ku, ab, &ldab, ipiv, &info);
    return info;
}

template <class T>
Int gbtrs(char trans, Int n, Int kl, Int ku, Int nrhs, const T* ab, Int ldab, const Int* ipiv, T* b,
          Int ldb) {
    Int info = 0;
    PYST_LAPACK(gbtrs, &trans, &n, &kl, &ku, &nrhs, ab, &ldab, ipiv, b, &ldb, &info);
    return info;
}

template <class T>
Real<T> gbcon(Int n, Int kl, Int ku, const T* ab, Int ldab, const Int* ipiv, Real<T> anorm) {
    Int info = 0;
    char norm = '1';
    Real<T> rcond = 0;
    if constexpr (is_complex_v<T>) {
        auto work = workspace<T, 1>(2 * n);
        auto rwork = workspace<Real<T>, 2>(n);
        PYST_LAPACK(gbcon, &norm, &n, &kl, &ku, ab, &ldab, ipiv, &anorm, &rcond, work, rwork,
                    &info);
    } else {
        auto work = workspace<T, 1>(3 * n);
        auto iwork = workspace<Int, 3>(n);
        PYST_LAPACK(gbcon, &norm, &n, &kl, &ku, ab, &ldab, ipiv, &anorm, &rcond, work, iwork,
                    &info);
    }
    return rcond;
}

/** Tridiagonal LU: dl, d, du are overwritten, du2 gets n - 2 entries. */
template <class T>
Int gttrf(Int n, T* dl, T* d, T* du, T* du2, Int* ipiv) {
    Int info = 0;
    PYST_LAPACK(gttrf, &n, dl, d, du, du2, ipiv, &info);
    return info;
}

template <class T>
Int gttrs(char trans, Int n, Int nrhs, const T* dl, const T* d, const T* du, const T* du2,
          const Int* ipiv, T* b, Int ldb) {
    Int info = 0;
    PYST_LAPACK(gttrs, &trans, &n, &nrhs, dl, d, du, du2, ipiv, b, &ldb, &info);
    return info;
}

template <class T>
Real<T> gtcon(Int n, const T* dl, const T* d, const T* du, const T* du2, const Int* ipiv,
              Real<T> anorm) {
    Int info = 0;
    char norm = '1';
    Real<T> rcond = 0;
    auto work = workspace<T, 1>(2 * n);
    if constexpr (is_complex_v<T>) {
        PYST_LAPACK(gtcon, &norm, &n, dl, d, du, du2, ipiv, &anorm, &rcond, work, &info);
    } else {
        auto iwork = workspace<Int, 3>(n);
        PYST_LAPACK(gtcon, &norm, &n, dl, d, du, du2, ipiv, &anorm, &rcond, work, iwork, &info);
    }
    return rcond;
}

/** Banded Cholesky of the lower band (kd + 1 rows). */
template <class T>
Int pbtrf(Int n, Int kd, T* ab, Int ldab) {
    Int info = 0;
    char uplo = 'L';
    PYST_LAPACK(pbtrf, &uplo, &n, &kd, ab, &ldab, &info);
    return info;
}

template <class T>
Int pbtrs(Int n, Int kd, Int nrhs, const T* ab, Int ldab, T* b, Int ldb) {
    Int info = 0;
    char uplo = 'L';
    PYST_LAPACK(pbtrs, &uplo, &n, &kd, &nrhs, ab, &ldab, b, &ldb, &info);
    return info;
}

template <class T>
Real<T> pbcon(Int n, Int kd, const T* ab, Int ldab, Real<T> anorm) {
    Int info = 0;
    char uplo = 'L';
    Real<T> rcond = 0;
    if constexpr (is_complex_v<T>) {
        auto work = workspace<T, 1>(2 * n);
        auto rwork = workspace<Real<T>, 2>(n);
        PYST_LAPACK(pbcon, &uplo, &n, &kd, ab, &ldab, &anorm, &rcond, work, rwork, &info);
    } else {
        auto work = workspace<T, 1>(3 * n);
        auto iwork = workspace<Int, 3>(n);
        PYST_LAPACK(pbcon, &uplo, &n, &kd, ab, &ldab, &anorm, &rcond, work, iwork, &info);
    }
    return rcond;
}

/** Tridiagonal L D Lᴴ of a positive definite matrix: d real (n), e the subdiagonal (n - 1). */
template <class T>
Int pttrf(Int n, Real<T>* d, T* e) {
    Int info = 0;
    PYST_LAPACK(pttrf, &n, d, e, &info);
    return info;
}

template <class T>
Int pttrs(Int n, Int nrhs, const Real<T>* d, const T* e, T* b, Int ldb) {
    Int info = 0;
    if constexpr (is_complex_v<T>) {
        char uplo = 'L';
        PYST_LAPACK(pttrs, &uplo, &n, &nrhs, d, e, b, &ldb, &info);
    } else {
        PYST_LAPACK(pttrs, &n, &nrhs, d, e, b, &ldb, &info);
    }
    return info;
}

template <class T>
Real<T> ptcon(Int n, const Real<T>* d, const T* e, Real<T> anorm) {
    Int info = 0;
    Real<T> rcond = 0;
    auto work = workspace<Real<T>, 4>(n);
    PYST_LAPACK(ptcon, &n, d, e, &anorm, &rcond, work, &info);
    return rcond;
}

/** Hermitian eigenproblem, the whole spectrum, by QR iteration (syev / heev); with jobz 'V' the
 * vectors overwrite a. */
template <class T>
Int syev(char jobz, char uplo, Int n, T* a, Int lda, Real<T>* w) {
    Int info = 0;
    Int lwork = -1;
    T q{};
    if constexpr (is_complex_v<T>) {
        auto rwork = workspace<Real<T>, 2>(std::max<Int>(1, 3 * n - 2));
        PYST_LAPACK_SYHE(syev, heev, &jobz, &uplo, &n, a, &lda, w, &q, &lwork, rwork, &info);
        lwork = query_size(q);
        auto work = workspace<T, 1>(lwork);
        PYST_LAPACK_SYHE(syev, heev, &jobz, &uplo, &n, a, &lda, w, work, &lwork, rwork, &info);
    } else {
        PYST_LAPACK(syev, &jobz, &uplo, &n, a, &lda, w, &q, &lwork, &info);
        lwork = query_size(q);
        auto work = workspace<T, 1>(lwork);
        PYST_LAPACK(syev, &jobz, &uplo, &n, a, &lda, w, work, &lwork, &info);
    }
    return info;
}

/**
 * Schur form a = vs t vsᴴ in place (gees; vs with jobvs 'V'). With sort 'S' the eigenvalues
 * that `select` accepts come first and sdim is their count; select may be nullptr for sort 'N'.
 * w gets the eigenvalues (complex T), or their real parts with the imaginary parts in wi (real
 * T; wi is not read for complex T).
 */
template <class T, class Select>
Int gees(char jobvs, char sort, Select select, Int n, T* a, Int lda, Int& sdim, T* w, Real<T>* wi,
         T* vs, Int ldvs) {
    Int info = 0;
    Int lwork = -1;
    T q{};
    auto bwork = workspace<__LAPACK_bool, 5>(std::max<Int>(n, 1));
    if constexpr (is_complex_v<T>) {
        auto rwork = workspace<Real<T>, 2>(std::max<Int>(n, 1));
        PYST_LAPACK(gees, &jobvs, &sort, select, &n, a, &lda, &sdim, w, vs, &ldvs, &q, &lwork,
                    rwork, bwork, &info);
        lwork = query_size(q);
        auto work = workspace<T, 1>(lwork);
        PYST_LAPACK(gees, &jobvs, &sort, select, &n, a, &lda, &sdim, w, vs, &ldvs, work, &lwork,
                    rwork, bwork, &info);
    } else {
        PYST_LAPACK(gees, &jobvs, &sort, select, &n, a, &lda, &sdim, w, wi, vs, &ldvs, &q, &lwork,
                    bwork, &info);
        lwork = query_size(q);
        auto work = workspace<T, 1>(lwork);
        PYST_LAPACK(gees, &jobvs, &sort, select, &n, a, &lda, &sdim, w, wi, vs, &ldvs, work, &lwork,
                    bwork, &info);
    }
    return info;
}

/**
 * Generalized Schur form a = vsl s vsrᴴ, b = vsl p vsrᴴ in place (gges, both sides with job
 * 'V'); sort and select as for gees. The eigenvalues are alpha / beta, with alpha = alpha +
 * i alphai for real T (alphai is not read for complex T).
 */
template <class T, class Select>
Int gges(char job, char sort, Select select, Int n, T* a, Int lda, T* b, Int ldb, Int& sdim,
         T* alpha, Real<T>* alphai, T* beta, T* vsl, Int ldvsl, T* vsr, Int ldvsr) {
    Int info = 0;
    Int lwork = -1;
    T q{};
    auto bwork = workspace<__LAPACK_bool, 5>(std::max<Int>(n, 1));
    if constexpr (is_complex_v<T>) {
        auto rwork = workspace<Real<T>, 2>(8 * std::max<Int>(n, 1));
        PYST_LAPACK(gges, &job, &job, &sort, select, &n, a, &lda, b, &ldb, &sdim, alpha, beta, vsl,
                    &ldvsl, vsr, &ldvsr, &q, &lwork, rwork, bwork, &info);
        lwork = query_size(q);
        auto work = workspace<T, 1>(lwork);
        PYST_LAPACK(gges, &job, &job, &sort, select, &n, a, &lda, b, &ldb, &sdim, alpha, beta, vsl,
                    &ldvsl, vsr, &ldvsr, work, &lwork, rwork, bwork, &info);
    } else {
        PYST_LAPACK(gges, &job, &job, &sort, select, &n, a, &lda, b, &ldb, &sdim, alpha, alphai,
                    beta, vsl, &ldvsl, vsr, &ldvsr, &q, &lwork, bwork, &info);
        lwork = query_size(q);
        auto work = workspace<T, 1>(lwork);
        PYST_LAPACK(gges, &job, &job, &sort, select, &n, a, &lda, b, &ldb, &sdim, alpha, alphai,
                    beta, vsl, &ldvsl, vsr, &ldvsr, work, &lwork, bwork, &info);
    }
    return info;
}

/** Reorder a complex Schur form t = q s qᴴ so that the selected eigenvalues come first
 * (trsen, job 'N', compq 'V'); m gets their count. */
template <class T>
Int trsen(const __LAPACK_bool* select, Int n, T* t, Int ldt, T* q, Int ldq, T* w, Int& m) {
    static_assert(is_complex_v<T>, "trsen is wrapped for complex Schur forms only");
    Int info = 0;
    char job = 'N';
    char compq = 'V';
    Int lwork = std::max<Int>(1, n);
    auto work = workspace<T, 1>(lwork);
    Real<T> s = 0;
    Real<T> sep = 0;
    PYST_LAPACK(trsen, &job, &compq, select, &n, t, &ldt, q, &ldq, w, &m, &s, &sep, work, &lwork,
                &info);
    return info;
}

/** All right eigenvectors of a complex upper triangular t (trevc, side 'R', howmny 'A') into
 * the n x n x. */
template <class T>
Int trevc(Int n, T* t, Int ldt, T* x, Int ldx) {
    static_assert(is_complex_v<T>, "trevc is wrapped for complex triangular matrices only");
    Int info = 0;
    Int m = 0;
    char side = 'R';
    char howmny = 'A';
    auto work = workspace<T, 1>(2 * std::max<Int>(n, 1));
    auto rwork = workspace<Real<T>, 2>(std::max<Int>(n, 1));
    PYST_LAPACK(trevc, &side, &howmny, nullptr, &n, t, &ldt, nullptr, &n, x, &ldx, &n, &m, work,
                rwork, &info);
    return info;
}

/** Solve op_a(a) x + isgn x op_b(b) = scale c for (quasi-)triangular a (m x m) and b (n x n),
 * c overwritten by x (trsyl). */
template <class T>
Int trsyl(char trana, char tranb, Int isgn, Int m, Int n, const T* a, Int lda, const T* b, Int ldb,
          T* c, Int ldc, Real<T>& scale) {
    Int info = 0;
    PYST_LAPACK(trsyl, &trana, &tranb, &isgn, &m, &n, a, &lda, b, &ldb, c, &ldc, &scale, &info);
    return info;
}

/** The same by the blocked, level-3 algorithm (trsyl3). */
template <class T>
Int trsyl3(char trana, char tranb, Int isgn, Int m, Int n, const T* a, Int lda, const T* b, Int ldb,
           T* c, Int ldc, Real<T>& scale) {
    Int info = 0;
    Int ldswork = -1;
    Real<T> query[2] = {0, 0};
    if constexpr (is_complex_v<T>) {
        PYST_LAPACK(trsyl3, &trana, &tranb, &isgn, &m, &n, a, &lda, b, &ldb, c, &ldc, &scale, query,
                    &ldswork, &info);
        ldswork = std::max<Int>(2, static_cast<Int>(query[0]));
        auto swork = workspace<Real<T>, 2>(ldswork * std::max<Int>(2, static_cast<Int>(query[1])));
        PYST_LAPACK(trsyl3, &trana, &tranb, &isgn, &m, &n, a, &lda, b, &ldb, c, &ldc, &scale, swork,
                    &ldswork, &info);
    } else {
        Int liwork = -1;
        Int iquery = 0;
        PYST_LAPACK(trsyl3, &trana, &tranb, &isgn, &m, &n, a, &lda, b, &ldb, c, &ldc, &scale,
                    &iquery, &liwork, query, &ldswork, &info);
        liwork = std::max<Int>(1, iquery);
        ldswork = std::max<Int>(2, static_cast<Int>(query[0]));
        auto iwork = workspace<Int, 3>(liwork);
        auto swork = workspace<Real<T>, 2>(ldswork * std::max<Int>(2, static_cast<Int>(query[1])));
        PYST_LAPACK(trsyl3, &trana, &tranb, &isgn, &m, &n, a, &lda, b, &ldb, c, &ldc, &scale, iwork,
                    &liwork, swork, &ldswork, &info);
    }
    return info;
}

/** Hessenberg reduction (gehrd); tau has n - 1 entries. */
template <class T>
Int gehrd(Int n, Int ilo, Int ihi, T* a, Int lda, T* tau) {
    Int info = 0;
    Int lwork = -1;
    T q{};
    PYST_LAPACK(gehrd, &n, &ilo, &ihi, a, &lda, tau, &q, &lwork, &info);
    lwork = query_size(q);
    auto work = workspace<T, 1>(lwork);
    PYST_LAPACK(gehrd, &n, &ilo, &ihi, a, &lda, tau, work, &lwork, &info);
    return info;
}

/** The orthogonal (real) or unitary (complex) Q of gehrd's reflectors (orghr / unghr). */
template <class T>
Int orghr(Int n, Int ilo, Int ihi, T* a, Int lda, const T* tau) {
    Int info = 0;
    Int lwork = -1;
    T q{};
    auto call = [&](T* work) {
        if constexpr (std::is_same_v<T, float>) {
            sorghr_(&n, &ilo, &ihi, a, &lda, tau, work, &lwork, &info);
        } else if constexpr (std::is_same_v<T, double>) {
            dorghr_(&n, &ilo, &ihi, a, &lda, tau, work, &lwork, &info);
        } else if constexpr (std::is_same_v<T, std::complex<float>>) {
            cunghr_(&n, &ilo, &ihi, a, &lda, tau, work, &lwork, &info);
        } else {
            zunghr_(&n, &ilo, &ihi, a, &lda, tau, work, &lwork, &info);
        }
    };
    call(&q);
    lwork = query_size(q);
    call(workspace<T, 1>(lwork));
    return info;
}

/** Selected eigenpairs of a symmetric tridiagonal matrix by relatively robust representations
 * (stevr); range 'V' (vl < w <= vu) or 'I' (il..iu, 1-based); found gets the count. */
template <class T>
Int stevr(char jobz, char range, Int n, T* d, T* e, T vl, T vu, Int il, Int iu, Int& found, T* w,
          T* z, Int ldz) {
    static_assert(!is_complex_v<T>, "stevr takes a real tridiagonal matrix");
    Int info = 0;
    T abstol = 0;
    auto isuppz = workspace<Int, 4>(2 * std::max<Int>(1, n));
    Int lwork = -1;
    Int liwork = -1;
    T q{};
    Int iq = 0;
    PYST_LAPACK(stevr, &jobz, &range, &n, d, e, &vl, &vu, &il, &iu, &abstol, &found, w, z, &ldz,
                isuppz, &q, &lwork, &iq, &liwork, &info);
    lwork = query_size(q);
    liwork = std::max<Int>(1, iq);
    auto work = workspace<T, 1>(lwork);
    auto iwork = workspace<Int, 3>(liwork);
    PYST_LAPACK(stevr, &jobz, &range, &n, d, e, &vl, &vu, &il, &iu, &abstol, &found, w, z, &ldz,
                isuppz, work, &lwork, iwork, &liwork, &info);
    return info;
}

#undef PYST_LAPACK
#undef PYST_LAPACK_SYHE

} // namespace pyst::linalg::lapack
