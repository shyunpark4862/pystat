// SPDX-License-Identifier: MIT
/**
 * @file
 * Typed wrappers over Accelerate's LAPACK for float, double and their complex types, with the
 * workspace of each call allocated inside. Matrices are column-major with leading dimension lda.
 */

#pragma once

#include <algorithm>
#include <complex>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <Accelerate/Accelerate.h>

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

template <class T>
inline constexpr bool kComplex = !std::is_same_v<T, Real<T>>;

/** A per-thread workspace of at least n elements, reused across calls (slot tells uses apart). */
template <class U, int Slot = 0>
U* workspace(Int n) {
    thread_local std::vector<U> buffer;
    if (static_cast<Int>(buffer.size()) < n) {
        buffer.resize(static_cast<std::size_t>(n));
    }
    return buffer.data();
}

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
    T* work = workspace<T, 1>(lwork);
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
    Real<T>* work = workspace<Real<T>, 4>(2 * n);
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
        if (kComplex<T> && hermitian) {
            PYST_LAPACK_SYHE(sytrf, hetrf, &uplo, &n, a, &lda, ipiv, work, &lwork, &info);
        } else {
            PYST_LAPACK(sytrf, &uplo, &n, a, &lda, ipiv, work, &lwork, &info);
        }
    };
    call(&query);
    lwork = std::max<Int>(1, static_cast<Int>(std::real(query)));
    T* work = workspace<T, 1>(lwork);
    call(work);
    return info;
}

template <class T>
Int sytrs(bool hermitian, char uplo, Int n, Int nrhs, const T* a, Int lda, const Int* ipiv, T* b,
          Int ldb) {
    Int info = 0;
    if (kComplex<T> && hermitian) {
        PYST_LAPACK_SYHE(sytrs, hetrs, &uplo, &n, &nrhs, a, &lda, ipiv, b, &ldb, &info);
    } else {
        PYST_LAPACK(sytrs, &uplo, &n, &nrhs, a, &lda, ipiv, b, &ldb, &info);
    }
    return info;
}

template <class T>
Int sytri(bool hermitian, char uplo, Int n, T* a, Int lda, const Int* ipiv) {
    Int info = 0;
    T* work = workspace<T, 1>(std::max<Int>(1, 2 * n));
    if (kComplex<T> && hermitian) {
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
    if constexpr (kComplex<T>) {
        T* work = workspace<T, 1>(2 * n);
        Real<T>* rwork = workspace<Real<T>, 2>(2 * n);
        PYST_LAPACK(gecon, &norm, &n, a, &lda, &anorm, &rcond, work, rwork, &info);
    } else {
        T* work = workspace<T, 1>(4 * n);
        Int* iwork = workspace<Int, 3>(n);
        PYST_LAPACK(gecon, &norm, &n, a, &lda, &anorm, &rcond, work, iwork, &info);
    }
    return rcond;
}

/** The same after potrf. */
template <class T>
Real<T> pocon(char uplo, Int n, const T* a, Int lda, Real<T> anorm) {
    Int info = 0;
    Real<T> rcond = 0;
    if constexpr (kComplex<T>) {
        T* work = workspace<T, 1>(2 * n);
        Real<T>* rwork = workspace<Real<T>, 2>(n);
        PYST_LAPACK(pocon, &uplo, &n, a, &lda, &anorm, &rcond, work, rwork, &info);
    } else {
        T* work = workspace<T, 1>(3 * n);
        Int* iwork = workspace<Int, 3>(n);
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
    if constexpr (kComplex<T>) {
        T* work = workspace<T, 1>(2 * n);
        if (hermitian) {
            PYST_LAPACK_SYHE(sycon, hecon, &uplo, &n, a, &lda, ipiv, &anorm, &rcond, work, &info);
        } else {
            PYST_LAPACK(sycon, &uplo, &n, a, &lda, ipiv, &anorm, &rcond, work, &info);
        }
    } else {
        T* work = workspace<T, 1>(2 * n);
        Int* iwork = workspace<Int, 3>(n);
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
    if constexpr (kComplex<T>) {
        T* work = workspace<T, 1>(2 * n);
        Real<T>* rwork = workspace<Real<T>, 2>(n);
        PYST_LAPACK(trcon, &norm, &uplo, &diag, &n, a, &lda, &rcond, work, rwork, &info);
    } else {
        T* work = workspace<T, 1>(3 * n);
        Int* iwork = workspace<Int, 3>(n);
        PYST_LAPACK(trcon, &norm, &uplo, &diag, &n, a, &lda, &rcond, work, iwork, &info);
    }
    return rcond;
}

/** Size of the optimal workspace that a query (lwork = -1) wrote to `query`. */
template <class T>
Int query_size(T query) {
    return std::max<Int>(1, static_cast<Int>(std::real(query)));
}

/** Householder QR; tau has min(m, n) entries. */
template <class T>
Int geqrf(Int m, Int n, T* a, Int lda, T* tau) {
    Int info = 0;
    Int lwork = -1;
    T q{};
    PYST_LAPACK(geqrf, &m, &n, a, &lda, tau, &q, &lwork, &info);
    lwork = query_size(q);
    T* work = workspace<T, 1>(lwork);
    PYST_LAPACK(geqrf, &m, &n, a, &lda, tau, work, &lwork, &info);
    return info;
}

/** Column-pivoted QR; jpvt must be zero on entry (all columns free). */
template <class T>
Int geqp3(Int m, Int n, T* a, Int lda, Int* jpvt, T* tau) {
    Int info = 0;
    Int lwork = -1;
    T q{};
    if constexpr (kComplex<T>) {
        Real<T>* rwork = workspace<Real<T>, 2>(2 * n);
        PYST_LAPACK(geqp3, &m, &n, a, &lda, jpvt, tau, &q, &lwork, rwork, &info);
        lwork = query_size(q);
        T* work = workspace<T, 1>(lwork);
        PYST_LAPACK(geqp3, &m, &n, a, &lda, jpvt, tau, work, &lwork, rwork, &info);
    } else {
        PYST_LAPACK(geqp3, &m, &n, a, &lda, jpvt, tau, &q, &lwork, &info);
        lwork = query_size(q);
        T* work = workspace<T, 1>(lwork);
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
    Int* iwork = workspace<Int, 3>(8 * mn);
    T q{};
    // The workspace query costs as much as a small SVD: reuse its answer for the same problem
    // shape, as in a batch.
    thread_local Int last_m = -1;
    thread_local Int last_n = -1;
    thread_local char last_job = 0;
    thread_local Int last_lwork = 0;
    bool known = last_m == m && last_n == n && last_job == jobz && lda == m;
    if constexpr (kComplex<T>) {
        Int mx = std::max(m, n);
        Int lrwork =
            jobz == 'N' ? 7 * mn : std::max(5 * mn * mn + 5 * mn, 2 * mx * mn + 2 * mn * mn + mn);
        Real<T>* rwork = workspace<Real<T>, 2>(std::max<Int>(1, lrwork));
        if (known) {
            lwork = last_lwork;
        } else {
            PYST_LAPACK(gesdd, &jobz, &m, &n, a, &lda, s, u, &ldu, vt, &ldvt, &q, &lwork, rwork,
                        iwork, &info);
            lwork = query_size(q);
        }
        T* work = workspace<T, 1>(lwork);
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
        T* work = workspace<T, 1>(lwork);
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
    if constexpr (kComplex<T>) {
        Real<T>* rwork = workspace<Real<T>, 2>(5 * std::min(m, n));
        PYST_LAPACK(gesvd, &job, &job, &m, &n, a, &lda, s, u, &ldu, vt, &ldvt, &q, &lwork, rwork,
                    &info);
        lwork = query_size(q);
        T* work = workspace<T, 1>(lwork);
        PYST_LAPACK(gesvd, &job, &job, &m, &n, a, &lda, s, u, &ldu, vt, &ldvt, work, &lwork, rwork,
                    &info);
    } else {
        PYST_LAPACK(gesvd, &job, &job, &m, &n, a, &lda, s, u, &ldu, vt, &ldvt, &q, &lwork, &info);
        lwork = query_size(q);
        T* work = workspace<T, 1>(lwork);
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
    Int* isuppz = workspace<Int, 4>(2 * std::max<Int>(1, n));
    Int lwork = -1;
    Int liwork = -1;
    T q{};
    Int iq = 0;
    if constexpr (kComplex<T>) {
        Int lrwork = -1;
        Real<T> rq = 0;
        PYST_LAPACK_SYHE(syevr, heevr, &jobz, &range, &uplo, &n, a, &lda, &vl, &vu, &il, &iu,
                         &abstol, &found, w, z, &ldz, isuppz, &q, &lwork, &rq, &lrwork, &iq,
                         &liwork, &info);
        lwork = query_size(q);
        lrwork = std::max<Int>(1, static_cast<Int>(rq));
        liwork = std::max<Int>(1, iq);
        T* work = workspace<T, 1>(lwork);
        Real<T>* rwork = workspace<Real<T>, 2>(lrwork);
        Int* iwork = workspace<Int, 3>(liwork);
        PYST_LAPACK_SYHE(syevr, heevr, &jobz, &range, &uplo, &n, a, &lda, &vl, &vu, &il, &iu,
                         &abstol, &found, w, z, &ldz, isuppz, work, &lwork, rwork, &lrwork, iwork,
                         &liwork, &info);
    } else {
        PYST_LAPACK(syevr, &jobz, &range, &uplo, &n, a, &lda, &vl, &vu, &il, &iu, &abstol, &found,
                    w, z, &ldz, isuppz, &q, &lwork, &iq, &liwork, &info);
        lwork = query_size(q);
        liwork = std::max<Int>(1, iq);
        T* work = workspace<T, 1>(lwork);
        Int* iwork = workspace<Int, 3>(liwork);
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
    if constexpr (kComplex<T>) {
        Int lrwork = -1;
        Real<T> rq = 0;
        PYST_LAPACK_SYHE(sygvd, hegvd, &itype, &jobz, &uplo, &n, a, &lda, b, &ldb, w, &q, &lwork,
                         &rq, &lrwork, &iq, &liwork, &info);
        lwork = query_size(q);
        lrwork = std::max<Int>(1, static_cast<Int>(rq));
        liwork = std::max<Int>(1, iq);
        T* work = workspace<T, 1>(lwork);
        Real<T>* rwork = workspace<Real<T>, 2>(lrwork);
        Int* iwork = workspace<Int, 3>(liwork);
        PYST_LAPACK_SYHE(sygvd, hegvd, &itype, &jobz, &uplo, &n, a, &lda, b, &ldb, w, work, &lwork,
                         rwork, &lrwork, iwork, &liwork, &info);
    } else {
        PYST_LAPACK(sygvd, &itype, &jobz, &uplo, &n, a, &lda, b, &ldb, w, &q, &lwork, &iq, &liwork,
                    &info);
        lwork = query_size(q);
        liwork = std::max<Int>(1, iq);
        T* work = workspace<T, 1>(lwork);
        Int* iwork = workspace<Int, 3>(liwork);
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
    if constexpr (kComplex<T>) {
        Real<T>* rwork = workspace<Real<T>, 2>(2 * n);
        PYST_LAPACK(geev, &jobvl, &jobvr, &n, a, &lda, w_or_wr, &vl, &ldvl, vr, &ldvr, &q, &lwork,
                    rwork, &info);
        lwork = query_size(q);
        T* work = workspace<T, 1>(lwork);
        PYST_LAPACK(geev, &jobvl, &jobvr, &n, a, &lda, w_or_wr, &vl, &ldvl, vr, &ldvr, work, &lwork,
                    rwork, &info);
    } else {
        PYST_LAPACK(geev, &jobvl, &jobvr, &n, a, &lda, w_or_wr, wi, &vl, &ldvl, vr, &ldvr, &q,
                    &lwork, &info);
        lwork = query_size(q);
        T* work = workspace<T, 1>(lwork);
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
    if constexpr (kComplex<T>) {
        Real<T>* rwork = workspace<Real<T>, 2>(8 * n);
        PYST_LAPACK(ggev, &jobvl, &jobvr, &n, a, &lda, b, &ldb, alpha, beta, &vl, &ldvl, vr, &ldvr,
                    &q, &lwork, rwork, &info);
        lwork = query_size(q);
        T* work = workspace<T, 1>(lwork);
        PYST_LAPACK(ggev, &jobvl, &jobvr, &n, a, &lda, b, &ldb, alpha, beta, &vl, &ldvl, vr, &ldvr,
                    work, &lwork, rwork, &info);
    } else {
        PYST_LAPACK(ggev, &jobvl, &jobvr, &n, a, &lda, b, &ldb, alpha, alphai, beta, &vl, &ldvl, vr,
                    &ldvr, &q, &lwork, &info);
        lwork = query_size(q);
        T* work = workspace<T, 1>(lwork);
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
    if constexpr (kComplex<T>) {
        Real<T>* rwork = workspace<Real<T>, 2>(2 * n);
        PYST_LAPACK(gelsy, &m, &n, &nrhs, a, &lda, b, &ldb, jpvt, &rcond, &rank, &q, &lwork, rwork,
                    &info);
        lwork = query_size(q);
        T* work = workspace<T, 1>(lwork);
        PYST_LAPACK(gelsy, &m, &n, &nrhs, a, &lda, b, &ldb, jpvt, &rcond, &rank, work, &lwork,
                    rwork, &info);
    } else {
        PYST_LAPACK(gelsy, &m, &n, &nrhs, a, &lda, b, &ldb, jpvt, &rcond, &rank, &q, &lwork, &info);
        lwork = query_size(q);
        T* work = workspace<T, 1>(lwork);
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
    if constexpr (kComplex<T>) {
        Real<T> rq = 0;
        PYST_LAPACK(gelsd, &m, &n, &nrhs, a, &lda, b, &ldb, s, &rcond, &rank, &q, &lwork, &rq, &iq,
                    &info);
        lwork = query_size(q);
        Real<T>* rwork = workspace<Real<T>, 2>(std::max<Int>(1, static_cast<Int>(rq)));
        Int* iwork = workspace<Int, 3>(std::max<Int>(1, iq));
        T* work = workspace<T, 1>(lwork);
        PYST_LAPACK(gelsd, &m, &n, &nrhs, a, &lda, b, &ldb, s, &rcond, &rank, work, &lwork, rwork,
                    iwork, &info);
    } else {
        PYST_LAPACK(gelsd, &m, &n, &nrhs, a, &lda, b, &ldb, s, &rcond, &rank, &q, &lwork, &iq,
                    &info);
        lwork = query_size(q);
        Int* iwork = workspace<Int, 3>(std::max<Int>(1, iq));
        T* work = workspace<T, 1>(lwork);
        PYST_LAPACK(gelsd, &m, &n, &nrhs, a, &lda, b, &ldb, s, &rcond, &rank, work, &lwork, iwork,
                    &info);
    }
    return info;
}

/** Hermitian eigenproblem, the whole spectrum, by divide and conquer (syevd / heevd) on the
 * lower triangle; with jobz 'V' the vectors overwrite a. */
template <class T>
Int syevd(char jobz, Int n, T* a, Int lda, Real<T>* w) {
    Int info = 0;
    char uplo = 'L';
    Int lwork = -1;
    Int liwork = -1;
    T q{};
    Int iq = 0;
    if constexpr (kComplex<T>) {
        Int lrwork = -1;
        Real<T> rq = 0;
        PYST_LAPACK_SYHE(syevd, heevd, &jobz, &uplo, &n, a, &lda, w, &q, &lwork, &rq, &lrwork, &iq,
                         &liwork, &info);
        lwork = query_size(q);
        lrwork = std::max<Int>(1, static_cast<Int>(rq));
        liwork = std::max<Int>(1, iq);
        T* work = workspace<T, 1>(lwork);
        Real<T>* rwork = workspace<Real<T>, 2>(lrwork);
        Int* iwork = workspace<Int, 3>(liwork);
        PYST_LAPACK_SYHE(syevd, heevd, &jobz, &uplo, &n, a, &lda, w, work, &lwork, rwork, &lrwork,
                         iwork, &liwork, &info);
    } else {
        PYST_LAPACK(syevd, &jobz, &uplo, &n, a, &lda, w, &q, &lwork, &iq, &liwork, &info);
        lwork = query_size(q);
        liwork = std::max<Int>(1, iq);
        T* work = workspace<T, 1>(lwork);
        Int* iwork = workspace<Int, 3>(liwork);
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
    if constexpr (kComplex<T>) {
        T* work = workspace<T, 1>(2 * n);
        Real<T>* rwork = workspace<Real<T>, 2>(n);
        PYST_LAPACK(gbcon, &norm, &n, &kl, &ku, ab, &ldab, ipiv, &anorm, &rcond, work, rwork,
                    &info);
    } else {
        T* work = workspace<T, 1>(3 * n);
        Int* iwork = workspace<Int, 3>(n);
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
    T* work = workspace<T, 1>(2 * n);
    if constexpr (kComplex<T>) {
        PYST_LAPACK(gtcon, &norm, &n, dl, d, du, du2, ipiv, &anorm, &rcond, work, &info);
    } else {
        Int* iwork = workspace<Int, 3>(n);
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
    if constexpr (kComplex<T>) {
        T* work = workspace<T, 1>(2 * n);
        Real<T>* rwork = workspace<Real<T>, 2>(n);
        PYST_LAPACK(pbcon, &uplo, &n, &kd, ab, &ldab, &anorm, &rcond, work, rwork, &info);
    } else {
        T* work = workspace<T, 1>(3 * n);
        Int* iwork = workspace<Int, 3>(n);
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
    if constexpr (kComplex<T>) {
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
    Real<T>* work = workspace<Real<T>, 4>(n);
    PYST_LAPACK(ptcon, &n, d, e, &anorm, &rcond, work, &info);
    return rcond;
}

#undef PYST_LAPACK
#undef PYST_LAPACK_SYHE

} // namespace pyst::linalg::lapack
