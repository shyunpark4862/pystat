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

#undef PYST_LAPACK
#undef PYST_LAPACK_SYHE

} // namespace pyst::linalg::lapack
