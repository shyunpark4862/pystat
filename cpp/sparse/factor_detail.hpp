// SPDX-License-Identifier: MIT
/**
 * @file
 * Helpers shared by the sparse factorizations: scalar traits and dtype dispatch, and the entry
 * points of the LDL^H factorization. Internal to cpp/sparse.
 */

#pragma once

#include <complex>
#include <cstdint>
#include <string>
#include <vector>

#include "linalg/lapack.hpp"
#include "sparse/factor.hpp"

namespace pyst::sparse::detail {

namespace lp = pyst::linalg::lapack;

template <class T>
constexpr bool kIsComplex = lp::kComplex<T>;

template <class T>
T conj_of(T v) {
    if constexpr (kIsComplex<T>) {
        return std::conj(v);
    } else {
        return v;
    }
}

/** v in the (equal or wider) type B. */
template <class B, class T>
B widen(T v) {
    using R = lp::Real<B>;
    if constexpr (kIsComplex<B> && kIsComplex<T>) {
        return B(static_cast<R>(v.real()), static_cast<R>(v.imag()));
    } else if constexpr (kIsComplex<B>) {
        return B(static_cast<R>(v), R(0));
    } else {
        return static_cast<B>(v);
    }
}

inline std::size_t u(std::int64_t i) {
    return static_cast<std::size_t>(i);
}

/** f.template operator()<T>() for the floating dtype d (float64 for anything else). */
template <class F>
decltype(auto) visit_float(DType d, F&& f) {
    switch (d) {
    case DType::Float32:
        return f.template operator()<float>();
    case DType::Complex64:
        return f.template operator()<std::complex<float>>();
    case DType::Complex128:
        return f.template operator()<std::complex<double>>();
    default:
        return f.template operator()<double>();
    }
}

/** The multifrontal LDL^H factorization of out.symbolic's matrix `a` into out's arrays. */
void ldlt_numeric(Factor& out, const SparseMatrix& a, const char* function);

/** Solve L D L^H x = b in place on `work` (n x k, row-major, the factor's numbering). */
void ldlt_solve(const Factor& f, NDArray& work, std::int64_t k);

/** log|det| and the sign (+1 or -1) of the factored matrix. */
void ldlt_logdet(const Factor& f, double& logabs, double& sign);

/** Stored entries of the LDL^H factors. */
std::int64_t ldlt_nnz(const Factor& f);

/** LU with partial pivoting of `a` with the column ordering in out.symbolic->perm. */
void lu_numeric(Factor& out, const SparseMatrix& a, const char* function);

/**
 * Multifrontal LU of `a` on out.symbolic's symmetric analysis (supernodes of a + a^T), into
 * out's LuParts; false, with out unchanged, when there is no such analysis or a pivot fails the
 * threshold test (the caller then factors column by column).
 */
bool lu_multifrontal(Factor& out, const SparseMatrix& a);

/** The fraction of the off-diagonal entries of square `a` whose transposed position is also
 * stored (1 for a pattern without off-diagonal entries). */
double pattern_symmetry(const SparseMatrix& a);

/** Solve L U y = work (or U^T L^T y = work) in place; work is in pivot order. */
void lu_solve(const Factor& f, NDArray& work, std::int64_t k, bool transpose);

/** log|det| and the phase (sign) of det. */
void lu_logdet(const Factor& f, double& logabs, std::complex<double>& phase);

/** Stored entries of L and U. */
std::int64_t lu_nnz(const Factor& f);

/** The column ordering of a QR factorization of a (or of a^H when a is wide). */
std::vector<std::int32_t> qr_ordering(const SparseMatrix& a, const std::string& ordering);

/** Householder QR of a (tall or square) or a^H (wide). */
void qr_numeric(Factor& out, const SparseMatrix& a, const char* function);

/** The least-squares or minimum-norm solution of a x = b (a^T x = b), in dtype d. */
NDArray qr_solve(const Factor& f, const NDArray& b, DType d, bool transpose);

/** log|det| and the phase of det for a square factored matrix. */
void qr_logdet(const Factor& f, double& logabs, std::complex<double>& phase);

/** Stored entries of V and R. */
std::int64_t qr_nnz(const Factor& f);

/** ILU(0) or IC(0) of a (out.kind IncompleteLu or IncompleteCholesky). */
void incomplete_numeric(Factor& out, const SparseMatrix& a, const char* function);

/** Apply the incomplete factors' solve in place (rows of work in a's numbering). */
void incomplete_solve(const Factor& f, NDArray& work, std::int64_t k, bool transpose);

/** Stored entries of the incomplete factors. */
std::int64_t incomplete_nnz(const Factor& f);

} // namespace pyst::sparse::detail
