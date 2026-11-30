// SPDX-License-Identifier: MIT
/**
 * @file
 * Helpers shared by the sparse factorizations, and the entry points of each kind's numeric
 * phase. Internal to cpp/sparse.
 */

#pragma once

#include <complex>
#include <cstdint>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "linalg/blas.hpp"
#include "linalg/element.hpp"
#include "linalg/lapack.hpp"
#include "sparse/factor.hpp"

namespace pyst::sparse::detail {

namespace blas = pyst::linalg::blas;
namespace lp = pyst::linalg::lapack;

using linalg::detail::conj_of;
using linalg::detail::is_complex;
using linalg::detail::to_array;
using linalg::detail::u;

/** The LinAlgError of an exactly singular matrix, which logdet turns into a zero determinant. */
class SingularError : public LinAlgError {
public:
    using LinAlgError::LinAlgError;
};

/** LinAlgError unless every stored value is finite: matrices that are factored must be finite
 * (conventions section 7). */
void check_finite(const NDArray& values, const char* function);

/** A postorder of the forest given by parent (-1 at the roots), children in increasing order:
 * post[k] is the k-th node. */
std::vector<std::int32_t> postorder(const std::vector<std::int64_t>& parent);

/** Relaxed amalgamation (CHOLMOD's defaults): a supernode merges into its parent when the merged
 * one has at most kRelaxCols[i] columns and explicit zeros below the share kRelaxZeros[i] of its
 * entries, for some i, or zeros below the last share at any width. */
inline constexpr std::int64_t kRelaxCols[3] = {4, 16, 48};
inline constexpr double kRelaxZeros[3] = {0.8, 0.1, 0.05};

/**
 * The boundaries `super` (first column of each supernode, then n) of the fundamental supernodes
 * of a postordered elimination tree `parent` with column counts `count` (entries of each column
 * of the factor, its diagonal included), each supernode merged into its parent by the relaxed
 * amalgamation rule when it is the parent's last child.
 */
std::vector<std::int64_t> relaxed_supernodes(const std::vector<std::int64_t>& super,
                                             const std::vector<std::int64_t>& parent,
                                             const std::vector<std::int64_t>& count);

/** The multifrontal LDL^H factorization of out.symbolic's matrix `a` into out's arrays. */
void ldlt_numeric(Factor& out, const SparseMatrix& a, const char* function);

/** Solve L D L^H x = b in place on `work` (n x k, row-major, the factor's numbering). */
void ldlt_solve(const Factor& f, NDArray& work, std::int64_t k);

/** The rows of both triangles of a in the factor's numbering and ||a||_inf, into f's LdltParts
 * (derive_parts). */
void ldlt_derive(Factor& f);

/**
 * r = b - a x in the factor's numbering, for b, x and r of n x k (row-major, the solve's dtype);
 * returns the largest normwise backward error ||r_c||_inf / (||a||_inf ||x_c||_inf +
 * ||b_c||_inf) over the columns c (0 for a zero denominator).
 */
double ldlt_residual(const Factor& f, const NDArray& b, const NDArray& x, NDArray& r);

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

/** Solve L U y = work (or U^H L^H y = work) in place; work is in pivot order. */
void lu_solve(const Factor& f, NDArray& work, std::int64_t k, bool transpose);

/** log|det| and the phase (sign) of det. */
void lu_logdet(const Factor& f, double& logabs, std::complex<double>& phase);

/** Stored entries of L and U. */
std::int64_t lu_nnz(const Factor& f);

/** The column ordering of a QR factorization of a (or of a^H when a is wide), postordered along
 * the column elimination tree. */
std::vector<std::int32_t> qr_ordering(const SparseMatrix& a, const std::string& ordering);

/** Multifrontal Householder QR of a (tall or square) or a^H (wide). */
void qr_numeric(Factor& out, const SparseMatrix& a, const char* function);

/** The least-squares or minimum-norm solution of a x = b (a^H x = b), in dtype d. */
NDArray qr_solve(const Factor& f, const NDArray& b, DType d, bool transpose);

/** log|det| and the phase of det for a square factored matrix. */
void qr_logdet(const Factor& f, double& logabs, std::complex<double>& phase);

/** Stored entries of the Householder vectors and of R. */
std::int64_t qr_nnz(const Factor& f);

/** ILU(0) or IC(0) of a (out.kind IncompleteLu or IncompleteCholesky). */
void incomplete_numeric(Factor& out, const SparseMatrix& a, const char* function);

/** Apply the incomplete factors' solve, with a^H for `transpose` (ILU only), in place (rows of
 * work in a's numbering). */
void incomplete_solve(const Factor& f, NDArray& work, std::int64_t k, bool transpose);

/** Stored entries of the incomplete factors. */
std::int64_t incomplete_nnz(const Factor& f);

} // namespace pyst::sparse::detail
