// SPDX-License-Identifier: MIT
/**
 * @file
 * Dense linear algebra on stacks of matrices (docs/design/linalg.md). Every function works on the
 * last two axes and broadcasts over the leading ones; errors name the failing matrix of a batch.
 */

#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "array/ndarray.hpp"

namespace pyst::linalg {

/** The structure argument of solve and inv. */
enum class Structure { General, Symmetric, Hermitian, PositiveDefinite, Lower, Upper };

/** Parse a structure name; ValueError for an unknown one. */
Structure parse_structure(const std::string& name, const char* function);

/** Reciprocal condition numbers seen in one call, for ConditioningWarning. */
struct Conditioning {
    std::int64_t nearly_singular = 0;
    std::int64_t total = 0;
    double smallest = std::numeric_limits<double>::infinity();
};

NDArray solve(const NDArray& a, const NDArray& b, Structure structure, bool transpose,
              bool unit_diagonal, Conditioning& conditioning);

NDArray inv(const NDArray& a, Structure structure, Conditioning& conditioning);

/** Determinant, shape `a.shape[:-2]`. */
NDArray det(const NDArray& a);

/** Sign (unit modulus for complex input, 0 when singular) and log |det|. */
void logdet(const NDArray& a, NDArray& sign, NDArray& log_abs_det);

/** LU with partial pivoting, a[perm] = l @ u; with `packed`, `l` holds both factors and `u` is
 * left empty. */
void lu(const NDArray& a, bool packed, NDArray& l, NDArray& u, NDArray& perm);

NDArray lu_solve(const NDArray& lu, const NDArray& perm, const NDArray& b, bool transpose);

/** Cholesky factor, lower (a = c cᴴ) or upper (a = cᴴ c). */
NDArray cholesky(const NDArray& a, bool upper);

/** Pivoted Cholesky of a positive semidefinite matrix: a[perm][:, perm] = c cᴴ. */
void cholesky_pivoted(const NDArray& a, bool upper, NDArray& c, NDArray& perm, NDArray& rank);

NDArray cholesky_solve(const NDArray& c, const NDArray& b, bool upper);

/** Sum of diagonal k (0 the main diagonal, k > 0 above it) over the last two axes. */
NDArray trace(const NDArray& a, std::int64_t k);

/** What qr returns: thin factors, the full square Q, or R alone. */
enum class QrMode { Reduced, Complete, R };

/** QR: a = q r, or a[:, perm] = q r with column pivoting (perm empty otherwise; q empty in
 * mode R). */
void qr(const NDArray& a, QrMode mode, bool pivoting, NDArray& q, NDArray& r, NDArray& perm);

/** SVD a = u diag(s) vh; with `vectors` false only s. Signs follow the rule of section 3. */
void svd(const NDArray& a, bool full, bool vectors, NDArray& u, NDArray& s, NDArray& vh);

/** A subset of eigenvalues of a Hermitian problem: by ascending index [first, last) or by value
 * (low, high]. */
struct EigRange {
    bool by_index = false;
    bool by_value = false;
    std::int64_t first = 0;
    std::int64_t last = 0;
    double low = 0;
    double high = 0;
};

/** Eigenvalues w and right eigenvectors v (columns) of a, or of the pencil (a, b) when b is not
 * null. Hermitian problems give real ascending w; others complex w and v. */
void eig(const NDArray& a, const NDArray* b, bool hermitian, bool vectors, const EigRange& range,
         NDArray& w, NDArray& v);

/** Least squares min ||a x - b||₂ with the minimum-norm solution for rank-deficient a; rtol < 0
 * selects the default. */
void least_squares(const NDArray& a, const NDArray& b, double rtol, bool use_svd, NDArray& x,
                   NDArray& rank);

/** The default relative tolerance of rank decisions: max(M, N) times the dtype's epsilon. */
double default_rtol(const NDArray& a);

NDArray rank(const NDArray& a, double rtol, bool hermitian);

NDArray pinv(const NDArray& a, double rtol, bool hermitian);

/** Matrix norms: ord 1, 2 or inf (as 1, 2, 0 with inf = true), "fro" or "nuc". */
enum class MatrixOrd { One, Two, Inf, Fro, Nuc };

NDArray matrix_norm(const NDArray& a, MatrixOrd ord, bool keepdims);

/**
 * Vector p-norm over `axes`, or over all axes with `all_axes`; p = inf for the largest magnitude.
 *
 * @pre p > 0, and `axes` are distinct axes of x in the range 0 .. ndim - 1.
 */
NDArray vector_norm(const NDArray& x, double p, const std::vector<int>& axes, bool all_axes,
                    bool keepdims);

/** Condition number in the 2-norm (from singular values), or ord 1, inf or "fro" exactly from
 * the inverse; `estimate` gives the 1-norm LAPACK estimate after LU. */
NDArray cond(const NDArray& a, MatrixOrd ord, bool estimate);

/** Vector products of 3-vectors along `axis`, broadcasting. */
NDArray cross(const NDArray& a, const NDArray& b, int axis);

/** Kronecker products of the last two axes. */
NDArray kron(const NDArray& a, const NDArray& b);

/** The block-diagonal matrix of the given matrices (leading axes broadcast). */
NDArray block_diag(const std::vector<NDArray>& blocks);

/** Toeplitz matrix of first column c and first row r (r[0] not read; conj(c) without r). */
NDArray toeplitz(const NDArray& c, const NDArray* r);

/** Circulant matrix of first column c. */
NDArray circulant(const NDArray& c);

/** Hankel matrix of first column c and last row r (r[0] not read; zeros without r). */
NDArray hankel(const NDArray& c, const NDArray* r);

/** a^power by repeated squaring; a negative power inverts first. */
NDArray matrix_power(const NDArray& a, std::int64_t power, Conditioning& conditioning);

/** Bunch–Kaufman: a[perm][:, perm] = l d lᴴ (lᵀ when not Hermitian), l unit lower
 * triangular, d block diagonal with 1 x 1 and 2 x 2 blocks. */
void ldl(const NDArray& a, bool hermitian, NDArray& l, NDArray& d, NDArray& perm);

/** The Cholesky factor of a ± v vᴴ from the factor c of a, in O(n²). */
NDArray cholesky_update(const NDArray& c, const NDArray& v, bool downdate, bool upper);

/** Banded systems in LAPACK band storage ab[upper + i - j, j] = a[i, j]. */
NDArray solve_banded(const NDArray& ab, const NDArray& b, std::int64_t lower, std::int64_t upper,
                     bool positive_definite, Conditioning& conditioning);

/** Toeplitz systems by Levinson's recursion; `conditioning` collects |1 - ef eg|. */
NDArray solve_toeplitz(const NDArray& c, const NDArray& r, const NDArray& b,
                       Conditioning& conditioning);

/** Rank-one update: the factors of a + u vᴴ from those of a (complete or thin). */
void qr_update(const NDArray& q, const NDArray& r, const NDArray& u, const NDArray& v,
               NDArray& q_out, NDArray& r_out);

/** Insert rows (axis 0) or columns (axis 1) x before index k. */
void qr_insert(const NDArray& q, const NDArray& r, const NDArray& x, std::int64_t k, int axis,
               NDArray& q_out, NDArray& r_out);

/** Delete `count` rows (axis 0) or columns (axis 1) from index k on. */
void qr_delete(const NDArray& q, const NDArray& r, std::int64_t k, std::int64_t count, int axis,
               NDArray& q_out, NDArray& r_out);

/** The eigenvalue selection of schur and qz. */
enum class SchurSort { None, LeftHalfPlane, RightHalfPlane, InsideUnitCircle, OutsideUnitCircle };

SchurSort parse_sort(const std::string& name, const char* function);

/** a = q h qᴴ with h upper Hessenberg. */
void hessenberg(const NDArray& a, NDArray& h, NDArray& q);

/** a = z t zᴴ: t quasi-triangular (real) or triangular (complex); the `count` selected
 * eigenvalues lead. */
void schur(const NDArray& a, bool complex_output, SchurSort sort, NDArray& t, NDArray& z,
           NDArray& count);

/** a = q aa zᴴ and b = q bb zᴴ, the `count` selected eigenvalues alpha / beta leading. */
void qz(const NDArray& a, const NDArray& b, bool complex_output, SchurSort sort, NDArray& aa,
        NDArray& bb, NDArray& q, NDArray& z, NDArray& count);

/** a = u p (right) or p u (left) with u of orthonormal rows or columns and p positive
 * semidefinite. */
void polar(const NDArray& a, bool left, NDArray& u, NDArray& p);

/** Orthonormal bases of the null space and the range of one matrix. */
NDArray null_space(const NDArray& a, double rtol);
NDArray column_space(const NDArray& a, double rtol);

/** Principal angles between the column spaces of a and b, ascending. */
NDArray subspace_angles(const NDArray& a, const NDArray& b);

/** The symmetric tridiagonal eigenproblem from its diagonal d and off-diagonal e. */
void eig_tridiagonal(const NDArray& d, const NDArray& e, bool vectors, const EigRange& range,
                     NDArray& w, NDArray& v);

/** The matrix exponential, principal square root and principal logarithm; real input gives
 * real output, nan where no real result exists. `hermitian` uses the eigendecomposition of the
 * lower triangle. */
NDArray expm(const NDArray& a, bool hermitian);
NDArray sqrtm(const NDArray& a, bool hermitian);
NDArray logm(const NDArray& a, bool hermitian);

/** a x + x b = c (Bartels–Stewart). */
NDArray solve_sylvester(const NDArray& a, const NDArray& b, const NDArray& c,
                        Conditioning& conditioning);

/** a x + x aᴴ + q = 0, or a x aᴴ - x + q = 0 with `discrete`. */
NDArray solve_lyapunov(const NDArray& a, const NDArray& q, bool discrete,
                       Conditioning& conditioning);

/** The stabilizing solution of the continuous or discrete algebraic Riccati equation;
 * `conditioning` collects the reciprocal condition numbers of the basis block u00. */
NDArray solve_riccati(const NDArray& a, const NDArray& b, const NDArray& q, const NDArray& r,
                      bool discrete, const NDArray* s, const NDArray* e,
                      Conditioning& conditioning);

} // namespace pyst::linalg
