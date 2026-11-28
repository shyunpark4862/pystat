# Design of `pyst.linalg`

The scope is [docs/scope/linalg.md](../scope/linalg.md). This file fixes the call path shared by
the module's functions and the algorithm of each group. Sections are written when their group
lands.

## 1. Call path

- **Operands.** Matrix arguments are `pyst.ndarray`s with at least two dimensions; the last two
  are the matrix, the leading ones a batch that broadcasts between arguments. Anything else is a
  `TypeError` (other objects, strings) or a `ValueError` (fewer than two dimensions, wrong
  extents). A right-hand side `b` with one dimension is a single vector of length M, and the
  result then has one dimension; with two or more dimensions it is a stack `(..., M, K)`.
- **Dtypes.** `bool` and integer input is widened to `float64`; `float32`, `float64`,
  `complex64` and `complex128` are computed in their own precision. Several matrix arguments
  promote as in arithmetic.
- **Layout.** LAPACK is column-major. A C-order matrix read column-major is its transpose, so
  where the transpose serves as well it is factored as it lies, with one contiguous copy: `solve`
  and `inv` in the general structure factor `aᵀ` and solve with the transposed operator, `det`
  and `logdet` use `det(aᵀ) = det(a)`, and `cholesky` reads the lower triangle of a as the upper
  triangle of `conj(a)`, whose factor read back in C order is the lower factor of a. Elsewhere
  each matrix is copied into a column-major buffer and back.
- **Batches** run one matrix after another through Accelerate (BLAS and LAPACK), outside pystat's
  parallel regions (conventions section 8), so results do not depend on pystat's thread count.
- **Errors.** An exactly singular matrix, or one that is not positive definite where that is
  required, raises `pyst.LinAlgError`. In a batch the message names the matrix:
  `solve: matrix 3 of the batch is singular (U[2, 2] is zero); ...`.
- **ConditioningWarning.** A solve appends two probe vectors to the right-hand side (all ones and
  Higham's `(-1)^i (1 + i/(n − 1))`), which costs no extra pass over the factor:
  `‖A⁻¹x‖₁ / ‖x‖₁` is a lower bound of `‖A⁻¹‖₁` and so gives an upper bound of the reciprocal
  condition number in the 1-norm of the operator solved with. Only when that bound lies within a
  factor 100 of the machine epsilon of the computation dtype does the LAPACK estimator (`gecon`,
  `pocon`, `sycon`/`hecon`, `trcon`) decide; it costs as much as a third of a solve at n = 500.
  Below epsilon the result is returned with one warning per call: `solve: 1 of 1 matrices were
  nearly singular (smallest reciprocal condition number 3.1e-18) and the results may be
  inaccurate`. A warning is never false; a matrix on which the probes underestimate `‖A⁻¹‖₁` by
  more than the factor 100 can go unreported. `inv` uses the exact `‖a‖₁ ‖a⁻¹‖₁` from the
  computed inverse.
- **Right-hand sides** are padded with zero columns to at least 8: Accelerate's triangular solves
  take a path about three times faster from 8 columns on.
- **Results.** Multi-part results are named tuples whose classes live in
  `pyst.linalg.results`; the C++ functions call those classes. Permutations are `int64` index
  arrays. A result of shape `()` is a Python scalar.
- **Accuracy.** Linear algebra is held to normwise backward error (process section 5.2):
  `‖A x − b‖ / ((‖A‖ ‖x‖ + ‖b‖) n ε)` for solves and `‖A − F‖ / (‖A‖ n ε)` for a factorization
  F. `contracts/linalg.toml` states the bound of each function, and tests/linalg/test_accuracy.py
  checks it on random matrices of several sizes, conditionings and dtypes.

## 2. Square systems, inverses, determinants and the LU and Cholesky factors

- `solve(a, b, *, structure, transpose, unit_diagonal)`: `"general"` is LU with partial pivoting
  (`getrf`, `getrs`); `"symmetric"` and `"hermitian"` are Bunch–Kaufman (`sytrf`/`hetrf`; for real
  input both are `sytrf`); `"positive_definite"` is Cholesky (`potrf`); `"lower"` and `"upper"`
  are triangular solves (`trtrs`), with `unit_diagonal=True` taking the diagonal as ones.
  Structured matrices read the lower triangle only (symmetric, Hermitian, positive definite) or
  the named triangle. `transpose=True` solves with `aᵀ`, or `aᴴ` for complex input.
- `inv(a, *, structure)` uses the same factorizations: the general inverse solves `aᵀ` with the
  identity (faster than `getri` in Accelerate), the others use the inverse routines (`sytri`/
  `hetri`, `potri`, `trtri`); a symmetric or Hermitian inverse is mirrored from the computed
  triangle so that it is exactly symmetric.
- `det(a)` is the product of U's diagonal with the sign of the permutation, accumulated as a
  mantissa and a binary exponent so that it overflows only when the determinant does; a singular
  matrix gives 0. `logdet(a)` returns `LogDet(sign, logabsdet)`: the sign is ±1 (a unit complex
  number for complex input) and `(0, -inf)` for a singular matrix.
- `lu(a, *, packed)` factors rectangular matrices as `a[perm] = l @ u` with l unit lower
  trapezoidal (M × K) and u upper trapezoidal (K × N), K = min(M, N); `packed=True` returns
  `LUPacked(lu, perm)` with both factors in one M × N array, for `lu_solve`. A zero pivot is not
  an error for `lu`: the factorization exists.
- `lu_solve(lu, perm, b, *, transpose)` permutes b and runs the two triangular solves; `perm` must
  be a permutation of `0 .. M-1`.
- `cholesky(a, *, upper, pivoting)`: `potrf` on the lower triangle; the other triangle of the
  result is zero. `pivoting=True` is `pstrf` for positive semidefinite input and returns
  `CholeskyPivoted(c, perm, rank)` with `a[perm][:, perm] = c @ cᴴ` restricted to the leading
  `rank` columns of c, its tolerance n ε max(diag a).
- `cholesky_solve(c, b, *, upper)`: `potrs` with the factor.
- `trace(a, *, offset)` sums a diagonal in the order of its index.
