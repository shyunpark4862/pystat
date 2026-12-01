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
- **Layout.** LAPACK is column-major. A C-order matrix read column-major is its transpose F = aᵀ,
  so where the transpose serves as well it is factored as it lies: `solve` and `inv` factor F in
  every structure (general: `getrf` of F and the transposed operator; symmetric, Hermitian and
  positive definite: the lower triangle of a is the upper triangle of F, which is a or, for
  Hermitian input, conj(a), solved on conjugated right-hand sides; lower and upper: the other
  triangle of F, used in place without a copy); `lu_solve` and `cholesky_solve` use the C-order
  factors in place the same way; `det` and `logdet` use `det(aᵀ) = det(a)`; `cholesky` reads the
  lower triangle of a as the upper triangle of `conj(a)`. The norm for the conditioning check
  is summed while the matrix is copied. Positive definite solves of C-order matrices below order
  1024 copy instead and factor the lower triangle, which Accelerate does faster there.
- **F-order input.** A stack of the computation dtype whose matrices are each column-major (an
  F-order matrix, a transposed C-order view; not broadcast) holds a itself when read
  column-major, and is factored as it lies, without the transposition into C order
  (conventions section 8: another layout may round differently, within the contracts, and is
  bit-identical across thread counts on its own): `solve` in every structure (general: `getrf`
  of a with `getrs` on a, aᵀ or aᴴ; symmetric, Hermitian and positive definite: the lower
  triangle of a as given, by `sytrf` or `potrf`; lower and upper: the named
  triangle in place), `inv` (general: aᵀ X = I gives X = (a⁻¹)ᵀ, which read in C order is a⁻¹;
  symmetric, Hermitian and positive definite from the lower triangle, mirrored, a Hermitian
  inverse conjugated; triangular inverses still transpose, since their result would need it),
  `det` and `logdet` (getrf of a), and `cholesky` with `output="upper"` (`potrf` of the lower
  triangle, whose factor read in C order is the upper one). Positive definite matrices from order
  2048 are transposed and factored as F = aᵀ by the recursive Cholesky below, as C-order ones are:
  there `potrf('L')` and a lower recursive variant are up to 40% slower at one or ten threads
  (measured at 2048 and 4096). `lu`, `qr` and the tall `svd` (sides
  above 16) copy it as it lies into the column-major buffer that a C-order matrix is transposed
  into, so they keep the bits of the C-order copy; the lower `cholesky` factor moves it into the
  output by the tiled transpose, as before. Elsewhere
  each matrix is copied into a column-major buffer and back by one transpose kernel (32 x 32
  tiles of 8 x 8 register blocks, walked by destination panels, parallel above 2¹⁸ elements;
  about 6 times faster than the naive loop at 4096²).
- **Padded workspaces.** Accelerate's factorizations slow down when the columns of the matrix
  they work on lie a multiple of 2 or 4 KiB apart (cache-set conflicts). Matrices are factored in
  workspaces whose columns are padded by 64 bytes (`padded_ld`), which gives the same bits:
  `getrf` (solve, inv, det, logdet, lu) where a column is a multiple of 4 KiB long, 10 to 30%
  faster at orders 512 to 4096 (other orders such as 640 and 768 lose up to 4% padded);
  `geqrf`, `geqp3` and `orgqr` (qr), `gesdd` (svd and the norms and condition numbers from
  singular values), `gehrd` (hessenberg), `gees` (schur, sqrtm, logm), `gges` (qz) and
  `geev`/`ggev` (eig of general matrices and pencils) and `pstrf` (pivoted `cholesky` above
  order 64) from columns of 2 KiB on, 5 to 35% faster, `geev` and `gees` up to 2.4 times at
  orders 512 and 1024 and `pstrf` 1.3 to 2 times at orders 256 to 2048 (measured at one and ten
  threads). `syevd` (eig of Hermitian matrices, whole spectrum) is padded from columns of
  8 KiB on: 1.1 to 1.7 times as fast at orders 1024 to 2048, with other bits than unpadded, and
  no faster below. `potrf` is left unpadded: padding slows it at most orders. `geqrf` and `orgqr` with padded columns were swept under
  libgmalloc outside the band of the blocked `geqrf` and on its panels without a write past an
  allocation.
- **Batches.** Matrices up to order 64 (and solves whose right-hand sides have at most 64
  columns) run in parallel blocks of about 2¹⁴ elements (the block size depends on n only);
  there Accelerate runs on the calling thread, and every matrix is
  computed by the same calls as in a serial loop, so the bits do not depend on the thread count.
  Larger matrices run one after another, with Accelerate's own threads, outside pystat's
  parallel regions (conventions section 8). An error names the lowest failing matrix of the
  batch, as in a serial loop.
- **GIL.** Every binding releases the GIL when its arrays hold 1024 elements or more.
- **Options.** A string option of another type than `str` is a `TypeError` and a string outside
  its set a `ValueError` naming the set; number options reject `bool`, integer options reject
  floats (conventions section 7). The readers are shared with `pyst.sparse`
  (`cpp/bind/linalg_args.hpp`).
- **Empty input** (0 x 0 matrices, empty batches) returns empty results without calling LAPACK
  or BLAS; `det` of an empty matrix is 1, `logdet` (1, 0) and `cond` 0 for every `ord` (both
  norms are 0).
- **Non-finite input.** A matrix argument that is factored, decomposed or solved with must be
  finite (the part that is read: a triangle for the structured solves): nan or inf raises
  `LinAlgError` naming the function, `solve: the matrix has nan or inf entries, which this
  function does not take; replace them with finite values first`. The scan precedes the
  factorization, since inf can give finite but meaningless results (a zero for an infinite
  pivot). Functions on given factors (`lu_solve`, `cholesky_solve`, the QR updates), products
  (`matrix_power` with n >= 0, `kron`), builders, norms and `trace` propagate nan as arithmetic
  does; so does a right-hand side.
- **Errors.** An exactly singular matrix or equation, or a matrix that is not positive definite
  where that is required, raises `pyst.LinAlgError` (conventions section 7, singular problems). In a batch the message names the matrix:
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
- **Right-hand sides** are padded with zero columns to at least 8 where Accelerate's solves take
  their faster path from 8 columns on: always for float64 (about three times faster at n = 1000),
  from order 512 for float32 and complex128, never for complex64 (there 8 columns cost more than
  3: 2.5 times as much for complex128 at n = 64).
- **Results.** Multi-part results are named tuples whose classes live in
  `pyst.linalg.results`; the C++ functions call those classes. Permutations are `int64` index
  arrays. A result of shape `()` is a Python scalar.
- **Accuracy.** Linear algebra is held to normwise backward error (process section 5.2):
  `‖A x − b‖ / ((‖A‖ ‖x‖ + ‖b‖) n ε)` for solves and `‖A − F‖ / (‖A‖ n ε)` for a factorization
  F. `contracts/linalg.toml` states the bound of each function, and tests/linalg/test_linalg_accuracy.py
  checks it on random matrices of several sizes, conditionings and dtypes and on hard ones
  (condition numbers up to 10/ε, graded, Hilbert, nearly singular, Kahan, Jordan blocks, clustered
  eigenvalues). Forward errors of solutions, eigenvalues and singular values against ball
  arithmetic or mpmath are divided by the condition number. The general inverse bounds the left
  residual `‖x a − I‖`, which solving `aᵀ xᵀ = I` controls; pivoted QR (`least_squares` with
  `method="qr"`) does not reveal the rank of Kahan's matrix, where only `"svd"` meets the bound.

## 2. Square systems, inverses, determinants and the LU and Cholesky factors

- `solve(a, b, *, structure="general", transpose=False, unit_diagonal=None)`: `"general"` is LU
  with partial pivoting
  (`getrf`, `getrs`); `"symmetric"` and `"hermitian"` are Bunch–Kaufman (`sytrf`/`hetrf`; for real
  input both are `sytrf`); `"positive_definite"` is Cholesky (`potrf`); `"lower"` and `"upper"`
  are triangular solves (`trtrs`; one float64 right-hand side by pystat's substitution, which
  reads the triangle once for the solve, the probes, the norm and the finiteness check, four rows
  at a time with NEON), with `unit_diagonal=True` taking the diagonal as ones;
  `unit_diagonal` applies to the triangular structures only (options of one mode).
  Structured matrices read the lower triangle only (symmetric, Hermitian, positive definite) or
  the named triangle. `transpose=True` solves with `aᵀ`, or `aᴴ` for complex input.
- `inv(a, *, structure)` uses the same factorizations: the general inverse solves `aᵀ` with the
  identity (faster than `getri` in Accelerate), the others use the inverse routines (`sytri`/
  `hetri`, `potri`, `trtri`); a symmetric or Hermitian inverse is mirrored from the computed
  triangle so that it is exactly symmetric.
- `det(a)` is the product of U's diagonal with the sign of the permutation (U of `getrf`, or up to
  order 32 of pystat's unblocked elimination with the same pivoting, 1.1 to 2.5 times as fast
  per matrix of a batch), accumulated as a
  mantissa and a binary exponent so that it overflows only when the determinant does; a singular
  matrix gives 0. `logdet(a)` returns `LogDet(sign, log_abs_det)`: the sign is ±1 (a unit complex
  number for complex input) and `(0, -inf)` for a singular matrix.
- `lu(a, *, packed)` factors rectangular matrices as `a[permutation] = l @ u` with l unit lower
  trapezoidal (M × K) and u upper trapezoidal (K × N), K = min(M, N); `packed=True` returns
  `LUPacked(lu, permutation)` with both factors in one M × N array, for `lu_solve`. A zero pivot is not
  an error for `lu`: the factorization exists.
- `lu_solve(lu, permutation, b, *, transpose)` permutes b and runs the two triangular solves
  (right-hand sides padded to 8 columns, as in `solve`); `permutation` must be a permutation of
  `0 .. M-1`.
- `cholesky(a, *, output="lower", pivoting=False)`: `potrf` on the lower triangle (real matrices
  up to order 8 by an unblocked row-by-row factorization, without the per-matrix LAPACK call,
  three times faster on batches of 4 x 4; orders 9 to 16 right-looking in a local column-major
  copy, as potf2, 3.3 times faster than a LAPACK call each on batches of 16 x 16; larger ones
  factored in place in the output, an F-order matrix first moved there by the tiled transpose
  (for the upper factor below order 2048, copied as it lies and factored as its lower triangle);
  from order 1024, in the positive definite solves and inverses as well, by recursion on halves
  with one `trsm` and one `syrk`/`herk` per level and `potrf` on blocks up to 256, 1.05 to 1.6
  times faster than `potrf` for real matrices at one thread and for complex ones at ten;
  the copy, its finiteness check and the clearing of the other triangle run in parallel row
  blocks above 2¹⁸ entries);
  `output`
  chooses the returned factor, lower (`a = c cᴴ`) or upper (`a = cᴴ c`), and the other triangle
  of the result is zero. `pivoting=True` is `pstrf` for positive semidefinite input (real matrices up to order 16 by
  pystat's left-looking factorization with the same pivot rule and tolerance, rows of the factor
  left in place and indexed through the permutation; up to order 64 `pstrf` on the upper triangle
  of F = aᵀ in the output, without transpositions; larger ones on a transposed copy) and returns
  `CholeskyPivoted(c, permutation, rank)` with `a[permutation][:, permutation] = c @ cᴴ`
  restricted to the leading `rank` columns of c, its tolerance n ε max(diag a).
- `cholesky_solve(c, b, *, structure="lower")`: `potrs` with the factor, whose triangle
  `structure` names (`"lower"` or `"upper"`, the matrix structure rule).
- `trace(a, *, k=0)` sums diagonal k (as `pyst.diagonal(x, k=)`) in the order of its index.

## 3. Decompositions, least squares and derived quantities

- **Sign rule.** Every eigenvector and singular vector is scaled by a unit factor so that its
  entry of largest magnitude (the first on ties) is real and positive; for the SVD the factor is
  applied to the column of u and its inverse to the row of vh. Results then do not depend on the
  sign choices inside LAPACK.
- `qr(a, *, mode, pivoting)`: `geqrf` (or `geqp3` with pivoting, `a[:, permutation] = q @ r`) and
  `orgqr`/`ungqr` for the thin (`"reduced"`) or square (`"complete"`) Q; `mode="r"` returns r,
  or `RPivoted(r, permutation)` with pivoting. LAPACK's signs of the diagonal of r are kept.
  Accelerate's real `sgeqrf`/`dgeqrf` write up to hundreds of kilobytes past the end of their
  own scratch buffer when n exceeds its 160 (double) or 320 (float) columns and m lies in a band
  above that width (faults measured with guard pages at 160 ≤ m ≤ 926 for double and
  322 ≤ m ≤ 1246 for float); the heap corruption crashed the process later at unrelated places.
  No fault was found with n at or below the width. In the band (`lapack::geqrf_overruns`: n
  above the width, m from half the width to 1024 or 1536) every geqrf call (`qr`,
  `solve_riccati`, `partial_svd`'s range finder) runs blocked by 128 columns instead: geqrf on
  each panel, `larft` and `larfb` on the columns to its right (0.86 to 1.1 times the speed of
  one geqrf call there; other bits than the single call). The complex routines, `geqp3`,
  `gelqf`, `orgqr` and `gesdd` showed no overrun. `test_qr_writes_no_byte_past_any_allocation`
  runs shapes of the band under libgmalloc, where an overrun stops the process.
- `svd(a, *, full=None, vectors=True)`: `full` applies with vectors only; divide and conquer (`gesdd`), QR iteration (`gesvd`) if it does
  not converge; real matrices whose sides are at most 16 and 32 by one-sided Jacobi rotations
  (Hestenes) with the vectors (the values alone when the sides are at most 6 and 16, beyond which
  the bidiagonal reduction is faster), whose reconstruction error there is at most 2.8 n ε
  against 12.7 n ε for `gesdd`: 4.2 times faster on batches of 4 x 4, 1.9 times on 16 x 8. Up
  to 8 columns the pairs are rotated in row-cyclic order; from 9 in parallel (round-robin)
  order, n / 2 disjoint pairs per round whose products, rotation angles and updates are
  independent and overlap: 2.0 to 2.8 times faster than `gesdd` on batches of 16 x 16 to 9 x 9. Accelerate is about 10% faster on tall matrices, so the tall orientation is
  factored: a wide matrix through `aᵀ`, which is its C-order data read column-major and whose
  factors read back in C order are vh and u. The workspace size is reused for a batch of equal
  shapes. Non-finite input is a `LinAlgError`.
- `eig(a, *, b=None, structure="general", vectors, index_range, value_range)`: `structure`
  `"symmetric"` (real input) or `"hermitian"` reads the lower triangle (`"symmetric"` with complex
  input, a complex symmetric matrix, is a `TypeError`); the whole spectrum is divide and conquer (`syevd`/`heevd`, whose vectors
  stay orthogonal where `syevr` loses up to 50 n ε on clustered eigenvalues; complex matrices
  with vectors from order 32 run heevd's three steps with the tridiagonal one real: `hetrd`,
  `stevd` on the real tridiagonal matrix, `unmtr` on its real vectors, 3.3 times faster than
  Accelerate's `heevd` at 1024; real matrices up to
  order 6 (5 for the values alone) by cyclic Jacobi rotations, which has smaller residuals and
  orthogonality errors than `syevd` there and avoids its per-matrix overhead: 2.2 times faster on
  batches of 4 x 4, slower than `syevd` from order 7), a subset is
  `syevr`/`heevr`: `index_range=(i, j)` is the half-open range of ascending positions, as a
  slice, and `value_range=(lo, hi)` the eigenvalues in `(lo, hi]`, for a single matrix only (the
  count differs between matrices). With b positive definite: `sygvd`/`hegvd`, vectors normalized
  so that `vᴴ b v = I`, ranges selected from the whole spectrum. Non-Hermitian problems give
  complex w and v for any input (`geev`, or `ggev` for a pencil, where `beta = 0` gives an
  infinite eigenvalue and vectors are rescaled to unit 2-norm), in LAPACK's order.
- `least_squares(a, b, *, rtol, method)`: `"qr"` is the complete orthogonal factorization with
  column pivoting (`gelsy`), `"svd"` is `gelsd`; both return the minimum-norm solution and the
  effective rank. The default `rtol` of every rank decision (`least_squares`, `rank`, `pinv`)
  is `max(M, N) ε`.
- `rank`, `pinv`: from singular values, or eigenvalues with `structure="symmetric"` or
  `"hermitian"` (`syevd`); `pinv`
  forms `vh_rᴴ diag(1/s_r) u_rᴴ` with one `gemm`.
- `matrix_norm(a, *, ord, keepdims, out)`: `"fro"` (as `vector_norm` of the matrix), `"nuc"` and 2
  from singular values, 1 and inf as the largest column sum (rows added in order) and row sum
  (each row by the blocked kernel of `vector_norm`), the lines of one large matrix in parallel
  panels; nan propagates. `cond(a, *, ord=2,
  estimate=None)`: 2 from singular values (rectangular allowed), 1, inf and `"fro"` exactly from
  the inverse, `ord=1, estimate=True` the LAPACK 1-norm estimate after LU (`estimate` applies to
  ord 1 only); a singular matrix gives inf. An `ord` outside the set, of any type, is a
  `ValueError` in all three norm functions.
- `vector_norm(x, *, ord, axis, keepdims, out)`: any `ord > 0` or inf, over all axes or the given
  ones (moved last and made contiguous). Sums of squares use Accelerate's dot products for
  float64 and complex128 (from 2^20 values in parallel chunks of 2^18 added in order: one core's
  dot product is bound by its memory bandwidth there, up to twice as fast at ten threads for a
  2048 x 2048 matrix) and pystat's blocks of `kBlockElements` with eight double accumulators
  otherwise (combined in block order); when a plain sum over- or underflows the norm is
  recomputed scaled by the largest magnitude. The largest magnitude (`ord=inf`) of float64 and
  float32 values is four NEON maxima, whose order does not matter.

## 4. Builders, powers, LDL, Cholesky updates, banded and Toeplitz systems

- Builders write each row as one contiguous copy: `toeplitz(c, *, r=None)` (first column c, first
  row r with r[0] not read; without r the first row is `conj(c)`, a Hermitian Toeplitz matrix),
  `hankel(c, *, r=None)` (first column c, last row r with r[0] not read, zeros without r) and
  `circulant(c)` (first column c) from one auxiliary vector; `kron`, `block_diag(arrays)` (a list or tuple of
  at least one matrix, leading axes broadcast) and `cross` (3-vectors along `axis`) broadcast as usual.
- `matrix_power(a, n)`: repeated squaring with `gemm`, `n < 0` through `inv` (so a singular
  matrix raises and a nearly singular one warns); an empty matrix makes no products. A dry run
  of the powering counts the scratch matrices the exponent needs (at most three), whose rows are
  padded; above the workspace cap they are allocated for the call without being cleared.
- `ldl(a, *, structure="hermitian")` (`"symmetric"` for complex symmetric input): Bunch–Kaufman (`sytrf`/`hetrf`) on the lower triangle; the factor
  is `L = P(1) L(1) P(2) L(2) ...`, and with q the composition of the interchanges `L[q]` is unit
  lower triangular: column k of it holds the multipliers of step k permuted by the interchanges
  of all later steps, applied in O(n²). Returns `LDL(l, d, permutation)` with
  `a[permutation][:, permutation] = l @ d @ lᴴ` (`lᵀ` for complex symmetric input), d with 1 × 1 and 2 × 2
  blocks, so its inertia is that of a.
- `cholesky_update(c, v, *, downdate=False, structure="lower")` (the triangle of c and of the
  result): for each column the rotation (update) or
  hyperbolic rotation (downdate) `a' = c a ± s̄ x`, `x' = c x − s a` with
  `c = L[k, k]/r`, `s = x[k]/r`, `r = √(L[k, k]² ± |x[k]|²)`; a downdate that leaves the matrix
  not positive definite raises `LinAlgError`. A lower factor runs in column panels of 64: the
  rotations of a panel come from its diagonal block, then each row below applies them to its
  contiguous stretch of the panel (rows split over threads for one factor); an upper factor
  sweeps its rows, which are the columns of L. Every entry sees the operations of the column
  sweep in the same order.
- `solve_banded(ab, b, *, lower_bandwidth, upper_bandwidth=None, structure="general")`: LAPACK
  band storage `ab[upper_bandwidth + i − j, j] = a[i, j]`; `structure="positive_definite"` reads
  the lower band `ab[i − j, j]`, and `upper_bandwidth` applies to the general structure only
  (options of one mode). General bands use `gbtrf`/`gbtrs`, positive definite bands `pbtrf`/`pbtrs`. Tridiagonal
  matrices are solved by pystat in two passes, factor and forward elimination of all columns
  together, then back substitution, with gttrf's pivoting (and pttrf's L D Lᴴ for the positive
  definite case): LAPACK's tridiagonal factorization takes about 5 ns per row, as long as a whole
  solve should. One vectorized pass over the band checks it, gives its 1-norm and its column
  dominance margin g = min |a[j, j]| − Σ|a[i, j]|; when g ≥ 200 ε ‖A‖₁, Varah's bound
  ‖A⁻¹‖₁ ≤ 1/g proves the reciprocal condition number far above the threshold and the probes
  are left out. Otherwise the probes of section 1 ride along; near the threshold LAPACK's factors
  and estimators (`gtcon`, `ptcon`, `gbcon`, `pbcon`) decide. The positive definite pivots come
  from the leading minors, p(i+1) = a[i, i] p(i) − |a[i, i−1]|² p(i−1) and d(i) = p(i+1)/p(i),
  rescaled by powers of two: one fused multiply-add per row in the chain of dependent operations
  instead of a division, twice as fast; the rounding errors propagate as in the pivot recurrence,
  which takes over when a minor leaves the normal range or a pivot is not positive. The general
  factorization interchanges rows by selects, not branches (partial pivoting swaps at an
  unpredictable half of the rows), and one right-hand side stays in registers.
- `solve_toeplitz(c, r, b)`: Levinson–Trench recursion with forward and backward vectors in
  O(n²) per right-hand side. A leading minor that is exactly singular raises `LinAlgError`; the
  ratio `|1 − ε_f ε_g|` of consecutive pivots below epsilon gives a `ConditioningWarning` naming
  the smallest ratio.

## 5. Updates of QR factorizations

- `qr_update(q, r, u, v)`, `qr_insert(q, r, x, k, *, axis)` and `qr_delete(q, r, k, *, count,
  axis)` take the complete (q square) or thin (`mode="reduced"`, q of m × n with m > n) factors
  of `qr` and return the factors of the changed matrix in the same form, as `QR(q, r)`. The
  rank-one update is `a + u vᴴ`. All work is O((m + n) n) Givens rotations: rotations of rows of
  r and, for each, of two columns of q.
- Internally q is column-major, so that each rotation of its columns is one BLAS `rot` over
  contiguous memory and an appended column goes at the end; the input and output are
  transposed in cache-sized tiles.
- A thin factor first grows by one orthonormal column where the change leaves its column space:
  the residual of u or of an inserted column after two Gram–Schmidt passes against q ("twice is
  enough", with BLAS `gemv`); when the residual vanishes (u or the column lies in the span of
  q), any unit vector orthogonal to q serves, taken from the coordinate vector of the row of q
  with the smallest norm. The complete algorithm then runs on the grown factor, and its last
  column of q and last row of r, which ends up zero, are dropped.
- Row deletion gathers row k of q into the last column by rotations between each column and the
  last, which leaves r upper triangular in its other rows; then row k and the last column of q
  and the last row of r go. A thin factor is first grown by `(e_k − q qᴴ e_k)` normalized, which
  makes row k of the grown q a unit vector.

## 6. Hessenberg, Schur and QZ forms, polar decomposition, subspaces, tridiagonal eigenproblems

- `hessenberg(a)`: `gehrd` and `orghr`/`unghr`, `Hessenberg(h, q)` with `a = q h qᴴ`.
- `schur(a, *, output=None, sort=None)` (`gees`) and `qz(a, b, *, output=None, sort=None)`
  (`gges`) return
  `Schur(t, z, count)` and `QZ(aa, bb, q, z, count)`: `a = z t zᴴ`, `a = q aa zᴴ`,
  `b = q bb zᴴ`. `sort` is one of `"left_half_plane"` (Re λ < 0), `"right_half_plane"`,
  `"inside_unit_circle"` (|λ| < 1) and `"outside_unit_circle"`; the selected eigenvalues come
  first and `count` says how many (0 without sorting), so `z[:, :count]` spans their invariant or
  deflating subspace. For a pencil the tests are made on α and β without division (an infinite
  eigenvalue lies outside the unit circle and in neither half plane). The selection reaches
  LAPACK's callbacks through a thread-local value, set by every block of a parallel batch.
  `output=None` follows the input (the quasi-triangular real form for real input, the complex form
  for complex input); `"complex"` gives the complex form of real input, and `"real"` with complex
  input is a `TypeError`.
- `polar(a, *, side)`: from the thin SVD, `u = U Vh` and `p = Vhᴴ S Vh` (right, `a = u p`) or
  `p = U S Uᴴ` (left, `a = p u`), each one `gemm`.
- `null_space(a, *, rtol)`, `column_space(a, *, rtol)`: the rows of vh beyond the rank,
  conjugated, and the leading columns of u, with the rank rule of section 3. The number of
  columns depends on the values, so these take one matrix, not a batch.
- `subspace_angles(a, b)`: orthonormal bases from `column_space`, cosines as the singular values
  of `qaᴴ qb`, and for angles below π/4 (cos² ≥ 1/2) the sines from the singular values of the
  part of the smaller basis outside the larger one (Björck and Golub), ascending.
- `eig_tridiagonal(d, e, *, vectors, index_range, value_range)`: real symmetric tridiagonal
  matrices; the whole spectrum by `stevd` (Accelerate's `stevr` takes 15 times as long and keeps
  orthogonality less well), subsets by `stevr`; ranges and the sign rule as in `eig`.

## 7. Matrix functions

- `expm(a, *, structure="general")`: scaling and squaring with the Taylor polynomials of degree
  1, 2, 4, 8, 12 and 18 evaluated in 0 to 5 matrix products and no solve (Bader, Blanes and
  Casas, 2019; degree 18 as `A9 = B1 B5 + B4`, `T18 = B2 + (B3 + A9) A9` with the B's
  combinations of I, A, A², A³ and A⁶). The coefficients solve the schemes' equations in mpmath
  (tools/expm_taylor.py, the solution of the smallest coefficient 1-norm); the thresholds θ_m
  bound the backward error `log(e^−x T_m(x))` by the unit roundoff. The degree and s follow from
  the smallest α_p = max(‖aᵖ‖^(1/p), ‖aᵖ⁺¹‖^(1/(p+1))) over p ≤ 4 with p(p − 1) ≤ m + 1
  (Al-Mohy and Higham, theorem 4.2): ‖a‖, ‖a²‖ and ‖a³‖ exact, ‖a⁴‖ and ‖a⁵‖ exact up to 64
  columns and estimated (Hager) above, ‖a⁵‖ only when it can change the decision. The scaling
  2^−s is carried by the coefficients. First comes the shift `exp(a) = e^μ exp(a − μI)`,
  μ = tr(a)/n, when it lowers ‖a‖₁: a Taylor sum at a negative argument cancels (error
  u e^(2|x|)), 4 ulp for exp(−1) without it. float32 uses degrees up to 12 with the
  single-precision θ. Against Padé 13 with `(V − U)⁻¹ (V + U)` by LU, whose ℓ correction added
  three squarings for random matrices, at one thread: 1.12 against 2.00 µs at 8 columns, 33
  against 57 µs at 64, 0.74 against 1.14 ms at 256 and 23 against 35 ms at 1024 (scipy 38 ms);
  the contract measures fell from 0.63 to 0.53 and, for non-normal matrices, from 0.82 to 0.39.
- `sqrtm(a, *, structure="general")`: Schur methods. Real input uses the real Schur form (Higham): 1 × 1
  blocks take the square root, a 2 × 2 block with eigenvalues θ ± iμ becomes
  `αI + (B − θI)/(2α)`, `α = √((θ + |λ|)/2)`, and off-diagonal blocks solve small Sylvester
  equations; complex input uses the complex Schur form with the scalar recurrence. Above 64
  columns the triangle is halved (at a 2 × 2 block boundary) and the halves coupled by one
  `trsyl3`, the blocked level-3 solver (2.5 times faster than `trsyl` at 128 columns, 4.4 times
  at 256). A negative real eigenvalue of a real matrix has no real root: the result is `nan`.
- `logm(a, *, structure="general")`: inverse scaling and squaring on the Schur form: square roots
  until `‖T − I‖₁ ≤ 0.288`, the θ₇ of Al-Mohy and Higham, then the [7/7] Padé approximant of
  `log(1 + x)` as 7-point Gauss–Legendre partial fractions, times 2^s. Complex input uses the
  complex Schur form, each fraction a triangular solve. Real input stays real (the complex
  Schur form took three quarters of the time, 30 of 41 ms at 256): the real Schur form, the
  square roots of sqrtm's real Schur method, and for each fraction `(I + βx) y = x` with x
  quasi-triangular, solved as `I + βx = LU`, L unit lower with one entry under each 2 × 2 block
  (no pivoting: `‖x‖ ≤ 0.288` keeps the diagonal near 1), by row operations and one triangular
  solve per block of 64 columns over the rows that can be nonzero. An eigenvalue on the negative
  real axis (a negative 1 × 1 block, or a 2 × 2 block whose pair is real to 64 ulp) leaves no
  real logarithm: the result is `nan`.
- `structure="symmetric"` or `"hermitian"`: `v f(w) vᴴ` from `syevd` of the lower triangle.
- Contracts: expm against ball arithmetic, normalized by `max(1, ‖a‖)`, and for non-normal
  and defective matrices by the condition number of the exponential; sqrtm by the residual
  `‖x² − a‖ / ‖x‖²`; logm by `‖exp(l) − a‖` with the exponential in ball arithmetic, normalized
  by `max(1, ‖l‖, κ_exp(l))`, the change of `exp(l)` that rounding l can cause.

## 8. Matrix equations

- `solve_sylvester(a, b, c)`: Bartels–Stewart. Schur forms `a = u tₐ uᴴ`, `b = v t_b vᴴ` (real
  quasi-triangular for real input), `tₐ y + y t_b = uᴴ c v` by `trsyl`, `x = u y vᴴ`. The
  separation `min |λᵢ + μⱼ|` of the eigenvalues of the Schur forms decides (conventions section
  7, singular problems): exactly zero (a and −b share a computed eigenvalue) raises
  `LinAlgError`; below ε relative to the largest eigenvalue modulus, or where `trsyl` perturbed
  the forms, the result comes with a `ConditioningWarning` naming the smallest relative
  separation.
- `solve_lyapunov(a, q, *, discrete)`: the continuous equation `a x + x aᴴ + q = 0` with one
  Schur form and `trsyl(tₐ, tₐᴴ)`. The discrete equation `a x aᴴ − x + q = 0` maps to the
  continuous one by the bilinear transform: with `m = a + I`, `bᴴ = m⁻¹ (a − I)` and
  `c = 2 m⁻¹ q m⁻ᴴ`, `bᴴ x + x b + c = 0`. When m is nearly singular (rcond below √ε, an
  eigenvalue near −1) the equation is solved directly on the complex Schur form, column by
  column from the last: `(conj(t_jj) t − I) y_j = −f_j − t Σ_(l>j) y_l conj(t_jl)`.
  The separations `min |λᵢ + conj(λⱼ)|` (continuous, and the bilinear image) and
  `min |λᵢ conj(λⱼ) − 1|` (direct discrete) raise and warn as for Sylvester.
- `solve_riccati(a, b, q, r, *, discrete, s, e)`: the stabilizing solution of
  `aᴴ x e + eᴴ x a − (eᴴ x b + s) r⁻¹ (bᴴ x e + sᴴ) + q = 0` or of
  `aᴴ x a − eᴴ x e − (aᴴ x b + s)(r + bᴴ x b)⁻¹ (bᴴ x a + sᴴ) + q = 0` (e = I and s = 0 by
  default). The extended pencil of size 2m + n (Arnold and Laub) is deflated to 2m by the QR
  factors of its last n columns (all rows of both matrices: the discrete pencil has −bᴴ in its
  last rows), its stable eigenvalues (left half plane, inside the unit circle) are ordered first
  by `qz`, and `x = u₁₀ u₀₀⁻¹` from the basis of their subspace (re-orthonormalized with e),
  symmetrized. An eigenvalue count other than m, an exactly singular u₀₀ or a non-Hermitian
  `u₀₀ᴴ u₁₀` (eigenvalues on or near the boundary) raise `LinAlgError`; a nearly singular u₀₀
  (reciprocal condition number below ε) gives a `ConditioningWarning`. scipy's balancing of the
  pencil is not done.
- Contracts: residuals in their natural scale, in units of n ε.

## 9. Partial decompositions

`partial_eig` (with `structure=`) and `partial_svd` accept dense arrays (batches give one result per
matrix), `SparseMatrix` and `LinearOperator`; every input becomes one `sparse::Operator`, whose
sparse products run inline. Results are `PartialEig(w, v, converged)` and
`PartialSVD(u, s, vh, converged)` in `pyst.linalg.results`.

- `which` with `structure="hermitian"`: `"largest"` (default), `"smallest"`, `"largest_magnitude"`,
  `"smallest_magnitude"`; otherwise `"largest_magnitude"` (default),
  `"smallest_magnitude"`, `"largest_real"`, `"smallest_real"`, `"largest_imag"`,
  `"smallest_imag"`. With `sigma` the eigenvalues nearest the shift are found; `which` given
  together with `sigma` is a `ValueError` (conventions section 7, options of one mode). With
  `structure="hermitian"`, `sigma` must be real.
- Output order: with `structure="hermitian"` eigenvalues come in ascending order, otherwise the most
  wanted first, `partial_svd` singular values in descending order. Every vector has unit norm
  and its entry of largest magnitude (the first on ties) real and positive, the sign rule of
  section 3 (`partial_svd`: the left singular vector, with v following).
- Defaults: `rtol` gives residual estimates of eps ||a|| (machine precision of the input),
  `max_iter = max(1000, 10 n)` restarts. `rtol` is a number >= 0, `max_iter` an int >= 1,
  `oversamples` and `power_iterations` ints >= 0. `converged` is one bool per matrix; a `False`
  comes with a `ConvergenceWarning` (`partial_eig: 2 of 5 matrices did not converge in max_iter
  restarts and hold the last Ritz approximations`). An empty stack gives empty results.
- Inner products and norms are those of the iterative solvers (`cpp/linalg/krylov.hpp`).
- Without `v0` or `rng` the start vector draws fresh entropy (conventions section 7); with
  either, results are bit-identical for every thread count.

Algorithms:

- Every restarted method reorthogonalizes by classical Gram-Schmidt as BLAS gemv, with a second
  pass only when the first shrinks the vector's norm below 1/sqrt(2) (Daniel, Gragg, Kaufman and
  Stewart 1976). The first cycle runs to max(3k + 1, 30) vectors and the later ones to
  max(3k + 1, 40): a problem that converges in the first cycle pays for no more vectors, and from
  30 to 40 the products to convergence fall by a third on a 2-D Laplacian of 4 * 10^4 rows and
  stay within 10% on random and decaying spectra. A restart rotates the basis in place, in blocks
  of 256 rows.
- `structure="hermitian"`: thick-restart Lanczos (Wu and Simon 2000) with full reorthogonalization;
  a restart keeps the k wanted Ritz vectors and half of the rest. The projected matrix holds only
  the Lanczos coefficients and the restart's arrow: the reorthogonalization coefficients are
  rounding noise, and storing them couples converged pairs back in, so residual estimates
  stall above eps ||a|| (measured: five times the products on a 2-D Laplacian).
- `structure="general"`: Krylov-Schur (Stewart 2001) on the complex Schur form of the projected
  Hessenberg matrix (zgees), reordered by ztrsen in two passes (the wanted k first, since ztrsen
  keeps relative order), eigenvectors by ztrevc. Real input gives complex eigenpairs.
- `converged` means that the k returned pairs have residual estimates below `tol`. For the
  interior targets `"smallest_magnitude"` (and, for `partial_eig`, the real and imaginary
  extremes of a spectrum with many eigenvalues of similar size), Krylov methods without a shift
  converge slowly and can return k accurate pairs that skip a wanted eigenvalue; `sigma=0` is
  the reliable way to find the eigenvalues nearest a point.
- Shift-invert: the operator becomes (a - sigma I)^-1 through `pyst.sparse.factorize` for sparse
  input or a dense LU, and eigenvalues map back as sigma + 1/theta. A singular a - sigma I
  (sigma an eigenvalue) is a `LinAlgError` for both. A `LinearOperator` cannot be shifted and
  raises `TypeError`.
- `partial_svd`, `method="lanczos"` (default): thick-restart Golub-Kahan-Lanczos
  bidiagonalization (Baglama and Reichel 2005) with full reorthogonalization of both bases, the
  subspace and restart sizes of the Hermitian case, and the SVD of the projected matrix by
  gesdd. Each new vector first loses its known components (the column of B above the diagonal,
  or alpha_j p_j), so that one reorthogonalization pass suffices; residual estimates are those of a itself. It converges like Lanczos on a^H a, in a third
  of the time of Lanczos on the dilation [[0, a], [a^H, 0]] (measured on a 2-D Laplacian of
  10^4 rows). Needs the adjoint (a `LinearOperator` with its rmatvec). `method="randomized"` (Halko, Martinsson and Tropp
  2011): a Gaussian block of k + `oversamples` (default 10) columns, `power_iterations`
  (default 2) passes through a and a^H with QR after each (a dense matrix multiplies the whole
  block by one gemm per pass), then the SVD of the small projection;
  `converged` is always `True`, and accuracy depends on the decay of the singular values.
  `oversamples` and `power_iterations` apply to the randomized method only, `v0`, `rtol` and
  `max_iter` to Lanczos only; each is `None` by default and a `ValueError` where it does not
  apply.

## 10. Measured speed

Against numpy.linalg and scipy.linalg (bench/cases/linalg.py; ratios of comparator time over
pystat time against the faster comparator, geometric means over the size sweep, baselines in
bench/baselines/linalg.json), level or faster everywhere, at one and at ten threads alike since
large matrices run on Accelerate's threads: solves, inverses, determinants and the LU and
Cholesky factors 1.3 to 1.8, the solves on given factors 2.3 to 4.5; `qr`, `svd`, `eig`,
`eig_tridiagonal`, `schur` and `sqrtm` 1.02 to 1.23, which share the comparators' LAPACK
routines (no clear margin); `least_squares`, `pinv`, `hessenberg` and `expm` 1.4 to 1.95, `logm`
4.2; batches of 4 x 4 matrices 1.3 to 4.3 at one thread and 2.6 to 8.9 at ten; banded and
Toeplitz solves 1.6 to 2.6, `qr_update` 4 to 4.5, `kron` 10.
