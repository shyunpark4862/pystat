# Design of `pyst.sparse`

The scope is [docs/scope/sparse.md](../scope/sparse.md). This file fixes the storage of
`SparseMatrix`, the call path shared by the module's functions and the algorithm of each group.
Sections are written when their group lands.

## 1. Storage and call path

- **One class.** `pyst.sparse.SparseMatrix` holds a two-dimensional matrix in compressed form:
  `format` `"csr"` (rows are the major axis) or `"csc"` (columns are). The three storage arrays
  are `data` (the stored values, one-dimensional, any numeric dtype), `indices` (`int32`, the
  minor index of each stored value) and `indptr` (`int64`, length major + 1, where slice
  `indptr[i]:indptr[i+1]` holds major line i). Both dimensions are below 2³¹; the number of stored
  values may exceed it.
- **Canonical form.** Within each major line the minor indices are strictly increasing: sorted,
  no duplicates. Every constructor produces it and every kernel relies on it, so lookups are
  binary searches and merges are linear. Stored zeros ("explicit zeros") are kept: arithmetic
  never removes a stored entry, so a fixed pattern (Jacobians, refactorization) stays fixed;
  `drop_zeros` removes them on request.
- **Views.** `data` is a writable view of the storage, `indices` and `indptr` are read-only
  views, so the canonical form cannot be broken from Python. `a.T` is a view: the CSR matrix of
  shape (m, n) becomes the CSC matrix of shape (n, m) over the same three arrays. `copy()`,
  `astype(dtype)` (the casting rules and warnings of arrays) and `asformat(format)` (an O(nnz)
  transposition of the storage, a stable counting sort run in parallel blocks of old lines with
  counts per block and offsets in block order; the canonical result is unique, so the split does
  not change it) are the only methods besides
  the properties `shape`, `dtype`, `ndim` (always 2), `nnz`, `format`.
- **Dtypes.** Every numeric dtype from `bool` to `complex128`; strings are a `TypeError`. The
  dtype rules of arrays apply to arithmetic unchanged.
- **No implicit conversion.** A `SparseMatrix` is never turned into an `ndarray`, or the reverse,
  without `to_dense` or `from_dense`. Functions that take arrays and are defined for sparse input
  accept a `SparseMatrix` under the same name (scope rule B); others raise `TypeError` naming
  `to_dense`.
- **Threads and reproducibility.** Kernels over CSR rows (or CSC columns) give each major line
  to one thread, so the result of a line never depends on the split. Kernels that scatter across
  lines (a CSC matrix times a vector, column reductions of a CSR matrix) split the stored values
  into blocks whose boundaries depend on the data only (whole lines of about 2¹⁶ stored values),
  accumulate each block into its own buffer, and add the buffers in block order. Every result is
  therefore bit-identical for any thread count.
- **Accelerate.** Dense blocks of the direct factorizations call Accelerate's BLAS and LAPACK,
  which are reproducible run to run; they are called outside pystat's parallel regions. The
  Sparse Solvers library is not used: its factorizations give different bits from run to run at a
  fixed thread count.
- **State protocol.** The state is the type name `"pystat.sparse.SparseMatrix"`, version 1, the
  shape, the format and the three arrays.
- **repr.** `<pyst.sparse.SparseMatrix 1000 x 500, csr, float64, 4983 stored (1.0%)>`; matrices
  are not printed element by element (`to_dense` shows the values).

## 2. Construction and conversion

- `from_coordinates(rows, cols, values, shape, *, format="csr")`: `rows` and `cols` integer
  arrays and `values` a numeric array of one length (values may also be a Python scalar, giving a
  pattern of that value). Indices are checked against the shape (negative indices are an error,
  not counted from the end: a coordinate list is data, not indexing). Entries are sorted by a
  stable counting sort on the major index, then by minor index within each line, and duplicates
  are summed in their input order, so the sum does not depend on threads.
- `from_components(values, indices, indptr, shape, *, format)`: checks lengths, monotone
  `indptr`, indices in range and strictly increasing per line. `values` is shared when its dtype
  fits; `indices` and `indptr` are always copied, so that the checked structure cannot change
  through the caller's arrays.
- `from_dense(x, *, format="csr")`: stores the nonzero entries (`nan` is nonzero) of a
  two-dimensional array. `to_dense(a)` returns a C-contiguous array.
- `coordinates(a)`: the named tuple `pyst.sparse.results.Coordinates(rows, cols, values)` of the
  stored entries in storage order (row-major for CSR, column-major for CSC), rows and cols
  `int64`.
- `from_diagonals(diagonals, offsets, shape, *, format="csr")`: `diagonals` a 2-D array with one
  row per offset (or a 1-D array with one integer offset), `offsets` an int or an integer array;
  diagonal k holds entry (i, i + k) at position i of its row for k ≥ 0 and at position i + k for
  k < 0 (the entries are read from the start of each row, whatever the offset). Repeated offsets
  are a `ValueError`.
- `random(shape, density, *, dtype=None, format="csr", rng=None)` (None is float64): exactly
  round(density · m · n) distinct positions chosen uniformly (Floyd's algorithm on the linear
  index, then sorted), values uniform on [0, 1) (both parts for complex dtypes). `dtype` is a
  floating or complex dtype; a pattern of another dtype is `random(...).astype(dtype)`.

## 3. Element-wise operations

- **The zero rule.** An element-wise operation is defined on sparse input exactly when it maps
  the implicit zeros to zero, so that the result keeps a sparse pattern. The rule is applied by
  evaluating the operation once at zero in the operands' dtypes, never from a list of names:
  `pyst.sqrt(a)`, `-a`, `abs(a)`, `a * 2`, `a / 2`, `a ** 2`, `a > 0.5` and `pyst.maximum(a, 0)`
  are defined; `pyst.exp(a)`, `a + 1`, `1 / a`, `a ** 0`, `a <= 0.5` and `~a` raise `TypeError`
  naming `to_dense`. A zero result means `== 0` (`False` for bool; `-0.0` counts as zero).
- **Values.** The operation runs on the stored values through the array kernels, so dtype
  promotion (with weak Python scalars), casting warnings and error behaviour are those of arrays.
  The pattern is kept, including stored zeros and `False` results of comparisons;
  `drop_zeros` removes them.
- **Two sparse operands** of one shape (the right one is brought to the left one's format) are
  combined on the union of their patterns, with zero standing in for an entry stored in only one
  of them, which is exact for every operation with op(0, 0) = 0 except division
  (`/`, `//`, `%`, where op(x, 0) is not defined; a `TypeError`). `*` and `&` use the
  intersection of the patterns, since op(x, 0) = op(0, y) = 0.
- **A sparse and a dense operand**: `a * x`, `x * a` and `a / x` with x broadcasting to the
  matrix's shape keep the pattern of `a` and combine each stored value with the dense value at its
  position (an unstored entry stays zero even where x is infinite or zero, which is the sparse
  meaning of the product). Other operations with a dense operand would be dense and raise
  `TypeError`.
- **Unary operators and functions**: `-a`, `+a`, `abs(a)`, `round(a, ndigits)` and every
  element-wise function of `pyst` with f(0) = 0 apply to the stored values; `out=` is not
  accepted for sparse input.

## 4. Reductions

- `pyst.sum`, `mean`, `var`, `std`, `min`, `max`, `argmin`, `argmax`, `any` and `all` accept a
  `SparseMatrix` with `axis` None, 0, 1 or (0, 1), `keepdims`, `nan` and `ddof`; the result is a
  Python scalar or a dense one-dimensional array, with the dtype of the dense reduction.
  `weights` and `out` are not accepted; `prod` and `log_sum_exp` are not zero at zero and raise
  `TypeError` naming `to_dense`.
- **Implicit zeros are values.** Each line is reduced as its stored values together with its
  unstored zeros: means and variances count them as observations, `min` of a line with an
  unstored entry is at most 0, and `argmin`/`argmax` return the first index in the line, which
  may be the first unstored position. `nan` follows the policy of the dense reductions; complex
  values are ordered by real, then imaginary part, as for arrays.
- **Along the compressed axis** (rows of CSR, columns of CSC) every line is reduced by one
  thread, sums pairwise. **Across it**, sums and moments use per-block buffers: the lines are cut
  into blocks of at least max(2¹⁸, 4 × width) stored values (boundaries from the data only, so
  the buffers stay below a quarter of the data), each block accumulates
  compensated sums per position (the exact error of each addition by TwoSum, kept while the sum
  is finite, so that an infinite sum stays infinite), and the buffers are added in block order; integer
  sums are exact in int64. Variances take two passes (means, then squared deviations, plus the
  unstored zeros' share). `any` and `all` use the same blocks, which mark or count the nonzero
  values per position. The other reductions across the compressed axis transpose the storage
  first. The whole-matrix reductions combine the line results pairwise in line order (C order
  for `argmin` and `argmax`). Every result is independent of the thread count.

## 5. Indexing and structure

- **Indexing keeps two dimensions.** `a[i, j]` with two integers returns the entry as a Python
  scalar (zero when unstored; negative integers count from the end). Every other key selects a
  submatrix: each of the two positions is a slice (any step), a one-dimensional integer array
  (any order, repeats allowed) or a `bool` mask of the axis's length; a single key selects rows
  (`a[k]` is `a[k, :]`). The result is a sparse matrix in the same format. Keys that would drop
  an axis are a `TypeError`: one integer with a slice or array (`a[i, :]`, use `a[i:i+1, :]`),
  and two integer arrays, which pair their entries into a one-dimensional result for dense arrays
  (select rows, then columns: `a[rows, :][:, cols]`). Lists are not indices
  (`pyst.array(list)`); item assignment is not supported (change values through `a.data`).
- **Selection** gathers the selected major lines, then maps minor indices through a table of the
  selected positions: a counting pass marks the stored entries whose minor index is selected
  (over a block's entries in one loop, with a running count whose differences at the line ends
  give the lines' counts, so that lines of random lengths cost no mispredicted branch), and the
  filling pass visits only the marked ones, eight marks at a time; selected major lines are
  copied with their data fetched a few lines ahead; a strictly increasing
  selection keeps the order of each line, any other is sorted per line. Selecting on the minor axis of a CSC matrix works on its CSR transpose.
- `pyst.concat(matrices, axis=)` stacks sparse matrices only (all of them sparse), `pyst.linalg.kron(a,
  b)` and `pyst.linalg.block_diag(matrices)` take sparse operands only; the result has the format
  of the first matrix and the promoted dtype. `pyst.tril` and `pyst.triu` keep the format.
- `pyst.diagonal(a, k=, axis=)` returns the diagonal as a dense array (axis (1, 0) gives the
  transpose's), `pyst.linalg.trace(a, k=)` its sum, `drop_zeros(a, *, atol=0.0)` the matrix
  without stored entries of magnitude at most `atol` (nan stays).
- `pyst.linalg.vector_norm(a, ord=, axis=)` treats the matrix as a vector (axis None) or its rows
  or columns, for any `ord > 0` or inf as for dense input; unstored zeros take part.
  `pyst.linalg.matrix_norm(a, ord=)` supports "fro", 1 and inf; 2 and "nuc" need singular
  values and raise `TypeError` naming `pyst.linalg.partial_svd`.

## 6. Products

- `a @ x` and `x @ a` with a dense one- or two-dimensional `x` give dense arrays of the shapes of
  the dense product; `a @ b` of two sparse matrices gives a sparse matrix in a's format. The
  result dtype is that of the dense product; values are accumulated in double precision (complex
  double for complex dtypes, wrapping 64-bit integers for integer and `bool` results) and
  rounded once. Stored zeros of the operands and cancellations in the result stay stored.
  The matrix-vector product is one kernel (`cpp/linalg/csr.hpp`), shared with the CSR maps of
  the iterative methods, so a float32 or complex64 operator also sums in double precision. It
  sums each row in a fixed shape that depends on the row's length only: entry k of the row goes
  into partial sum k mod 4 (real) or k mod 2 (complex, where each partial sum keeps the products
  with the real and the imaginary part of the matrix entry apart until the row's end), and the
  partial sums are added pairwise. Several independent chains of multiply-adds instead of one
  made the product 1.2 to 1.6 times faster at one thread on rows of ten entries.
- **Sparse times dense.** Rows of a CSR matrix are independent dot products, one thread each. A
  CSC matrix scatters its columns: the columns are cut into blocks of at least
  max(2¹⁸, 4 × rows × k) stored values,
  each block accumulates into its own dense buffer, and the buffers are added in block order
  (when the buffers would exceed 512 MiB the matrix is first converted to CSR). `x @ a` is
  `(aᵀ @ xᵀ)ᵀ`, where `aᵀ` is the free transpose view.
- **Sparse times sparse** (Gustavson): each result row is formed by one thread in a dense
  accumulator with a list of touched columns, which is sorted before the row is written; a
  symbolic pass sizes the rows first. A CSC product is computed as the transposed CSR product
  `(bᵀ aᵀ)ᵀ`, so the result keeps a's format without conversion.

## 7. Direct factorizations

- **API.** `factorize(a, *, kind, ordering="default")` returns a `pyst.sparse.results.Factor` with the
  read-only attributes `kind` ("cholesky", "ldlt", "lu", "qr"), `shape`, `dtype`, `ordering` and
  `nnz` (stored entries of the factors) and no methods; `factor_solve(factor, b, *,
  transpose=False)`, `factor_logdet(factor)` (a `LogDet(sign, log_abs_det)`) and
  `refactorize(factor, a)` (new values on the same pattern, the symbolic analysis reused) take it
  first. `ordering` is "default" (AMD for cholesky and ldlt, COLAMD for lu and qr), "amd",
  "colamd" or "natural"; all are pystat's own. AMD and COLAMD share one elimination core on a
  quotient graph (approximate external degrees, Amestoy, Davis and Duff 1996) with one list per
  variable (its variables, then its elements) in a pooled store, aggressive absorption of
  elements covered by the new one, and supervariables found by a hash of their lists (the
  smallest index of a set stays); it is serial and its ties are broken by the order of the
  degree lists, so an ordering depends on the pattern alone. Ties decide much of the fill:
  keeping a supervariable's last-met member instead of its smallest index gave LU's a + a^T on
  the convection-diffusion grids (a 2-D grid with couplings across its rows) 9% more fill, and
  eliminating variables adjacent only to the pivot with it (mass elimination) gave COLAMD 3%
  more on random patterns, so neither is done. Factors follow the state protocol; a saved
  state is checked array by array (count, dimension and dtype) when it is restored.
- **nan and inf.** `factorize`, `refactorize`, `incomplete_factorize` and the triangular path of
  `solve` raise `LinAlgError` when a stored value is nan or inf (conventions section 7);
  `logdet` turns only an exactly singular matrix into (0, -inf).
- **Symbolic analysis** (shared by Cholesky and LDLᵀ): the pattern of P(A + Aᵀ)Pᵀ, its
  elimination tree and postorder, column counts, and fundamental supernodes, each merged into its
  parent when it is the parent's last child by the relaxed amalgamation rule that QR uses below,
  so that the numeric phase works on dense column blocks.
- **Cholesky** is a supernodal left-looking factorization: each supernode gathers the updates of
  its descendants into a dense block (Accelerate dgemm/zherk), factors its diagonal block
  (potrf) and solves its off-diagonal rows (trsm), in postorder, serially, so the result is
  bit-identical for any thread count; the updates of a supernode are applied in increasing order
  of the descendant, an order fixed by the tree alone, so independent subtrees can be factored
  in parallel later with the same bits; the dense kernels run outside pystat's parallel regions.
- **LDLᵀ** (symmetric indefinite) is multifrontal on the same analysis: the supernodes are the
  fronts, a front holds its own columns, the columns its children delayed and the rows below
  (the supernode's rows of the symbolic analysis, which hold every row a child passes up), and
  its fully summed columns are eliminated with 1 × 1 or 2 × 2 pivots that pass the threshold
  test of Duff and Reid; a column that fails is delayed to the parent front (MA57's approach), and
  the roots eliminate what remains with Bunch–Kaufman pivoting, so the factorization is accurate
  for saddle-point systems. Fronts run serially in postorder. Fronts and contribution blocks keep
  their lower triangle only (half the memory traffic of full blocks), and the fully summed
  columns are eliminated in panels of 32 pivots as in LAPACK's `lasyf`: a candidate column is
  brought up to date with the panel's earlier pivots when it is tested, and the panel's update
  of the other fully summed columns, like the final update of the rows below, is a matrix
  product. The threshold u = 0.01 can still
  leave a backward error above n ε on random indefinite matrices,
  so `factor_solve` refines: while the normwise backward error of some column exceeds n ε and
  decreases, it solves for the residual (from a's lower triangle, kept in the factor) and
  corrects x, at most twice. The check runs in the factor's numbering on the rows of both
  triangles and ‖a‖∞, derived once per factorization or restore, so it costs one product with
  a; the rows are computed in parallel blocks, each row by one thread.
- **Solves** with one right-hand side work per supernode or front on its dense column block:
  the rows below are updated or reduced several columns at a time (the same operations per
  entry as column by column), and the backward sweep takes the block's columns in groups of
  four from the last, each reduced over all rows below it before its own small triangle, so a
  column waits only for the four after it and every read runs down a column.
- **LU** of a matrix whose pattern is at least 50% symmetric (matched off-diagonal entries) is
  multifrontal with the default ordering: AMD on a + aᵀ and its supernodes as dense square
  fronts, which gather a's entries and their children's contribution blocks (extend-add),
  eliminate their fully summed columns in panels of 32 and update the rest by triangular solves
  and matrix products (Accelerate). The pivot is the largest fully summed entry, accepted when it
  is the largest in its whole column (threshold 1: partial pivoting; 0.1 lost up to 5 n ε of
  backward error on convection-diffusion grids); a column without one is delayed, with a row, to
  the parent front (Duff and Reid 1983). A root cannot delay, and then the factorization falls
  back to the column-by-column path. The 50% bound is measured: on 2-D grids with one-sided
  convection or random couplings (57% to 80% symmetric) and on random matrices made 67%
  symmetric, the fronts of a + aᵀ were 4 to 30 times faster than the column-by-column path with
  COLAMD, whose fill grew faster than the symmetrized pattern's; a triangular pattern (0%) is
  the opposite case, nine times faster column by column.
- That path, for other patterns and orderings, is the left-looking Gilbert–Peierls
  factorization: column k solves L x = a[:, q[k]] by a sparse triangular solve on the reach of
  its pattern, and takes the entry of largest magnitude among unpivoted rows as pivot (the
  smallest row index among ties). Its column ordering is minimum degree on the implicit pattern
  of aᵀa, with a's rows as the quotient graph's initial elements (COLAMD's idea, sharing the
  elimination core with AMD).
- **QR** is multifrontal with dense fronts (the scheme of SuiteSparseQR, Davis 2011). The
  column ordering (COLAMD by default) is postordered along the column elimination tree, the
  elimination tree of aᴴa; column counts of R (Gilbert, Ng and Peyton in the form for aᴴa) give
  fundamental supernodes, merged into their parents by CHOLMOD's relaxed amalgamation rule
  (at most 4, 16, 48 columns with explicit zeros below 80%, 10%, 5% of R's rows, or any width
  below 5%). Each front holds the rows of a whose leftmost column is one of its pivots and its
  children's contribution blocks, sorted by leftmost column so that each reflection spans only
  the rows up to the staircase, and is reduced completely to upper trapezoidal form: its pivot
  rows are rows of R, the next min(rows, columns) − pivots rows go up as an upper trapezoidal
  contribution block, the rest are zero. Reflections are I − τ v vᴴ with v₀ = 1 and τ real, so
  Q is a product of Hermitian reflections. Fronts are reduced in panels of 8 reflections whose
  block reflector (T from LAPACK larft's recurrence on VᴴV, applied as c −= (V Tᴴ)(Vᴴ c)) runs in
  pystat's own register-tiled kernels; fronts of 256² entries or more use panels of 32 whose
  block reflectors run through Accelerate (UT form, gemm and trsm). The analysis fixes every
  front's place in the factor, so independent subtrees of the small fronts run as parallel
  tasks (at most 2²² units of work each) and the fronts above them follow serially with
  Accelerate; every kernel choice depends on the structure only, so the bits do not depend on
  the thread count. The factor keeps each front's columns, row slots (rows of a carried up the
  tree), Householder vectors and dense rows of R; a solve applies Qᴴ front by front on the
  slots and back-substitutes with R front by front. A tall or square matrix gives
  least-squares solutions; a wide one is factored through aᴴ and gives minimum-norm solutions;
  `transpose=True` solves the other problem with the same factor. A zero on R's diagonal is
  exact rank deficiency (structurally missing rows count as zero); the first such column in
  column order among the parallel subtrees, else among the fronts above, is reported.
- **QR speed** (bench/cases/sparse.py, 1 and 10 threads, against SuiteSparseQR): see the table
  below, measured on the convection-diffusion grids of 10² to 200² unknowns and on the same
  grids stacked on their discrete gradient (about 3n × n least squares). Bound: the 200² grid
  needs 1.24 GFlop of useful reflection work (4 · span · columns summed over the reflections)
  and writes 5.5 · 10⁶ factor entries (44 MB); at Accelerate's 420 GFlop/s (dgemm, one thread)
  and about 100 GB/s that is about 3.5 ms. pystat reaches some 6% of it at one thread: most
  fronts are too small (median 6 pivots, 60 columns) for BLAS-3 speed, and the ordering takes a
  quarter of the time.

  | case (grid side 10, 30, 100, 200) | pystat, ms | SPQR / pystat, 1 thread | 10 threads |
  |---|---|---|---|
  | factorize qr | 0.051, 0.67, 12.9, 54 | 0.90, 0.99, 1.03, 1.20 (1.03) | 0.94, 0.99, 1.78, 1.86 (1.32) |
  | factor_solve qr | 0.003, 0.050, 0.76, 3.5 | 7.0, 5.1, 4.9, 4.9 (5.4) | (5.5) |
  | factorize qr tall | 0.087, 1.5, 29, 136 | 0.86, 1.10, 1.13, 1.36 (1.10) | 0.86, 1.10, 2.05, 2.18 (1.44) |
  | factor_solve qr tall | 0.008, 0.12, 2.1, 9.4 | 5.8, 5.4, 5.2, 5.5 (5.5) | (5.5) |
  | least_squares tall | 0.096, 1.6, 31, 145 | 0.88, 1.06, 1.11, 1.31 (1.08) | 0.88, 1.10, 1.84, 2.03 (1.38) |

  Geometric means in parentheses. At 10² unknowns pystat's COLAMD alone takes half the time.
- `transpose=True` of `factor_solve` and of the one-shot `solve` solves with aᵀ, or aᴴ for complex
  input, as dense `solve` does: LU and ILU run their triangular solves with the conjugated factors,
  QR's two problems are a and aᴴ already, and a Hermitian factorization (Cholesky, LDLᴴ, IC) is its
  own aᴴ. A zero on R's diagonal is a `LinAlgError`.
- **Comparators** (bench/cases/sparse.py): SuperLU through scipy (`splu`) for LU, and in its
  symmetric mode (minimum degree on a + aᵀ, diagonal pivots) for Cholesky and LDLᵀ, which are also
  compared with CHOLMOD through R's Matrix package and rpy2 (scikit-sparse and scikit-umfpack
  need a SuiteSparse installation that pip cannot provide, so UMFPACK is not compared), since
  Accelerate's Sparse Solvers have no widely used Python binding. QR is compared with
  SuiteSparseQR 4.3 (Accelerate BLAS) from the pyspqr wheel through its C interface
  (bench/spqr.py, bench-only): factorization, solve with the kept factor (Qᴴb, then R), and the
  one-shot backslash for `least_squares`.

## 8. One-shot solves under the dense names

- `pyst.linalg.solve(a, b, structure=, transpose=, unit_diagonal=)` with a sparse square `a`
  factors internally: "general" by LU, "positive_definite" by Cholesky, "hermitian" and real
  "symmetric" by LDLᵀ (complex symmetric matrices, which are not Hermitian, by LU), and "lower"
  and "upper" by substitution with that triangle only (entries of the other one are not read;
  `unit_diagonal` as for dense input). The result is dense. No ConditioningWarning is computed
  for sparse input (`one_norm_estimate` on the matrix and its factor gives the estimate).
- `pyst.linalg.least_squares(a, b)` uses sparse QR: the least-squares solution of a tall `a`
  of full column rank, the minimum-norm solution of a wide one of full row rank; `rank` is
  min(m, n). `method="svd"` and `rtol` need a rank-revealing factorization and raise
  `TypeError` (conventions section 7, sparse input); a rank-deficient matrix is a `LinAlgError`.
- `pyst.linalg.logdet(a)` uses sparse LU; a singular matrix gives (0, -inf) as for dense input.

## 9. Iterative methods and operators

- **Operators.** Every function that needs only products takes a `SparseMatrix`, a dense
  two-dimensional array or a `LinearOperator(shape, matvec, *, rmatvec=None, matmat=None,
  dtype)`. The callbacks receive a one-dimensional pystat array and must return one of the
  right length (anything else is a `TypeError`; nothing is converted); without `matmat`,
  blocks are applied column by column. `@`, `+`, `-`, scalar `*` and `.T` (with `rmatvec`)
  build new operators without forming them. Operators follow the state protocol when their
  callbacks pickle.
- **iterative_solve(a, b, *, method, x0=None, rtol=None, atol=0.0, max_iter=None, restart=None,
  preconditioner=None)**: method "cg" (Hermitian positive definite), "minres" (Hermitian),
  "gmres" (with `restart=`, default min(n, 50)) or "bicgstab". The test is ‖b − a x‖ ≤
  max(rtol ‖b‖, atol) with rtol = √ε of the dtype and max_iter = max(1000, 10 n) by default
  (`rtol` and `atol` are numbers >= 0, `max_iter` and `restart` ints >= 1);
  the reported residual norm is recomputed from the final x. GMRES and BiCGSTAB precondition on
  the right, so the residual they test is the true one; CG and MINRES take a Hermitian positive
  definite preconditioner. The preconditioner is anything accepted as an operator (applied as
  M r ≈ a⁻¹ r) or a `Factor` (applied by `factor_solve`), including the incomplete ones.
- **iterative_least_squares(a, b, *, damp=0.0, rtol=None, normal_rtol=None, max_iter=None,
  x0=None)** is LSMR (Fong and Saunders 2011) with its stopping rules: ‖r‖ ≤ rtol ‖b‖ +
  normal_rtol ‖a‖ ‖x‖ or ‖aᴴ r‖ ≤ normal_rtol ‖a‖ ‖r‖ (their btol and atol), both √ε by
  default.
- Both return `IterativeResult(x, converged, iterations, residual_norm)`; a run that does not
  converge returns its last iterate with converged=False and a ConvergenceWarning
  (`iterative_solve: 1 of 1 systems did not converge in 37 iterations (residual norm 2.5e-05)
  ...`).
- **Reproducibility.** Inner products are sums in eight interleaved partial sums over fixed
  blocks of 2¹⁴ entries, combined in order, and norms scale against over- and underflow
  (`cpp/linalg/krylov.hpp`, shared with the partial decompositions), so iterates do not depend
  on the thread count.
- **incomplete_factorize(a, *, kind="lu")** gives ILU(0) ("lu") or IC(0) ("cholesky") on a's
  pattern as a `Factor` of kind "incomplete_lu" or "incomplete_cholesky", accepted by
  `factor_solve` and as a preconditioner.
- **one_norm_estimate(a, *, blocks=2)** is the block 1-norm estimator of Higham and Tisseur (2000)
  with a deterministic starting block (ones, then Rademacher columns of +-1), so it takes no
  `rng`, and without the algorithm's early exit on h[ind_best], which stopped at 80% of the norm
  on test matrices; **expm_multiply(a, b, *, t=1.0)** the truncated Taylor method of Al-Mohy
  and Higham (2011) with its choice of degree and scaling from 1-norm estimates; an array `t` is
  computed by steps between sorted times. For a sparse or dense matrix the diagonal's mean mu
  shifts the operator (exp(t a) = exp(t mu) exp(t (a - mu I))) and the 1-norm of a - mu I comes
  from the entries; a LinearOperator is estimated. Both run in C++ on the operator's map
  (`cpp/sparse/expm.cpp`).

## 10. Accuracy

contracts/sparse.toml, measured by tests/sparse/test_sparse_accuracy.py: solves with every
factorization, refactorizations and the incomplete factors on matrices without fill meet the
normwise backward error n ε (1); `factor_logdet` within `n ε` of the dense value scaled by
`max(1, |exact|)` (2 for LDLᵀ); products and sums within 2 ε of the sum of the magnitudes;
converged iterative solves within their `rtol`; LSMR within 6 `cond(a) √ε` of the dense
least-squares solution; `expm_multiply` within 7 `max(1, ‖t a‖₁) ε`; the 1-norm estimate never
exceeds the norm.

## 11. Measured speed

Against scipy.sparse and scipy.sparse.linalg (bench/cases/sparse.py; ratios of comparator time
over pystat time, geometric means over the size sweep, baselines in
bench/baselines/sparse.json): construction and conversion 1.4 to 8.4 at one thread and 1.9 to
20 at ten; element-wise operations 2.4 to 3.6 and 5.4 to 8.6; reductions 1.4 to 98 and 1.7 to
230 (`argmax` along rows the most); indexing and structure 1.4 to 3.9 and 2.7 to 11; products
with dense operands 1.4 to 1.7 and 4.1 to 7.7, sparse times sparse 1.17 and 3.6; direct
factorizations 1.1 (LDLᵀ) to 1.65 (Cholesky) and their solves 1.6 to 1.8, at either thread
count (they run serially); iterative methods and `expm_multiply` 2.2 to 3.7 and 3.5 to 4.5;
`partial_eig` and `partial_svd` 1.7 to 2.1.
