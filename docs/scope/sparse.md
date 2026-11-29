# sparse scope

`pyst.sparse` provides two-dimensional sparse matrices and the numerical work that depends on
sparsity: construction and conversion, arithmetic that keeps the result sparse, direct
factorizations with fill-reducing orderings, Krylov iterative solvers and preconditioners,
matrix-free linear operators, and the action of the matrix exponential. Truncated eigenvalue and
singular value decompositions (`partial_eig`, `partial_svd`) are in `pyst.linalg`
and accept `SparseMatrix` and `LinearOperator`. There is one sparse class,
`pyst.sparse.SparseMatrix`, stored as CSR or CSC (its `format`); it is never converted to or from a
dense `ndarray` implicitly. Two placement rules decide where a sparse feature lives, both derived
from "one feature, one name": a function that produces a sparse matrix from non-sparse data, or that
computes something with no dense counterpart (factor objects, iterative methods), lives in
`pyst.sparse`; a function that already exists for dense arrays and whose operation is defined for
sparse input keeps its single name and accepts `SparseMatrix` (owner rule B; rows written
as `pyst.<f>` or `pyst.linalg.<f>` below use the names defined in the [array](array.md) and
[linalg](linalg.md) scope files). An element-wise operation is defined on sparse input only when it
maps 0 to 0, so the result stays sparse; anything else is a `TypeError` that names the explicit
conversion. Direct factorizations (LU, Cholesky, LDLᵀ and QR, real and complex, single and double
precision, with fill-reducing orderings) are pystat's own supernodal and multifrontal kernels, whose
dense blocks use Accelerate's BLAS and LAPACK; storage, products, reductions and iterative methods
are pystat's own kernels as well. Graph algorithms on
sparse adjacency matrices belong to `pyst.graph` (L2); reading and writing Matrix Market files
belongs to `pyst.io` (L1); dense banded and structured matrices belong to `pyst.linalg`.

## Functions

| Name | Decision | Reason | Cost | Depends on | Frames |
|---|---|---|---|---|---|
| `SparseMatrix` (format `"csr"` or `"csc"`) | include | One class for every compressed sparse matrix; the two orientations are a layout choice like C or F order, so they are an attribute, not two near-identical classes. CSR serves row access and products with vectors; CSC serves column access and is the input layout of the direct factorizations; the transpose of one is the other without copying | M | array core | no |
| Values of every numeric dtype (`bool` to `complex128`) | include | `bool` holds patterns and unweighted graphs, integers hold count matrices, floating and complex types hold operators; the dtype rules of the arrays apply unchanged | S | `SparseMatrix` | no |
| `string` values | exclude | Strings never enter numerical work, and a sparse string matrix has no implicit zero | S | — | no |
| `indices` `int32`, `indptr` `int64` | include | 32-bit indices halve the memory traffic of every sparse product, which is bandwidth-bound; 64-bit pointers allow more than 2³¹ stored entries; the factorization library takes 32-bit row indices | S | `SparseMatrix` | no |
| 64-bit indices (dimensions of 2³¹ or more) | exclude | Matrices with more than two billion rows or columns do not fit the working memory of the target machine at useful densities | S | — | no |
| COO as a stored format | exclude | Coordinate storage supports no efficient product, indexing or factorization, so every computation would convert it first; its one role, assembly from and export to triplets, is covered by `from_coordinates` and `coordinates` | M | — | no |
| Incremental formats (dictionary of keys, list of lists) | exclude | They exist for element-by-element insertion, which is slow in Python and is replaced by collecting triplets and calling `from_coordinates` once | M | — | no |
| Block sparse format (BSR) | exclude | Gains over CSR appear only for matrices with dense fixed-size blocks, mainly from finite elements, which are out of scope | M | — | no |
| Diagonal storage format (DIA) | exclude | Banded matrices are handled by `pyst.linalg`; diagonal construction is covered by `from_diagonals` | S | — | no |
| n-dimensional sparse arrays and one-dimensional sparse vectors | exclude | Every operation of the module (products, factorizations, Krylov methods) is defined on matrices; a sparse vector is a 1-row matrix, and count and adjacency data are matrices | L | — | no |
| `a.shape`, `a.dtype`, `a.ndim`, `a.nnz`, `a.format` | include | The matrix's own properties; `nnz` is the number of stored entries, needed to size work and judge density | S | `SparseMatrix` | no |
| `a.data`, `a.indices`, `a.indptr` | include | Direct access to the three storage arrays as `ndarray` views lets graph algorithms, assembly and value updates run without copies; `indices` and `indptr` are read-only so the canonical form (sorted, no duplicates) cannot be broken, `data` is writable | S | `SparseMatrix` | no |
| `a.T` | include | Transposition is a layout change: a CSR matrix becomes the CSC view of its transpose without copying | S | `SparseMatrix` | no |
| `a.astype(dtype)`, `a.copy()` | include | Layout methods shared with arrays; `astype` follows the casting rules and warnings | S | `SparseMatrix` | no |
| `a.asformat(format)` | include | Changing between CSR and CSC is a layout change in O(nnz), the same kind of operation as `astype` | S | `SparseMatrix` | no |
| `a.reshape(shape)` | exclude | Reshaping a sparse matrix has no common numerical use and scatters its structure | S | — | no |
| `a.to_numpy()` | exclude | There is no sparse NumPy type; dense export is `to_dense(a)` followed by `to_numpy()`, the storage arrays export directly | S | — | no |
| `from_coordinates(rows, cols, values, shape, *, format="csr")` | include | Assembly from triplets is how count matrices, edge lists, Jacobians and Matrix Market files become matrices; duplicates are summed, which is the meaning of assembly | S | `SparseMatrix` | no |
| `from_components(values, indices, indptr, shape, *, format)` | include | Builds a matrix from existing compressed arrays without re-sorting (neighbour lists, exchange with other software through `pyst.asarray`); validates the canonical form | S | `SparseMatrix` | no |
| `from_dense(x, *, format="csr")` | include | Explicit conversion from a dense array, as required by the no-implicit-conversion rule | S | `SparseMatrix` | no |
| `to_dense(a)` | include | Explicit conversion to a dense array | S | `SparseMatrix` | no |
| `coordinates(a)` | include | Returns `Coordinates(rows, cols, values)` (pyst.sparse.results) of the stored entries; the inverse of `from_coordinates`, used for writing files and for iterating over entries | S | `SparseMatrix` | no |
| `from_diagonals(diagonals, offsets, shape, *, format="csr")` | include | Diagonal scaling matrices, identity, finite-difference stencils and tridiagonal operators are built from diagonals; covers the identity with `from_diagonals(pyst.ones(n), 0, (n, n))` | S | `SparseMatrix` | no |
| Sparse identity constructor (`eye`) | exclude | Covered by `from_diagonals` | S | — | no |
| `random(shape, density, *, dtype=None, format="csr", rng=None)` | include | Random sparse matrices with uniform values are the test and benchmark inputs of every sparse kernel and the basis of sparse random projections | S | `pyst.random` | no |
| `a @ b` for two sparse matrices | include | Sparse matrix product gives Gram matrices `XᵀX`, co-occurrence `XXᵀ`, normal equations `ADAᵀ` and graph powers; the result is sparse, computed with a deterministic row-wise accumulator | M | `SparseMatrix` | no |
| `a @ x` and `x @ a` with a dense array | include | Sparse matrix-vector and matrix-matrix products are the core of every iterative method and of linear models with sparse designs; the result is dense, `ndarray.__matmul__` defers to the sparse operand | S | `SparseMatrix` | no |
| `a + b`, `a - b`, `-a` for sparse matrices | include | Shifting and combining operators (`M - hJ`, `A + Aᵀ`, `A - σI`) keeps the union pattern sparse | S | `SparseMatrix` | no |
| `a + x` with a dense array or nonzero scalar | exclude | The result would be dense; silently densifying a large matrix is never what the caller wants, so it raises `TypeError` naming `to_dense` | S | — | no |
| `a * b` element-wise: sparse with sparse, scalar or broadcast dense array | include | Hadamard products and row or column scaling (`X * w`, TF-IDF weighting, `D * A`) keep the left pattern or the intersection; the result is sparse | S | `SparseMatrix` | no |
| `a / s` and `a / x` by a scalar or broadcast dense array | include | Row and column normalization (dividing by row norms or degrees) keeps the pattern; division of a sparse by a sparse matrix is rejected because 0/0 fills every unstored entry | S | `SparseMatrix` | no |
| `a ** p` for a positive scalar `p` | include | Squaring entries for variances and Frobenius-type sums, and powers of weights; maps 0 to 0 | S | `SparseMatrix` | no |
| Comparisons with a scalar (`a > t`, `a < t`, `a >= t`, `a <= t`, `a != 0`) | include | Thresholding similarities into ε-graphs and building masks; allowed only when the comparison at 0 is False, so the result is a sparse `bool` matrix, otherwise `ValueError` | S | `SparseMatrix` | no |
| `a & b`, `a \| b`, `a ^ b` for `bool` matrices | include | Intersection, union and symmetric difference of sparsity patterns (graph edges, Jacobian patterns) | S | `SparseMatrix` | no |
| `~a` | exclude | The complement of a sparse pattern is dense | S | — | no |
| Zero-preserving element-wise functions of `pyst` (`sign`, `sqrt`, `expm1`, `log1p`, `sin`, `tan`, `asin`, `atan`, `sinh`, `tanh`, `floor`, `ceil`, `trunc`, `rint`, `conj`, `real`, `imag`, `isnan`) and the built-ins `abs(a)` and `round(a, ndigits)` through `__abs__` and `__round__` | include | One name per feature: the element-wise function applies to the stored values and keeps the pattern; `log1p` gives sublinear term frequencies, `abs` and `sqrt` are used in scaling | S | `SparseMatrix`, array core | no |
| Element-wise functions with f(0) ≠ 0 (`exp`, `cos`, `log`, `isfinite`, and similar) | exclude | The result would be dense; raises `TypeError` naming `to_dense` | S | — | no |
| `pyst.maximum(a, b)`, `pyst.minimum(a, b)` for sparse matrices | include | Symmetrizing directed neighbour graphs as `maximum(A, Aᵀ)` and clipping; both map (0, 0) to 0 | S | `SparseMatrix` | no |
| `pyst.sum(a, axis=None)` | include | Row and column sums give degrees, totals of count matrices and normalizations; `axis=None` gives a scalar, an axis gives a dense 1-D array | S | `SparseMatrix` | no |
| `pyst.mean`, `pyst.var`, `pyst.std` with `axis` | include | Column means and variances standardize sparse design matrices without densifying them; implicit zeros count as observations | S | `pyst.sum` | no |
| `pyst.min`, `pyst.max`, `pyst.argmin`, `pyst.argmax` with `axis` | include | Range scaling of features and the strongest entry per row (assignments, nearest neighbour); implicit zeros take part | S | `SparseMatrix` | no |
| `pyst.count_nonzero(a, axis=None)` | exclude | Not a top-level function; document frequency per term, unweighted degree per node and density checks are `pyst.sum(a != 0, axis=)`, where `a != 0` is a sparse `bool` matrix | S | — | no |
| `pyst.any`, `pyst.all` with `axis` | include | Row and column emptiness tests on patterns; cheap and consistent with the other reductions | S | `SparseMatrix` | no |
| `pyst.prod`, `pyst.median`, `pyst.quantile`, cumulative sums | exclude | On sparse data they are almost always zero or produce dense results; they have no sparse-specific use | S | — | no |
| `a[i, j]` with two integers | include | Reading a single entry; returns a Python scalar, 0 when unstored | S | `SparseMatrix` | no |
| `a[rows, cols]` with slices, integer arrays or `bool` masks | include | Row batches, train and test splits, vocabulary pruning, permutations and submatrices; the result is sparse and two-dimensional; one row is selected as `a[i:i+1, :]` | M | `SparseMatrix` | no |
| A single integer index on one axis (`a[i, :]`, `a[:, j]`) | exclude | An integer index drops its axis, and sparse matrices are two-dimensional only; raises `TypeError` naming the slice form `a[i:i+1, :]` | S | — | no |
| Item assignment `a[...] = v` | exclude | Inserting entries into compressed storage is O(nnz) per call; values are changed through `a.data` and new structure is built with `from_coordinates` | M | — | no |
| `pyst.concat(matrices, axis=0)` for sparse matrices | include | Stacking feature blocks, assembling block systems such as KKT matrices from row and column blocks | S | `SparseMatrix` | no |
| `pyst.linalg.kron(a, b)` for sparse matrices | include | Kronecker products build separable operators (two-dimensional stencils) and design matrices of crossed random effects | S | `SparseMatrix` | no |
| `pyst.linalg.block_diag(matrices)` for sparse matrices | include | Block-diagonal covariance and design matrices of mixed models and stacked independent systems | S | `SparseMatrix` | no |
| `pyst.tril(a, k)`, `pyst.triu(a, k)` | include | Triangular parts for symmetric storage, Gauss–Seidel splittings and triangular solves | S | `SparseMatrix` | no |
| `pyst.diagonal(a, k)`, `pyst.linalg.trace(a)` | include | Diagonals for Jacobi preconditioning, Laplacian degrees and checks; the diagonal is returned dense | S | `SparseMatrix` | no |
| `drop_zeros(a, *, atol=0.0)` | include | Removes stored entries with magnitude at most `atol`: cancellation after arithmetic and pruning of weak similarities; explicit zeros are otherwise kept so a fixed pattern (Jacobian, factorization reuse) is preserved | S | `SparseMatrix` | no |
| `kronsum(a, b)` | exclude | Covered by `pyst.linalg.kron(a, I) + pyst.linalg.kron(I, b)` | S | — | no |
| Public fill-reducing and bandwidth orderings (AMD, COLAMD, nested dissection, reverse Cuthill–McKee) | exclude | Orderings serve the factorizations and are chosen there through `ordering=`; reverse Cuthill–McKee is a graph algorithm and belongs to `pyst.graph` | M | — | no |
| `factorize(a, *, kind, ordering="default")` | include | A sparse factorization is a different object from a dense one: permuted, with sparse factors, reused for many right-hand sides; returns a factor object | L | own supernodal and multifrontal kernels | no |
| `factorize(kind="lu")` | include | General square systems: implicit ODE steps, Newton iterations, unsymmetric models | S | `factorize` | no |
| `factorize(kind="cholesky")` | include | Symmetric positive definite systems: normal equations, precision matrices and the mixed-model equations; the fastest and most stable direct path | S | `factorize` | no |
| `factorize(kind="ldlt")` | include | Symmetric indefinite systems: saddle-point (KKT) systems of interior-point optimization and shift-invert with a shift inside the spectrum | S | `factorize` | no |
| `factorize(kind="qr")` | include | Sparse least squares with rectangular designs without forming `XᵀX`, which squares the condition number | S | `factorize` | no |
| `refactorize(factor, a)` | include | Reuses the symbolic analysis when only the values change on the same pattern: every Newton step of an implicit ODE solver, every iteration of REML and interior-point methods; often the dominant saving | S | `factorize` | no |
| `factor_solve(factor, b, *, transpose=False)` | include | Solves with an existing factorization for dense right-hand sides (vector or matrix); for a QR factor it returns the least-squares solution | S | `factorize` | no |
| `factor_logdet(factor)` | include | Sign and log-determinant from an existing factorization, needed by restricted likelihoods of mixed models and Gaussian Markov random fields without factorizing twice | S | `factorize` | no |
| `pyst.linalg.solve(a, b)` for a sparse `a` | include | Solving a linear system is one feature; a one-shot solve with a sparse matrix factorizes internally and returns a dense solution | S | `factorize` | no |
| `pyst.linalg.least_squares(a, b)` for a sparse `a` | include | One-shot least-squares solution with a sparse design through sparse QR | S | `factorize(kind="qr")` | no |
| `pyst.linalg.logdet(a)` for a sparse `a` | include | Log-determinant of a sparse matrix as a one-shot call, the same feature as the dense one | S | `factorize` | no |
| `pyst.linalg.solve(a, b, structure="lower" \| "upper")` for a sparse triangular `a` | include | Forward and back substitution with given sparse triangular matrices (Gauss–Seidel sweeps, user-supplied factors) | S | `SparseMatrix` | no |
| `pyst.linalg.inv(a)`, `pyst.linalg.det(a)` for a sparse `a` | exclude | The inverse of a sparse matrix is dense, and the determinant overflows; both are covered by `factor_solve` and `factor_logdet` | S | — | no |
| Sparse right-hand sides in `factor_solve` | exclude | The solution of a sparse system is generally dense; sparse right-hand sides have no common use outside elimination internals | M | — | no |
| Own supernodal or multifrontal factorization kernels | include | Accelerate's Sparse Solvers give different bits from run to run at a fixed thread count (measured on a 90 000-row Laplacian, LU and Cholesky), and only a process-wide single-thread setting makes them reproducible, which would also serialize dense BLAS and LAPACK; own kernels keep results bit-identical, with dense blocks in Accelerate's BLAS and LAPACK, which are reproducible | L | Accelerate BLAS and LAPACK | no |
| `iterative_solve(a, b, *, method, x0=None, rtol=None, atol=0.0, max_iter=None, restart=None, preconditioner=None)` | include | Krylov methods solve systems too large to factorize or available only as operator products; one function with a `method` option, accepting `SparseMatrix`, `LinearOperator` or dense arrays, returning a result with `x`, `converged`, `iterations` and the residual norm | M | `LinearOperator` | no |
| `iterative_solve(method="cg")` | include | Conjugate gradients for symmetric positive definite systems: normal equations, Laplacians, Gaussian process and ridge systems | S | `iterative_solve` | no |
| `iterative_solve(method="minres")` | include | Symmetric indefinite systems (saddle points, shifted operators) where conjugate gradients breaks down | S | `iterative_solve` | no |
| `iterative_solve(method="gmres", restart=)` | include | Restarted GMRES for general unsymmetric systems, including Newton–Krylov steps with matrix-free Jacobians; residual decreases monotonically | M | `iterative_solve` | no |
| `iterative_solve(method="bicgstab")` | include | Unsymmetric systems with constant memory per iteration and no restart length to tune | S | `iterative_solve` | no |
| Other Krylov methods (QMR, TFQMR, CGS, BiCG, LGMRES, GCROT) | exclude | Their convergence advantages over GMRES and BiCGSTAB are problem-specific; BiCG and QMR also need transposed products | M | — | no |
| `iterative_least_squares(a, b, *, damp=0.0, rtol=None, normal_rtol=None, max_iter=None, x0=None)` | include | LSMR for large sparse least squares and damped (ridge) least squares; used by trust-region nonlinear least squares and by regression with very large sparse designs; the normal-equation residual decreases monotonically, which makes the stopping rule reliable | M | `LinearOperator` | no |
| LSQR | exclude | Solves the same problem as LSMR with the same cost per iteration and a less reliable stopping behaviour | S | — | no |
| `incomplete_factorize(a, *, kind="lu")` | include | ILU(0) preconditioner for unsymmetric iterative solves; turns many non-converging GMRES and BiCGSTAB runs into converging ones; the result is accepted as `preconditioner=` | M | `SparseMatrix` | no |
| `incomplete_factorize(kind="cholesky")` | include | IC(0) preconditioner for conjugate gradients on symmetric positive definite systems | S | `incomplete_factorize` | no |
| Threshold incomplete factorizations (ILUT, ILUTP) | exclude | Fill and drop parameters need per-problem tuning; a complete factorization of the matrix or of an approximation covers the hard cases | M | — | no |
| Algebraic multigrid preconditioners | exclude | Their main use is elliptic PDE discretizations, which are out of scope | L | — | no |
| Separate Jacobi and SSOR preconditioner functions | exclude | A Jacobi preconditioner is `from_diagonals(1 / pyst.diagonal(a), 0, a.shape)`, already a valid `preconditioner=`; any `LinearOperator` or factor object is accepted as a preconditioner | S | — | no |
| `LinearOperator(shape, matvec, *, rmatvec=None, matmat=None, dtype)` | include | Matrix-free operators: Jacobian-vector products, implicitly centred sparse data (`X - 1μᵀ`) for PCA, inverses through factorizations, compositions; accepted by every iterative, eigenvalue and exponential function | S | — | no |
| `@`, `+`, `-`, scalar `*` and `.T` on `LinearOperator` | include | Composition, sums, scaling and the adjoint (when `rmatvec` is given) build operators like `AᵀA + λI` without forming them | S | `LinearOperator` | no |
| Conversion function from matrices to operators (`aslinearoperator`) | exclude | Functions that take operators accept `SparseMatrix` and dense arrays directly | S | — | no |
| `partial_eig`, `partial_svd` in `pyst.sparse` | exclude | Truncated decompositions are one feature each in `pyst.linalg`, which accepts `SparseMatrix` and `LinearOperator` (owner rule B); shift-invert there uses `factorize` for sparse input | — | — | no |
| `expm_multiply(a, b, *, t=1.0)` | include | The action `exp(tA)B` without forming `exp(tA)`: transition probabilities of continuous-time Markov chains and multi-state survival models, linear ODE systems, exponential integrators; `t` may be an array of times; accepts `SparseMatrix`, `LinearOperator` and dense arrays | M | `one_norm_estimate` | no |
| `pyst.linalg.expm(a)` for a sparse `a` | exclude | The exponential of a sparse matrix is generally dense; `expm_multiply` covers the uses | M | — | no |
| `one_norm_estimate(a, *, blocks=2)` | include | Estimates ‖A‖₁ from a few products (block 1-norm estimator); needed by `expm_multiply`, and gives condition estimates ‖A‖₁‖A⁻¹‖₁ when `A⁻¹` is a factor wrapped in a `LinearOperator` | S | `LinearOperator` | no |
| `pyst.linalg.vector_norm(a, ord=, axis=)` and `pyst.linalg.matrix_norm(a, ord=)` for a sparse `a` | include | Row norms (`vector_norm(a, axis=1)`) for L2 normalization of TF-IDF and similarity matrices; Frobenius, 1- and ∞-norms for convergence checks; the 2- and nuclear norms raise `TypeError` naming `pyst.linalg.partial_svd(a, 1)` | S | `SparseMatrix` | no |
| Condition number function for sparse matrices | exclude | Covered by `one_norm_estimate` on the matrix and on its factorization | S | — | no |
| `pyst.linalg.matrix_power(a, n)` for a sparse `a` | exclude | Repeated `@` covers the rare uses; powers fill in quickly | S | — | no |
| `pyst.einsum`, `pyst.sort` and other array functions on sparse input | exclude | They have no sparse-specific use; `einsum` on sparse operands needs a separate contraction engine | L | — | no |
| Type test function (`issparse`) | exclude | `isinstance(x, pyst.sparse.SparseMatrix)` is the one way to ask | S | — | no |
| Graph algorithms (components, shortest paths, Laplacians, orderings) | exclude | They belong to `pyst.graph` (L2), which takes `SparseMatrix` adjacency matrices | M | — | no |
| Sparse file formats (Matrix Market, compressed archives) | exclude | Files are read and written by `pyst.io` only; `SparseMatrix` follows the state protocol, so pickle and `.pyst` files cover saving | S | — | no |

## Needed by upper layers

- **L1 `pyst.io` (Matrix Market)**: `from_coordinates` with summed duplicates for coordinate
  files, including mirrored entries of symmetric, skew-symmetric and Hermitian files; `bool`
  matrices for `pattern` files; integer, real and complex value dtypes; `coordinates` for writing;
  the state protocol of `SparseMatrix` (type name, version, shape, format and three buffers) for
  `.pyst` files and pickle.
- **L2 `pyst.graph`**: CSR adjacency with direct read-only access to `indptr` and `indices` and
  writable `data`; `a.T` as a free reverse graph; `from_coordinates` and `from_components` for edge
  lists and neighbour lists; `pyst.sum(a, axis=)` and `pyst.sum(a != 0, axis=)` for weighted and
  unweighted degrees; `maximum(a, a.T)` and `a + a.T` for symmetrization; `drop_zeros`;
  `pyst.linalg.partial_eig(structure="hermitian")` with `sigma` for Laplacian spectra; sparse `@` with vectors for power
  iteration.
- **L2 `pyst.ode`**: sparse Jacobians assembled with `from_coordinates` on a fixed pattern;
  `M - h·γ·J` with sparse `+`, `-` and scalar `*`, keeping explicit zeros so the pattern stays
  fixed; `factorize(kind="lu")`, `refactorize` and `factor_solve` for Newton iterations; mass
  matrices as `SparseMatrix`; `iterative_solve(method="gmres")` with a `LinearOperator` for
  Newton–Krylov; `expm_multiply` for exponential integrators and linear systems.
- **L2 `pyst.optim`**: sparse Jacobians in nonlinear least squares with `iterative_least_squares`
  (damped, as a trust-region subproblem) and `LinearOperator`; `factorize(kind="ldlt")` with
  `refactorize` for KKT systems of interior-point methods; `A * d` scaling and sparse `@` for normal
  equations `ADAᵀ` followed by `factorize(kind="cholesky")`; `pyst.concat` for block assembly.
- **L2 `pyst.calculus`**: sparse Jacobian results built with `from_coordinates` from a given
  sparsity pattern.
- **L3 `pyst.regress`**: sparse design matrices in linear and generalized linear models: `Xᵀ @ X`
  and `Xᵀ @ y`, row weights `X * w` (IRLS), `factorize(kind="qr")` and `factorize(kind="cholesky")`,
  `iterative_least_squares` with `damp` for ridge on very large designs; column means and variances
  along `axis=0` without densifying; `LinearOperator` for centred designs. Mixed models: sparse
  random-effects designs built with `pyst.linalg.kron` and `pyst.linalg.block_diag`,
  `factorize(kind="cholesky")` with `refactorize` across variance-parameter iterations,
  `factor_solve` and `factor_logdet` for the restricted likelihood.
- **L3 `pyst.bayes`, `pyst.ts`**: sparse precision matrices with Cholesky, `factor_solve` and
  `factor_logdet`; `expm_multiply` for continuous-time Markov models (also `pyst.survival`
  multi-state models).
- **L4 `pyst.text`**: count matrices built with `from_coordinates` in `int32` or `int64`; document
  frequency with `pyst.sum(x != 0, axis=0)`; IDF weighting with broadcast `*`; sublinear term
  frequency with `pyst.log1p`; row normalization with `pyst.linalg.vector_norm(x, axis=1)` and
  broadcast `/`; column selection for vocabulary pruning and row selection for batches and splits;
  `pyst.concat` along columns; `x @ x.T` for co-occurrence and cosine similarity; `astype` to
  `float32`.
- **L4 `pyst.embed`**: `pyst.linalg.partial_svd` with both methods on `SparseMatrix` and on
  `LinearOperator` (centred data for PCA of sparse input); `pyst.linalg.partial_eig(structure="hermitian")` for spectral
  embedding; column means; sparse `@` with dense blocks.
- **L4 `pyst.cluster`, `pyst.learn`**: neighbour graphs built with `from_components` from k-d tree
  results; symmetrization with `pyst.maximum(a, a.T)`; thresholding with comparisons and
  `drop_zeros`; degree normalization with broadcast `*` and `/`; `pyst.linalg.partial_eig(structure="hermitian")` with
  `sigma` or `which` for normalized Laplacians in spectral clustering; feature scaling of sparse
  inputs with `pyst.max(abs(x), axis=0)` and broadcast `/`; `x @ w` and `x @ y.T` for linear models
  and pairwise similarities.

## Rows to review

**Owner rules (decided)**

- **Rule B (decided)**: "a function that exists for dense arrays accepts a `SparseMatrix` under the
  same name when its operation is defined for sparse input". The rows written as `pyst.<f>` and
  `pyst.linalg.<f>` above, the one-shot `pyst.linalg.solve`, `least_squares` and `logdet`, and the
  truncated decompositions in `pyst.linalg` rely on it. If it is rejected, those rows need a
  sparse-only namespace, which conflicts with conventions section 1.

**Decided**

- One class `SparseMatrix` with `format` `"csr"` or `"csc"`.
- COO is not a stored format; assembly is `from_coordinates`.
- `sparse + dense` and `sparse + nonzero scalar` are rejected with `TypeError`.
- A single integer index on one axis (`a[i, :]`) is not allowed; slices (`a[i:i+1, :]`) are.
- BiCGSTAB: included. LSQR: excluded.
- ILU(0) and IC(0): included.
- Generalized symmetric eigenproblems: excluded.
- Truncated decompositions: in `pyst.linalg` (`partial_svd`, `partial_eig`).
- Direct factorizations: pystat's own kernels. Accelerate's Sparse Solvers were measured and are
  not reproducible run to run at a fixed thread count; the owner chose own deterministic
  supernodal and multifrontal kernels over registering an exception.

**Decided with the owner**
- Rule B is accepted, including `LinearOperator` for functions that need only products.
- `a[i, j]` with two integers returns a scalar and is allowed; only indexing that would drop one
  axis of the matrix (`a[i, :]`) is excluded.
