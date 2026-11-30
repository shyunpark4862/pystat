# linalg scope

`pyst.linalg` is dense linear algebra on `pyst.ndarray`: solving linear systems and least-squares
problems, factorizations, truncated decompositions (a few eigenpairs or singular triplets), norms
and other matrix quantities, subspaces, matrix functions, matrix equations and the dense structured
matrices (banded, triangular, Toeplitz) that upper layers meet most often. Every function works on
the last two axes and broadcasts over any leading axes, so a stack of matrices `(..., M, N)` is
handled in one call; for a batch, `pyst.LinAlgError` names the batch index that failed. Accepted
dtypes are `float32`, `float64`, `complex64` and `complex128` (integer and `bool` input is widened
to `float64`); `float32` and `complex64` are computed in their own precision. **dtype rule**: real
input gives real output, and when no real result exists the output is filled with `nan` without a
warning, exactly as element-wise `sqrt` of a negative real gives `nan` (for example `sqrtm` and
`logm` of a real matrix with a negative real eigenvalue); complex input gives complex output. An
exactly singular or not-positive-definite input raises `pyst.LinAlgError`; a nearly singular one
gives the result and a `ConditioningWarning`. Large dense work calls Apple Accelerate (BLAS and
LAPACK), outside pystat's parallel regions. **Boundaries**: the `@` operator is in the array core;
outer products are written with broadcasting and other contractions with the top-level `einsum`;
transposition and `pyst.conj` are array-core operations; sparse matrices, sparse factorizations and
iterative solvers are in `pyst.sparse`, while the truncated decompositions here accept
`pyst.sparse.SparseMatrix` and `pyst.sparse.LinearOperator` (owner rule B, see Rows to
review); FFT-based work is in `pyst.fft`; nonlinear and constrained least squares (bounds,
non-negativity) are in `pyst.optim` (`pyst.optim.nonlinear_least_squares`); polynomial-specific
matrices (companion, Vandermonde) are built in `pyst.poly`. **One rule decides between an option and
a separate function**: one mathematical problem on a full matrix is one function, and the matrix's
structure (`structure=`), the algorithm (`method=`) and what is returned (`vectors=`,
`mode=`, `pivoting=`) are options; a separate function exists only when the input itself has a
different form (banded storage, Toeplitz generators, the two diagonals of a tridiagonal matrix, an
existing factorization) or when the problem is a different one: a truncated decomposition computes
`k` eigenpairs or singular triplets by iterative methods, with a convergence result, and is one
feature per decomposition (`partial_svd`, `partial_eig`). Truncated decompositions
of sparse input are not batched. **Results**: functions return arrays or, for factorizations and
other multi-part results, named tuples: tuple subclasses with fixed field names, whose classes live
in `pyst.linalg.results`. The field order is documented and unpacking works as for any tuple (`l, u,
permutation = pyst.linalg.lu(a)`, or `pyst.linalg.lu(a).u`). Permutations are returned as `int64` index
arrays, not permutation matrices. No function accepts frames: a matrix result does not carry column
labels of its input, so `Frames` is `no` throughout and a frame is converted with `to_array()`.

## Functions

| Name | Decision | Reason | Cost | Depends on | Frames |
|---|---|---|---|---|---|
| `trace(a, *, k=0)` | include | Sum of a diagonal over the last two axes; appears in likelihoods, effective degrees of freedom (trace of a hat matrix) and matrix norms | S | — | no |
| `cross(a, b, *, axis=-1)` | include | Vector product of 3-vectors; surface normals, areas and orientation tests in spatial and image geometry | S | — | no |
| `kron(a, b)` | include | Kronecker product; covariance structures of mixed models and VAR models, vectorized forms of matrix equations | S | — | no |
| `block_diag(arrays)` | include | Builds a block-diagonal matrix; random-effect covariance of mixed models, stacked multi-output systems | S | — | no |
| `toeplitz(c, *, r=None)` | include | Builds a Toeplitz matrix from its first column and row; autocovariance matrices in time series, convolution matrices in signal processing | S | — | no |
| `circulant(c)` | include | Builds a circulant matrix; periodic convolution and periodic-boundary operators, test cases for FFT-based methods | S | — | no |
| `hankel(c, *, r=None)` | include | Builds a Hankel matrix; trajectory matrices of singular spectrum analysis and subspace system identification | S | — | no |
| `matrix_power(a, n)` | include | Integer power by repeated squaring (negative `n` through the inverse); multi-step transition matrices of Markov chains, walk counts in graphs | S | `inv` | no |
| `matrix_power(a, p)` with non-integer `p` | exclude | Fractional powers are rarely needed; `sqrtm` covers the common case p = 1/2 and Hermitian matrices are handled through `eig(structure="hermitian")` | M | Schur | no |
| `matmul`, `dot` | exclude | Duplicates the `@` operator, which already broadcasts over leading axes | S | — | no |
| `vecdot`, `inner`, `outer`, `tensordot` | exclude | Vector and tensor contractions are `@`, broadcasting and the top-level `einsum`; a second path would break one feature, one name | S | — | no |
| `multi_dot(*arrays)` | exclude | Choosing the cheapest order of a matrix chain matters only for long chains of very unequal shapes; written explicitly with `@` or through `einsum` | S | — | no |
| `companion(p)`, `vander(x)` | exclude | Polynomial matrices are built in `pyst.poly`, where polynomial roots and fits are computed; `eig` provides the eigenvalues of a companion matrix | S | — | no |
| `hilbert`, `pascal`, `hadamard`, `leslie`, other named test matrices | exclude | Test and teaching matrices with little use in data analysis; tests build them themselves | S | — | no |
| `vector_norm(x, *, ord=2, axis=None, keepdims=False, out=None)` | include | Vector p-norms (1, 2, inf, general p); convergence tests, distances, normalization | S | — | no |
| `matrix_norm(a, *, ord="fro", keepdims=False, out=None)` | include | Frobenius, induced 1-, 2- and inf-norms and the nuclear norm; error measures, regularization and convergence tests. The 2- and nuclear norms are a thin layer over singular values | S | `svd` | no |
| `norm(x, *, ord, axis)` | exclude | One function for vector and matrix norms would infer which norm from `axis` and give `ord` two meanings; the two norms are separate mathematical features with different `ord` values | S | — | no |
| `cond(a, *, ord=2, estimate=None)` | include | Condition number: exact (2-norm from singular values) or an O(n²) 1-norm estimate after LU for large matrices; diagnoses collinearity in regression and decides when `ConditioningWarning` is due | S | `svd`, `lu` | no |
| `det(a)` | include | Determinant from LU; change of variables, characteristic tests, small closed-form problems | S | `lu` | no |
| `logdet(a)` | include | Returns `(sign, log_abs_det)`; the log-determinant of covariance matrices appears in every multivariate normal likelihood and overflows if computed as `log(det(a))` | S | `lu` | no |
| `rank(a, *, rtol=None, structure="general")` | include | Numerical rank from singular values (eigenvalues when Hermitian); detects rank-deficient designs and identifiability problems | S | `svd` | no |
| `inv(a, *, structure="general")` | include | Explicit inverse, with `structure="positive_definite"` (Cholesky) and the other `solve` structures; needed when the inverse itself is the result, for example covariance of estimates (inverse information matrix). Thin layer over a factorization | S | `lu`, `cholesky`, `ldl` | no |
| `pinv(a, *, rtol=None, structure="general")` | include | Moore–Penrose pseudo-inverse from the SVD; minimum-norm solutions and generalized inverses of singular covariance matrices | S | `svd`, `eig` | no |
| `solve(a, b, *, structure="general", transpose=False, unit_diagonal=None)` | include | Solves square systems; `structure` is `"general"` (LU), `"symmetric"`/`"hermitian"` (LDL), `"positive_definite"` (Cholesky), `"lower"`/`"upper"` (triangular), so one name covers every full-storage case; `transpose` solves with the (conjugate) transpose. Thin layer over the factorizations | M | `lu`, `ldl`, `cholesky` | no |
| `solve_triangular(a, b, ...)` | exclude | Covered by `solve(structure="lower" \| "upper", unit_diagonal=)`; the input is a full matrix, so by the intro rule it is an option | S | — | no |
| `least_squares(a, b, *, rtol=None, method="qr")` | include | Linear least squares and minimum-norm solutions with rank detection; `method` is `"qr"` (pivoted QR, fast) or `"svd"` (most robust); returns `(x, rank)`. The basis of regression and curve fitting. Thin layer over the factorizations. The nonlinear problem is `pyst.optim.nonlinear_least_squares` | M | `qr`, `svd` | no |
| Bounded and non-negative least squares | exclude | Constrained problems with an active set belong to `pyst.optim`, which builds them on `qr_insert` and `qr_delete` | M | — | no |
| Equality-constrained and generalized (Gauss–Markov) least squares | exclude | `pyst.regress` solves constrained and generalized linear models by transforming with Cholesky and QR; a separate routine adds little | M | — | no |
| `solve_banded(ab, b, *, lower_bandwidth, upper_bandwidth=None, structure="general")` | include | Banded systems in band storage, general (banded LU) or `"positive_definite"` (banded Cholesky); interpolating and smoothing splines, collocation for boundary value problems, implicit ODE steps with banded Jacobians. Thin layer over LAPACK band solvers | M | — | no |
| `solve_tridiagonal(dl, d, du, b)` | exclude | A tridiagonal matrix is the band case `lower_bandwidth=upper_bandwidth=1` of `solve_banded`, which uses the tridiagonal solver internally | S | — | no |
| `solve_toeplitz(c, r, b)` | include | O(n²) Levinson solve of Toeplitz systems; Yule–Walker equations and autoregressive fitting in time series, linear prediction in signal processing. Warns with `ConditioningWarning` when a leading minor is nearly singular | M | — | no |
| `solve_circulant(c, b)` | exclude | A circulant solve is a division of Fourier transforms; `pyst.fft` and `pyst.signal` do it directly, and linalg is implemented before FFT in L0 | S | `pyst.fft` | no |
| Cauchy and Vandermonde solvers | exclude | Fast special-purpose solvers with narrow use; polynomial fitting uses `least_squares` on a basis matrix | M | — | no |
| `tensorsolve`, `tensorinv` | exclude | A reshape followed by `solve` or `inv`; no separate mathematics | S | — | no |
| `lu(a, *, packed=False)` | include | LU with partial pivoting of square and rectangular matrices; returns `(l, u, permutation)`, or `(lu, permutation)` with `packed=True` for reuse in `lu_solve`. Thin layer over LAPACK `getrf` | S | — | no |
| `lu_solve(lu, permutation, b, *, transpose=False)` | include | Solves with an existing LU factor; the same matrix with many right-hand sides, Newton iterations of implicit ODE solvers that keep their iteration matrix | S | `lu` | no |
| `cholesky(a, *, output="lower", pivoting=False)` | include | Cholesky factor of positive definite matrices: sampling multivariate normals, whitening, normal equations, Gaussian processes. `pivoting=True` handles positive semidefinite matrices and returns `(c, permutation, rank)` | M | — | no |
| `cholesky_solve(c, b, *, structure="lower")` | include | Solves with an existing Cholesky factor (two triangular solves); repeated solves with covariance matrices in likelihood evaluations | S | `cholesky` | no |
| `cholesky_update(c, v, *, downdate=False, structure="lower")` | include | Rank-one update or downdate of a Cholesky factor in O(n²); recursive and online least squares, quasi-Newton updates, leave-one-out computations | M | `cholesky` | no |
| `ldl(a, *, structure="hermitian")` | include | Bunch–Kaufman LDLᵀ/LDLᴴ factorization of symmetric indefinite matrices; returns `(l, d, permutation)`; saddle-point (KKT) systems of constrained optimization and interior-point methods, inertia counts | M | — | no |
| `qr(a, *, mode="reduced", pivoting=False)` | include | Householder QR; `mode` is `"reduced"`, `"complete"` or `"r"`; `pivoting=True` gives column-pivoted, rank-revealing QR and returns `(q, r, permutation)`. Basis of least squares and regression. Thin layer over LAPACK `geqrf`/`geqp3` | S | — | no |
| `qr_update(q, r, u, v)` | include | Rank-one update of a QR factorization in O(n²); recursive least squares and model updates without refactoring | M | `qr` | no |
| `qr_insert(q, r, x, k, *, axis)` | include | Inserts rows (new observations) or columns (new predictors) into a QR factorization; stepwise regression, active-set methods, online regression | M | `qr` | no |
| `qr_delete(q, r, k, *, count=1, axis)` | include | Removes rows or columns from a QR factorization; backward elimination, leave-out diagnostics, active-set methods | M | `qr` | no |
| `rq`, `ql`, `lq` | exclude | Obtained from `qr` of the transpose or reversed matrix; no separate use case justifies three more names | S | — | no |
| `svd(a, *, full=None, vectors=True)` | include | Singular value decomposition; returns `(u, s, vh)`, or `s` with `vectors=False`. PCA, low-rank approximation, pseudo-inverses, rank and norms. Thin layer over LAPACK (divide and conquer with a QR-iteration fallback) | M | `qr` | no |
| `svd(..., k=, method="randomized")` | exclude | A truncated decomposition is its own feature, `partial_svd`, which also has the randomized method | — | `partial_svd` | no |
| `eigh`, `eigvals`, `eigvalsh`, `svdvals` | exclude | Covered by `eig(structure="hermitian")` and `vectors=False`, and by `svd(vectors=False)`; separate names for options would break the intro rule | S | — | no |
| `eig(a, *, b=None, structure="general", vectors=True, index_range=None, value_range=None)` | include | Standard and generalized eigenproblems; returns `(w, v)` or `w`. `structure="symmetric"` or `"hermitian"` gives real ascending eigenvalues and orthonormal vectors (with `b` positive definite for the generalized case); `index_range`/`value_range` (Hermitian only) compute a subset. PCA and factor analysis, polynomial roots from companion matrices, stability of linear systems, stationary distributions. Thin layer over LAPACK `geev`/`syevr`/`ggev`/`sygvd` | M | `hessenberg`, `schur` | no |
| `eig_tridiagonal(d, e, *, vectors=True, index_range=None, value_range=None)` | include | Symmetric tridiagonal eigenproblem from its two diagonals in O(n²); Gauss quadrature nodes and weights (Golub–Welsch) and roots of orthogonal polynomials, Lanczos post-processing | S | — | no |
| `eig_banded(ab, ...)` | exclude | Banded symmetric eigenproblems are rare in this library's uses; small ones are dense, large ones go to `pyst.sparse` | M | — | no |
| Left eigenvectors (`eig(..., left=True)`) | exclude | The left eigenvectors of `a` are the right eigenvectors of its conjugate transpose, and their main use (eigenvalue condition numbers) has no user in the upper layers | S | — | no |
| `partial_svd(a, k, *, method="lanczos", v0=None, rtol=None, max_iter=None, oversamples=None, power_iterations=None, rng=None)` | include | The `k` largest singular triplets without a full decomposition, by Golub–Kahan–Lanczos bidiagonalization with thick restart: truncated SVD and latent semantic analysis of large and sparse count matrices, PCA of large data, low-rank approximation, the spectral norm (`k=1`). Accepts dense arrays, `SparseMatrix` and `LinearOperator`; returns `(u, s, vh, converged)` | L | Lanczos kernel, `svd` | no |
| `partial_svd(method="randomized", oversamples=, power_iterations=, rng=)` | include | Randomized range finding gives truncated SVDs of very large matrices with a fixed number of passes over the data, which suits embeddings where moderate accuracy suffices | M | `qr`, `svd`, `pyst.random` | no |
| `partial_eig(a, k, *, structure="general", which=None, sigma=None, v0=None, rtol=None, max_iter=None, rng=None)` | include | A few extreme eigenpairs of a large symmetric or Hermitian matrix by thick-restart Lanczos: spectral clustering and embedding, graph connectivity, principal components of large covariance operators. Accepts dense arrays, `SparseMatrix` and `LinearOperator`; returns `(w, v, converged)` | L | Lanczos kernel, `eig_tridiagonal` | no |
| `partial_eig(structure="hermitian", sigma=)` shift-invert | include | Eigenvalues nearest a shift, in particular the smallest eigenvalues of graph Laplacians (Fiedler vector), converge in few iterations only with shift-invert through an LDLᵀ or Cholesky factorization (`ldl` for dense input, `pyst.sparse.factorize` for sparse input) | M | `ldl`, `cholesky`, `pyst.sparse.factorize` | no |
| Generalized problems `Ax = λBx` in `partial_eig(structure="hermitian")` | exclude | Their main uses are finite-element vibration problems, out of scope; a symmetric positive definite `B` can be handled by the caller with a Cholesky factor and a `LinearOperator` | M | — | no |
| `partial_eig(a, k, *, structure="general", which=None, sigma=None, v0=None, rtol=None, max_iter=None, rng=None)` | include | A few eigenvalues of a large unsymmetric matrix by Krylov–Schur: stability of Jacobians in ODE and optimization, spectral gaps of Markov transition matrices. Accepts dense arrays, `SparseMatrix` and `LinearOperator` | L | Krylov–Schur kernel, `schur` | no |
| LOBPCG | exclude | Its niche (preconditioned extreme eigenvalues) is covered by shift-invert Lanczos in `partial_eig(structure="hermitian")` | M | — | no |
| `schur(a, *, output=None, sort=None)` | include | Real or complex Schur form `(t, z)`; `sort` (`"left_half_plane"`, `"inside_unit_circle"`, ...) orders eigenvalues to give invariant subspaces. Basis of matrix functions, Sylvester and Riccati solvers | S | `hessenberg` | no |
| `hessenberg(a)` | include | Returns `(h, q)`; reduces repeated shifted solves `(a - σI)x = b` (frequency responses, implicit ODE steps with changing step size) to O(n²) each. Thin layer over LAPACK `gehrd` | S | — | no |
| `qz(a, b, *, output=None, sort=None)` | include | Generalized Schur form `(aa, bb, q, z)` with eigenvalue ordering; the stable way to solve discrete Riccati equations with singular matrices and generalized eigenvalue problems with infinite eigenvalues. Thin layer over LAPACK `gges`/`tgsen` | S | — | no |
| `polar(a, *, side="right")` | include | Polar decomposition `a = u p` from the SVD; nearest orthogonal matrix, orthogonal Procrustes alignment (`polar(a.T @ b)`) in MDS, factor-rotation targets and shape analysis | S | `svd` | no |
| `orthogonal_procrustes(a, b)` | exclude | One line on top of `polar`; documented as an example there rather than given a second name | S | `polar` | no |
| Generalized SVD | exclude | Used for Tikhonov regularization with a general penalty matrix; `pyst.regress` handles penalized fits with Cholesky and QR | M | — | no |
| CS decomposition | exclude | Specialized; no use in the upper layers | M | — | no |
| Complete orthogonal decomposition | exclude | An internal step of rank-deficient `least_squares`, not a result users need | S | — | no |
| `balance(a)` | exclude | Balancing is done inside `eig` and `expm`; on its own it has no use in the upper layers | S | — | no |
| Real block-diagonal form of complex eigenpairs | exclude | A post-processing step for control-theory displays, outside this library's uses | S | — | no |
| `null_space(a, *, rtol=None)` | include | Orthonormal basis of the null space from the SVD; identifiability constraints, contrasts, linear equality constraints | S | `svd` | no |
| `column_space(a, *, rtol=None)` | include | Orthonormal basis of the range from the SVD; projections, removing collinear columns, subspace comparisons | S | `svd` | no |
| `subspace_angles(a, b)` | include | Principal angles between two column spaces; comparing PCA or factor solutions, canonical correlations between two variable sets | S | `qr`, `svd` | no |
| `expm(a, *, structure="general")` | include | Matrix exponential (scaling and squaring with Padé); transition probabilities of continuous-time Markov chains (multi-state survival models), linear ODE solutions, exponential integrators. `structure="symmetric"` or `"hermitian"` uses the eigendecomposition | M | `solve`, `eig` | no |
| `logm(a, *, structure="general")` | include | Matrix logarithm (inverse scaling and squaring on the Schur form); estimating generators of continuous-time Markov chains from transition matrices, interpolation of rotations and covariances | M | `schur`, `sqrtm` | no |
| `sqrtm(a, *, structure="general")` | include | Principal square root (blocked Schur method); Wasserstein and Fréchet distances between Gaussians, symmetric whitening, matrix means | M | `schur` | no |
| `funm(a, f)` | exclude | A general Schur–Parlett method needs derivatives of `f` and has no reliable accuracy contract for arbitrary `f`; for Hermitian matrices `f` applied to eigenvalues is a three-line idiom on `eig` | L | `schur` | no |
| `cosm`, `sinm`, `tanm`, `coshm`, `sinhm`, `tanhm` | exclude | Rare in statistics and numerical analysis; second-order linear ODEs use `expm` of a block matrix | M | `expm` | no |
| `signm(a)` | exclude | Its main use (Riccati and Lyapunov equations by sign iteration) is covered by Schur-based solvers | M | — | no |
| Fréchet derivatives and condition numbers of matrix functions | exclude | Needed for sensitivity analysis of matrix functions only; no upper-layer use | M | `expm` | no |
| Action of the exponential on vectors (`expm(a) @ v` without forming `expm(a)`) | exclude | Pays off for large sparse matrices, so it belongs to `pyst.sparse`; for dense matrices `expm(a) @ v` is fine | M | — | no |
| `solve_sylvester(a, b, c)` | include | Solves `AX + XB = C` (Bartels–Stewart on Schur forms); sensitivity of matrix functions, block decoupling, the core of the Lyapunov solver | M | `schur`, `solve` | no |
| `solve_lyapunov(a, q, *, discrete=False)` | include | Continuous (`AX + XAᴴ + Q = 0`) and discrete (`AXAᴴ − X + Q = 0`) Lyapunov equations; stationary state covariance of state-space, VAR and ARMA models (initializing the Kalman filter), Gramians | M | `solve_sylvester`, `schur` | no |
| `solve_riccati(a, b, q, r, *, discrete=False, s=None, e=None)` | include | Continuous and discrete algebraic Riccati equations (ordered Schur or QZ of the Hamiltonian or symplectic pencil); steady-state Kalman gain in `pyst.ts`, linear-quadratic regulators | L | `schur`, `qz`, `solve` | no |
| Nearest correlation or positive semidefinite matrix | exclude | Repairing estimated correlation matrices is a statistical task (`pyst.stats`), built on `eig` | M | — | no |

## Needed by upper layers

**L2 numerical analysis**
- `pyst.optim`: `cholesky` (Newton steps, trust regions; failure as the cheap test for positive
  definiteness), `cholesky_update` (quasi-Newton factor updates), `ldl` with inertia for
  indefinite KKT systems in interior-point and SQP methods, `qr` with pivoting and
  `least_squares` (Gauss–Newton and Levenberg–Marquardt steps), `qr_insert`/`qr_delete` (active
  sets in bounded and non-negative least squares and quadratic programs), `lu`/`lu_solve` and
  `solve(transpose=True)` (simplex basis solves, adjoint systems), `eig(structure="hermitian")` (trust
  region subproblems).
- `pyst.ode`: `lu` + `lu_solve` with reuse across Newton iterations of implicit methods
  (including mass matrices), `solve_banded` for banded Jacobians, `hessenberg` for fast
  re-solves after step-size changes, `expm` for linear and exponential methods, `solve_banded` and
  `lu` on block structures for boundary-value collocation.
- `pyst.interp` and `pyst.smooth`: `solve_banded` (spline coefficients, smoothing splines),
  `solve(structure="symmetric")` and `least_squares` (radial basis functions, scattered data).
- `pyst.poly`: `eig(vectors=False)` on companion matrices for roots, `eig_tridiagonal` for Gauss
  quadrature and roots of orthogonal polynomials, `least_squares` on basis matrices.
- `pyst.calculus`: `eig_tridiagonal` (Golub–Welsch quadrature).
- `pyst.signal` and `pyst.spatial`: `solve_toeplitz` (linear prediction), `polar` (Procrustes,
  rotation fitting), `cross`.
- Throughout: batched operation over leading axes, `float32` paths, and the condition estimate
  `cond(estimate=True)` reused after an LU without a second factorization.

**L3 statistics**
- `pyst.regress`: `qr(pivoting=True)` as the rank-revealing default for linear models, with the
  rank and pivot order used to drop aliased columns; `r` alone (`mode="r"`) for the covariance of
  estimates; `cholesky`, `cholesky_solve`, `cholesky_update` and `qr_update`/`qr_insert`/
  `qr_delete` for iteratively reweighted fits, online fits and stepwise selection;
  `least_squares(method="svd")` for badly conditioned designs; `logdet`, `cholesky` of block
  structures, `kron` and `block_diag` for mixed models (REML likelihood with penalized
  Cholesky); `inv(structure="positive_definite")` for information matrices; `pinv` for
  generalized inverses; `null_space` for constraints and contrasts.
- `pyst.dist`: `cholesky` (with `pivoting=True` for singular covariances) and `logdet` for
  multivariate normal and t densities and sampling, `eig(structure="hermitian")` as the fallback for
  semidefinite covariances.
- `pyst.stats` and `pyst.test`: `eig(structure="hermitian")` and `svd` (canonical correlation,
  correspondence analysis, MANOVA test statistics on `eig(a, b=b, structure="hermitian")`),
  `subspace_angles`, `solve`.
- `pyst.ts`: `solve_toeplitz` (Yule–Walker, Levinson–Durbin), `solve_lyapunov(discrete=True)` for
  initial state covariance, `solve_riccati(discrete=True)` for steady-state Kalman gains,
  `cholesky_update` for square-root filters, `hankel` for singular spectrum analysis, `kron` for
  VAR covariance, `eig` for stationarity checks (companion roots).
- `pyst.survival` and `pyst.bayes`: `expm` for multi-state transition probabilities,
  `cholesky` for proposal covariances.
- Throughout: `ConditioningWarning` with a measured condition number so that procedures can report
  near-collinearity, and errors that name the failing batch index.

**L4 learning**
- `pyst.embed`: `partial_svd(a, k, method="randomized", rng=)` for PCA and truncated SVD of large
  dense and sparse matrices, `partial_eig(structure="hermitian")` for spectral embedding; `eig(structure="hermitian",
  index_range=)` for the leading or trailing eigenvectors in classical MDS, spectral embedding and
  factor analysis; `polar` for Procrustes alignment and rotations; `sqrtm(structure="hermitian")` and
  `cholesky` for whitening (ICA).
- `pyst.learn`: `cholesky` and `cholesky_solve` for Gaussian processes (`pivoting=True` and
  `logdet` for marginal likelihoods), `eig(a, b=b, structure="hermitian")` for linear discriminant
  analysis, `least_squares` and `cholesky_update` for linear models, `svd` for ridge paths over
  many penalties.
- `pyst.cluster`: `cholesky`, `logdet` and `inv(structure="positive_definite")` for Gaussian
  mixture covariances, batched over components.
- `pyst.text`: `partial_svd` on sparse count matrices for latent semantic analysis.
- `pyst.cluster`, `pyst.graph`: `partial_eig(structure="hermitian", sigma=)` for Laplacian spectra in spectral
  clustering and connectivity.
- Throughout: batched `cholesky`/`logdet`/`solve` over a leading component axis, and
  deterministic signs of singular and eigenvectors (a fixed sign rule) so that results are
  reproducible across thread counts.

## Rows to review

**Owner rules (decided)**

- **Rule B (decided)**: "a function that exists for dense arrays accepts a `SparseMatrix` under the
  same name when its operation is defined for sparse input". The truncated decompositions
  (`partial_svd`, `partial_eig`) and the sparse support of `solve`,
  `least_squares`, `logdet`, `vector_norm`, `matrix_norm`, `trace`, `kron` and `block_diag` listed
  in the [sparse scope](sparse.md) rely on it.

**Decided**

- Factorizations return named tuples whose classes live in `pyst.linalg.results`; field order is
  documented.
- `solve(..., structure=)` covers triangular systems; there is no `solve_triangular`.
- `vector_norm` and `matrix_norm` are two functions; there is no single `norm`.
- `least_squares` is the linear problem; the nonlinear one is `pyst.optim.nonlinear_least_squares`.
- `rank` keeps its name.
- Truncated decompositions are `partial_svd` (methods `"lanczos"` and `"randomized"`),
  `partial_eig` (with `structure=` and shift-invert); `svd` has no randomized option.
- `solve_riccati` and `qz`: included.
- `funm`, non-integer `matrix_power`, `solve_circulant`, `solve_tridiagonal` and the nearest
  correlation matrix: excluded.
- `companion` and `vander`: `pyst.poly`.
- `sqrtm` and `logm` follow the dtype rule: real input gives real output, `nan` where no real
  result exists.

**Decided with the owner**
- Rule B is accepted; it covers `LinearOperator` as well, for functions that need only products.
- The dtype rule reads: the result dtype depends only on the input dtypes and options. Results
  that are complex in general are complex: `eig` of a non-Hermitian matrix returns complex
  eigenvalues and vectors for real input; with `structure="hermitian"` they are real. Functions whose
  results are real in general return real output for real input, with `nan` where no real result
  exists (`sqrtm`, `logm`).
