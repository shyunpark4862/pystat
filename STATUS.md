# Status

| Phase | State |
|---|---|
| P0 setup | done |
| P1 infrastructure | done |
| L0 foundation | in progress (step 5, accuracy) |

## L0 modules

| Module | State |
|---|---|
| foundation (buffers, dtypes, thread pool, errors, warnings) | implemented |
| `pyst` array core | implemented: creation, casting, printing, basic and array indexing, operators, element-wise functions, reductions, cumulative operations, shape functions, sorting, sets, counting, histograms, quantiles, `@`, einsum, the string dtype, pickling (protocol 5 buffers out of band). Open: DLPack import, `unique(axis=)`, frame arguments |
| `pyst.strings` | implemented |
| `pyst.random` | implemented: Generator, seed, spawn, uniform, integers, permutation, choice, sobol, halton, latin_hypercube, discrepancy; internal normal, exponential and gamma kernels |
| `pyst.special` | implemented: call path, AccuracyWarning from the contract, coefficient generator; logistic, logit, softplus, log_add_exp, log_sub_exp, x_log_y, x_log1p_y, gcd, lcm, erf, erfc, dawson, erf_inv, erfc_inv, gamma, log_gamma, reciprocal_gamma, polygamma, zeta, pochhammer, beta, log_beta, binomial (real arguments), gamma_inc, gamma_inc_inv, beta_inc, beta_inc_inv, ei, en, si, ci, fresnel, lambert_w, carlson_rf, carlson_rd, carlson_rj, carlson_rg, elliptic_k, elliptic_e, elliptic_pi, jacobi_elliptic, owens_t, bessel_i, bessel_k, bessel_j, bessel_y, airy_ai, airy_bi, hyp1f1, hyp2f1; complex gamma, log_gamma, erf, erfc. |
| `pyst.linalg` | implemented: call path (batches, column-major buffers, LinAlgError naming the matrix, ConditioningWarning from probe columns), named-tuple results; solve, inv, det, logdet, lu, lu_solve, cholesky (also pivoted), cholesky_solve, trace, qr, svd, eig (Hermitian, general, generalized), least_squares, rank, pinv, matrix_norm, vector_norm, cond, cross, kron, block_diag, toeplitz, circulant, hankel, matrix_power, ldl, cholesky_update, solve_banded, solve_toeplitz, qr_update, qr_insert, qr_delete, hessenberg, schur, qz, polar, null_space, column_space, subspace_angles, eig_tridiagonal, expm, sqrtm, logm, solve_sylvester, solve_lyapunov, solve_riccati, partial_eig, partial_svd (design section 9) |
| `pyst.fft` | implemented, review 1 applied: call path (axis and lengths, rows and strided lines transformed in place of their layout, blocks by thread count, GIL released), plan cache; fft, ifft, rfft, irfft, dct, idct, dst, idst (types 1 to 4), fft_frequencies, rfft_frequencies, fft_shift, ifft_shift, next_fast_len |
| `pyst.sparse` | implemented: SparseMatrix (CSR/CSC, canonical form, views, state protocol), from_coordinates, from_components, from_dense, to_dense, coordinates, from_diagonals, random; element-wise operators and functions by the zero rule (union and intersection patterns, dense and scalar operands); reductions (sum, mean, var, std, min, max, argmin, argmax, any, all); indexing (entries, slices, index arrays, masks), concat, kron, block_diag, tril, triu, diagonal, trace, drop_zeros, vector_norm, matrix_norm; products with dense arrays and sparse matrices (`@`); factorize (Cholesky: own AMD, symbolic analysis, supernodal left-looking numeric phase; LDLᵀ: multifrontal with delayed threshold pivoting and Bunch–Kaufman at the roots; LU: Gilbert–Peierls with partial pivoting after a COLAMD-style column ordering; QR: left-looking Householder, least squares and minimum norm), refactorize, factor_solve, factor_logdet, the Factor object; pyst.linalg.solve (all structures, sparse substitution for triangles), least_squares and logdet with sparse input; iterative_solve (cg, minres, gmres, bicgstab), iterative_least_squares (LSMR), LinearOperator, incomplete_factorize (ILU(0), IC(0)), one_norm_estimate, expm_multiply |

## Findings to carry into later steps
- Calling a scalar function through the binding layer costs about 40 ns, against about 31 ns for
  the standard library's built-in functions (L0 step 6: the vectorcall fast path).
- The platform libm `erf` reaches 3 ULP for tiny arguments; special functions need their own
  kernels to meet 2 ULP.
- The C++ standard library's complex square root loses the zero real part of sqrt(-1); the
  library now uses its own algorithm. Other complex functions need the accuracy sweep of step 5.
- String heap reads are lock-free and parallel string copies give the same heap layout at any
  thread count; casts from numbers to strings still build strings on one thread.
- Mixed-dtype element-wise operations cast on load per chunk. Reductions no longer copy strided
  input; at one thread axis-0 sums and max of a large C-ordered matrix are still 1.3 and 1.8
  times slower than numpy (tiled lanes; step 6), at 10 threads 4 and 3.5 times faster.
- `pyst.random` (first measurements, 10 threads): uniform, integers and the internal samplers are
  2 to 7 times faster than numpy, weighted `choice` 65 times. `permutation` is level with numpy,
  and `choice(replace=False)` for k above n/16 is 1.5 to 2 times slower (serial partial
  Fisher–Yates); both are for step 6.
- Element-wise loops are typed per operand layout and vectorized; against numpy (1 thread, 20 000
  elements in cache and 10 million): add, multiply, comparisons and sqrt of float64, float32 and
  int32 at 0.90 to 1.0 in cache (the gap is the fixed call overhead, about 0.2 us) and 0.92 to 1.0
  at 10 million, float64 comparisons 1.3 to 1.4, float64 + int32 1.8; at 10 threads 1.7 to 3.8 at
  10 million. Casts: float64 to float32 0.86 to 0.90 at 1 thread, 1.9 at 10 threads; float64 to
  int32 0.48 to 0.51 at 1 thread (pystat counts the lossy elements for CastWarning, numpy does
  not), 3.6 at 10 threads. Augmented assignment still computes a temporary in the binding until it
  calls `binary_assign` (measured with it: 0.97 to 1.06 at 1 thread). Loops run in parallel above
  2^17 units of work (an addition is one unit), whatever the rank.
- `pyst.special` kernels are scalar: about 11 ns per element for `erf` on one thread. Step 6
  vectorizes them (the polynomial pieces suit NEON) and removes the per-element dispatch.
- Contracts may name a `condition` expression: the error is divided by the condition number
  where it exceeds 1 (process section 5.2). `log_gamma` on the negative axis, `polygamma(0, x)`
  for x < 0, `log_add_exp` and `log_sub_exp` near their zeros use it.
- `gamma_inc` needs about 9 sqrt(a) series or continued-fraction steps in double-double when x is
  near a (about 30 microseconds at a = 10^6); Temme's uniform expansion is the step-6 remedy.
- `beta_inc(upper=True)` for a below 1e-6 is guaranteed only above x = 0.01: below the mean,
  1 - I is formed from I close to 1, and `lgamma_dd` truncates Stirling's series at z = 8 with an
  absolute error of about 1e-22 (5 ULP at a = 1e-8, no accuracy left near a = 1e-280). A
  first-order expansion in a (DiDonato and Morris's APSER) or Stirling's series from z = 16
  would close the gap.
- `elliptic_pi` for m < 0 and n < -1 near n = m reaches 8 ULP (either form of Pi cancels by a few
  bits). `jacobi_elliptic` with m > 1 or m < 0 stays outside the guaranteed domain: the
  reciprocal and imaginary modulus transformations round the scaled argument u sqrt(m) (tens of
  ULP, dn relative near its zeros).
- `hyp1f1` sums its series in double-double, about |x| terms: 10 microseconds per element at
  |x| = 250. Recurrences in the parameters or uniform expansions are the step-6 remedy; outside
  the guaranteed domain very large |x| with negative parameters still costs O(|x|).
- `hyp2f1` near x = 1 and far below 0 steps along the hypergeometric equation: about 110
  double-double terms per halving of 1 - z. The 1 - z transformation (with its limit forms where
  c - a - b is near an integer) is the step-6 speed-up.
- `pyst.linalg` against numpy (best of 30, 10 threads): `solve` and `inv` level at n = 500 and
  1.2 to 1.6 times faster at n = 1000; batches of matrices up to order 64 run in parallel
  blocks: 10^5 4 x 4 matrices solve 10 times, invert 11 times and factor (cholesky, eig, svd,
  qr) 7 to 10 times faster than numpy (6 to 10 times faster than one thread). Solves on the
  C-order storage (review 1): `solve(structure="lower")` 1.8 times and `lu_solve` 2 times
  faster than scipy at n = 4096 (were 18 and 13 times slower), `cholesky_solve` 3.9 times,
  symmetric and positive definite solves 1.6 and 3 times faster at n = 2000; `cholesky` of
  single small matrices is 1.2 times slower than numpy (the upper factor of the transpose).
- `pyst.linalg` decompositions against numpy: qr, svd, eig, pinv, rank and cond within 3% or
  faster (wide SVDs 7 to 10% faster); `least_squares` 2.8 times faster with the default pivoted
  QR. `vector_norm` of 10^6 float32 values takes 33 microseconds against numpy's 10 (float64
  level): the thread pool's wake-up of about 20 microseconds dominates, as for `pyst.sum`
  (step 6); at 10^7 values pystat is 1.8 times faster.
- `pyst.linalg` structured solvers against scipy: general tridiagonal `solve_banded` 1.18 times
  and positive definite tridiagonal 1.5 times slower for one right-hand side (the two probe
  columns and a division chain per row), faster from 4 right-hand sides; wider bands 1.4 times
  slower (gbtrs with the probes). `ldl` 1.2 to 1.9 times faster, `solve_toeplitz` 1.25 times
  faster, `cholesky_update` 4 times faster than refactoring.
- `pyst.linalg` QR updates against scipy: within 1.4 times at 300 x 300 (column deletion 1.8),
  thin rank-one updates 1.15 times faster, thin column insertion 1.9 times slower; the tiled
  transposes in and out of the column-major work copy cost as much as the rotations (step 6).
- `pyst.linalg` results of LAPACK come back column-major and are copied into C order: for
  `eig_tridiagonal` with vectors at n = 1000 the copies take as long as `stevd` (1.9 times
  scipy, which returns Fortran-ordered arrays). Results as column-major views would remove them
  (step 6, a layout decision). Hessenberg, Schur, QZ, polar and the subspaces are level with
  scipy.
- `pyst.linalg` matrix functions against scipy: expm and sqrtm level (sqrtm of real input in
  the real Schur form); logm 1.8 to 2 times slower for n >= 100 (complex Schur form for real
  input, and a square root per halving; a real Schur variant and the 2012 algorithm's choice of
  degree are the step-6 remedy), much faster for small n.
- `pyst.linalg` partial decompositions against scipy's ARPACK (best of 5, 2-D Laplacian of
  40000 rows, random sparse matrices of 20000 rows): `partial_eig` 2.5 times faster;
  `partial_eig(structure="hermitian")` level (1050 against 1069 ms); shift-invert 1.8 times slower
  (the factorization, and a solve per step that now includes the LDLᵀ refinement's residual);
  `partial_svd` 1.5 times slower (Lanczos on the dilation of size rows + cols, where svds works
  on a^H a of size cols). Step 6.
- Complex inverse trigonometric and hyperbolic functions (own algorithms, 2 ULP, double-double
  for |z| moderate): complex128 1.1 to 1.7 times faster than numpy at 10^6 values on one thread;
  complex64 acos and acosh 0.45 to 0.59 of numpy's speed, asin and asinh about level (step 6).
- `pyst.fft` against numpy and scipy (best of 50, one transform): complex, real and trigonometric
  transforms 1.3 to 3 times faster for lengths from 64 to 2^20 (2^20 complex points: 4.3 ms
  against scipy's 7.1), Bluestein lengths 1.7 to 2.4 times faster, complex64 1.4 to 2.6 times.
  Axes other than the last (strided lines, no transposes; best of 15 on a loaded machine, ratio
  scipy/pystat at 1 and 10 threads): complex 1000^2 axis 0 1.25 and 1.07, real-input fft and
  rfft along axis 0 1.3 to 1.7, fftn 128^3 1.2, irfft2 2048^2 1.1 to 1.3, fft2 1000^2 1.1;
  complex 1024^2 axis 0 0.8 to 1.1 and fft2 2048^2 0.84 and 1.0 (power-of-two strides: the
  lines of a block share cache sets), rfft2 2048^2 0.9, DCT-II along axis 0 0.65 at 1 thread
  and level at 10 (the reorder, pair packing and post-twiddle passes of the block buffer; a
  fused strided pre- and post-pass is the step-6 remedy). Before: 0.36 to 0.6 for all of these.
  Level or slower along the last axis: DST-II 0.75 (input negation and output reversal copies),
  dct float32 0.8 at 1 thread, DCT-IV and DST-IV of odd length (complex FFT of length 2n), DST-I
  of lengths with 2(n + 1) having a large prime factor (1024: radix 41). A single long
  transform runs on one thread; the four-step split of the scope is a step-6 option.
- `pyst.sparse` construction against scipy.sparse (2 million entries, 10 threads):
  from_coordinates 3.6 times faster, to_dense 2 to 3 times, from_dense 25 times, coordinates 3.5
  times, random 1.2 times; asformat (the storage transposition, serial) 1.15 times slower
  (step 6: a parallel counting sort with per-block histograms). Element-wise operations 2.8 to 50
  times faster than scipy.sparse (sums, products, scaling, comparisons, functions). Reductions
  1.8 to 300 times faster (row and column sums and means, argmax), max over all entries 3.5 times
  slower (0.5 against 0.15 ms: row results combined through the dense reduction; step 6).
  Indexing and structure 1.3 to 50 times faster (row and column selection, slices, entries,
  stacking, kron, tril, drop_zeros, norms). Products 3 to 8 times faster (matrix-vector 4, with
  16 columns 7.7, sparse times sparse 3, Gram matrix 3.5).
- `pyst.sparse` Cholesky against single-threaded Accelerate (2-D Laplacians of 90 000 and
  360 000 rows): the numeric phase is level or faster (17 against 19 ms, 85 against 88), the
  whole factorization 1.4 to 1.6 times slower because the symbolic analysis is (AMD 14.5 ms
  against Accelerate's whole analysis of 11), solves 1.15 to 1.25 times slower (scalar loops per
  column). Step 6: AMD's inner loops, relaxed supernode amalgamation, blocked solves.
  LDLᵀ numeric phase 2.1 times slower than single-threaded Accelerate (45 against 21.5 ms on a
  shifted 2-D Laplacian of 90 000 rows): fronts are stored full and the fully summed columns are
  eliminated one at a time (step 6: lower-triangle fronts, blocked elimination).
  LU against SuperLU (unsymmetric 2-D grids): the same fill (COLAMD 3.44 against 3.47 million
  entries at 40 000 rows), level up to 2 500 rows, 2.8 to 4 times slower at 40 000 rows (230
  against 56 ms) since the column-by-column Gilbert–Peierls kernel uses no dense blocks (step 6:
  a multifrontal LU on the pattern of a + a^T with delayed threshold pivoting, as for LDLᵀ).
  QR against single-threaded Accelerate: 14 to 37 times slower (1 030 against 28 ms for a
  20 000 x 10 000 stacked Laplacian) since reflections are applied one at a time; the first
  step-6 item for this module is a multifrontal QR with dense fronts (geqrf, larfb).
  Iterative methods against scipy: CG on a 160 000-row Laplacian 1.6 times faster (277 against
  444 ms), 2.4 against 4.5 ms per iteration at 2 million rows; expm_multiply (in C++ on the CSR
  kernel) 1.14 times faster (8.5 against 9.7 ms at 90 000 rows), one_norm_estimate 1.3 times
  faster.
- `bessel_j`, `bessel_y` and the Airy functions on the negative axis call J and Y twice where
  one continued fraction would give both orders.
