# Status

| Phase | State |
|---|---|
| P0 setup | done |
| P1 infrastructure | done |
| L0 foundation | in progress (step 8, documents and cleanup) |

## L0 modules

| Module | State |
|---|---|
| foundation (buffers, dtypes, thread pool, errors, warnings) | implemented, reviewed, benchmarked; shared helpers in base (double-double, polynomials, workspaces, thread helpers, dtype visitors) |
| `pyst` array core | implemented: creation, casting, printing, basic and array indexing, operators, element-wise functions, reductions, cumulative operations, shape functions, sorting, sets (`unique` also along an axis), counting, histograms, quantiles, `@`, einsum (contraction order always optimized), the string dtype, buffer protocol and DLPack import, pickling (protocol 5 buffers out of band). In progress: einsum `...` subscripts, DLPack export (`ndarray.__dlpack__`). Open: frame arguments (L1), the bin rules of `histogram` (`"sturges"`, `"fd"`, `"scott"`) |
| `pyst.strings` | implemented: every function of the scope, `Split` results, parallel casts between strings and numbers |
| `pyst.random` | implemented: Generator, seed, spawn, uniform, integers, permutation, choice, sobol, halton, latin_hypercube, discrepancy; internal normal, exponential and gamma kernels |
| `pyst.special` | implemented: every function of the scope (complex gamma, log_gamma, erf, erfc), AccuracyWarning from the contract, named-tuple results |
| `pyst.linalg` | implemented: every function of the scope, partial_eig and partial_svd for dense, sparse and operator input |
| `pyst.fft` | implemented: fft, ifft, rfft, irfft, dct, idct, dst, idst (types 1 to 4), fft_frequencies, rfft_frequencies, fft_shift, ifft_shift, next_fast_len |
| `pyst.sparse` | implemented: SparseMatrix, construction and conversion, element-wise operations by the zero rule, reductions, indexing and structure, products, factorize (Cholesky, LDLᵀ, LU, QR), iterative methods, LinearOperator, incomplete factors, one_norm_estimate, expm_multiply |

## Speed

Every benchmark case against the comparators of the design notes, at 1 and 10 threads:
[docs/status/bench-L0.md](docs/status/bench-L0.md) (baselines in `bench/baselines/`). Ten
case-conditions are below 1.0: `hyp2f1` at one thread (0.73, accepted by the owner), and calls
that share a floor with their comparator (scalar functions against `math` and `cmath`,
`to_numpy`, `astype` from float64 to int32 with its CastWarning count) at 0.89 to 0.99, where
parity is the target. Each design note states its module's ratios.

## Open items for later steps
- Sparse QR applies its Householder reflections one column at a time and has no benchmark case;
  a multifrontal QR with dense fronts is the remedy.
- Large-matrix decompositions that share the comparators' LAPACK routines (`qr`, `svd`, `eig`,
  `eig_tridiagonal`, `schur`, `sqrtm`) are 1.02 to 1.23 times faster: no clear margin.
