# Decisions

One entry per decision, grouped by topic and module. The rationale lives in the conventions,
process and style documents; this list records what was decided. A note in parentheses names the
review that decided it.

## Project
- Name `pystat`, imported as `pyst`. MIT license. Public GitHub repository; no package index.
- Built only for the development machine (Apple M4 Pro, macOS 26): `-mcpu=native`.
- C++23 with nanobind, Python 3.15, Apple clang, CMake with Ninja, scikit-build-core.
- Scope is version 1; nothing beyond it is planned.
- External code: nanobind, Kiwi (Korean analysis, with only the submodules it needs), utf8proc.
  Operating-system libraries are not external code. No runtime Python dependencies.
- No assembly; NEON and SME intrinsics are allowed.

## Process
- Layers L0 foundation, L1 data, L2 numerical analysis, L3 statistics, L4 learning, run one after
  another.
- Each layer: scope, design, implementation and tests, review, accuracy, benchmarks, final review,
  documents and cleanup, soft freeze.
- Benchmark comparators are chosen per function.

## API and behaviour
- One feature has one name. Computation is done by functions, not methods. Special cases of a
  general function get no second name; `abs` and `round` are the Python built-ins.
- One function serves dense and sparse input alike where the operation is defined.
- Functions never turn non-pystat objects into arrays and never guess shapes.
- No zero-dimensional arrays; shape `()` results are Python scalars.
- dtypes: bool, uint8, int32, int64, float32, float64, complex64, complex128, string. Frames add
  categorical and datetime.
- The result dtype depends only on the input dtypes; real input gives real output, `nan` where no
  real result exists.
- How a `float32` kernel meets its contract is an implementation choice.
- Casting never raises; lossy casts warn. Implicit promotion is allowed.
- Bit reproducibility: required for a fixed thread count, default across thread counts.
- Warnings use the standard `warnings` module; `AccuracyWarning` is on by default unless its check
  costs more than 1%.
- `verbose=0|1|2` means silent, progress bar, step log.
- New rules in conventions sections 1 and 7 (review 1 of sparse): data arguments, `rtol`/`atol`,
  options of one mode, sparse-only TypeError.
- New rules in conventions section 7 (L0 review 1): allowed abbreviations, `structure=`, `axis`,
  one kind per data argument, `out=`, defaults valid for every dtype, sequences of arrays,
  singular problems, saturating bounds and int64 integer products.
- After the module fixes of L0 review 1: mathematical symbols as names, eig/pinv/ldl/qz as
  abbreviations; factorizations reject nan and inf; layout arguments are keyword options.

## L0 foundation
- The foundation is reworked before optimization (L0 review 1): typed contiguous, scalar and
  strided loop variants for SIMD; light arrays with inline shapes and one allocation; scalar and
  vectorcall paths; reductions over outer axes without copies; a spin-then-sleep pool and the
  GIL released in every binding; a lock-free string heap with a deterministic layout; gather and
  scatter kernels; batched and strided FFT execution; batched special-function kernels; parallel
  batches of small matrices; block products of operators; one tuned transpose.
- Strings are stored as 16-byte string views.

## Special functions
- Complex asin, acos, asinh and acosh reach 2 ULP with double-double steps (after the module
  fixes of L0 review 1).
- `LogGamma(sign, log_abs_gamma)` (after the module fixes of L0 review 1).

## Linear algebra
- `cholesky(output=)` (after the module fixes of L0 review 1).
- `partial_eigh` merges into `partial_eig(a, k, *, structure="general")` like dense `eig` (review 1
  of sparse).

## Sparse
- Sparse direct factorizations are pystat's own deterministic kernels; Accelerate's Sparse Solvers
  are not reproducible run to run. Dense blocks use Accelerate's BLAS and LAPACK.
- `factorize` returns `pyst.sparse.results.Factor`, a result object without methods (new general
  rule in conventions section 7).
  - Orderings "default", "amd", "colamd", "natural" (no nested dissection in v1).
  - LDLᵀ uses delayed Bunch–Kaufman pivoting.
  - Speed comparators are scipy's SuperLU, in symmetric mode for Cholesky and LDLᵀ, and
    SuiteSparseQR (the pyspqr wheel through its C interface, benchmarks only) for QR.
  - QR is multifrontal with dense fronts, bit-identical across thread counts.
- Iterative methods:
  - ‖r‖ ≤ max(rtol ‖b‖, atol) with rtol = √ε of the dtype, atol = 0 and max_iter = max(1000, 10 n)
    by default.
  - Non-convergence returns converged=False with a ConvergenceWarning.
  - Results are the NamedTuple pyst.sparse.results.IterativeResult(x, converged, iterations,
    residual_norm).
  - LinearOperator callbacks take and return 1-D pystat arrays only (TypeError otherwise), matmat
    optional, dtype required.
- The sparse structure is reworked before optimization (review 1 of sparse): one operator kernel
  below linalg and sparse, width-aware scatter blocks, parallel `asformat`, typed factor parts, a
  deterministic tree order for Cholesky, `expm_multiply` in C++.
- LDLᵀ solves refine iteratively when the backward error exceeds n eps (review 1 of sparse).

## Frames
- Frames are accepted only by functions that carry the input's labels into the result.
  Top-level element-wise functions, reductions and cumulative operations accept frames and keep
  column names.
- Frames have no row index. NA is never turned into `nan` implicitly.

## I/O
- Arrow IPC is the binary frame format; Parquet is out of scope; ZSTD is not supported.
- Images and audio go through ImageIO and AudioToolbox and are returned as stored.
- `.pyst` is the safe object format; every public type also supports pickle.

## Text
- Korean: Kiwi. English: tokenizer rules and rule-based lemmatizer ported from spaCy's tables, a
  pre-trained averaged-perceptron tagger, utf8proc normalization. One `Analyzer` interface with
  Universal Dependencies parts of speech.
