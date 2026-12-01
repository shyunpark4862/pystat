# Development process

## 1. Principles, in priority order

1. **Speed**: at least as fast as the fastest widely used implementation of each function. Keep
   optimizing aggressively while there is room. If a target looks unreachable, ask the owner
   before settling for less.
2. **Accuracy**: every function states a guaranteed domain and meets a stated precision inside it.
   Agreement with another library is not a criterion.
3. **Consistency** of API, default behaviour and output across modules
   ([conventions](conventions.md)).
4. **English** everywhere, in the register of a professional programmer.
5. **Rules stay sharp over long, repetitive work**: whatever can be checked by a tool is checked by
   a tool (section 6).

Fixed constraints:
- No external code except nanobind, the Korean analyzer (Kiwi) and utf8proc. Operating-system
  libraries (Accelerate, zlib, libcompression, ImageIO, AudioToolbox, CoreGraphics, CoreText) are
  allowed.
- No assembly. No runtime Python dependencies.
- Distribution only through the public GitHub repository.
- Scope is version 1 only.

## 2. Phases

```
P0 setup → P1 infrastructure → L0 foundation → L1 data → L2 numerical analysis
         → L3 statistics → L4 learning and plot → consistency review → API freeze
         → public docstrings → website → v1
```

- Layers run one after another: each starts once the layer below is soft-frozen.
- Requests from upper layers for additions to lower layers go to a wish list and are applied
  between layers.
- Order inside L0: foundation (buffers, dtypes, thread pool, errors and warnings), array core,
  strings, random, special, linear algebra, FFT, sparse.
- Order inside L1: frame column model, frame operations, categorical and datetime, I/O.

## 3. The cycle of each layer

| Step | Work | Owner involvement |
|---|---|---|
| 1. Scope | candidate table per module | reviews the rows where a different judgement is plausible |
| 2. Design | design note per module | decisions not covered by the conventions; the L0 foundation design |
| 3. Implement and test | code, tests, contracts and benchmark cases, group by group | — |
| 4. Review 1 (structure) | fresh reviewers per concern | findings that change the design |
| 5. Accuracy | wide sweeps fix the guaranteed domain | lowering a target |
| 6. Benchmark and optimize | baseline, shortfall table, optimization | accepting a shortfall |
| 7. Review 2 (final) | the whole layer, for its structure | summary |
| 8. Documents and cleanup | documents match the code; unused files deleted | — |
| 9. Soft freeze | the public API only grows from now on | layer report |

Step 3 tests whether the code works; step 5 measures how accurate it is; step 6 measures speed.
Reviewers (steps 4 and 7) get the code and the conventions, not the implementer's conclusions.
Only findings with evidence are acted on.

### 3.1 Scope
A candidate table per module (include or exclude) in `docs/scope/<module>.md`.

### 3.2 Design
A short design note per module:
- the API, each choice justified by a rule of the conventions; a missing rule is proposed as a
  new general rule;
- algorithms with sources, accuracy targets, the performance plan and the benchmark comparators.

L0 adds the foundation: array memory model, dtype dispatch, thread pool, call path, string
buffers, array repr. L1 adds the frame column model and frame repr.

### 3.3 Implement and test
In dependency order, one group of functions at a time: C++, bindings, tests, golden cases,
accuracy contracts, and benchmark cases with the comparators of the design note (section 5.4).

### 3.4 Review 1 (structure)
Fresh reviewers per concern: correctness, conventions, structure and data layout, missing tests,
and scope completeness (every included row of the scope table, with each of its options, dtypes
and cases, against the code, the tests and the benchmark cases). Structural problems are cheapest
to fix before optimization.

### 3.5 Accuracy
Wide sweeps fix the guaranteed domain; shortfalls are fixed (section 5.2).

### 3.6 Benchmark and optimize
Two parts, in order (the cases themselves are written in step 3):
1. A run of the whole suite at 1 and 10 threads, stored as the baseline, and a table of the
   shortfalls (ratio below 1.0, and below 1.2 as no clear margin) in
   `docs/status/bench-<layer>.md`.
2. Optimization, slowest ratios first; continue while there is room.

Optimization is aggressive: the goal is to beat the fastest comparator by a clear margin, not to
reach parity (except where both reach the same floor, section 5.4), and structural changes are in
scope.

### 3.7 Review 2 (final)
The whole layer, for its structure rather than its speed:
- duplicated code or mechanisms that should be one;
- inconsistency with the conventions and between modules;
- needless complexity: code, options or special cases that a simpler form would cover.

Correctness of the SIMD, parallel and undefined-behaviour changes from steps 5 and 6 is checked
along the way. Tests, accuracy and benchmarks are re-run afterwards, and a simplification may not
cost speed beyond noise.

### 3.8 Documents and cleanup
- Design notes, conventions, decisions, STATUS and the module docs are brought up to date with the
  code as built: APIs, algorithms, accuracy domains, measured speed.
- Files nothing uses are deleted: dead code, tools and scripts, reference data and golden cases
  without an owner, stale branches and worktrees.

### 3.9 Soft freeze
The layer's public API only grows from now on.

## 4. Done criteria for a group of functions (before each commit)

1. The quick test tier passes. The sanitizer build is tested in review steps and once a day.
2. Formatting, lint and comment checks pass; zero compiler warnings.
3. Consistency checks pass.
4. Results of the changed modules are bit-identical at 1, 3 and 10 threads, except registered
   exceptions.
5. Every new public function has golden cases and an accuracy contract.
6. A function is complete when it is committed:
   - every option, option value and dtype that its scope row includes is implemented and has a
     test;
   - the function has a benchmark case, and so has every option, option value and dtype that
     selects a different path (section 5.4);
   - the scope table and the code agree (`tests/test_scope.py`);
   - library code holds no TODOs or stubs that raise in place of a feature; what is not done yet
     is an open item in `docs/status/<module>.md`, not code.

Commits are small, go to `main`, and have English messages.

## 5. Quality system

### 5.1 Reference values
1. Checks without reference values first: residuals and backward errors (‖Ax−b‖, ‖A−QR‖,
   ‖Av−λv‖, |f(x)|, optimality conditions, ODE residuals) and identities (`ppf(cdf(x)) = x`,
   inverse transforms, recurrences, densities integrating to 1).
2. Problems built with a known answer: matrices with chosen singular values, polynomials with
   chosen roots, ODEs with closed-form solutions, integrals with closed forms, samples from
   distributions with known parameters.
3. High-precision values, computed once:
   - Ball arithmetic (python-flint), then exact rationals, then mpmath as a last resort.
     Precision doubles until the relative radius is below 2⁻⁶⁰, with an absolute floor and a
     precision cap for values near zero.
   - One generator reads the contract files and serves every function that has a closed-form
     expression. Procedures without one (models, tests, ODE solvers, learning) use items 1, 2 and
     4 plus high-precision recomputation of small problems.
   - Points are sampled log-uniformly with extra density at boundaries, singularities and regime
     changes.
   - Generation runs in worker processes (8 by default, at most the 10 performance cores) that
     take small chunks of points as they become free. It is cached by a generator version and the
     value-determining fields of the contract entry.
   - A small set per function lives in the repository; large sweep sets live in a cache outside
     it. Values are stored as raw `float64` with a small JSON manifest and are reused for every
     dtype.
4. Exact rational statistics with ball-arithmetic p-values, certified datasets (NIST StRD),
   property-based tests. Other libraries are used only for cross-checks.

### 5.2 Accuracy
- Relative error in ULP; for ill-conditioned problems, backward error and forward error divided
  by the condition number.
- Complex results are measured normwise: max(|Δ real part|, |Δ imaginary part|) in ULP of the
  modulus of the reference. Near zeros, as for oscillating real functions, a contract may name a
  local envelope that replaces the modulus where it is larger.
- One contract file per module (`contracts/<module>.toml`) states each function's guaranteed domain
  and tolerance. Tests, accuracy sweeps, documentation and `AccuracyWarning` all read it.
- Targets: elementary functions ≤ 2 ULP; special functions and distributions ≤ 1e-14 relative error
  inside the guaranteed domain, with relative accuracy in distribution tails down to 1e-300; linear
  algebra backward stable (≤ c·n·ε); iterative methods meet the requested tolerance.
- A contract's tolerance is the measured largest error over the sweep, rounded up to a whole ULP.
  The owner is asked only when a function misses the target above or needs more than 8 ULP.
- A tolerance tighter than the target is not a reason to stay slow. When keeping it needs
  extended precision at every step and the function then misses its speed target, it moves to a
  float64 algorithm, and the tolerance becomes that algorithm's measured largest error, rounded
  up, at most 8 ULP.

### 5.3 Tests
- pytest, hypothesis and pytest-xdist. Tiers: `quick` (every commit), `deep` (end of a layer),
  `external` (needs R or downloaded data).
- Golden files store bit-exact results for refactoring checks and for the 1, 3 and 10 thread
  comparison. Optimization may change bits: a golden case is re-recorded when the changed results
  still meet their accuracy contracts and the commit message gives the reason.

### 5.4 Benchmarks
- **Harness**: pystat's own, with warm-up, automatic repetition count, minimum and median, noise
  estimate, size sweeps from 10 to 10⁷, separate measurement processes, shuffled cases, several
  rounds. Each size is timed on up to 8 independently drawn inputs of the same shape, cycled call
  by call and identical for every implementation; an input above 1 MiB, or one whose setup draws
  nothing at random, is timed alone (`tools/benchkit.py`). Benchmarks take an exclusive lock:
  nothing else may build or test while they run.
- **Comparators are chosen per function** in the design step: the fastest widely used
  implementations of the same functionality, usually Python libraries and, where a package is the
  standard of the field, R. Each choice is recorded with a one-line reason. Comparators run in
  their recommended fastest mode.
- **Conditions**: 1 thread and the default thread count, with the comparator's threads matched.
- **Pass criterion**: for every chosen comparator, the geometric mean of the speed ratio over the
  size sweep is at least 1.0 in both conditions. Functions without a comparator get a target
  relative to a bound derived from memory bandwidth and operation count.
- **Shared floor**: where the comparator and pystat reach the same floor, parity (a ratio of at
  least 0.9) is the target and the shortfall table says why. The shared floors are:
  - a scalar call already on CPython's fastest call path, against `math`;
  - a conversion that is the comparator's own call (`to_numpy` is `numpy.asarray`);
  - the cost of a warning that the conventions require, paid only when the warning is emitted.
- **Baselines** are stored as JSON; a slowdown fails.
- **Rules for cases**, checked when a case is written and in each review:
  1. *Coverage.* Every public function and method has a case. A function whose cost is a
     constant of the call path (settings, dtype objects, shape arithmetic) may instead name the
     case that measures its path; the exemption list with those reasons, `bench/exempt.toml`,
     is checked by `tests/test_bench_coverage.py`.
  2. *Variants.* Every option value, dtype family and layout that selects a different kernel or
     path has its own case: `out=`, `axis`, `keepdims`, `structure=`, methods, `return_*` flags,
     float32 and complex where a kernel differs, strided and transposed input, broadcasting. The
     cases are part of the commit that adds the function or option.
  3. *Same work.* Both sides compute the same result from the same input: equal parameters
     wherever the defaults differ (tolerances, ddof, normalization), the same output allocation
     (both allocate, or both write into a given array), no precomputed state on one side only,
     and no conversion cost on one side only. Where the comparator lacks an option, the case
     composes the closest equivalent from its public functions and the reason says so. Data for
     functions with an early exit (`allclose`, `any`, searches) makes both sides do the full work
     unless the early exit itself is what is measured.
  4. *Representative data.* Values inside the function's domain and in the regime it is used
     in; enough distinct values and unpredictable order where the kernel branches on the data, so
     that small sizes do not hide branch mispredictions; no fast path that only one side has,
     unless that path is the point of the case and its name says so. Random data is drawn from
     `benchkit.rng(seed)`, so that each call of the timing loop sees another variant of the input
     and the branch predictor cannot learn the inputs of a small size (one pass over the variants
     holds about 64K float64 values, from 8 to 64 variants); a case whose data must not
     vary (a fixed matrix with a known answer) sets `variants=1` and says why.
  5. *Sizes.* At least three sizes from 10 to 10⁷ elements, the smallest included so that call
     overhead is measured; a heavy function stops where one call exceeds about a second, and the
     case says so.
  6. *Per-size results.* The geometric mean is the pass criterion, but a size below 1.0 is a
     shortfall of its own: the shortfall table lists it with its size, so that a large margin at
     one size cannot hide a loss at another. `tools/bench_table.py` writes the table from the
     baselines, and `tools/check.py` fails when it is out of date.
  7. *Checked results.* A case is run once with its outputs compared between pystat and each
     comparator (equal, or within the function's tolerance) before its first baseline, so that a
     case that measures different work is caught (`tools/bench.py --check-results`; a case gives
     its own `compare`, with a reason, where the default comparison does not fit).

### 5.5 Build
- scikit-build-core, nanobind, CMake and Ninja. Nothing rebuilds on import; `tools/build.py`
  builds explicitly and incrementally.
- Presets: `release` (`-O3 -mcpu=native`, output into `src/pystat`), `debug`, `asan` (ASan and
  UBSan). Each worktree has its own build directories. `PYSTAT_BUILD=debug|asan` selects a
  non-release build at import.
- Compile time: several binding files per module, explicit template instantiation, split heavy
  headers, precompiled headers, ccache.

## 6. Rules that are checked automatically

- Checked rules: public names and signature shapes, agreement of the scope tables with the code,
  no stubs in library code, one path per feature, no computation methods, error and warning
  message formats, which functions accept frames, layer dependencies, comment rules, presence of
  docstring skeletons.
- A new rule in the conventions comes with its check in the same commit, or names why it cannot
  be checked.
- Formatting and comments are checked by the pre-commit hook, the quick tests by the pre-push
  hook, and formatting again in CI.

## 7. Sessions

- One main session plans, scopes, designs, integrates and freezes. L0 is built by the main session
  in order.
- After L0, modules can be built by parallel sessions, each in its own worktree, branch and build
  directory. Such a session's branch is merged into `main` only after its module has passed
  review 2; the main session itself commits to `main` (section 4).
- Status is kept in one line per module in `docs/status/<module>.md`; `STATUS.md` is generated from
  those files. Binding registration and `__all__` stay inside each module so that parallel work does
  not conflict.

## 8. When to ask the owner

Scope tables, the L0 foundation design, review findings that change the design, API decisions not
covered by the conventions, accuracy or speed compromises, new external code or data outside the
delegated categories, the end of each layer, and the API freeze. Delegated, without asking:
development and benchmark-only packages that are not shipped (build tools, test tools,
comparators) and reference data for tests and accuracy sweeps.
