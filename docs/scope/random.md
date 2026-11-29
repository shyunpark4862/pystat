# random scope

`pyst.random` supplies the one random-number generator of pystat (Philox4x64-10, counter-based),
seeding and independent streams, the distribution-free sampling primitives that every layer
needs (unit-interval floats, bounded integers, permutations, choice), and quasi-random point sets
with their quality measure. **Boundary rule:** `pyst.random` provides only primitives that have
no distribution parameters, plus index-level operations; every parametric distribution (normal,
exponential, gamma, binomial, Poisson, uniform on `[a, b)`, multivariate normal, random
orthogonal matrices, ...) is sampled through its object in `pyst.dist`, for example
`pyst.dist.Normal(0, 1).sample(shape, rng=g)`, which is the single public path for that feature.
The C++ kernels behind those samplers (standard normal, standard exponential, gamma) are written
in L0 next to the generator, because L2 modules such as `pyst.optim` need them internally and
may not depend on L3; they are not public in `pyst.random`.

**API shape.** The generator is an object, `pyst.random.Generator`, that holds only state: a
128-bit key and a 256-bit counter position. It has no sampling methods; sampling is done by
functions that take it as `rng=` (`pyst.random.uniform(shape, rng=g)`), as in every other
module. Without `rng=`, a function uses the process-wide default generator, which starts from
fresh operating-system entropy; `pyst.random.seed(s)` replaces it with `Generator(s)`. Each call
atomically reserves a counter range of a size fixed by the call's arguments, so concurrent calls
from several Python threads never reuse numbers (but which thread gets which range depends on
timing; reproducible threaded code passes one spawned generator per thread).

**Thread-count independence.** Element `i` of a call's output is a function of the key, the
call's reserved start position and `i` only: the counter's high words hold the element index and
its low word numbers the draws used by that element (rejection in `integers`, the alias table in
weighted `choice`), so a rejection never shifts other elements. Parallel filling splits the index
range into blocks of any size and produces the same bits. The shuffle in `permutation` and
`choice(replace=False)` uses random keys per element followed by a deterministic sort or a
fixed-order merge, never a thread-dependent sequence of swaps.

**State.** Saving and restoring is the state protocol of conventions section 12: `copy.copy(g)`
is a snapshot that continues identically, `pickle` and `pyst.io.save` store key and position.
There are no separate get/set functions.

## Functions

| Name | Decision | Reason | Cost | Depends on | Frames |
|---|---|---|---|---|---|
| `Generator(seed=None)` | include | The single generator type: Philox4x64-10 with a key hashed from a non-negative integer or a sequence of them, so nearby seeds (0, 1, 2) give unrelated streams; `None` takes operating-system entropy. Counter-based so any position is addressable and parallel filling is thread-count independent | S | — | no |
| state protocol of `Generator` (copy, pickle, `pyst.io.save`) | include | Saving and restoring a stream position is needed to reproduce or resume simulations; the general state protocol already covers it, so no second mechanism is added | S | Generator, conventions section 12 | no |
| `seed(value)` | include | Fixes the process-wide default generator so that a script without explicit `rng=` arguments is reproducible; `seed(None)` returns to fresh entropy | S | Generator | no |
| `spawn(n, *, rng=None)` | include | Returns `n` statistically independent generators (distinct keys derived from the parent's key and a child counter). Needed for one stream per chain, per tree, per worker, per replicate, the only reproducible way to use randomness from several threads | S | Generator | no |
| `uniform(shape=None, *, dtype="float64", rng=None)` | include | Uniform floats on `[0, 1)`: the basic primitive of Monte Carlo integration, acceptance steps, random initialisation and inverse-transform sampling. Exact multiples of 2⁻⁵³ (2⁻²⁴ for `float32`); `shape=None` gives a Python float. No `low`/`high`: a uniform distribution with parameters is `pyst.dist.Uniform` | S | Generator | no |
| `integers(low, high, *, shape=None, dtype=None, rng=None)` | include | Unbiased integers in `[low, high)` (Lemire's multiply-and-reject, per-element rejection). Bootstrap and subsampling indices, random seeds, random signs. Raw generation, a different feature from the discrete uniform distribution object of `pyst.dist`. `low`/`high` may be `int64` arrays that broadcast with `shape` (per-group ranges in stratified sampling); `dtype` is `uint8`, `int32` or `int64` | S | Generator | no |
| `permutation(x, *, axis=-1, independent=False, rng=None)` | include | A shuffled copy of the array `x` along `axis` (`pyst.arange(0, n)` gives a permutation of `0..n-1`; conventions section 7, data arguments). `independent=True` shuffles each slice along `axis` separately, which permutation tests over many columns and permutation importance need. Returns a new array, input unchanged | S | Generator, sort | no |
| `choice(x, *, shape=None, replace=True, p=None, rng=None)` | include | Draws from the rows of the array `x` with or without replacement, optionally with weights `p`: weighted with replacement by Walker's alias method, weighted without replacement by Efraimidis–Spirakis keys, unweighted without replacement by a partial shuffle. Used for subsampling, k-means++ seeding, feature subsets in forests, sparse random projections | M | Generator, sort | no |
| `sobol(n, dimensions, *, scramble=True, start=0, rng=None)` | include | Sobol low-discrepancy points in `[0, 1)^dimensions` (Joe–Kuo direction numbers, up to 21201 dimensions) for quasi-Monte Carlo integration and design of computer experiments. `scramble=True` applies Owen-type nested scrambling (hash-based) with a key drawn from `rng`, giving unbiased estimates and error bars from independent scramblings; `start=` continues a sequence in chunks | M | Generator | no |
| `halton(n, dimensions, *, scramble=True, start=0, rng=None)` | include | Halton points (radical inverse in the first `dimensions` primes) for quasi-Monte Carlo in low dimensions and for sample sizes that are not powers of two, where Sobol loses its balance properties. `scramble=True` uses random digit permutations, which removes the correlation of high dimensions | S | Generator, primes | no |
| `latin_hypercube(n, dimensions, *, centered=False, rng=None)` | include | Latin hypercube samples: one point in each of `n` strata per coordinate. Variance reduction for Monte Carlo with arbitrary `n` and the standard design for sensitivity analysis; `centered=True` places points at stratum centres | S | permutation | no |
| `discrepancy(x, *, method="centered")` | include | Measures how uniformly points fill `[0, 1)^d`; needed to compare and validate point sets. `method` is `"centered"`, `"wrap-around"`, `"mixture"` or `"L2-star"`: closed-form L2 discrepancies, O(n² d), parallel with a fixed reduction order | M | reductions | no |
| `get_state(rng)`, `set_state(rng, state)` | exclude | Duplicates the state protocol (copy, pickle, `pyst.io.save`); one feature, one name | S | — | no |
| `advance(rng, k)` (jump ahead) | exclude | Counter-based streams make it trivial, but the uses (non-overlapping parallel streams, resuming) are covered by `spawn` and by copying the generator | S | — | no |
| `Generator(..., algorithm=...)` (choice of bit generator) | exclude | One generator keeps results comparable across the library; Philox meets the reproducibility rules and alternatives add no capability | M | — | no |
| `rng=<int>` (seed given in place of a generator) | exclude | Would be a second spelling of `rng=Generator(seed)` and an implicit conversion of a non-generator object (conventions section 6) | S | — | no |
| `uniform(low, high, ...)` with parameters | exclude | Uniform on `[a, b)` is a parametric distribution, sampled by `pyst.dist.Uniform(a, b).sample`; arithmetic on `uniform()` gives the same | S | — | no |
| `normal`, `exponential`, `gamma`, `binomial`, `poisson` and other parametric samplers | exclude | Each distribution has exactly one public sampling path, its `pyst.dist` object. The kernels live in L0 C++ (see Needed by upper layers) | — | — | no |
| `bits(shape)` (raw random bits) | exclude | No unsigned 64-bit dtype exists to hold them; `integers` with the full range covers the uses (hash seeds, random signs) | S | — | no |
| `shuffle(x)` (in place) | exclude | Near-duplicate of `permutation`; `x[...] = pyst.random.permutation(x)` does the same and no other pystat function mutates its argument | S | — | no |
| Streaming reservoir sampling | exclude | Data in pystat is in memory, so `choice(replace=False)` covers it | S | — | no |
| `latin_hypercube(..., optimization=...)`, strength-2 (orthogonal-array) designs | exclude | Optimised and orthogonal-array designs are experimental design, which is out of scope | M | — | no |
| Rank-1 lattice rules | exclude | Strong for smooth periodic integrands, but they need tables of generating vectors and their use overlaps with scrambled Sobol for the integration in `pyst.calculus` | M | — | no |
| Faure and Niederreiter sequences | exclude | Sobol and Halton cover the low-discrepancy needs; these add no use case of their own | M | — | no |
| Poisson-disk sampling | exclude | A spatial and graphics method, not a sampling primitive; minimum-distance designs are experimental design | M | — | no |
| Exact star discrepancy (L∞) | exclude | Computing it is NP-hard in the dimension; the L2 discrepancies above serve comparison | L | — | no |
| Random orthogonal and rotation matrices | exclude | They are distributions on matrix groups and belong in `pyst.dist` | — | — | no |
| Random sparse matrices | exclude | Built by `pyst.sparse.random`, next to the other sparse constructors | S | — | no |
| `bytes(n)`, `entropy()` | exclude | Cryptographic or seed material is not a numerical feature; `Generator()` already takes operating-system entropy | S | — | no |

## Needed by upper layers

- **Internal C++ API** (not public): a counter-addressable kernel interface, "fill elements
  `[i, j)` of the stream reserved at position `p`", so that higher-layer kernels draw inside their
  own parallel loops with thread-count-independent results. Includes unit floats on `(0, 1)` and
  `[0, 1)` in `float32` and `float64`, and samplers for the standard normal (ziggurat), standard
  exponential and gamma, each using the per-element draw counter so that rejection does not shift
  later elements. `pyst.dist` builds all its samplers on these; `pyst.optim` uses the normal and
  uniform kernels for global optimisation.
- **L2 `pyst.calculus`** (quasi-Monte Carlo integration): scrambled `sobol` and `halton`
  with `start=` to extend a sequence, several independent scramblings from `spawn` for error
  estimates, and `latin_hypercube` for stratified Monte Carlo.
- **L2 `pyst.optim`** (global optimisation, stochastic search): `uniform`, `integers`,
  `permutation` (population mixing), `latin_hypercube` or `sobol` for initial populations, and
  `spawn` for multi-start runs in parallel.
- **L2 `pyst.signal`, `pyst.image`**: random noise for tests and dithering through `uniform` and
  the `pyst.dist` samplers (no special need).
- **L3 `pyst.test`** (bootstrap and permutation): `integers(0, n, (B, n))` for bootstrap index
  matrices, `permutation(..., independent=True)` for many permutations at once, `choice` with
  `p=` for weighted bootstrap, `spawn` so that replicates computed in parallel do not depend on
  the thread count.
- **L3 `pyst.bayes`** (MCMC): `uniform` for acceptance steps, one spawned generator per chain,
  and the state protocol to stop and resume a chain exactly.
- **L3 `pyst.dist`**: the internal kernels above, `choice` with weights for discrete
  distributions with finite support (or the alias table directly), and `sobol` for quasi-random
  sampling of distributions by quantile transform.
- **L4 `pyst.embed`, `pyst.learn`** (random projections, stochastic algorithms, splitting):
  Gaussian projection matrices through `pyst.dist.Normal`, sparse projections through `choice`
  with `p=`; `permutation` per epoch for stochastic gradient methods and mini-batches;
  `permutation` for train/test splitting and cross-validation folds, applied per group for
  stratified splits; `integers` for bootstrap samples and `choice(replace=False)` for feature
  subsets in forests, with one spawned generator per tree; random initialisation of t-SNE, UMAP,
  NMF and k-means (`uniform`, `choice` with `p=` for k-means++).

## Rows to review

**Decided**

- `pyst.random` holds primitives only (unit `uniform`, `integers`, `permutation`, `choice`,
  quasi-random sequences); parametric distributions are sampled through `pyst.dist`.
- `pyst.dist` has both `Uniform` and a discrete uniform distribution, because every distribution
  object offers the common distribution interface (pdf, cdf, ppf, sample); the primitives here are
  raw generation, a different feature.
- `Generator` holds state only; sampling is done by functions taking `rng=`.
- No `rng=<int>` shortcut.
- No in-place `shuffle`.
- `sobol` and `halton` extend a sequence with `start=` and a generator in the same state; a
  separate `scramble_key=` is not in scope, and the design step settles the details.
- Rank-1 lattice rules: excluded.
- `discrepancy`: included with the O(n² d) closed forms only.
