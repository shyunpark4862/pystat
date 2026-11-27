# Status

| Phase | State |
|---|---|
| P0 setup | done |
| P1 infrastructure | done |
| L0 foundation | in progress (step 3, implementation and tests) |

## L0 modules

| Module | State |
|---|---|
| foundation (buffers, dtypes, thread pool, errors, warnings) | implemented |
| `pyst` array core | implemented: creation, casting, printing, basic and array indexing, operators, element-wise functions, reductions, cumulative operations, shape functions, sorting, sets, counting, histograms, quantiles, `@`, einsum, the string dtype. Open: DLPack import, `unique(axis=)`, frame arguments |
| `pyst.strings` | implemented |
| `pyst.random` | implemented: Generator, seed, spawn, uniform, integers, permutation, choice, halton, latin_hypercube, discrepancy; internal normal, exponential and gamma kernels. Open: `sobol` (needs the Joe–Kuo direction numbers) |
| `pyst.special` | not started |
| `pyst.linalg` | not started |
| `pyst.fft` | not started |
| `pyst.sparse` | not started |

## Findings to carry into later steps
- Calling a scalar function through the binding layer costs about 40 ns, against about 31 ns for
  the standard library's built-in functions (L0 step 6: the vectorcall fast path).
- The platform libm `erf` reaches 3 ULP for tiny arguments; special functions need their own
  kernels to meet 2 ULP.
- The C++ standard library's complex square root loses the zero real part of sqrt(-1); the
  library now uses its own algorithm. Other complex functions need the accuracy sweep of step 5.
- Several kernels convert through temporary arrays (mixed dtypes, strided reductions); each is
  marked with a TODO for the optimization step.
- `pyst.random` (first measurements, 10 threads): uniform, integers and the internal samplers are
  2 to 7 times faster than numpy, weighted `choice` 65 times. `permutation` is level with numpy,
  and `choice(replace=False)` for k above n/16 is 1.5 to 2 times slower (serial partial
  Fisher–Yates); both are for step 6.
