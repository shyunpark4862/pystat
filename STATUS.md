# Status

| Phase | State |
|---|---|
| P0 setup | done |
| P1 infrastructure | done: progress bars, warnings, test runner with tiers, reference generator, accuracy, benchmarks, goldens, consistency checks; exercised end to end by an internal probe kernel |
| L0 foundation | scope in progress |

Per-module status files (`docs/status/<module>.md`) and the generated table start with L0.

## Findings to carry into the L0 design
- Calling a scalar function through the binding layer costs about 40 ns, against about 31 ns for
  the standard library's built-in `math.erf`. Small calls need a faster call path.
- The platform libm `erf` reaches 3 ULP for tiny arguments; library kernels cannot rely on libm to
  meet a 2 ULP target.
