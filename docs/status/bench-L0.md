# L0 benchmark shortfalls

The cases of `bench/cases/` whose geometric-mean speed ratio (comparator time / pystat time
over the size sweep) is below 1.0, and those between 1.0 and 1.2 (no clear margin), for the
1-thread and 10-thread conditions. Each row is one case in one condition; the ratio is that of
its slowest comparison, and other comparators below 1.2 are listed after it. The baselines
are in `bench/baselines/`.

Measured with `tools/bench.py --rounds 3 --promote` (minimum of three rounds per size), Apple M4
Pro, release build, after six optimization passes, the final review and the cases it added, with no other heavy process running.

Where pystat and the comparator share a floor, parity (0.9) is the target (docs/process.md 5.4):
scalar calls against `math`, `to_numpy`, and `astype` with the CastWarning the conventions require.

Accepted by the owner: `hyp2f1` at 1 thread. Its series needs extended-precision terms to keep
the 4-ULP tolerance with a rigorous error bound; a plain float64 series, as scipy uses, would
exceed the 8-ULP limit of docs/process.md 5.2 inside the guaranteed domain.

## Summary

| Module | Cases | Below 1.0 in a condition | 1.0 to 1.2 at worst | After review 2 | After pass 6 | After pass 5 | After passes 2 to 4 | After pass 1 | Before |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| array | 213 | 5 | 6 | 5 / 5 | 4 / 7 | 4 / 7 | 5 / 24 | 23 / 44 | 64 / 43 |
| fft | 31 | 0 | 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 2 | 5 / 3 |
| linalg | 40 | 0 | 6 | 0 / 8 | 0 / 8 | 0 / 8 | 0 / 8 | 2 / 12 | 3 / 10 |
| random | 16 | 0 | 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 4 / 4 |
| sparse | 40 | 0 | 2 | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 2 | 2 / 4 | 10 / 4 |
| special | 59 | 2 | 13 | 2 / 12 | 2 / 12 | 7 / 10 | 15 / 9 | 36 / 7 | 41 / 3 |
| strings | 32 | 0 | 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 2 | 21 / 3 |

## Below 1.0 (10 rows), slowest first

| # | Module | Case | Condition | Ratio | Comparator |
|---:|---|---|---|---:|---|
| 1 | special | hyp2f1 | 1 thread | 0.72 | scipy |
| 2 | special | erf scalar against math | 1 thread | 0.91 | math |
| 3 | special | erf scalar against math | 10 threads | 0.93 | math |
| 4 | array | astype float64 to int32 | 1 thread | 0.94 | numpy |
| 5 | array | scalar exp | 10 threads | 0.94 | math |
| 6 | array | scalar exp | 1 thread | 0.97 | math |
| 7 | array | to_numpy | 10 threads | 0.97 | numpy |
| 8 | array | scalar sin | 1 thread | 0.97 | math |
| 9 | array | scalar sin | 10 threads | 0.97 | math |
| 10 | array | scalar sqrt | 10 threads | 0.99 | math |

## Between 1.0 and 1.2 (38 rows)

| # | Module | Case | Condition | Ratio | Comparator |
|---:|---|---|---|---:|---|
| 1 | array | to_numpy | 1 thread | 1.00 | numpy |
| 2 | array | scalar exp complex | 10 threads | 1.03 | cmath |
| 3 | special | log_beta | 1 thread | 1.03 | scipy |
| 4 | linalg | eig general | 10 threads | 1.03 | numpy, scipy 1.06 |
| 5 | special | erfc_inv | 1 thread | 1.04 | scipy |
| 6 | array | scalar exp complex | 1 thread | 1.04 | cmath |
| 7 | linalg | eig general | 1 thread | 1.04 | numpy, scipy 1.08 |
| 8 | array | scalar atan2 | 1 thread | 1.04 | math |
| 9 | array | scalar sqrt | 1 thread | 1.05 | math |
| 10 | special | erfc | 1 thread | 1.05 | scipy |
| 11 | array | scalar atan2 | 10 threads | 1.06 | math |
| 12 | array | astype float64 to int64 | 1 thread | 1.07 | numpy |
| 13 | array | asarray from DLPack | 10 threads | 1.07 | numpy |
| 14 | sparse | factorize ldlt | 10 threads | 1.09 | scipy |
| 15 | sparse | factorize ldlt | 1 thread | 1.09 | scipy |
| 16 | special | bessel_j 0 | 1 thread | 1.09 | scipy |
| 17 | special | x_log1p_y | 1 thread | 1.09 | scipy |
| 18 | array | asarray from DLPack | 1 thread | 1.09 | numpy |
| 19 | special | x_log_y | 1 thread | 1.10 | scipy |
| 20 | special | log_gamma | 1 thread | 1.10 | scipy |
| 21 | special | zeta hurwitz | 1 thread | 1.11 | scipy |
| 22 | linalg | svd values | 1 thread | 1.13 | numpy, scipy 1.16 |
| 23 | linalg | eig hermitian | 1 thread | 1.13 | numpy |
| 24 | linalg | eig hermitian | 10 threads | 1.14 | numpy |
| 25 | linalg | svd values | 10 threads | 1.14 | numpy, scipy 1.17 |
| 26 | special | gamma_inc | 1 thread | 1.15 | scipy |
| 27 | array | * complex64 | 1 thread | 1.15 | numpy |
| 28 | linalg | eig hermitian values | 1 thread | 1.16 | numpy |
| 29 | sparse | sparse times sparse | 1 thread | 1.17 | scipy |
| 30 | special | bessel_y | 1 thread | 1.17 | scipy |
| 31 | linalg | eig hermitian values | 10 threads | 1.18 | numpy |
| 32 | array | atan2 float64 | 1 thread | 1.18 | numpy |
| 33 | linalg | eig_tridiagonal | 1 thread | 1.19 | scipy |
| 34 | special | log_add_exp | 1 thread | 1.19 | numpy |
| 35 | special | erf float32 | 1 thread | 1.19 | scipy |
| 36 | special | erf | 1 thread | 1.20 | scipy |
| 37 | linalg | qr | 1 thread | 1.20 | scipy |
| 38 | linalg | eig_tridiagonal | 10 threads | 1.20 | scipy |
