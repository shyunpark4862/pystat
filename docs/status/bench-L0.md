# L0 benchmark shortfalls

The cases of `bench/cases/` whose geometric-mean speed ratio (comparator time / pystat time
over the size sweep) is below 1.0, and those between 1.0 and 1.2 (no clear margin), for the
1-thread and 10-thread conditions. Each row is one case in one condition; the ratio is that of
its slowest comparison, and other comparators below 1.2 are listed after it. The baselines
are in `bench/baselines/`.

Measured with `tools/bench.py --rounds 3 --promote` (minimum of three rounds per size), Apple M4
Pro, release build, after six optimization passes, with no other heavy process running.

Where pystat and the comparator share a floor, parity (0.9) is the target (docs/process.md 5.4):
scalar calls against `math`, `to_numpy`, and `astype` with the CastWarning the conventions require.

## Summary

| Module | Cases | Below 1.0 in a condition | 1.0 to 1.2 at worst | After pass 5 | After passes 2 to 4 | After pass 1 | Before |
|---|---:|---:|---:|---:|---:|---:|---:|
| array | 199 | 4 | 7 | 4 / 7 | 5 / 24 | 23 / 44 | 64 / 43 |
| fft | 31 | 0 | 0 | 0 / 0 | 0 / 0 | 0 / 2 | 5 / 3 |
| linalg | 40 | 0 | 8 | 0 / 8 | 0 / 8 | 2 / 12 | 3 / 10 |
| random | 14 | 0 | 0 | 0 / 0 | 0 / 0 | 0 / 0 | 4 / 4 |
| sparse | 38 | 0 | 2 | 0 / 2 | 0 / 2 | 2 / 4 | 10 / 4 |
| special | 59 | 2 | 12 | 7 / 10 | 15 / 9 | 36 / 7 | 41 / 3 |
| strings | 31 | 0 | 0 | 0 / 0 | 0 / 0 | 0 / 2 | 21 / 3 |

## Below 1.0 (9 rows), slowest first

| # | Module | Case | Condition | Ratio | Comparator |
|---:|---|---|---|---:|---|
| 1 | special | hyp2f1 | 1 thread | 0.72 | scipy |
| 2 | array | astype float64 to int32 | 1 thread | 0.93 | numpy |
| 3 | special | erf scalar against math | 1 thread | 0.96 | math |
| 4 | special | erf scalar against math | 10 threads | 0.96 | math |
| 5 | array | to_numpy | 1 thread | 0.97 | numpy |
| 6 | array | to_numpy | 10 threads | 0.97 | numpy |
| 7 | array | scalar sin | 1 thread | 0.98 | math |
| 8 | array | scalar exp | 10 threads | 0.98 | math |
| 9 | array | scalar sin | 10 threads | 0.99 | math |

## Between 1.0 and 1.2 (43 rows)

| # | Module | Case | Condition | Ratio | Comparator |
|---:|---|---|---|---:|---|
| 1 | array | scalar exp | 1 thread | 1.00 | math |
| 2 | array | scalar sqrt | 10 threads | 1.01 | math |
| 3 | special | log_beta | 1 thread | 1.01 | scipy |
| 4 | array | scalar sqrt | 1 thread | 1.01 | math |
| 5 | special | erfc | 1 thread | 1.03 | scipy |
| 6 | linalg | eig general | 1 thread | 1.03 | numpy, scipy 1.06 |
| 7 | linalg | eig general | 10 threads | 1.03 | numpy, scipy 1.06 |
| 8 | array | astype float64 to int64 | 1 thread | 1.04 | numpy |
| 9 | array | scalar exp complex | 1 thread | 1.04 | cmath |
| 10 | array | scalar atan2 | 1 thread | 1.04 | math |
| 11 | special | erfc_inv | 1 thread | 1.04 | scipy |
| 12 | array | scalar exp complex | 10 threads | 1.05 | cmath |
| 13 | array | asarray foreign buffer | 1 thread | 1.05 | numpy |
| 14 | array | scalar atan2 | 10 threads | 1.05 | math |
| 15 | special | bessel_j 0 | 1 thread | 1.07 | scipy |
| 16 | sparse | factorize ldlt | 1 thread | 1.08 | scipy |
| 17 | linalg | eig hermitian | 1 thread | 1.09 | numpy |
| 18 | sparse | factorize ldlt | 10 threads | 1.10 | scipy |
| 19 | array | asarray foreign buffer | 10 threads | 1.10 | numpy |
| 20 | linalg | eig hermitian | 10 threads | 1.10 | numpy |
| 21 | special | x_log1p_y | 1 thread | 1.11 | scipy |
| 22 | special | x_log_y | 1 thread | 1.11 | scipy |
| 23 | special | bessel_y | 1 thread | 1.11 | scipy |
| 24 | special | log_gamma | 1 thread | 1.12 | scipy |
| 25 | special | zeta hurwitz | 1 thread | 1.12 | scipy |
| 26 | linalg | qr | 1 thread | 1.12 | scipy |
| 27 | linalg | qr | 10 threads | 1.14 | scipy |
| 28 | linalg | svd values | 10 threads | 1.14 | numpy, scipy 1.18 |
| 29 | linalg | svd values | 1 thread | 1.15 | numpy, scipy 1.17 |
| 30 | linalg | eig_tridiagonal | 1 thread | 1.15 | scipy |
| 31 | array | * complex128 | 1 thread | 1.17 | numpy |
| 32 | special | gamma_inc | 1 thread | 1.17 | scipy |
| 33 | linalg | eig_tridiagonal | 10 threads | 1.17 | scipy |
| 34 | array | atan2 float64 | 1 thread | 1.18 | numpy |
| 35 | sparse | sparse times sparse | 1 thread | 1.18 | scipy |
| 36 | linalg | schur | 10 threads | 1.18 | scipy |
| 37 | linalg | eig hermitian values | 10 threads | 1.19 | numpy |
| 38 | special | erf float32 | 1 thread | 1.19 | scipy |
| 39 | linalg | eig hermitian values | 1 thread | 1.19 | numpy |
| 40 | linalg | sqrtm | 10 threads | 1.19 | scipy |
| 41 | linalg | schur | 1 thread | 1.19 | scipy |
| 42 | linalg | sqrtm | 1 thread | 1.19 | scipy |
| 43 | special | log_add_exp | 1 thread | 1.20 | numpy |
