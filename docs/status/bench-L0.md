# L0 benchmark shortfalls

The cases of `bench/cases/` whose geometric-mean speed ratio (comparator time / pystat time
over the size sweep) is below 1.0, and those between 1.0 and 1.2 (no clear margin), for the
1-thread and 10-thread conditions. Each row is one case in one condition; the ratio is that of
its slowest comparison, and other comparators below 1.2 are listed after it. The baselines
are in `bench/baselines/`.

Measured with `tools/bench.py --rounds 3 --promote` (minimum of three rounds per size), Apple M4
Pro, release build, after four optimization passes, with no other heavy process running.

Where pystat and the comparator share a floor, parity (0.9) is the target (docs/process.md 5.4):
scalar calls against `math`, `to_numpy`, and `astype` with the CastWarning the conventions require.

## Summary

| Module | Cases | Below 1.0 in a condition | 1.0 to 1.2 at worst | After pass 1 | Before |
|---|---:|---:|---:|---:|---:|
| array | 199 | 5 | 24 | 23 / 44 | 64 / 43 |
| fft | 31 | 0 | 0 | 0 / 2 | 5 / 3 |
| linalg | 40 | 0 | 8 | 2 / 12 | 3 / 10 |
| random | 14 | 0 | 0 | 0 / 0 | 4 / 4 |
| sparse | 38 | 0 | 2 | 2 / 4 | 10 / 4 |
| special | 59 | 15 | 9 | 36 / 7 | 41 / 3 |
| strings | 31 | 0 | 0 | 0 / 2 | 21 / 3 |

## Below 1.0 (23 rows), slowest first

| # | Module | Case | Condition | Ratio | Comparator |
|---:|---|---|---|---:|---|
| 1 | special | hyp2f1 | 1 thread | 0.33 | scipy |
| 2 | special | zeta hurwitz | 1 thread | 0.68 | scipy |
| 3 | array | astype float64 to int64 | 1 thread | 0.74 | numpy |
| 4 | array | astype float64 to int32 | 1 thread | 0.75 | numpy |
| 5 | special | reciprocal_gamma | 1 thread | 0.81 | scipy |
| 6 | special | polygamma 0 | 1 thread | 0.81 | scipy |
| 7 | special | erfc | 1 thread | 0.83 | scipy |
| 8 | special | bessel_j 0 | 1 thread | 0.84 | scipy |
| 9 | special | gamma | 1 thread | 0.86 | scipy |
| 10 | special | logit | 1 thread | 0.88 | scipy |
| 11 | special | erf scalar against math | 10 threads | 0.92 | math |
| 12 | special | erfc_inv | 1 thread | 0.92 | scipy |
| 13 | special | erf scalar against math | 1 thread | 0.94 | math |
| 14 | special | log_beta | 1 thread | 0.95 | scipy |
| 15 | array | to_numpy | 10 threads | 0.96 | numpy |
| 16 | array | scalar exp | 1 thread | 0.96 | math |
| 17 | array | to_numpy | 1 thread | 0.97 | numpy |
| 18 | special | x_log1p_y | 1 thread | 0.97 | scipy |
| 19 | array | scalar exp | 10 threads | 0.97 | math |
| 20 | special | x_log_y | 1 thread | 0.98 | scipy |
| 21 | special | erf | 1 thread | 0.98 | scipy |
| 22 | special | erf float32 | 1 thread | 0.99 | scipy |
| 23 | array | scalar sqrt | 10 threads | 1.00 | math |

## Between 1.0 and 1.2 (60 rows)

| # | Module | Case | Condition | Ratio | Comparator |
|---:|---|---|---|---:|---|
| 1 | array | scalar sqrt | 1 thread | 1.01 | math |
| 2 | array | scalar atan2 | 10 threads | 1.01 | math |
| 3 | array | scalar exp complex | 1 thread | 1.02 | cmath |
| 4 | linalg | eig general | 10 threads | 1.02 | numpy, scipy 1.04 |
| 5 | array | scalar exp complex | 10 threads | 1.02 | cmath |
| 6 | array | scalar sin | 10 threads | 1.02 | math |
| 7 | special | log_gamma | 1 thread | 1.02 | scipy |
| 8 | array | scalar atan2 | 1 thread | 1.03 | math |
| 9 | array | asarray foreign buffer | 1 thread | 1.03 | numpy |
| 10 | special | logistic | 1 thread | 1.03 | scipy |
| 11 | array | scalar sin | 1 thread | 1.03 | math |
| 12 | array | asarray foreign buffer | 10 threads | 1.03 | numpy |
| 13 | special | polygamma 1 | 1 thread | 1.03 | scipy |
| 14 | linalg | eig general | 1 thread | 1.04 | numpy, scipy 1.08 |
| 15 | special | si | 1 thread | 1.08 | scipy |
| 16 | sparse | factorize ldlt | 10 threads | 1.09 | scipy |
| 17 | special | gcd | 1 thread | 1.09 | numpy |
| 18 | linalg | eig hermitian | 1 thread | 1.09 | numpy |
| 19 | special | log_add_exp | 1 thread | 1.10 | numpy |
| 20 | special | gamma_inc | 1 thread | 1.10 | scipy |
| 21 | sparse | factorize ldlt | 1 thread | 1.10 | scipy |
| 22 | array | astype int64 to int32 | 1 thread | 1.11 | numpy |
| 23 | linalg | eig hermitian | 10 threads | 1.11 | numpy |
| 24 | special | zeta | 1 thread | 1.12 | scipy |
| 25 | array | ** float64 | 1 thread | 1.13 | numpy |
| 26 | linalg | qr | 1 thread | 1.13 | scipy |
| 27 | array | slice view | 1 thread | 1.13 | numpy |
| 28 | special | bessel_y | 1 thread | 1.13 | scipy |
| 29 | linalg | svd values | 10 threads | 1.14 | numpy, scipy 1.16 |
| 30 | array | element write | 1 thread | 1.14 | numpy |
| 31 | linalg | svd values | 1 thread | 1.14 | numpy, scipy 1.16 |
| 32 | linalg | qr | 10 threads | 1.14 | scipy |
| 33 | array | matmul complex128 | 10 threads | 1.15 | numpy |
| 34 | array | argmax float64 axis 1 | 1 thread | 1.15 | numpy |
| 35 | linalg | eig_tridiagonal | 1 thread | 1.16 | scipy |
| 36 | linalg | eig_tridiagonal | 10 threads | 1.16 | scipy |
| 37 | array | + float64 | 1 thread | 1.16 | numpy |
| 38 | array | astype float64 to float32 | 1 thread | 1.17 | numpy |
| 39 | array | concat two vectors | 1 thread | 1.17 | numpy |
| 40 | array | concat matrices axis 1 | 1 thread | 1.17 | numpy |
| 41 | array | matmul complex128 | 1 thread | 1.17 | numpy |
| 42 | array | astype float64 to int64 | 10 threads | 1.18 | numpy |
| 43 | array | += float64 | 1 thread | 1.18 | numpy |
| 44 | array | element write | 10 threads | 1.18 | numpy |
| 45 | array | asinh float64 | 1 thread | 1.18 | numpy |
| 46 | array | maximum float64 | 1 thread | 1.18 | numpy |
| 47 | linalg | schur | 10 threads | 1.18 | scipy |
| 48 | array | / float64 | 1 thread | 1.18 | numpy |
| 49 | array | cumsum float64 | 10 threads | 1.19 | numpy |
| 50 | sparse | sparse times sparse | 1 thread | 1.19 | scipy |
| 51 | linalg | eig hermitian values | 1 thread | 1.19 | numpy |
| 52 | linalg | sqrtm | 1 thread | 1.19 | scipy |
| 53 | array | atanh float64 | 1 thread | 1.19 | numpy |
| 54 | linalg | schur | 1 thread | 1.19 | scipy |
| 55 | linalg | eig hermitian values | 10 threads | 1.19 | numpy |
| 56 | array | astype float64 to complex128 | 1 thread | 1.19 | numpy |
| 57 | array | atan2 float64 | 1 thread | 1.19 | numpy |
| 58 | linalg | sqrtm | 10 threads | 1.20 | scipy |
| 59 | array | * complex64 | 1 thread | 1.20 | numpy |
| 60 | array | * float64 | 1 thread | 1.20 | numpy |
