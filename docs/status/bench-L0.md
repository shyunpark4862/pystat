# L0 benchmark shortfalls

The cases of `bench/cases/` whose geometric-mean speed ratio (comparator time / pystat time
over the size sweep) is below 1.0, and those between 1.0 and 1.2 (no clear margin), for the
1-thread and 10-thread conditions. Each row is one case in one condition; the ratio is that of
its slowest comparison, and other comparators below 1.2 are listed after it. The baselines
are in `bench/baselines/`.

Measured with `tools/bench.py --rounds 3 --promote` (minimum of three rounds per size), Apple M4
Pro, release build, after the first optimization pass; no other heavy process ran. A second full
run just before gave the same counts within two cases per module.

## Summary

| Module | Cases | Below 1.0 in a condition | 1.0 to 1.2 at worst | Before the first pass |
|---|---:|---:|---:|---:|
| array | 199 | 23 | 44 | 64 / 43 |
| fft | 28 | 0 | 2 | 5 / 3 |
| linalg | 40 | 2 | 12 | 3 / 10 |
| random | 14 | 0 | 0 | 4 / 4 |
| sparse | 38 | 2 | 4 | 10 / 4 |
| special | 59 | 36 | 7 | 41 / 3 |
| strings | 31 | 0 | 2 | 21 / 3 |

## Below 1.0 (89 rows), slowest first

| # | Module | Case | Condition | Ratio | Comparator |
|---:|---|---|---|---:|---|
| 1 | special | hyp2f1 | 1 thread | 0.02 | scipy |
| 2 | special | erf complex128 | 1 thread | 0.03 | scipy |
| 3 | special | gamma_inc_inv | 1 thread | 0.04 | scipy |
| 4 | special | beta_inc_inv | 1 thread | 0.05 | scipy |
| 5 | special | gamma_inc | 1 thread | 0.07 | scipy |
| 6 | special | bessel_i | 1 thread | 0.07 | scipy |
| 7 | special | hyp2f1 | 10 threads | 0.08 | scipy |
| 8 | special | gamma complex128 | 1 thread | 0.08 | scipy |
| 9 | special | hyp1f1 | 1 thread | 0.09 | scipy |
| 10 | special | en | 1 thread | 0.09 | scipy |
| 11 | special | beta_inc | 1 thread | 0.10 | scipy |
| 12 | special | erf complex128 | 10 threads | 0.12 | scipy |
| 13 | special | bessel_k | 1 thread | 0.16 | scipy |
| 14 | special | gamma_inc_inv | 10 threads | 0.17 | scipy |
| 15 | special | beta_inc_inv | 10 threads | 0.19 | scipy |
| 16 | special | gamma_inc upper | 1 thread | 0.20 | scipy |
| 17 | special | gamma_inc | 10 threads | 0.24 | scipy |
| 18 | special | carlson_rj | 1 thread | 0.25 | scipy |
| 19 | special | bessel_i scaled | 1 thread | 0.26 | scipy |
| 20 | special | jacobi_elliptic | 1 thread | 0.27 | scipy |
| 21 | special | owens_t | 1 thread | 0.27 | scipy |
| 22 | special | bessel_i | 10 threads | 0.28 | scipy |
| 23 | special | gamma complex128 | 10 threads | 0.29 | scipy |
| 24 | special | log_beta | 1 thread | 0.31 | scipy |
| 25 | special | en | 10 threads | 0.33 | scipy |
| 26 | special | hyp1f1 | 10 threads | 0.34 | scipy |
| 27 | special | beta_inc | 10 threads | 0.36 | scipy |
| 28 | array | sqrt complex128 | 1 thread | 0.41 | numpy |
| 29 | special | beta | 1 thread | 0.46 | scipy |
| 30 | array | / complex128 | 1 thread | 0.51 | numpy |
| 31 | special | pochhammer | 1 thread | 0.52 | scipy |
| 32 | special | bessel_j | 1 thread | 0.53 | scipy |
| 33 | special | bessel_k | 10 threads | 0.58 | scipy |
| 34 | special | binomial | 1 thread | 0.59 | scipy |
| 35 | array | sqrt complex64 | 1 thread | 0.63 | numpy |
| 36 | special | reciprocal_gamma | 1 thread | 0.65 | scipy |
| 37 | special | zeta hurwitz | 1 thread | 0.67 | scipy |
| 38 | special | bessel_y | 1 thread | 0.67 | scipy |
| 39 | special | erf scalar against math | 10 threads | 0.69 | math |
| 40 | special | erf scalar against math | 1 thread | 0.70 | math |
| 41 | special | gamma_inc upper | 10 threads | 0.70 | scipy |
| 42 | sparse | partial_svd | 1 thread | 0.71 | scipy |
| 43 | array | gather int64 indices | 1 thread | 0.73 | numpy |
| 44 | sparse | partial_svd | 10 threads | 0.74 | scipy |
| 45 | array | astype float64 to int64 | 1 thread | 0.75 | numpy |
| 46 | array | astype float64 to int32 | 1 thread | 0.77 | numpy |
| 47 | array | acosh complex64 | 1 thread | 0.77 | numpy |
| 48 | array | acos complex64 | 1 thread | 0.79 | numpy |
| 49 | special | airy_ai | 1 thread | 0.80 | scipy |
| 50 | special | polygamma 0 | 1 thread | 0.80 | scipy |
| 51 | array | tanh complex128 | 1 thread | 0.81 | numpy |
| 52 | array | tanh float64 | 1 thread | 0.81 | numpy |
| 53 | special | erfc | 1 thread | 0.82 | scipy |
| 54 | array | scatter int64 indices | 1 thread | 0.84 | numpy |
| 55 | array | scatter int64 indices | 10 threads | 0.84 | numpy |
| 56 | array | partition float64 | 10 threads | 0.85 | numpy |
| 57 | array | partition float64 | 1 thread | 0.86 | numpy |
| 58 | special | logit | 1 thread | 0.86 | scipy |
| 59 | special | bessel_j 0 | 1 thread | 0.86 | scipy |
| 60 | linalg | expm | 1 thread | 0.87 | scipy |
| 61 | linalg | expm | 10 threads | 0.87 | scipy |
| 62 | special | gamma | 1 thread | 0.87 | scipy |
| 63 | special | log_beta | 10 threads | 0.89 | scipy |
| 64 | array | astype int64 to int32 | 1 thread | 0.90 | numpy |
| 65 | array | astype float64 to float32 | 1 thread | 0.91 | numpy |
| 66 | special | carlson_rj | 10 threads | 0.91 | scipy |
| 67 | linalg | eig_tridiagonal | 1 thread | 0.92 | scipy |
| 68 | special | erfc_inv | 1 thread | 0.92 | scipy |
| 69 | linalg | eig_tridiagonal | 10 threads | 0.93 | scipy |
| 70 | array | // int64 | 1 thread | 0.94 | numpy |
| 71 | array | tanh float32 | 1 thread | 0.94 | numpy |
| 72 | special | owens_t | 10 threads | 0.94 | scipy |
| 73 | sparse | factor_solve cholesky | 1 thread | 0.95 | scipy |
| 74 | array | scalar exp | 1 thread | 0.95 | math |
| 75 | special | erf | 1 thread | 0.95 | scipy |
| 76 | array | // int32 | 1 thread | 0.96 | numpy |
| 77 | array | to_numpy | 10 threads | 0.96 | numpy |
| 78 | array | to_numpy | 1 thread | 0.96 | numpy |
| 79 | special | x_log_y | 1 thread | 0.96 | scipy |
| 80 | sparse | factor_solve cholesky | 10 threads | 0.96 | scipy |
| 81 | special | x_log1p_y | 1 thread | 0.96 | scipy |
| 82 | array | asarray foreign buffer | 10 threads | 0.96 | numpy |
| 83 | array | scalar exp | 10 threads | 0.96 | math |
| 84 | special | erf float32 | 1 thread | 0.97 | scipy |
| 85 | array | minimum float64 | 1 thread | 0.97 | numpy |
| 86 | array | scalar sin | 1 thread | 0.98 | math |
| 87 | array | scalar sin | 10 threads | 0.98 | math |
| 88 | special | bessel_i scaled | 10 threads | 0.98 | scipy |
| 89 | array | scalar sqrt | 1 thread | 0.99 | math |

## Between 1.0 and 1.2 (94 rows)

| # | Module | Case | Condition | Ratio | Comparator |
|---:|---|---|---|---:|---|
| 1 | special | jacobi_elliptic | 10 threads | 1.00 | scipy |
| 2 | array | concat two vectors | 1 thread | 1.00 | numpy |
| 3 | array | scalar sqrt | 10 threads | 1.00 | math |
| 4 | array | scalar atan2 | 1 thread | 1.01 | math |
| 5 | array | scalar atan2 | 10 threads | 1.01 | math |
| 6 | linalg | eig hermitian batch 4x4 | 1 thread | 1.01 | numpy |
| 7 | sparse | matrix 16 columns | 1 thread | 1.01 | scipy |
| 8 | special | polygamma 1 | 1 thread | 1.02 | scipy |
| 9 | linalg | svd | 1 thread | 1.02 | scipy, numpy 1.03 |
| 10 | array | scalar exp complex | 10 threads | 1.02 | cmath |
| 11 | special | log_gamma | 1 thread | 1.02 | scipy |
| 12 | linalg | eig general | 10 threads | 1.02 | numpy, scipy 1.05 |
| 13 | special | logistic | 1 thread | 1.02 | scipy |
| 14 | array | % int32 | 1 thread | 1.03 | numpy |
| 15 | linalg | eig general | 1 thread | 1.03 | numpy, scipy 1.06 |
| 16 | linalg | svd batch 4x4 | 1 thread | 1.04 | numpy |
| 17 | array | maximum float64 | 1 thread | 1.04 | numpy |
| 18 | array | scalar exp complex | 1 thread | 1.04 | cmath |
| 19 | array | argpartition float64 | 1 thread | 1.04 | numpy |
| 20 | array | clip float64 | 1 thread | 1.04 | numpy |
| 21 | array | argpartition float64 | 10 threads | 1.05 | numpy |
| 22 | array | concat matrices axis 1 | 1 thread | 1.05 | numpy |
| 23 | linalg | svd | 10 threads | 1.06 | scipy, numpy 1.09 |
| 24 | special | si | 1 thread | 1.06 | scipy |
| 25 | special | log_add_exp | 1 thread | 1.07 | numpy |
| 26 | array | astype float32 to float64 | 1 thread | 1.08 | numpy |
| 27 | array | asarray foreign buffer | 1 thread | 1.08 | numpy |
| 28 | array | matmul complex128 | 10 threads | 1.08 | numpy |
| 29 | sparse | factorize ldlt | 10 threads | 1.08 | scipy |
| 30 | sparse | factorize ldlt | 1 thread | 1.09 | scipy |
| 31 | special | zeta | 1 thread | 1.09 | scipy |
| 32 | special | gcd | 1 thread | 1.09 | numpy |
| 33 | array | matmul complex128 | 1 thread | 1.09 | numpy |
| 34 | array | ** float64 | 1 thread | 1.10 | numpy |
| 35 | linalg | eig hermitian | 10 threads | 1.10 | numpy |
| 36 | linalg | eig hermitian | 1 thread | 1.10 | numpy |
| 37 | array | cos complex128 | 1 thread | 1.11 | numpy |
| 38 | array | slice view | 10 threads | 1.11 | numpy |
| 39 | array | array from list | 1 thread | 1.11 | numpy |
| 40 | array | sin complex128 | 1 thread | 1.11 | numpy |
| 41 | linalg | sqrtm | 1 thread | 1.12 | scipy |
| 42 | array | eye | 10 threads | 1.12 | numpy |
| 43 | array | slice view | 1 thread | 1.12 | numpy |
| 44 | linalg | sqrtm | 10 threads | 1.12 | scipy |
| 45 | array | atan2 float64 | 1 thread | 1.12 | numpy |
| 46 | array | eye | 1 thread | 1.13 | numpy |
| 47 | linalg | qr | 10 threads | 1.13 | scipy |
| 48 | linalg | svd values | 1 thread | 1.13 | numpy, scipy 1.17 |
| 49 | array | asinh float64 | 1 thread | 1.13 | numpy |
| 50 | array | array from list | 10 threads | 1.13 | numpy |
| 51 | linalg | qr | 1 thread | 1.13 | scipy |
| 52 | array | + complex128 | 1 thread | 1.14 | numpy |
| 53 | linalg | svd values | 10 threads | 1.14 | numpy, scipy 1.16 |
| 54 | array | astype float64 to int64 | 10 threads | 1.14 | numpy |
| 55 | array | * float64 | 1 thread | 1.14 | numpy |
| 56 | array | astype float64 to complex128 | 1 thread | 1.15 | numpy |
| 57 | sparse | asformat csc | 1 thread | 1.15 | scipy |
| 58 | strings | array from list | 10 threads | 1.15 | pyarrow |
| 59 | array | argmax float64 axis 1 | 1 thread | 1.15 | numpy |
| 60 | array | element write | 10 threads | 1.15 | numpy |
| 61 | array | log2 float64 | 1 thread | 1.15 | numpy |
| 62 | array | sinh float64 | 1 thread | 1.15 | numpy |
| 63 | array | element write | 1 thread | 1.15 | numpy |
| 64 | array | atanh float64 | 1 thread | 1.15 | numpy |
| 65 | fft | fft complex128 rows | 1 thread | 1.16 | scipy, numpy 1.17 |
| 66 | array | cumsum float64 | 10 threads | 1.16 | numpy |
| 67 | array | log1p float64 | 1 thread | 1.16 | numpy |
| 68 | array | sqrt complex128 | 10 threads | 1.16 | numpy |
| 69 | linalg | eig hermitian values | 10 threads | 1.16 | numpy |
| 70 | array | log float64 | 1 thread | 1.16 | numpy |
| 71 | array | * complex64 | 1 thread | 1.17 | numpy |
| 72 | array | sum float32 axis 0 | 1 thread | 1.17 | numpy |
| 73 | array | * complex128 | 1 thread | 1.17 | numpy |
| 74 | array | expm1 float64 | 1 thread | 1.17 | numpy |
| 75 | array | log float32 | 1 thread | 1.17 | numpy |
| 76 | sparse | sparse times sparse | 1 thread | 1.17 | scipy |
| 77 | array | acosh float64 | 1 thread | 1.17 | numpy |
| 78 | array | cbrt float64 | 1 thread | 1.17 | numpy |
| 79 | strings | array from list | 1 thread | 1.17 | pyarrow |
| 80 | array | atan float32 | 1 thread | 1.18 | numpy |
| 81 | linalg | eig hermitian values | 1 thread | 1.18 | numpy |
| 82 | array | sin float64 | 1 thread | 1.18 | numpy |
| 83 | linalg | cholesky batch 4x4 | 1 thread | 1.18 | numpy |
| 84 | array | acos float64 | 1 thread | 1.18 | numpy |
| 85 | fft | ifft complex128 | 10 threads | 1.18 | scipy |
| 86 | strings | concat arrays | 1 thread | 1.19 | pyarrow |
| 87 | linalg | pinv | 1 thread | 1.19 | numpy |
| 88 | linalg | schur | 1 thread | 1.19 | scipy |
| 89 | array | += float64 | 1 thread | 1.19 | numpy |
| 90 | array | asin float64 | 1 thread | 1.19 | numpy |
| 91 | array | / float64 | 1 thread | 1.19 | numpy |
| 92 | linalg | schur | 10 threads | 1.19 | scipy |
| 93 | array | exp float64 | 1 thread | 1.20 | numpy |
| 94 | array | arange | 10 threads | 1.20 | numpy |
