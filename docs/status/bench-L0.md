# L0 benchmark shortfalls

The cases of `bench/cases/` whose geometric-mean speed ratio (comparator time / pystat time
over the size sweep) is below 1.0, and those between 1.0 and 1.2 (no clear margin), for the
1-thread and 10-thread conditions. Each row is one case in one condition; the ratio is that of
its slowest comparison, and other comparators below 1.2 are listed after it. The last column
gives the ratio of the slowest comparison at each size. The baselines are in
`bench/baselines/`; `tools/bench_table.py` writes this file from them.

A size below 1.0 is a shortfall of its own (docs/process.md 5.4, rule 6): the last section lists
every size below 1.0 in a case whose geometric mean is at least 1.0.

Measured with `tools/bench.py --rounds 3 --promote` (minimum of three rounds per size), Apple M4
Pro, release build, after six optimization passes, the final review and the cases it added, with
no other heavy process running.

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

| # | Module | Case | Condition | Ratio | Comparator | Ratio per size |
|---:|---|---|---|---:|---|---|
| 1 | special | hyp2f1 | 1 thread | 0.72 | scipy | 10: 0.63, 1e3: 0.78, 1e5: 0.76 |
| 2 | special | erf scalar against math | 1 thread | 0.91 | math | 1: 0.91 |
| 3 | special | erf scalar against math | 10 threads | 0.93 | math | 1: 0.93 |
| 4 | array | astype float64 to int32 | 1 thread | 0.94 | numpy | 10: 0.45, 1e4: 1.26, 1e7: 1.46 |
| 5 | array | scalar exp | 10 threads | 0.94 | math | 1: 0.94 |
| 6 | array | scalar exp | 1 thread | 0.97 | math | 1: 0.97 |
| 7 | array | to_numpy | 10 threads | 0.97 | numpy | 10: 0.97, 1e7: 0.97 |
| 8 | array | scalar sin | 1 thread | 0.97 | math | 1: 0.97 |
| 9 | array | scalar sin | 10 threads | 0.97 | math | 1: 0.97 |
| 10 | array | scalar sqrt | 10 threads | 0.99 | math | 1: 0.99 |

## Between 1.0 and 1.2 (38 rows)

| # | Module | Case | Condition | Ratio | Comparator | Ratio per size |
|---:|---|---|---|---:|---|---|
| 1 | array | to_numpy | 1 thread | 1.00 | numpy | 10: 1.01, 1e7: 0.99 |
| 2 | array | scalar exp complex | 10 threads | 1.03 | cmath | 1: 1.03 |
| 3 | special | log_beta | 1 thread | 1.03 | scipy | 10: 0.97, 1e3: 0.94, 1e5: 1.20 |
| 4 | linalg | eig general | 10 threads | 1.03 | numpy, scipy 1.06 | 8: 1.19, 64: 0.97, 256: 0.99, 512: 1.00 |
| 5 | special | erfc_inv | 1 thread | 1.04 | scipy | 10: 1.27, 1e3: 0.99, 1e5: 0.97, 1e6: 0.94 |
| 6 | array | scalar exp complex | 1 thread | 1.04 | cmath | 1: 1.04 |
| 7 | linalg | eig general | 1 thread | 1.04 | numpy, scipy 1.08 | 8: 1.18, 64: 1.00, 256: 0.99, 512: 1.00 |
| 8 | array | scalar atan2 | 1 thread | 1.04 | math | 1: 1.04 |
| 9 | array | scalar sqrt | 1 thread | 1.05 | math | 1: 1.05 |
| 10 | special | erfc | 1 thread | 1.05 | scipy | 10: 1.35, 1e3: 0.95, 1e5: 1.03, 1e6: 0.92 |
| 11 | array | scalar atan2 | 10 threads | 1.06 | math | 1: 1.06 |
| 12 | array | astype float64 to int64 | 1 thread | 1.07 | numpy | 10: 0.48, 1e4: 1.50, 1e7: 1.71 |
| 13 | array | asarray from DLPack | 10 threads | 1.07 | numpy | 10: 1.10, 1e7: 1.04 |
| 14 | sparse | factorize ldlt | 10 threads | 1.09 | scipy | 10: 1.03, 30: 0.95, 100: 1.13, 200: 1.27 |
| 15 | sparse | factorize ldlt | 1 thread | 1.09 | scipy | 10: 1.03, 30: 0.99, 100: 1.12, 200: 1.25 |
| 16 | special | bessel_j 0 | 1 thread | 1.09 | scipy | 10: 1.06, 1e3: 0.93, 1e5: 1.32 |
| 17 | special | x_log1p_y | 1 thread | 1.09 | scipy | 10: 1.46, 1e3: 1.03, 1e5: 0.98, 1e6: 0.97 |
| 18 | array | asarray from DLPack | 1 thread | 1.09 | numpy | 10: 1.11, 1e7: 1.08 |
| 19 | special | x_log_y | 1 thread | 1.10 | scipy | 10: 1.50, 1e3: 1.01, 1e5: 0.98, 1e6: 0.97 |
| 20 | special | log_gamma | 1 thread | 1.10 | scipy | 10: 1.31, 1e3: 0.89, 1e5: 1.13, 1e6: 1.13 |
| 21 | special | zeta hurwitz | 1 thread | 1.11 | scipy | 10: 0.92, 1e3: 1.47, 1e5: 1.01 |
| 22 | linalg | svd values | 1 thread | 1.13 | numpy, scipy 1.16 | 8: 1.61, 64: 0.99, 256: 1.00, 1024: 1.02 |
| 23 | linalg | eig hermitian | 1 thread | 1.13 | numpy | 8: 1.52, 64: 1.00, 256: 1.04, 1024: 1.05 |
| 24 | linalg | eig hermitian | 10 threads | 1.14 | numpy | 8: 1.52, 64: 1.01, 256: 1.04, 1024: 1.05 |
| 25 | linalg | svd values | 10 threads | 1.14 | numpy, scipy 1.17 | 8: 1.61, 64: 1.02, 256: 1.01, 1024: 1.03 |
| 26 | special | gamma_inc | 1 thread | 1.15 | scipy | 10: 1.25, 1e3: 0.99, 1e5: 1.22 |
| 27 | array | * complex64 | 1 thread | 1.15 | numpy | 10: 2.24, 1e4: 0.85, 1e7: 0.80 |
| 28 | linalg | eig hermitian values | 1 thread | 1.16 | numpy | 8: 1.82, 64: 1.00, 256: 1.00, 1024: 1.01 |
| 29 | sparse | sparse times sparse | 1 thread | 1.17 | scipy | 100: 1.76, 1e4: 0.92, 1e5: 0.99 |
| 30 | special | bessel_y | 1 thread | 1.17 | scipy | 10: 1.51, 1e3: 1.04, 1e5: 1.03 |
| 31 | linalg | eig hermitian values | 10 threads | 1.18 | numpy | 8: 1.86, 64: 1.01, 256: 1.01, 1024: 1.01 |
| 32 | array | atan2 float64 | 1 thread | 1.18 | numpy | 10: 1.68, 1e4: 1.01, 1e7: 0.96 |
| 33 | linalg | eig_tridiagonal | 1 thread | 1.19 | scipy | 10: 1.91, 100: 0.98, 1e3: 0.88 |
| 34 | special | log_add_exp | 1 thread | 1.19 | numpy | 10: 1.37, 1e3: 0.77, 1e5: 1.36, 1e6: 1.39 |
| 35 | special | erf float32 | 1 thread | 1.19 | scipy | 10: 1.30, 1e3: 0.89, 1e5: 1.36, 1e6: 1.27 |
| 36 | special | erf | 1 thread | 1.20 | scipy | 10: 1.30, 1e3: 0.95, 1e5: 1.31, 1e6: 1.27 |
| 37 | linalg | qr | 1 thread | 1.20 | scipy | 8: 1.63, 64: 1.00, 256: 1.13, 1024: 1.12 |
| 38 | linalg | eig_tridiagonal | 10 threads | 1.20 | scipy | 10: 1.93, 100: 1.00, 1e3: 0.90 |

## Sizes below 1.0 in cases that pass on the geometric mean (223 rows)

| # | Module | Case | Condition | Size | Ratio | Comparator |
|---:|---|---|---|---:|---:|---|
| 1 | array | sum float32 axis 0 | 1 thread | 1e7 | 0.31 | numpy |
| 2 | array | quantile float64 axis 1 | 1 thread | 1e4 | 0.32 | numpy |
| 3 | array | quantile float64 axis 1 | 10 threads | 1e4 | 0.33 | numpy |
| 4 | strings | hash | 10 threads | 1e4 | 0.34 | polars |
| 5 | array | histogram 100 bins range | 1 thread | 1e7 | 0.35 | numpy |
| 6 | array | histogram 100 bins | 1 thread | 1e7 | 0.35 | numpy |
| 7 | array | histogram 100 bins range | 10 threads | 1e7 | 0.35 | numpy |
| 8 | array | histogram 100 bins | 10 threads | 1e7 | 0.35 | numpy |
| 9 | strings | hash | 1 thread | 1e4 | 0.35 | polars |
| 10 | strings | hash | 1 thread | 1e6 | 0.37 | polars |
| 11 | strings | length bytes | 1 thread | 1e6 | 0.37 | pyarrow |
| 12 | array | mean float64 axis 0 | 1 thread | 1e7 | 0.42 | numpy |
| 13 | array | sum float64 axis 0 | 1 thread | 1e7 | 0.42 | numpy |
| 14 | array | astype float64 to int32 | 10 threads | 10 | 0.45 | numpy |
| 15 | array | astype float64 to int64 | 10 threads | 10 | 0.45 | numpy |
| 16 | array | astype float64 to int64 | 1 thread | 10 | 0.48 | numpy |
| 17 | array | histogram 100 bins range | 10 threads | 1e4 | 0.49 | numpy |
| 18 | array | / complex128 | 10 threads | 1e4 | 0.50 | numpy |
| 19 | array | histogram 100 bins range | 1 thread | 1e4 | 0.50 | numpy |
| 20 | array | histogram 100 bins | 1 thread | 1e4 | 0.50 | numpy |
| 21 | array | histogram 100 bins | 10 threads | 1e4 | 0.51 | numpy |
| 22 | random | sobol | 1 thread | 1048576 | 0.55 | scipy |
| 23 | array | tanh float32 | 10 threads | 1e4 | 0.56 | numpy |
| 24 | linalg | matrix_power 5 | 1 thread | 64 | 0.61 | numpy |
| 25 | sparse | sum axis 0 | 1 thread | 1e6 | 0.62 | scipy |
| 26 | array | var float64 axis 0 | 1 thread | 1e7 | 0.63 | numpy |
| 27 | special | hyp2f1 | 10 threads | 10 | 0.64 | scipy |
| 28 | sparse | to_dense | 1 thread | 1e3 | 0.65 | scipy |
| 29 | array | max float64 axis 0 | 1 thread | 1e7 | 0.66 | numpy |
| 30 | linalg | solve_banded tridiagonal positive_definite | 1 thread | 1e6 | 0.66 | scipy |
| 31 | array | median float64 | 10 threads | 1e4 | 0.67 | numpy |
| 32 | linalg | solve_banded tridiagonal positive_definite | 10 threads | 1e6 | 0.67 | scipy |
| 33 | array | median float64 | 1 thread | 1e4 | 0.67 | numpy |
| 34 | array | histogram fd | 1 thread | 1e4 | 0.67 | numpy |
| 35 | linalg | solve_banded tridiagonal positive_definite | 10 threads | 1e5 | 0.67 | scipy |
| 36 | linalg | solve_banded tridiagonal positive_definite | 1 thread | 1e5 | 0.68 | scipy |
| 37 | linalg | matrix_power 5 | 10 threads | 64 | 0.68 | numpy |
| 38 | array | histogram fd | 10 threads | 1e4 | 0.68 | numpy |
| 39 | random | sobol | 1 thread | 65536 | 0.68 | scipy |
| 40 | sparse | max | 10 threads | 1e4 | 0.70 | scipy |
| 41 | sparse | select columns | 1 thread | 1e4 | 0.70 | scipy |
| 42 | array | lexical_argsort two keys | 1 thread | 10 | 0.71 | numpy |
| 43 | fft | fft_shift 2-D | 1 thread | 2048 | 0.72 | scipy |
| 44 | fft | fft_shift 2-D | 1 thread | 2048 | 0.72 | numpy |
| 45 | array | lexical_argsort two keys | 10 threads | 10 | 0.73 | numpy |
| 46 | sparse | sum axis 0 | 1 thread | 1e5 | 0.74 | scipy |
| 47 | array | histogram fd | 1 thread | 1e7 | 0.75 | numpy |
| 48 | sparse | to_dense | 1 thread | 3000 | 0.75 | scipy |
| 49 | sparse | to_dense | 10 threads | 300 | 0.75 | scipy |
| 50 | array | * complex128 | 10 threads | 1e4 | 0.75 | numpy |
| 51 | sparse | sum axis 0 | 1 thread | 1e4 | 0.76 | scipy |
| 52 | special | log_add_exp | 1 thread | 1e3 | 0.77 | numpy |
| 53 | array | sin float32 | 10 threads | 1e4 | 0.77 | numpy |
| 54 | strings | length out | 1 thread | 1e6 | 0.78 | polars |
| 55 | special | gcd | 10 threads | 1e3 | 0.78 | numpy |
| 56 | strings | length | 1 thread | 1e6 | 0.78 | polars |
| 57 | array | histogram fd | 10 threads | 1e7 | 0.78 | numpy |
| 58 | array | max int64 | 1 thread | 1e7 | 0.79 | numpy |
| 59 | linalg | solve_banded tridiagonal | 1 thread | 1e6 | 0.79 | scipy |
| 60 | sparse | select columns | 10 threads | 1e4 | 0.79 | scipy |
| 61 | special | log_add_exp | 10 threads | 1e3 | 0.79 | numpy |
| 62 | array | cos float32 | 10 threads | 1e4 | 0.80 | numpy |
| 63 | sparse | select columns | 1 thread | 1e5 | 0.80 | scipy |
| 64 | array | * complex64 | 1 thread | 1e7 | 0.80 | numpy |
| 65 | sparse | sum axis 0 | 10 threads | 1e4 | 0.80 | scipy |
| 66 | special | gcd | 1 thread | 1e3 | 0.81 | numpy |
| 67 | array | exp float32 | 10 threads | 1e4 | 0.82 | numpy |
| 68 | fft | dct type 2 axis 0 | 1 thread | 1024 | 0.82 | scipy |
| 69 | strings | string to float64 | 1 thread | 1e6 | 0.84 | polars |
| 70 | array | einsum ij->j | 10 threads | 256 | 0.84 | numpy |
| 71 | array | minimum float64 | 1 thread | 1e4 | 0.84 | numpy |
| 72 | strings | find | 1 thread | 1e6 | 0.85 | polars |
| 73 | linalg | solve_banded tridiagonal | 10 threads | 1e6 | 0.85 | scipy |
| 74 | strings | string to float64 | 1 thread | 1e4 | 0.85 | polars |
| 75 | fft | dct type 2 axis 0 | 10 threads | 8192 | 0.85 | scipy |
| 76 | array | * complex64 | 1 thread | 1e4 | 0.85 | numpy |
| 77 | sparse | sum axis 0 | 10 threads | 1e6 | 0.85 | scipy |
| 78 | array | log float32 | 10 threads | 1e4 | 0.85 | numpy |
| 79 | linalg | solve_banded tridiagonal | 1 thread | 1e5 | 0.86 | scipy |
| 80 | sparse | one_norm_estimate | 1 thread | 300 | 0.87 | scipy |
| 81 | sparse | select columns | 1 thread | 1e6 | 0.87 | scipy |
| 82 | array | sin complex64 | 1 thread | 1e7 | 0.87 | numpy |
| 83 | array | quantile float64 three | 1 thread | 1e4 | 0.87 | numpy |
| 84 | sparse | iterative_solve bicgstab | 1 thread | 1e5 | 0.88 | scipy |
| 85 | strings | length bytes | 1 thread | 1e6 | 0.88 | polars |
| 86 | array | * complex64 | 10 threads | 1e4 | 0.88 | numpy |
| 87 | fft | fft complex128 2-D | 1 thread | 2048 | 0.88 | scipy |
| 88 | strings | length bytes | 10 threads | 1e4 | 0.88 | pyarrow |
| 89 | linalg | eig_tridiagonal | 1 thread | 1e3 | 0.88 | scipy |
| 90 | fft | dst type 4 | 10 threads | 65536 | 0.89 | scipy |
| 91 | special | log_gamma | 1 thread | 1e3 | 0.89 | scipy |
| 92 | array | / complex128 | 1 thread | 1e4 | 0.89 | numpy |
| 93 | sparse | solve general | 1 thread | 10 | 0.89 | scipy |
| 94 | sparse | factorize lu | 1 thread | 10 | 0.89 | scipy |
| 95 | linalg | cholesky | 1 thread | 256 | 0.89 | scipy |
| 96 | sparse | factorize lu | 10 threads | 10 | 0.89 | scipy |
| 97 | sparse | solve general | 10 threads | 10 | 0.89 | scipy |
| 98 | array | quantile float64 three | 10 threads | 1e4 | 0.89 | numpy |
| 99 | linalg | cholesky | 10 threads | 256 | 0.89 | scipy |
| 100 | random | permutation | 1 thread | 1e6 | 0.89 | numpy_sfc64 |
| 101 | special | erf float32 | 1 thread | 1e3 | 0.89 | scipy |
| 102 | array | astype float64 to float32 | 1 thread | 1e7 | 0.89 | numpy |
| 103 | fft | dst type 1 | 1 thread | 65537 | 0.90 | scipy |
| 104 | linalg | cholesky | 1 thread | 1024 | 0.90 | scipy |
| 105 | linalg | eig_tridiagonal | 10 threads | 1e3 | 0.90 | scipy |
| 106 | special | log_gamma | 10 threads | 1e3 | 0.90 | scipy |
| 107 | linalg | cholesky | 10 threads | 1024 | 0.90 | scipy |
| 108 | sparse | iterative_solve gmres | 1 thread | 1e5 | 0.90 | scipy |
| 109 | array | clip float64 | 1 thread | 1e7 | 0.90 | numpy |
| 110 | special | erf float32 | 10 threads | 1e3 | 0.91 | scipy |
| 111 | array | matmul float32 | 10 threads | 256 | 0.91 | numpy |
| 112 | linalg | solve_banded tridiagonal | 10 threads | 1e5 | 0.91 | scipy |
| 113 | array | matmul float32 | 1 thread | 256 | 0.91 | numpy |
| 114 | linalg | lu | 10 threads | 64 | 0.91 | scipy |
| 115 | special | erfc | 1 thread | 1e6 | 0.92 | scipy |
| 116 | special | si | 10 threads | 1e3 | 0.92 | scipy |
| 117 | linalg | matrix_power 5 | 10 threads | 256 | 0.92 | numpy |
| 118 | linalg | matrix_power 5 | 1 thread | 256 | 0.92 | numpy |
| 119 | sparse | iterative_solve cg | 1 thread | 300 | 0.92 | scipy |
| 120 | special | zeta hurwitz | 10 threads | 10 | 0.92 | scipy |
| 121 | special | zeta hurwitz | 1 thread | 10 | 0.92 | scipy |
| 122 | sparse | sparse times sparse | 1 thread | 1e4 | 0.92 | scipy |
| 123 | strings | slice | 1 thread | 1e6 | 0.92 | polars |
| 124 | linalg | matrix_power 5 | 10 threads | 1024 | 0.92 | numpy |
| 125 | special | bessel_j 0 | 1 thread | 1e3 | 0.93 | scipy |
| 126 | array | matmul float64 | 10 threads | 256 | 0.93 | numpy |
| 127 | array | * float64 | 1 thread | 1e4 | 0.93 | numpy |
| 128 | fft | rfft float64 2-D | 10 threads | 2048 | 0.93 | scipy |
| 129 | array | matmul float64 | 1 thread | 256 | 0.93 | numpy |
| 130 | array | matmul complex128 | 10 threads | 256 | 0.93 | numpy |
| 131 | special | si | 1 thread | 1e3 | 0.93 | scipy |
| 132 | special | log_beta | 10 threads | 1e3 | 0.93 | scipy |
| 133 | strings | length bytes | 1 thread | 1e4 | 0.93 | pyarrow |
| 134 | sparse | asformat csc | 10 threads | 1e4 | 0.94 | scipy |
| 135 | special | bessel_j 0 | 10 threads | 1e3 | 0.94 | scipy |
| 136 | array | mask select | 1 thread | 10 | 0.94 | numpy |
| 137 | array | + int64 | 1 thread | 1e4 | 0.94 | numpy |
| 138 | fft | fft complex128 2-D | 10 threads | 2048 | 0.94 | scipy |
| 139 | special | erfc_inv | 1 thread | 1e6 | 0.94 | scipy |
| 140 | special | log_beta | 1 thread | 1e3 | 0.94 | scipy |
| 141 | array | cbrt float64 | 10 threads | 1e4 | 0.94 | numpy |
| 142 | array | astype int64 to int32 | 1 thread | 1e7 | 0.94 | numpy |
| 143 | fft | fft complex128 3-D | 1 thread | 256 | 0.95 | scipy |
| 144 | special | erf | 1 thread | 1e3 | 0.95 | scipy |
| 145 | sparse | factorize ldlt | 10 threads | 30 | 0.95 | scipy |
| 146 | sparse | select rows | 1 thread | 1e6 | 0.95 | scipy |
| 147 | special | erfc | 1 thread | 1e3 | 0.95 | scipy |
| 148 | special | erf | 10 threads | 1e3 | 0.95 | scipy |
| 149 | array | quantile float64 | 10 threads | 1e4 | 0.95 | numpy |
| 150 | array | atan2 float64 | 1 thread | 1e7 | 0.96 | numpy |
| 151 | sparse | asformat csc | 1 thread | 1e4 | 0.96 | scipy |
| 152 | array | * complex128 | 1 thread | 1e7 | 0.96 | numpy |
| 153 | array | quantile float64 | 1 thread | 1e4 | 0.96 | numpy |
| 154 | array | mask select | 10 threads | 10 | 0.96 | numpy |
| 155 | array | asin float64 | 1 thread | 1e7 | 0.96 | numpy |
| 156 | random | permutation | 1 thread | 1e6 | 0.96 | numpy_pcg64 |
| 157 | array | angle complex128 | 1 thread | 1e4 | 0.96 | numpy |
| 158 | array | tan float64 | 1 thread | 1e4 | 0.96 | numpy |
| 159 | fft | fft complex128 2-D odd | 10 threads | 1500 | 0.96 | scipy |
| 160 | array | acos float64 | 1 thread | 1e7 | 0.97 | numpy |
| 161 | strings | string to float64 | 1 thread | 1e6 | 0.97 | pyarrow |
| 162 | special | log_beta | 10 threads | 10 | 0.97 | scipy |
| 163 | special | erfc_inv | 1 thread | 1e5 | 0.97 | scipy |
| 164 | linalg | eig general | 10 threads | 64 | 0.97 | scipy |
| 165 | array | log2 float64 | 10 threads | 1e4 | 0.97 | numpy |
| 166 | linalg | eig general | 10 threads | 64 | 0.97 | numpy |
| 167 | fft | rfft float64 2-D | 1 thread | 2048 | 0.97 | scipy |
| 168 | special | x_log1p_y | 1 thread | 1e6 | 0.97 | scipy |
| 169 | special | x_log_y | 1 thread | 1e6 | 0.97 | scipy |
| 170 | sparse | matrix_norm fro | 1 thread | 1e5 | 0.97 | scipy |
| 171 | special | log_beta | 1 thread | 10 | 0.97 | scipy |
| 172 | sparse | asformat csc | 1 thread | 1e5 | 0.97 | scipy |
| 173 | array | angle complex128 | 1 thread | 1e7 | 0.97 | numpy |
| 174 | array | atan float32 | 1 thread | 1e7 | 0.97 | numpy |
| 175 | sparse | matrix_norm fro | 10 threads | 1e5 | 0.98 | scipy |
| 176 | array | atan float64 | 1 thread | 1e7 | 0.98 | numpy |
| 177 | linalg | matrix_power 5 | 1 thread | 1024 | 0.98 | numpy |
| 178 | special | x_log1p_y | 1 thread | 1e5 | 0.98 | scipy |
| 179 | linalg | lu | 1 thread | 64 | 0.98 | scipy |
| 180 | special | erfc | 10 threads | 1e3 | 0.98 | scipy |
| 181 | array | sinh float64 | 1 thread | 1e7 | 0.98 | numpy |
| 182 | special | x_log_y | 1 thread | 1e5 | 0.98 | scipy |
| 183 | random | permutation of columns independent | 1 thread | 1e6 | 0.98 | numpy_sfc64 |
| 184 | sparse | matrix vector | 1 thread | 1e6 | 0.98 | scipy |
| 185 | array | matmul complex128 | 10 threads | 1024 | 0.98 | numpy |
| 186 | strings | isin vocabulary | 1 thread | 1e6 | 0.98 | polars |
| 187 | array | log float64 | 10 threads | 1e4 | 0.98 | numpy |
| 188 | strings | string to float64 | 1 thread | 1e4 | 0.98 | pyarrow |
| 189 | array | max int64 | 10 threads | 1e4 | 0.98 | numpy |
| 190 | linalg | sqrtm | 10 threads | 64 | 0.98 | scipy |
| 191 | array | astype int64 to int32 | 1 thread | 1e4 | 0.98 | numpy |
| 192 | linalg | eig_tridiagonal | 1 thread | 100 | 0.98 | scipy |
| 193 | linalg | sqrtm | 1 thread | 64 | 0.98 | scipy |
| 194 | array | arange | 10 threads | 1e7 | 0.98 | numpy |
| 195 | sparse | sparse times sparse | 1 thread | 1e5 | 0.99 | scipy |
| 196 | array | cbrt float64 | 1 thread | 1e7 | 0.99 | numpy |
| 197 | array | to_numpy | 1 thread | 1e7 | 0.99 | numpy |
| 198 | fft | dct type 2 axis 0 | 10 threads | 1024 | 0.99 | scipy |
| 199 | sparse | solve complex conjugate transpose | 1 thread | 10 | 0.99 | scipy |
| 200 | linalg | eig general | 10 threads | 256 | 0.99 | numpy |
| 201 | array | maximum float64 | 1 thread | 1e7 | 0.99 | numpy |
| 202 | special | gamma_inc | 1 thread | 1e3 | 0.99 | scipy |
| 203 | sparse | factorize ldlt | 1 thread | 30 | 0.99 | scipy |
| 204 | linalg | eig general | 1 thread | 64 | 0.99 | scipy |
| 205 | linalg | eig general | 10 threads | 256 | 0.99 | scipy |
| 206 | strings | normalize NFKD | 1 thread | 1e6 | 0.99 | pyarrow |
| 207 | array | log2 float64 | 1 thread | 1e4 | 0.99 | numpy |
| 208 | linalg | eig general | 1 thread | 256 | 0.99 | numpy |
| 209 | array | matmul matrix vector | 1 thread | 1e7 | 0.99 | numpy |
| 210 | special | erfc_inv | 1 thread | 1e3 | 0.99 | scipy |
| 211 | special | lcm | 10 threads | 1e3 | 0.99 | numpy |
| 212 | special | erfc_inv | 10 threads | 1e3 | 0.99 | scipy |
| 213 | linalg | qr | 10 threads | 64 | 0.99 | scipy |
| 214 | array | + int64 | 1 thread | 1e7 | 0.99 | numpy |
| 215 | linalg | svd values | 1 thread | 64 | 0.99 | numpy |
| 216 | array | arange | 1 thread | 1e7 | 0.99 | numpy |
| 217 | array | minimum float64 | 1 thread | 1e7 | 0.99 | numpy |
| 218 | fft | fft complex128 composite | 1 thread | 1e6 | 0.99 | numpy |
| 219 | special | lcm | 1 thread | 1e3 | 0.99 | numpy |
| 220 | special | erfc scaled | 1 thread | 1e3 | 0.99 | scipy |
| 221 | linalg | eig_tridiagonal values | 10 threads | 4000 | 0.99 | scipy |
| 222 | array | * int32 | 1 thread | 1e7 | 0.99 | numpy |
| 223 | linalg | eig_tridiagonal values | 1 thread | 4000 | 0.99 | scipy |
