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
Pro, release build, after seven optimization passes, the final review and the cases it added, with
no other heavy process running.

Where pystat and the comparator share a floor, parity (0.9) is the target (docs/process.md 5.4):
scalar calls against `math`, `to_numpy`, and `astype` with the CastWarning the conventions require.

Accepted by the owner: `hyp2f1` at 1 thread. Its series needs extended-precision terms to keep
the 4-ULP tolerance with a rigorous error bound; a plain float64 series, as scipy uses, would
exceed the 8-ULP limit of docs/process.md 5.2 inside the guaranteed domain. Scrambled `sobol` at
large point counts, 1 thread: each point is scrambled by a nested Owen-type hash, while scipy
applies one linear matrix scramble and digital shift per sequence, a weaker randomization.
`astype` from float64 to integers at 10 to 10^3 elements: every call in these cases emits a
CastWarning, and CPython's warning machinery alone costs more than the comparator's whole call.

## Summary

| Module | Cases | Below 1.0 in a condition | 1.0 to 1.2 at worst | Cases overhauled | After review 2 | After pass 6 | After pass 5 | After passes 2 to 4 | After pass 1 | Before |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| array | 291 | 11 | 41 | 41 / 55 | 5 / 5 | 4 / 7 | 4 / 7 | 5 / 24 | 23 / 44 | 64 / 43 |
| fft | 53 | 1 | 1 | 14 / 3 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 2 | 5 / 3 |
| linalg | 112 | 4 | 25 | 9 / 58 | 0 / 8 | 0 / 8 | 0 / 8 | 0 / 8 | 2 / 12 | 3 / 10 |
| random | 19 | 0 | 0 | 2 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 4 / 4 |
| sparse | 86 | 1 | 7 | 6 / 10 | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 2 | 2 / 4 | 10 / 4 |
| special | 88 | 3 | 17 | 29 / 22 | 2 / 12 | 2 / 12 | 7 / 10 | 15 / 9 | 36 / 7 | 41 / 3 |
| strings | 53 | 0 | 2 | 3 / 5 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 2 | 21 / 3 |

## Below 1.0 (25 rows), slowest first

| # | Module | Case | Condition | Ratio | Comparator | Ratio per size |
|---:|---|---|---|---:|---|---|
| 1 | special | hyp2f1 | 1 thread | 0.66 | scipy | 10: 0.60, 1e3: 0.71, 1e4: 0.70, 1e5: 0.66, 1e6: 0.65 |
| 2 | array | mask select 1% | 1 thread | 0.70 | numpy | 10: 0.49, 1e3: 0.69, 1e4: 0.66, 1e5: 0.70, 1e6: 0.85, 1e7: 0.91 |
| 3 | special | logistic float32 | 1 thread | 0.73 | scipy | 10: 1.49, 1e3: 0.66, 1e4: 0.63, 1e5: 0.63, 1e6: 0.62, 1e7: 0.63 |
| 4 | array | astype float64 to int32 | 1 thread | 0.73 | numpy | 10: 0.46, 1e3: 0.60, 1e4: 0.84, 1e5: 0.86, 1e6: 0.87, 1e7: 0.87 |
| 5 | array | astype float64 to uint8 | 1 thread | 0.73 | numpy | 10: 0.45, 1e3: 0.60, 1e4: 0.84, 1e5: 0.88, 1e6: 0.88, 1e7: 0.89 |
| 6 | array | astype float64 to int64 | 1 thread | 0.78 | numpy | 10: 0.45, 1e3: 0.63, 1e4: 0.93, 1e5: 0.95, 1e6: 0.96, 1e7: 0.96 |
| 7 | special | erf scalar against math | 1 thread | 0.83 | math | 1: 0.83 |
| 8 | fft | rfft float64 rows of 64 | 1 thread | 0.86 | scipy, numpy 1.01 | 16: 2.00, 1024: 0.66, 16384: 0.64, 131072: 0.64 |
| 9 | special | erf scalar against math | 10 threads | 0.87 | math | 1: 0.87 |
| 10 | array | median float64 | 10 threads | 0.89 | polars | 10: 0.45, 1e3: 0.98, 1e4: 0.96, 1e5: 0.99, 1e6: 1.17, 1e7: 0.98 |
| 11 | sparse | factor_solve ldlt | 1 thread | 0.94 | scipy | 10: 1.46, 30: 0.95, 100: 0.72, 200: 0.77, 400: 0.95 |
| 12 | array | matmul float64 transposed | 1 thread | 0.94 | numpy | 8: 2.55, 64: 0.53, 256: 0.62, 1024: 1.10, 2048: 0.85, 4096: 0.88 |
| 13 | array | matmul float64 transposed | 10 threads | 0.95 | numpy | 8: 2.71, 64: 0.54, 256: 0.62, 1024: 0.87, 2048: 0.96, 4096: 0.96 |
| 14 | array | scalar exp | 1 thread | 0.95 | math | 1: 0.95 |
| 15 | sparse | factor_solve ldlt | 10 threads | 0.95 | scipy | 10: 1.51, 30: 0.95, 100: 0.73, 200: 0.77, 400: 0.97 |
| 16 | array | scalar exp | 10 threads | 0.95 | math | 1: 0.95 |
| 17 | array | to_numpy | 10 threads | 0.97 | numpy | 10: 0.97, 1e3: 0.97, 1e4: 0.98, 1e5: 0.97, 1e6: 0.97, 1e7: 0.98 |
| 18 | array | unravel_index 2-D | 1 thread | 0.98 | numpy | 10: 1.09, 1e3: 0.99, 1e4: 0.90, 1e5: 0.92, 1e6: 0.98, 1e7: 0.98 |
| 19 | array | scalar sin | 1 thread | 0.98 | math | 1: 0.98 |
| 20 | linalg | eig hermitian batch 64x64 | 1 thread | 0.98 | numpy | 10: 0.98, 100: 0.98, 1e3: 0.98 |
| 21 | array | scalar sin | 10 threads | 0.99 | math | 1: 0.99 |
| 22 | linalg | svd batch 64x64 | 1 thread | 0.99 | numpy | 10: 1.00, 100: 0.98, 1e3: 1.00 |
| 23 | linalg | cholesky pivoting | 1 thread | 0.99 | scipy | 8: 1.12, 64: 0.79, 256: 0.99, 1024: 1.01, 2048: 1.08 |
| 24 | linalg | eig hermitian batch 16x16 | 1 thread | 0.99 | numpy | 10: 1.01, 1e3: 0.98, 1e4: 0.98 |
| 25 | array | gather points 2-D | 1 thread | 0.99 | numpy | 10: 0.96, 1e3: 0.79, 1e4: 0.92, 1e5: 0.81, 1e6: 0.84, 1e7: 2.03 |

## Between 1.0 and 1.2 (126 rows)

| # | Module | Case | Condition | Ratio | Comparator | Ratio per size |
|---:|---|---|---|---:|---|---|
| 1 | linalg | svd batch 16x16 | 1 thread | 1.00 | numpy | 10: 1.01, 1e3: 1.00, 1e4: 0.99 |
| 2 | array | scalar sqrt | 10 threads | 1.01 | math | 1: 1.01 |
| 3 | array | partition float64 near the start | 1 thread | 1.02 | numpy | 10: 2.32, 1e3: 0.76, 1e4: 0.46, 1e5: 1.08, 1e6: 1.02, 1e7: 1.24 |
| 4 | special | log_gamma float32 | 1 thread | 1.02 | scipy | 10: 1.24, 1e3: 0.82, 1e4: 0.80, 1e5: 1.10, 1e6: 1.12, 1e7: 1.13 |
| 5 | linalg | eig general | 1 thread | 1.03 | numpy, scipy 1.04 | 8: 1.17, 64: 0.99, 256: 0.96, 1024: 0.99 |
| 6 | array | scalar exp complex | 1 thread | 1.03 | cmath | 1: 1.03 |
| 7 | linalg | svd complex128 | 1 thread | 1.03 | scipy, numpy 1.05 | 8: 1.15, 64: 0.99, 256: 1.00, 1024: 1.01, 2048: 1.01 |
| 8 | array | scalar sqrt | 1 thread | 1.03 | math | 1: 1.03 |
| 9 | linalg | eig general | 10 threads | 1.03 | numpy, scipy 1.04 | 8: 1.20, 64: 1.00, 256: 0.97, 1024: 0.99 |
| 10 | linalg | svd full | 1 thread | 1.04 | scipy, numpy 1.07 | 8: 1.11, 64: 1.00, 256: 1.03, 1024: 1.04, 2048: 1.00 |
| 11 | array | scalar exp complex | 10 threads | 1.04 | cmath | 1: 1.04 |
| 12 | array | to_numpy | 1 thread | 1.04 | numpy | 10: 1.02, 1e3: 1.04, 1e4: 1.04, 1e5: 1.04, 1e6: 1.05, 1e7: 1.04 |
| 13 | linalg | cholesky pivoting | 10 threads | 1.04 | scipy | 8: 1.10, 64: 0.80, 256: 0.99, 1024: 1.10, 2048: 1.26 |
| 14 | linalg | svd complex128 | 10 threads | 1.04 | scipy, numpy 1.05 | 8: 1.18, 64: 0.99, 256: 1.01, 1024: 1.02, 2048: 1.01 |
| 15 | array | partition float64 near the start | 10 threads | 1.04 | numpy | 10: 2.38, 1e3: 0.76, 1e4: 0.46, 1e5: 1.17, 1e6: 1.04, 1e7: 1.27 |
| 16 | array | scalar atan2 | 1 thread | 1.04 | math | 1: 1.04 |
| 17 | special | x_log_y | 1 thread | 1.05 | scipy | 10: 1.49, 1e3: 1.02, 1e4: 1.00, 1e5: 0.98, 1e6: 0.96, 1e7: 0.96 |
| 18 | linalg | svd full | 10 threads | 1.06 | scipy, numpy 1.08 | 8: 1.14, 64: 0.99, 256: 1.03, 1024: 1.05, 2048: 1.08 |
| 19 | linalg | det batch 64x64 | 1 thread | 1.06 | numpy | 10: 1.06, 100: 1.05, 1e3: 1.06 |
| 20 | sparse | factorize qr | 1 thread | 1.07 | spqr | 10: 0.93, 30: 1.09, 100: 1.14, 200: 1.12 |
| 21 | linalg | qr complex128 | 1 thread | 1.07 | scipy | 8: 1.29, 64: 1.00, 256: 1.00, 1024: 1.07, 2048: 1.01 |
| 22 | linalg | eig general values | 1 thread | 1.07 | numpy, scipy 1.11 | 8: 1.30, 64: 1.02, 256: 0.99, 1024: 1.00 |
| 23 | sparse | solve hermitian | 1 thread | 1.07 | cholmod | 10: 1.22, 30: 0.59, 100: 0.84, 200: 1.23, 400: 1.88 |
| 24 | special | x_log1p_y | 1 thread | 1.07 | scipy | 10: 1.46, 1e3: 1.04, 1e4: 1.00, 1e5: 1.00, 1e6: 0.99, 1e7: 0.99 |
| 25 | linalg | eig general values | 10 threads | 1.07 | numpy, scipy 1.12 | 8: 1.32, 64: 1.00, 256: 1.00, 1024: 1.00 |
| 26 | special | log_gamma | 1 thread | 1.08 | scipy | 10: 1.35, 1e3: 0.88, 1e4: 0.88, 1e5: 1.10, 1e6: 1.15, 1e7: 1.16 |
| 27 | array | atan2 float64 | 1 thread | 1.08 | numpy | 10: 1.67, 1e3: 1.05, 1e4: 1.02, 1e5: 0.95, 1e6: 0.97, 1e7: 0.97 |
| 28 | array | isfinite float64 | 1 thread | 1.08 | numpy | 10: 2.53, 1e3: 1.51, 1e4: 0.71, 1e5: 0.80, 1e6: 0.78, 1e7: 0.94 |
| 29 | array | scalar atan2 | 10 threads | 1.08 | math | 1: 1.08 |
| 30 | special | elliptic_e incomplete | 1 thread | 1.08 | scipy | 10: 0.98, 1e3: 0.85, 1e4: 1.13, 1e5: 1.19, 1e6: 1.20, 1e7: 1.21 |
| 31 | linalg | qr complex128 | 10 threads | 1.08 | scipy | 8: 1.30, 64: 0.99, 256: 1.04, 1024: 1.03, 2048: 1.08 |
| 32 | linalg | det batch 16x16 | 1 thread | 1.08 | numpy | 10: 1.15, 1e3: 1.08, 1e4: 1.03 |
| 33 | sparse | solve hermitian | 10 threads | 1.08 | cholmod | 10: 1.24, 30: 0.59, 100: 0.86, 200: 1.27, 400: 1.87 |
| 34 | linalg | least_squares svd | 1 thread | 1.09 | numpy | 8: 1.42, 64: 1.01, 256: 1.01, 1024: 1.02, 2048: 1.03 |
| 35 | array | bincount weights | 1 thread | 1.09 | numpy | 10: 1.62, 1e3: 1.02, 1e4: 0.94, 1e5: 1.00, 1e6: 1.08, 1e7: 1.00 |
| 36 | linalg | least_squares svd | 10 threads | 1.09 | numpy | 8: 1.42, 64: 1.02, 256: 1.00, 1024: 1.02, 2048: 1.04 |
| 37 | linalg | sqrtm | 1 thread | 1.09 | scipy | 8: 1.19, 64: 0.98, 256: 1.00, 1024: 1.22 |
| 38 | special | logit float32 | 1 thread | 1.10 | scipy | 10: 1.41, 1e3: 0.78, 1e4: 0.88, 1e5: 1.25, 1e6: 1.22, 1e7: 1.20 |
| 39 | special | erfc float32 | 1 thread | 1.10 | scipy | 10: 1.28, 1e3: 0.97, 1e4: 1.03, 1e5: 1.10, 1e6: 1.13, 1e7: 1.12 |
| 40 | special | zeta hurwitz | 1 thread | 1.10 | scipy | 10: 0.92, 1e3: 1.44, 1e4: 1.41, 1e5: 0.99, 1e6: 0.98, 1e7: 0.98 |
| 41 | array | exp float64 strided | 1 thread | 1.11 | numpy | 10: 1.72, 1e3: 1.03, 1e4: 1.01, 1e5: 1.00, 1e6: 1.01, 1e7: 1.01 |
| 42 | special | bessel_y | 1 thread | 1.11 | scipy | 10: 1.49, 1e3: 1.03, 1e4: 1.03, 1e5: 1.03, 1e6: 1.02 |
| 43 | array | nextafter float64 | 1 thread | 1.11 | numpy | 10: 1.93, 1e3: 1.21, 1e4: 0.82, 1e5: 1.01, 1e6: 0.99, 1e7: 0.99 |
| 44 | linalg | eig hermitian | 1 thread | 1.11 | numpy | 8: 1.53, 64: 1.00, 256: 1.04, 1024: 1.03, 2048: 1.03 |
| 45 | array | bincount weights | 10 threads | 1.11 | numpy | 10: 1.68, 1e3: 0.98, 1e4: 0.94, 1e5: 1.00, 1e6: 1.13, 1e7: 1.07 |
| 46 | array | cosh float64 | 1 thread | 1.11 | numpy | 10: 2.02, 1e3: 1.01, 1e4: 0.99, 1e5: 0.99, 1e6: 0.98, 1e7: 0.98 |
| 47 | sparse | solve positive_definite | 1 thread | 1.12 | cholmod | 10: 1.79, 30: 0.82, 100: 0.98, 200: 1.05, 400: 1.14 |
| 48 | linalg | svd values | 1 thread | 1.12 | numpy, scipy 1.14 | 8: 1.60, 64: 1.03, 256: 1.01, 1024: 1.02, 2048: 1.02 |
| 49 | linalg | eig hermitian | 10 threads | 1.12 | numpy | 8: 1.55, 64: 1.01, 256: 1.03, 1024: 1.03, 2048: 1.04 |
| 50 | array | concat 100 pieces | 10 threads | 1.12 | numpy | 10: 1.41, 1e3: 1.39, 1e4: 1.16, 1e5: 1.19, 1e6: 0.99, 1e7: 0.73 |
| 51 | sparse | factorize ldlt | 10 threads | 1.12 | cholmod | 10: 1.20, 30: 0.59, 100: 0.87, 200: 1.29, 400: 2.19 |
| 52 | array | gather int64 indices | 1 thread | 1.12 | numpy | 10: 1.53, 1e3: 1.05, 1e4: 1.11, 1e5: 0.98, 1e6: 1.00, 1e7: 1.12 |
| 53 | array | astype int64 to int32 | 1 thread | 1.12 | numpy | 10: 2.26, 1e3: 1.70, 1e4: 0.93, 1e5: 0.81, 1e6: 0.73, 1e7: 0.93 |
| 54 | array | acosh float64 | 1 thread | 1.12 | numpy | 10: 1.91, 1e3: 1.03, 1e4: 1.00, 1e5: 1.00, 1e6: 1.00, 1e7: 1.00 |
| 55 | array | log1p float64 | 1 thread | 1.12 | numpy | 10: 1.92, 1e3: 1.04, 1e4: 1.00, 1e5: 1.00, 1e6: 1.00, 1e7: 1.00 |
| 56 | array | sinh float64 | 1 thread | 1.12 | numpy | 10: 2.00, 1e3: 1.03, 1e4: 1.01, 1e5: 0.98, 1e6: 0.99, 1e7: 0.99 |
| 57 | array | isinf float64 | 1 thread | 1.12 | numpy | 10: 2.61, 1e3: 1.58, 1e4: 0.83, 1e5: 0.79, 1e6: 0.79, 1e7: 0.95 |
| 58 | special | erfc | 1 thread | 1.12 | scipy | 10: 1.32, 1e3: 0.98, 1e4: 1.05, 1e5: 1.12, 1e6: 1.15, 1e7: 1.15 |
| 59 | sparse | factorize ldlt | 1 thread | 1.12 | cholmod | 10: 1.27, 30: 0.60, 100: 0.86, 200: 1.27, 400: 2.18 |
| 60 | special | erfc_inv | 1 thread | 1.13 | scipy | 10: 1.30, 1e3: 1.11, 1e4: 1.10, 1e5: 1.09, 1e6: 1.10, 1e7: 1.08 |
| 61 | linalg | solve batch 64x64 | 1 thread | 1.13 | numpy | 10: 1.12, 100: 1.10, 1e3: 1.15 |
| 62 | array | atan float32 | 1 thread | 1.13 | numpy | 10: 2.02, 1e3: 1.07, 1e4: 1.01, 1e5: 0.98, 1e6: 0.97, 1e7: 0.98 |
| 63 | linalg | svd values | 10 threads | 1.13 | numpy, scipy 1.15 | 8: 1.62, 64: 1.03, 256: 1.01, 1024: 1.03, 2048: 1.05 |
| 64 | array | acos float64 | 1 thread | 1.13 | numpy | 10: 2.03, 1e3: 1.07, 1e4: 1.06, 1e5: 0.98, 1e6: 0.96, 1e7: 0.96 |
| 65 | array | * complex128 | 1 thread | 1.13 | numpy | 10: 2.28, 1e3: 0.99, 1e4: 1.01, 1e5: 0.97, 1e6: 0.97, 1e7: 0.97 |
| 66 | special | erfc out | 1 thread | 1.13 | scipy | 10: 1.34, 1e3: 0.99, 1e4: 1.07, 1e5: 1.12, 1e6: 1.14, 1e7: 1.15 |
| 67 | array | expm1 float64 | 1 thread | 1.13 | numpy | 10: 1.99, 1e3: 1.05, 1e4: 1.00, 1e5: 1.00, 1e6: 1.01, 1e7: 1.00 |
| 68 | special | log_beta | 1 thread | 1.13 | scipy | 10: 0.96, 1e3: 0.98, 1e4: 1.24, 1e5: 1.23, 1e6: 1.22, 1e7: 1.22 |
| 69 | array | log float64 | 1 thread | 1.13 | numpy | 10: 2.07, 1e3: 1.06, 1e4: 0.96, 1e5: 1.01, 1e6: 1.00, 1e7: 0.99 |
| 70 | array | mask select 1% | 10 threads | 1.13 | numpy | 10: 0.50, 1e3: 0.69, 1e4: 0.67, 1e5: 0.51, 1e6: 2.68, 1e7: 6.75 |
| 71 | linalg | eig hermitian values | 10 threads | 1.14 | numpy | 8: 1.83, 64: 1.01, 256: 1.01, 1024: 1.01, 2048: 1.02 |
| 72 | linalg | qz | 1 thread | 1.14 | scipy | 8: 1.59, 32: 1.04, 128: 1.00, 256: 1.01 |
| 73 | array | log2 float64 | 1 thread | 1.14 | numpy | 10: 2.08, 1e3: 1.06, 1e4: 1.01, 1e5: 1.00, 1e6: 1.00, 1e7: 0.98 |
| 74 | linalg | qz | 10 threads | 1.14 | scipy | 8: 1.60, 32: 1.04, 128: 1.00, 256: 1.01 |
| 75 | array | cbrt float64 | 1 thread | 1.14 | numpy | 10: 2.08, 1e3: 1.07, 1e4: 1.01, 1e5: 1.00, 1e6: 1.00, 1e7: 0.99 |
| 76 | linalg | qr complete | 1 thread | 1.14 | scipy | 8: 1.53, 64: 1.01, 256: 1.11, 1024: 1.10, 2048: 1.02 |
| 77 | linalg | eig hermitian values | 1 thread | 1.14 | numpy | 8: 1.84, 64: 1.01, 256: 1.02, 1024: 1.02, 2048: 1.01 |
| 78 | sparse | sparse times sparse | 1 thread | 1.14 | scipy | 100: 1.76, 1e4: 0.95, 1e5: 0.98, 1e6: 1.04 |
| 79 | array | atan float64 | 1 thread | 1.14 | numpy | 10: 1.95, 1e3: 1.08, 1e4: 1.05, 1e5: 1.06, 1e6: 0.99, 1e7: 0.98 |
| 80 | array | asarray from DLPack | 1 thread | 1.15 | numpy | 10: 1.13, 1e3: 1.18, 1e4: 1.14, 1e5: 1.14, 1e6: 1.15, 1e7: 1.15 |
| 81 | array | exp float64 out | 1 thread | 1.15 | numpy | 10: 1.88, 1e3: 1.06, 1e4: 1.08, 1e5: 1.05, 1e6: 1.03, 1e7: 1.01 |
| 82 | array | log float32 | 1 thread | 1.15 | numpy | 10: 2.16, 1e3: 1.07, 1e4: 1.01, 1e5: 1.00, 1e6: 1.00, 1e7: 1.00 |
| 83 | linalg | sqrtm | 10 threads | 1.15 | scipy | 8: 1.34, 64: 0.98, 256: 1.06, 1024: 1.28 |
| 84 | array | scatter int64 indices | 10 threads | 1.15 | numpy | 10: 2.01, 1e3: 1.49, 1e4: 1.21, 1e5: 0.63, 1e6: 1.01, 1e7: 1.02 |
| 85 | array | asin float64 | 1 thread | 1.15 | numpy | 10: 1.99, 1e3: 1.08, 1e4: 1.16, 1e5: 0.96, 1e6: 0.99, 1e7: 0.99 |
| 86 | linalg | qr complete | 10 threads | 1.15 | scipy | 8: 1.50, 64: 1.00, 256: 1.09, 1024: 1.14, 2048: 1.10 |
| 87 | special | si and ci | 1 thread | 1.15 | scipy | 10: 1.59, 1e3: 0.84, 1e4: 0.95, 1e5: 1.20, 1e6: 1.24, 1e7: 1.24 |
| 88 | sparse | factorize cholesky | 1 thread | 1.16 | cholmod | 10: 1.77, 30: 0.80, 100: 0.96, 200: 1.05, 400: 1.48 |
| 89 | linalg | solve_riccati discrete | 1 thread | 1.16 | scipy | 8: 1.70, 32: 1.04, 64: 1.01, 128: 1.01 |
| 90 | linalg | qr pivoting | 1 thread | 1.16 | scipy | 8: 1.57, 64: 1.01, 256: 1.12, 1024: 1.12, 2048: 1.06 |
| 91 | linalg | cond | 10 threads | 1.16 | numpy | 8: 2.11, 64: 1.03, 256: 1.02, 1024: 1.02, 2048: 0.95 |
| 92 | array | zeros then write | 10 threads | 1.16 | numpy | 10: 1.73, 1e3: 1.39, 1e4: 1.21, 1e5: 0.54, 1e6: 1.08, 1e7: 1.44 |
| 93 | array | sin float64 | 1 thread | 1.17 | numpy | 10: 2.02, 1e3: 1.09, 1e4: 1.05, 1e5: 1.05, 1e6: 1.01, 1e7: 1.03 |
| 94 | array | asarray from DLPack | 10 threads | 1.17 | numpy | 10: 1.17, 1e3: 1.17, 1e4: 1.18, 1e5: 1.18, 1e6: 1.14, 1e7: 1.15 |
| 95 | linalg | solve_lyapunov | 10 threads | 1.17 | scipy | 8: 1.69, 64: 1.02, 256: 1.01, 512: 1.07 |
| 96 | array | cos float64 | 1 thread | 1.17 | numpy | 10: 2.03, 1e3: 1.14, 1e4: 1.07, 1e5: 1.06, 1e6: 0.98, 1e7: 1.00 |
| 97 | array | median float64 | 1 thread | 1.17 | polars | 10: 0.47, 1e3: 1.01, 1e4: 0.97, 1e5: 1.35, 1e6: 1.95, 1e7: 2.14 |
| 98 | strings | length bytes | 1 thread | 1.17 | pyarrow | 10: 13.69, 1e3: 4.51, 1e4: 0.94, 1e5: 0.42, 1e6: 0.35, 1e7: 0.30 |
| 99 | linalg | eig hermitian generalized | 10 threads | 1.17 | scipy | 8: 2.12, 64: 1.02, 256: 0.98, 1024: 1.01, 2048: 1.02 |
| 100 | array | concat 100 pieces | 1 thread | 1.17 | numpy | 10: 1.40, 1e3: 1.37, 1e4: 1.14, 1e5: 1.13, 1e6: 1.04, 1e7: 1.00 |
| 101 | array | tanh complex128 | 1 thread | 1.17 | numpy | 10: 1.55, 1e3: 1.03, 1e4: 1.10, 1e5: 1.13, 1e6: 1.14, 1e7: 1.13 |
| 102 | strings | string to float64 | 1 thread | 1.17 | polars | 10: 3.09, 1e3: 0.98, 1e4: 0.94, 1e5: 0.95, 1e6: 0.98, 1e7: 0.97 |
| 103 | linalg | qr pivoting | 10 threads | 1.17 | scipy | 8: 1.57, 64: 1.02, 256: 1.12, 1024: 1.17, 2048: 1.06 |
| 104 | linalg | cond | 1 thread | 1.18 | numpy | 8: 2.11, 64: 1.03, 256: 1.02, 1024: 1.01, 2048: 1.02 |
| 105 | linalg | solve_riccati discrete | 10 threads | 1.18 | scipy | 8: 1.77, 32: 1.05, 64: 1.02, 128: 1.01 |
| 106 | linalg | eig hermitian generalized | 1 thread | 1.18 | scipy | 8: 2.15, 64: 1.03, 256: 1.01, 1024: 1.00, 2048: 1.02 |
| 107 | linalg | cholesky batch 16x16 | 1 thread | 1.18 | numpy | 10: 1.41, 1e3: 1.08, 1e4: 1.08 |
| 108 | array | exp float64 | 1 thread | 1.18 | numpy | 10: 2.12, 1e3: 1.09, 1e4: 1.03, 1e5: 1.09, 1e6: 1.02, 1e7: 1.01 |
| 109 | fft | ifft complex128 long | 10 threads | 1.18 | scipy | 65536: 1.48, 1048576: 1.10, 4194304: 1.01 |
| 110 | sparse | least_squares tall | 1 thread | 1.18 | spqr | 10: 0.89, 30: 1.29, 100: 1.32, 200: 1.29 |
| 111 | linalg | schur | 10 threads | 1.18 | scipy | 8: 1.87, 64: 1.01, 256: 0.95, 1024: 1.09 |
| 112 | linalg | schur | 1 thread | 1.18 | scipy | 8: 1.85, 64: 1.01, 256: 0.99, 1024: 1.06 |
| 113 | array | log10 float64 | 1 thread | 1.18 | numpy | 10: 1.99, 1e3: 1.12, 1e4: 1.06, 1e5: 1.06, 1e6: 1.05, 1e7: 1.06 |
| 114 | special | bessel_y 0 | 1 thread | 1.19 | scipy | 10: 0.98, 1e3: 1.01, 1e4: 1.13, 1e5: 1.44, 1e6: 1.47 |
| 115 | array | astype float64 to complex128 | 1 thread | 1.19 | numpy | 10: 2.26, 1e3: 1.44, 1e4: 1.06, 1e5: 0.83, 1e6: 0.99, 1e7: 0.98 |
| 116 | array | matmul complex128 | 10 threads | 1.19 | numpy | 8: 3.13, 64: 1.04, 256: 0.97, 1024: 0.92, 2048: 1.04, 4096: 0.93 |
| 117 | linalg | eig_tridiagonal | 10 threads | 1.19 | scipy | 10: 1.91, 100: 0.99, 1e3: 0.89 |
| 118 | linalg | solve_lyapunov | 1 thread | 1.19 | scipy | 8: 1.82, 64: 1.01, 256: 1.01, 512: 1.08 |
| 119 | linalg | eig_tridiagonal | 1 thread | 1.19 | scipy | 10: 1.95, 100: 0.99, 1e3: 0.87 |
| 120 | array | ravel_index 2-D | 1 thread | 1.19 | numpy | 10: 1.39, 1e3: 1.23, 1e4: 1.30, 1e5: 1.21, 1e6: 1.15, 1e7: 0.94 |
| 121 | special | gamma_inc | 1 thread | 1.20 | scipy | 10: 1.24, 1e3: 1.00, 1e4: 1.24, 1e5: 1.26, 1e6: 1.23, 1e7: 1.23 |
| 122 | linalg | solve_sylvester | 1 thread | 1.20 | scipy | 8: 1.64, 64: 1.02, 256: 1.07, 512: 1.16 |
| 123 | linalg | solve_sylvester | 10 threads | 1.20 | scipy | 8: 1.66, 64: 1.02, 256: 1.06, 512: 1.15 |
| 124 | special | bessel_y 1 | 1 thread | 1.20 | scipy | 10: 0.98, 1e3: 1.04, 1e4: 1.21, 1e5: 1.41, 1e6: 1.44 |
| 125 | array | minimum float64 | 1 thread | 1.20 | numpy | 10: 2.35, 1e3: 1.35, 1e4: 1.10, 1e5: 1.00, 1e6: 0.85, 1e7: 1.02 |
| 126 | array | * complex64 | 1 thread | 1.20 | numpy | 10: 2.31, 1e3: 1.40, 1e4: 1.02, 1e5: 0.99, 1e6: 0.97, 1e7: 0.96 |

## Sizes below 1.0 in cases that pass on the geometric mean (648 rows)

| # | Module | Case | Condition | Size | Ratio | Comparator |
|---:|---|---|---|---:|---:|---|
| 1 | strings | length bytes | 1 thread | 1e7 | 0.30 | pyarrow |
| 2 | array | any bool | 10 threads | 1e6 | 0.35 | numpy |
| 3 | array | quantile float64 axis 1 | 1 thread | 1e7 | 0.35 | polars |
| 4 | strings | length bytes | 1 thread | 1e6 | 0.35 | pyarrow |
| 5 | array | all bool | 10 threads | 1e6 | 0.39 | numpy |
| 6 | strings | length bytes | 1 thread | 1e5 | 0.42 | pyarrow |
| 7 | strings | length bytes | 10 threads | 1e5 | 0.43 | pyarrow |
| 8 | array | astype float64 to uint8 | 10 threads | 10 | 0.45 | numpy |
| 9 | array | sort float64 with nan | 10 threads | 1e5 | 0.45 | polars |
| 10 | array | partition float64 near the start | 10 threads | 1e4 | 0.46 | numpy |
| 11 | array | sum float32 axis 0 | 1 thread | 1e7 | 0.46 | numpy |
| 12 | array | astype float64 to int64 | 10 threads | 10 | 0.46 | numpy |
| 13 | array | partition float64 near the start | 1 thread | 1e4 | 0.46 | numpy |
| 14 | array | / complex128 | 10 threads | 1e4 | 0.46 | numpy |
| 15 | array | astype float64 to int32 | 10 threads | 10 | 0.46 | numpy |
| 16 | array | median float64 | 1 thread | 10 | 0.47 | polars |
| 17 | array | sort float64 | 10 threads | 1e5 | 0.48 | polars |
| 18 | array | full | 10 threads | 1e5 | 0.49 | numpy |
| 19 | array | mask select 1% | 10 threads | 10 | 0.50 | numpy |
| 20 | array | mask select 1% | 10 threads | 1e5 | 0.51 | numpy |
| 21 | array | any bool axis 0 | 10 threads | 1e6 | 0.52 | numpy |
| 22 | array | zeros then write | 10 threads | 1e5 | 0.54 | numpy |
| 23 | array | searchsorted float64 right | 1 thread | 1e3 | 0.56 | numpy |
| 24 | array | partition float64 near the end | 10 threads | 1e4 | 0.57 | numpy |
| 25 | array | unique float64 | 10 threads | 1e5 | 0.57 | polars |
| 26 | array | searchsorted float64 right | 10 threads | 1e3 | 0.58 | numpy |
| 27 | sparse | solve hermitian | 1 thread | 30 | 0.59 | cholmod |
| 28 | array | partition float64 near the end | 1 thread | 1e4 | 0.59 | numpy |
| 29 | sparse | factorize ldlt | 10 threads | 30 | 0.59 | cholmod |
| 30 | sparse | solve hermitian | 10 threads | 30 | 0.59 | cholmod |
| 31 | sparse | factorize ldlt | 1 thread | 30 | 0.60 | cholmod |
| 32 | array | astype float64 to int32 | 10 threads | 1e3 | 0.60 | numpy |
| 33 | array | astype float64 to uint8 | 10 threads | 1e3 | 0.60 | numpy |
| 34 | sparse | sum axis 0 | 1 thread | 1e6 | 0.61 | scipy |
| 35 | special | hyp2f1 | 10 threads | 10 | 0.61 | scipy |
| 36 | array | sum float32 axis 0 | 1 thread | 1e6 | 0.62 | numpy |
| 37 | array | tile float64 | 10 threads | 1e5 | 0.63 | numpy |
| 38 | array | scatter int64 indices | 10 threads | 1e5 | 0.63 | numpy |
| 39 | strings | length bytes | 10 threads | 1e7 | 0.64 | pyarrow |
| 40 | array | nextafter float64 | 1 thread | 1e4 | 0.64 | numexpr |
| 41 | array | max int64 | 1 thread | 1e6 | 0.64 | numpy |
| 42 | array | astype float64 to int64 | 10 threads | 1e3 | 0.64 | numpy |
| 43 | array | + float64 transposed | 10 threads | 1e7 | 0.65 | numexpr |
| 44 | array | + float64 transposed | 1 thread | 1e6 | 0.66 | numexpr |
| 45 | sparse | factor_solve ldlt | 1 thread | 100 | 0.66 | cholmod |
| 46 | sparse | iterative_solve cg jacobi | 1 thread | 300 | 0.66 | scipy |
| 47 | array | quantile float64 axis 1 | 1 thread | 1e6 | 0.67 | polars |
| 48 | special | logistic float32 | 10 threads | 1e3 | 0.67 | scipy |
| 49 | sparse | min | 10 threads | 1e4 | 0.67 | scipy |
| 50 | array | mask select 1% | 10 threads | 1e4 | 0.67 | numpy |
| 51 | sparse | select rows csc | 1 thread | 1e4 | 0.67 | scipy |
| 52 | array | unique float64 few distinct | 1 thread | 1e4 | 0.67 | polars |
| 53 | array | sort int64 | 10 threads | 1e5 | 0.68 | polars |
| 54 | array | max int64 | 1 thread | 1e5 | 0.69 | numpy |
| 55 | array | max int64 | 10 threads | 1e5 | 0.69 | numpy |
| 56 | array | mask select 1% | 10 threads | 1e3 | 0.69 | numpy |
| 57 | sparse | max | 10 threads | 1e4 | 0.69 | scipy |
| 58 | strings | find no match long texts | 1 thread | 1e6 | 0.69 | polars |
| 59 | sparse | factor_solve ldlt | 10 threads | 100 | 0.70 | cholmod |
| 60 | array | histogram 100 bins | 1 thread | 1e7 | 0.70 | polars |
| 61 | sparse | matrix vector csc | 1 thread | 1e4 | 0.70 | scipy |
| 62 | array | isfinite float64 | 10 threads | 1e4 | 0.71 | numpy |
| 63 | strings | find no match long texts | 1 thread | 1e5 | 0.71 | polars |
| 64 | sparse | select columns | 1 thread | 1e4 | 0.71 | scipy |
| 65 | array | isfinite float64 | 1 thread | 1e4 | 0.71 | numpy |
| 66 | array | + complex128 | 1 thread | 1e5 | 0.71 | numpy |
| 67 | array | concat matrices axis 0 | 10 threads | 1e5 | 0.72 | numpy |
| 68 | array | histogram 100 bins | 1 thread | 1e6 | 0.72 | polars |
| 69 | array | / complex128 | 1 thread | 1e6 | 0.72 | numexpr |
| 70 | sparse | factor_solve ldlt | 1 thread | 400 | 0.72 | cholmod |
| 71 | array | / complex128 | 1 thread | 1e5 | 0.72 | numexpr |
| 72 | array | abs float32 | 1 thread | 1e6 | 0.72 | numpy |
| 73 | strings | slice negative | 1 thread | 1e5 | 0.72 | polars |
| 74 | strings | find long texts | 1 thread | 1e4 | 0.72 | polars |
| 75 | array | concat 100 pieces | 10 threads | 1e7 | 0.73 | numpy |
| 76 | array | astype int64 to int32 | 1 thread | 1e6 | 0.73 | numpy |
| 77 | sparse | matrix vector csc | 10 threads | 1e4 | 0.73 | scipy |
| 78 | special | gcd | 10 threads | 1e3 | 0.73 | numpy |
| 79 | array | abs float64 | 1 thread | 1e5 | 0.73 | numpy |
| 80 | sparse | sum axis 0 | 1 thread | 1e5 | 0.73 | scipy |
| 81 | array | mean float64 axis 0 | 1 thread | 1e7 | 0.73 | numpy |
| 82 | random | sobol | 1 thread | 1048576 | 0.74 | scipy |
| 83 | array | abs float64 | 10 threads | 1e5 | 0.74 | numpy |
| 84 | array | astype int64 to int32 | 10 threads | 1e5 | 0.74 | numpy |
| 85 | array | / complex128 | 1 thread | 1e7 | 0.74 | numexpr |
| 86 | sparse | select rows csc | 1 thread | 1e5 | 0.74 | scipy |
| 87 | sparse | factor_solve ldlt | 10 threads | 400 | 0.74 | cholmod |
| 88 | strings | slice negative | 1 thread | 1e6 | 0.74 | polars |
| 89 | array | astype float64 to float32 | 10 threads | 1e5 | 0.75 | numpy |
| 90 | strings | slice negative | 1 thread | 1e7 | 0.75 | polars |
| 91 | array | lexical_argsort two keys | 10 threads | 10 | 0.75 | numpy |
| 92 | strings | find long texts | 1 thread | 1e6 | 0.75 | polars |
| 93 | array | where float64 | 10 threads | 1e7 | 0.75 | numexpr |
| 94 | array | astype float64 to float32 | 1 thread | 1e5 | 0.75 | numpy |
| 95 | array | where float64 out | 10 threads | 1e7 | 0.75 | numexpr |
| 96 | array | sum float64 axis 0 | 1 thread | 1e7 | 0.75 | numpy |
| 97 | array | lexical_argsort two keys | 1 thread | 10 | 0.75 | numpy |
| 98 | array | gather points 2-D | 10 threads | 1e3 | 0.75 | numpy |
| 99 | array | - float64 | 1 thread | 1e5 | 0.75 | numpy |
| 100 | array | floor float64 | 10 threads | 1e5 | 0.76 | numpy |
| 101 | array | partition float64 near the start | 1 thread | 1e3 | 0.76 | numpy |
| 102 | special | softplus float32 | 1 thread | 1e4 | 0.76 | scipy |
| 103 | array | partition float64 near the start | 10 threads | 1e3 | 0.76 | numpy |
| 104 | strings | find long texts | 1 thread | 1e5 | 0.77 | polars |
| 105 | array | sum float32 axis 0 | 10 threads | 1e5 | 0.77 | numpy |
| 106 | fft | rfft float64 rows of 64 | 1 thread | 131072 | 0.77 | numpy |
| 107 | array | conj complex128 | 10 threads | 1e5 | 0.77 | numpy |
| 108 | fft | rfft float64 rows of 64 | 1 thread | 16384 | 0.77 | numpy |
| 109 | array | sum float32 axis 0 | 1 thread | 1e5 | 0.77 | numpy |
| 110 | special | logit float32 | 10 threads | 1e3 | 0.77 | scipy |
| 111 | strings | slice negative | 1 thread | 1e6 | 0.77 | pyarrow |
| 112 | special | gcd | 1 thread | 1e3 | 0.78 | numpy |
| 113 | special | logit float32 | 1 thread | 1e3 | 0.78 | scipy |
| 114 | array | isinf float64 | 10 threads | 1e5 | 0.78 | numpy |
| 115 | array | max int64 | 1 thread | 1e7 | 0.78 | numpy |
| 116 | special | log_add_exp | 10 threads | 1e3 | 0.78 | numpy |
| 117 | array | isfinite float64 | 1 thread | 1e6 | 0.78 | numpy |
| 118 | array | sort float32 | 10 threads | 1e5 | 0.78 | polars |
| 119 | array | isinf float64 | 1 thread | 1e5 | 0.79 | numpy |
| 120 | array | isinf float64 | 1 thread | 1e6 | 0.79 | numpy |
| 121 | array | stack eight vectors | 10 threads | 1e6 | 0.79 | numpy |
| 122 | special | log_add_exp | 1 thread | 1e3 | 0.79 | numpy |
| 123 | strings | find | 1 thread | 1e6 | 0.79 | polars |
| 124 | array | histogram 100 bins | 1 thread | 1e5 | 0.79 | polars |
| 125 | strings | sort | 10 threads | 1e5 | 0.79 | polars |
| 126 | strings | lexical_argsort string and int64 keys | 10 threads | 1e5 | 0.79 | polars |
| 127 | sparse | select rows csc | 10 threads | 1e4 | 0.79 | scipy |
| 128 | sparse | select columns | 10 threads | 1e4 | 0.79 | scipy |
| 129 | fft | dct type 2 axis 0 | 1 thread | 1024 | 0.79 | scipy |
| 130 | special | softplus float32 | 10 threads | 1e3 | 0.80 | scipy |
| 131 | strings | find | 1 thread | 1e7 | 0.80 | polars |
| 132 | array | isfinite float64 | 10 threads | 1e5 | 0.80 | numpy |
| 133 | array | + float32 | 1 thread | 1e5 | 0.80 | numpy |
| 134 | special | logistic float32 | 10 threads | 1e4 | 0.80 | scipy |
| 135 | array | isfinite float64 | 1 thread | 1e5 | 0.80 | numpy |
| 136 | array | + uint8 | 1 thread | 1e5 | 0.80 | numpy |
| 137 | linalg | cholesky pivoting | 10 threads | 64 | 0.80 | scipy |
| 138 | special | softplus float32 | 1 thread | 1e3 | 0.80 | scipy |
| 139 | sparse | factorize cholesky | 1 thread | 30 | 0.80 | cholmod |
| 140 | special | log_gamma float32 | 1 thread | 1e4 | 0.80 | scipy |
| 141 | fft | rfft float64 rows of 64 | 1 thread | 1024 | 0.81 | numpy |
| 142 | array | meshgrid two vectors | 10 threads | 1e5 | 0.81 | numpy |
| 143 | sparse | solve positive_definite | 10 threads | 30 | 0.81 | cholmod |
| 144 | sparse | factorize cholesky | 10 threads | 30 | 0.81 | cholmod |
| 145 | strings | contains no match long texts | 1 thread | 1e6 | 0.81 | polars |
| 146 | array | astype int64 to int32 | 1 thread | 1e5 | 0.81 | numpy |
| 147 | array | unique float64 few distinct | 10 threads | 1e4 | 0.81 | polars |
| 148 | sparse | select columns | 1 thread | 1e5 | 0.82 | scipy |
| 149 | sparse | sum axis 0 | 10 threads | 1e4 | 0.82 | scipy |
| 150 | sparse | sum axis 0 | 1 thread | 1e4 | 0.82 | scipy |
| 151 | array | nextafter float64 | 1 thread | 1e4 | 0.82 | numpy |
| 152 | strings | slice negative | 1 thread | 1e5 | 0.82 | pyarrow |
| 153 | array | lexical_argsort two keys | 10 threads | 1e5 | 0.82 | polars |
| 154 | array | sum int64 | 1 thread | 1e6 | 0.82 | numpy |
| 155 | special | log_gamma float32 | 1 thread | 1e3 | 0.82 | scipy |
| 156 | sparse | solve positive_definite | 1 thread | 30 | 0.82 | cholmod |
| 157 | sparse | iterative_solve bicgstab | 1 thread | 1e6 | 0.82 | scipy |
| 158 | array | astype float64 to complex128 | 1 thread | 1e5 | 0.83 | numpy |
| 159 | array | cbrt float64 | 10 threads | 1e4 | 0.83 | numpy |
| 160 | array | isinf float64 | 1 thread | 1e4 | 0.83 | numpy |
| 161 | array | log2 float64 | 10 threads | 1e4 | 0.83 | numpy |
| 162 | array | astype float64 to uint8 | 10 threads | 1e4 | 0.83 | numpy |
| 163 | linalg | solve F-order | 1 thread | 1024 | 0.83 | numpy |
| 164 | strings | find | 1 thread | 1e5 | 0.83 | polars |
| 165 | array | astype float64 to int32 | 10 threads | 1e4 | 0.83 | numpy |
| 166 | array | sort float64 with nan | 1 thread | 1e3 | 0.83 | polars |
| 167 | array | * float64 | 10 threads | 1e5 | 0.84 | numpy |
| 168 | array | triu_indices | 1 thread | 1e7 | 0.84 | numpy |
| 169 | strings | slice negative | 1 thread | 1e7 | 0.84 | pyarrow |
| 170 | array | astype float32 to float64 | 1 thread | 1e5 | 0.84 | numpy |
| 171 | array | + float64 | 1 thread | 1e4 | 0.84 | numpy |
| 172 | strings | contains no match long texts | 1 thread | 1e5 | 0.84 | polars |
| 173 | array | isinf float64 | 10 threads | 1e4 | 0.84 | numpy |
| 174 | special | log_gamma float32 | 10 threads | 1e3 | 0.84 | scipy |
| 175 | sparse | solve hermitian | 1 thread | 100 | 0.84 | cholmod |
| 176 | array | quantile float64 three | 10 threads | 1e6 | 0.84 | polars |
| 177 | special | si and ci | 1 thread | 1e3 | 0.84 | scipy |
| 178 | array | + complex64 | 1 thread | 1e5 | 0.85 | numpy |
| 179 | strings | length bytes | 1 thread | 1e6 | 0.85 | polars |
| 180 | special | elliptic_e incomplete | 1 thread | 1e3 | 0.85 | scipy |
| 181 | array | minimum float64 | 1 thread | 1e6 | 0.85 | numpy |
| 182 | array | / complex128 | 1 thread | 1e4 | 0.85 | numexpr |
| 183 | sparse | select rows csc | 1 thread | 1e6 | 0.85 | scipy |
| 184 | sparse | iterative_solve bicgstab convection-diffusion | 1 thread | 300 | 0.85 | scipy |
| 185 | array | & bool | 10 threads | 1e6 | 0.85 | numpy |
| 186 | linalg | matrix_power 5 | 1 thread | 1024 | 0.85 | numpy |
| 187 | sparse | iterative_solve bicgstab | 1 thread | 1e5 | 0.85 | scipy |
| 188 | array | * complex64 | 10 threads | 1e5 | 0.85 | numpy |
| 189 | sparse | iterative_solve gmres | 1 thread | 1e6 | 0.85 | scipy |
| 190 | sparse | var axis 0 | 1 thread | 1e6 | 0.85 | scipy |
| 191 | array | sort float64 | 1 thread | 1e3 | 0.85 | polars |
| 192 | array | sort int64 | 1 thread | 1e3 | 0.85 | polars |
| 193 | array | + float64 transposed | 1 thread | 1e6 | 0.86 | numpy |
| 194 | sparse | solve hermitian | 10 threads | 100 | 0.86 | cholmod |
| 195 | special | si and ci | 10 threads | 1e3 | 0.86 | scipy |
| 196 | array | acos complex128 | 1 thread | 1e3 | 0.86 | numpy |
| 197 | array | sin complex64 | 1 thread | 1e7 | 0.86 | numpy |
| 198 | strings | split on white space | 1 thread | 1e6 | 0.86 | pyarrow |
| 199 | array | + float64 | 10 threads | 1e5 | 0.86 | numpy |
| 200 | fft | fft complex128 3-D | 10 threads | 256 | 0.86 | scipy |
| 201 | sparse | factorize ldlt | 1 thread | 100 | 0.86 | cholmod |
| 202 | array | max float64 axis 0 | 10 threads | 1e5 | 0.86 | numpy |
| 203 | special | elliptic_e incomplete | 10 threads | 1e3 | 0.86 | scipy |
| 204 | sparse | * dense row | 1 thread | 1e4 | 0.86 | scipy |
| 205 | array | max float64 axis 0 | 1 thread | 1e5 | 0.86 | numpy |
| 206 | array | sin complex64 | 1 thread | 1e6 | 0.87 | numpy |
| 207 | array | sum int64 | 1 thread | 1e5 | 0.87 | numpy |
| 208 | sparse | vector matrix | 1 thread | 1e6 | 0.87 | scipy |
| 209 | sparse | factorize ldlt | 10 threads | 100 | 0.87 | cholmod |
| 210 | array | sum int64 | 10 threads | 1e5 | 0.87 | numpy |
| 211 | array | astype float64 to int32 | 10 threads | 1e5 | 0.87 | numpy |
| 212 | array | acosh complex128 | 10 threads | 1e3 | 0.87 | numpy |
| 213 | sparse | select columns | 1 thread | 1e6 | 0.87 | scipy |
| 214 | sparse | factorize qr tall | 1 thread | 10 | 0.87 | spqr |
| 215 | array | searchsorted float64 | 10 threads | 1e3 | 0.87 | numpy |
| 216 | array | roll float64 | 10 threads | 1e5 | 0.87 | numpy |
| 217 | sparse | asformat csc | 1 thread | 1e5 | 0.87 | scipy |
| 218 | linalg | eig_tridiagonal | 1 thread | 1e3 | 0.87 | scipy |
| 219 | array | acos complex128 | 10 threads | 1e3 | 0.87 | numpy |
| 220 | array | acosh complex128 | 1 thread | 1e3 | 0.87 | numpy |
| 221 | sparse | factorize qr tall | 10 threads | 10 | 0.88 | spqr |
| 222 | array | searchsorted float64 | 1 thread | 1e3 | 0.88 | numpy |
| 223 | strings | split on white space | 1 thread | 1e7 | 0.88 | pyarrow |
| 224 | array | concat matrices axis 1 | 10 threads | 1e5 | 0.88 | numpy |
| 225 | array | max float64 axis 0 | 1 thread | 1e6 | 0.88 | numpy |
| 226 | special | log_gamma | 10 threads | 1e3 | 0.88 | scipy |
| 227 | special | log_gamma | 1 thread | 1e3 | 0.88 | scipy |
| 228 | special | logit float32 | 1 thread | 1e4 | 0.88 | scipy |
| 229 | array | tan float64 | 1 thread | 1e3 | 0.88 | numpy |
| 230 | special | log_gamma | 1 thread | 1e4 | 0.88 | scipy |
| 231 | fft | fft complex128 2-D | 1 thread | 2048 | 0.88 | scipy |
| 232 | sparse | sum axis 0 | 10 threads | 1e6 | 0.88 | scipy |
| 233 | linalg | cholesky | 10 threads | 2048 | 0.88 | scipy |
| 234 | strings | split on white space | 1 thread | 1e5 | 0.88 | pyarrow |
| 235 | linalg | eig_tridiagonal | 10 threads | 1e3 | 0.89 | scipy |
| 236 | sparse | least_squares tall | 1 thread | 10 | 0.89 | spqr |
| 237 | special | log_sub_exp | 1 thread | 1e6 | 0.89 | numpy |
| 238 | array | hypot float64 | 1 thread | 1e6 | 0.89 | numexpr |
| 239 | array | gather points 2-D | 10 threads | 1e5 | 0.89 | numpy |
| 240 | sparse | least_squares tall | 10 threads | 10 | 0.89 | spqr |
| 241 | special | log_sub_exp | 1 thread | 1e7 | 0.89 | numpy |
| 242 | array | astype float64 to uint8 | 10 threads | 1e5 | 0.89 | numpy |
| 243 | array | * float64 by scalar | 10 threads | 1e5 | 0.89 | numpy |
| 244 | array | maximum float64 out | 10 threads | 1e4 | 0.89 | numpy |
| 245 | array | triu_indices | 10 threads | 1e7 | 0.89 | numpy |
| 246 | strings | contains long texts | 1 thread | 1e6 | 0.89 | polars |
| 247 | array | partition float64 near the end | 10 threads | 1e7 | 0.89 | numpy |
| 248 | array | clip float64 | 1 thread | 1e7 | 0.89 | numpy |
| 249 | sparse | iterative_solve gmres | 1 thread | 1e5 | 0.89 | scipy |
| 250 | array | / complex128 | 1 thread | 1e4 | 0.89 | numpy |
| 251 | sparse | one_norm_estimate | 1 thread | 300 | 0.89 | scipy |
| 252 | array | max float64 axis 0 | 1 thread | 1e7 | 0.89 | numpy |
| 253 | array | argsort float64 unstable | 10 threads | 1e3 | 0.90 | numpy |
| 254 | sparse | from_diagonals | 1 thread | 1e6 | 0.90 | scipy |
| 255 | array | argsort float64 unstable | 1 thread | 1e3 | 0.90 | numpy |
| 256 | special | lcm | 10 threads | 1e3 | 0.90 | numpy |
| 257 | array | tan float64 | 10 threads | 1e3 | 0.90 | numpy |
| 258 | fft | fft complex128 axis 0 | 1 thread | 1024 | 0.90 | scipy |
| 259 | array | exp float64 strided | 1 thread | 1e4 | 0.90 | numexpr |
| 260 | array | exp float32 | 1 thread | 1e7 | 0.90 | numexpr |
| 261 | array | partition float64 near the end | 1 thread | 1e7 | 0.90 | numpy |
| 262 | fft | fft complex128 3-D | 1 thread | 256 | 0.90 | scipy |
| 263 | array | + uint8 | 10 threads | 1e6 | 0.90 | numpy |
| 264 | array | matmul float32 | 10 threads | 4096 | 0.90 | numpy |
| 265 | sparse | matrix vector complex128 | 1 thread | 1e4 | 0.90 | scipy |
| 266 | array | astype float64 to float32 | 1 thread | 1e7 | 0.90 | numpy |
| 267 | array | asinh complex128 | 10 threads | 1e3 | 0.90 | numpy |
| 268 | array | gather points 2-D | 10 threads | 1e4 | 0.91 | numpy |
| 269 | array | exp float32 | 1 thread | 1e6 | 0.91 | numexpr |
| 270 | random | sobol | 1 thread | 65536 | 0.91 | scipy |
| 271 | array | asinh complex128 | 1 thread | 1e3 | 0.91 | numpy |
| 272 | array | sum int64 | 1 thread | 1e7 | 0.91 | numpy |
| 273 | array | unravel_index 2-D | 10 threads | 1e4 | 0.91 | numpy |
| 274 | array | angle complex128 | 1 thread | 1e4 | 0.91 | numpy |
| 275 | random | permutation | 1 thread | 1e6 | 0.91 | numpy_sfc64 |
| 276 | sparse | mean axis 0 | 1 thread | 1e6 | 0.91 | scipy |
| 277 | special | zeta hurwitz | 1 thread | 10 | 0.92 | scipy |
| 278 | linalg | cholesky float32 | 10 threads | 4096 | 0.92 | scipy |
| 279 | array | hypot float64 | 1 thread | 1e5 | 0.92 | numexpr |
| 280 | array | matmul complex128 | 10 threads | 1024 | 0.92 | numpy |
| 281 | special | log_sub_exp | 1 thread | 1e5 | 0.92 | numpy |
| 282 | array | hypot float64 | 1 thread | 1e7 | 0.92 | numexpr |
| 283 | special | zeta hurwitz | 10 threads | 10 | 0.92 | scipy |
| 284 | array | exp float32 | 1 thread | 1e5 | 0.92 | numexpr |
| 285 | sparse | matrix vector csc | 1 thread | 1e5 | 0.92 | scipy |
| 286 | sparse | matrix vector csc | 1 thread | 1e6 | 0.92 | scipy |
| 287 | linalg | cholesky | 10 threads | 4096 | 0.92 | scipy |
| 288 | array | partition float64 near the end | 10 threads | 1e6 | 0.92 | numpy |
| 289 | special | lcm | 1 thread | 1e3 | 0.92 | numpy |
| 290 | array | astype float64 to int64 | 10 threads | 1e4 | 0.92 | numpy |
| 291 | array | asin complex128 | 1 thread | 1e3 | 0.92 | numpy |
| 292 | sparse | iterative_solve cg | 1 thread | 300 | 0.92 | scipy |
| 293 | fft | dct type 2 axis 0 | 10 threads | 8192 | 0.92 | scipy |
| 294 | sparse | iterative_solve minres | 1 thread | 300 | 0.92 | scipy |
| 295 | linalg | cholesky complex128 | 10 threads | 2048 | 0.92 | scipy |
| 296 | strings | contains long texts | 1 thread | 1e5 | 0.93 | polars |
| 297 | sparse | matrix vector complex128 | 1 thread | 1e5 | 0.93 | scipy |
| 298 | array | mask assign 1% | 10 threads | 1e5 | 0.93 | numpy |
| 299 | array | astype int64 to int32 | 1 thread | 1e7 | 0.93 | numpy |
| 300 | array | expm1 float64 | 1 thread | 1e4 | 0.93 | numexpr |
| 301 | array | partition float64 near the end | 1 thread | 1e6 | 0.93 | numpy |
| 302 | array | sin float64 | 1 thread | 1e5 | 0.93 | numexpr |
| 303 | sparse | factorize qr | 1 thread | 10 | 0.93 | spqr |
| 304 | linalg | solve transpose | 1 thread | 1024 | 0.93 | numpy |
| 305 | array | asin complex128 | 10 threads | 1e3 | 0.93 | numpy |
| 306 | array | log1p float64 | 1 thread | 1e4 | 0.93 | numexpr |
| 307 | array | move_axis copy 3-D | 1 thread | 1e7 | 0.93 | numpy |
| 308 | fft | rfft float64 2-D | 10 threads | 2048 | 0.93 | scipy |
| 309 | array | acos float64 | 1 thread | 1e5 | 0.93 | numexpr |
| 310 | array | quantile float64 three | 10 threads | 1e7 | 0.93 | polars |
| 311 | array | matmul complex128 | 10 threads | 4096 | 0.93 | numpy |
| 312 | array | log1p float64 | 1 thread | 1e5 | 0.93 | numexpr |
| 313 | array | sort float64 with nan | 10 threads | 1e4 | 0.93 | polars |
| 314 | linalg | cholesky complex128 | 1 thread | 4096 | 0.93 | scipy |
| 315 | array | quantile float64 three | 10 threads | 1e5 | 0.93 | polars |
| 316 | array | astype int64 to int32 | 1 thread | 1e4 | 0.93 | numpy |
| 317 | strings | length bytes | 10 threads | 1e4 | 0.94 | pyarrow |
| 318 | special | erf float32 | 10 threads | 1e3 | 0.94 | scipy |
| 319 | array | asin float64 | 1 thread | 1e5 | 0.94 | numexpr |
| 320 | array | sin complex64 | 1 thread | 1e5 | 0.94 | numpy |
| 321 | array | ravel_index 2-D | 1 thread | 1e7 | 0.94 | numpy |
| 322 | array | tan float64 | 1 thread | 1e4 | 0.94 | numexpr |
| 323 | array | stack eight vectors | 1 thread | 1e6 | 0.94 | numpy |
| 324 | array | cosh float64 | 10 threads | 1e4 | 0.94 | numpy |
| 325 | array | expm1 float64 | 1 thread | 1e5 | 0.94 | numexpr |
| 326 | array | tan float64 | 1 thread | 1e4 | 0.94 | numpy |
| 327 | special | erf float32 | 1 thread | 1e3 | 0.94 | scipy |
| 328 | random | integers int32 | 1 thread | 1e6 | 0.94 | numpy_sfc64 |
| 329 | fft | ifft complex128 | 10 threads | 8388608 | 0.94 | scipy |
| 330 | array | isfinite float64 | 1 thread | 1e7 | 0.94 | numpy |
| 331 | sparse | partial_svd | 1 thread | 200 | 0.94 | scipy |
| 332 | array | nextafter float64 | 10 threads | 1e7 | 0.94 | numexpr |
| 333 | strings | length bytes | 1 thread | 1e4 | 0.94 | pyarrow |
| 334 | fft | fft complex128 2-D | 10 threads | 2048 | 0.94 | scipy |
| 335 | array | matmul float64 | 1 thread | 256 | 0.94 | numpy |
| 336 | array | bincount weights | 1 thread | 1e4 | 0.94 | numpy |
| 337 | linalg | lu | 10 threads | 64 | 0.94 | scipy |
| 338 | array | matmul float64 | 10 threads | 256 | 0.94 | numpy |
| 339 | array | mean float64 axis 0 | 1 thread | 1e6 | 0.94 | numpy |
| 340 | array | bincount weights | 10 threads | 1e4 | 0.94 | numpy |
| 341 | strings | string to float64 | 1 thread | 1e4 | 0.94 | polars |
| 342 | array | mask select | 10 threads | 10 | 0.94 | numpy |
| 343 | sparse | asformat csc | 10 threads | 1e4 | 0.94 | scipy |
| 344 | random | integers int32 | 1 thread | 1e7 | 0.94 | numpy_sfc64 |
| 345 | array | matmul matrix vector | 1 thread | 1e6 | 0.94 | numpy |
| 346 | array | exp float64 strided | 1 thread | 1e5 | 0.94 | numexpr |
| 347 | array | matmul complex128 | 1 thread | 256 | 0.95 | numpy |
| 348 | sparse | matrix vector complex128 | 1 thread | 1e6 | 0.95 | scipy |
| 349 | array | astype float64 to int64 | 10 threads | 1e5 | 0.95 | numpy |
| 350 | sparse | sparse times sparse | 1 thread | 1e4 | 0.95 | scipy |
| 351 | array | maximum float64 | 10 threads | 1e4 | 0.95 | numpy |
| 352 | array | isinf float64 | 1 thread | 1e7 | 0.95 | numpy |
| 353 | array | sum float64 axis 0 | 1 thread | 1e6 | 0.95 | numpy |
| 354 | array | nextafter float64 | 1 thread | 1e5 | 0.95 | numexpr |
| 355 | array | log float64 | 10 threads | 1e4 | 0.95 | numpy |
| 356 | linalg | schur | 10 threads | 256 | 0.95 | scipy |
| 357 | sparse | asformat csc | 1 thread | 1e4 | 0.95 | scipy |
| 358 | array | log1p float64 | 1 thread | 1e6 | 0.95 | numexpr |
| 359 | linalg | cond | 10 threads | 2048 | 0.95 | numpy |
| 360 | strings | string to float64 | 1 thread | 1e5 | 0.95 | polars |
| 361 | sparse | factorize qr | 10 threads | 10 | 0.95 | spqr |
| 362 | linalg | solve F-order | 1 thread | 256 | 0.95 | numpy |
| 363 | array | conj complex128 | 1 thread | 1e4 | 0.95 | numpy |
| 364 | array | quantile float64 axis 1 | 1 thread | 1e5 | 0.95 | numpy |
| 365 | linalg | matrix_power 5 | 10 threads | 256 | 0.95 | numpy |
| 366 | linalg | solve F-order | 10 threads | 1024 | 0.95 | numpy |
| 367 | linalg | solve F-order | 10 threads | 256 | 0.95 | numpy |
| 368 | linalg | matrix_power 5 | 1 thread | 256 | 0.95 | numpy |
| 369 | linalg | cholesky | 1 thread | 2048 | 0.95 | scipy |
| 370 | array | quantile float64 | 1 thread | 1e4 | 0.95 | polars |
| 371 | array | * float64 by scalar | 1 thread | 1e5 | 0.95 | numpy |
| 372 | array | quantile float64 | 10 threads | 1e4 | 0.95 | polars |
| 373 | linalg | cholesky | 1 thread | 256 | 0.95 | scipy |
| 374 | array | atan2 float64 | 1 thread | 1e5 | 0.95 | numpy |
| 375 | strings | find long texts | 10 threads | 1e4 | 0.95 | polars |
| 376 | array | matmul float64 tall-skinny | 10 threads | 1e6 | 0.95 | numpy |
| 377 | array | maximum float64 out | 10 threads | 1e5 | 0.95 | numpy |
| 378 | linalg | matrix_norm nuc | 10 threads | 2048 | 0.95 | scipy |
| 379 | array | astype float32 to float64 | 1 thread | 1e7 | 0.95 | numpy |
| 380 | array | nextafter float64 | 1 thread | 1e6 | 0.95 | numexpr |
| 381 | linalg | cholesky complex128 | 1 thread | 1024 | 0.95 | scipy |
| 382 | array | clip float64 | 1 thread | 1e6 | 0.95 | numpy |
| 383 | special | erf | 10 threads | 1e3 | 0.95 | scipy |
| 384 | linalg | matrix_norm nuc | 10 threads | 2048 | 0.95 | numpy |
| 385 | special | si and ci | 1 thread | 1e4 | 0.95 | scipy |
| 386 | linalg | matrix_norm 2 | 10 threads | 2048 | 0.95 | numpy |
| 387 | strings | set_intersection strings | 1 thread | 1e6 | 0.95 | polars |
| 388 | array | trunc float64 | 10 threads | 1e4 | 0.95 | numpy |
| 389 | array | log1p float64 | 1 thread | 1e7 | 0.96 | numexpr |
| 390 | array | matmul matrix vector | 10 threads | 1e6 | 0.96 | numpy |
| 391 | sparse | factorize cholesky | 1 thread | 100 | 0.96 | cholmod |
| 392 | array | matmul float32 matrix vector | 1 thread | 1e6 | 0.96 | numpy |
| 393 | special | log_beta | 10 threads | 10 | 0.96 | scipy |
| 394 | special | x_log_y | 1 thread | 1e6 | 0.96 | scipy |
| 395 | linalg | matrix_norm 2 | 10 threads | 2048 | 0.96 | scipy |
| 396 | linalg | cholesky | 10 threads | 256 | 0.96 | scipy |
| 397 | special | log_beta | 1 thread | 10 | 0.96 | scipy |
| 398 | strings | find no match long texts | 1 thread | 1e4 | 0.96 | polars |
| 399 | array | acos float64 | 1 thread | 1e6 | 0.96 | numpy |
| 400 | array | exp float32 | 10 threads | 1e7 | 0.96 | numexpr |
| 401 | sparse | factorize cholesky 3-D | 1 thread | 10 | 0.96 | cholmod |
| 402 | array | nextafter float64 | 1 thread | 1e7 | 0.96 | numexpr |
| 403 | array | einsum ij,jk->ik | 10 threads | 1024 | 0.96 | numpy |
| 404 | sparse | vector matrix | 10 threads | 1e4 | 0.96 | scipy |
| 405 | sparse | vector matrix | 1 thread | 1e5 | 0.96 | scipy |
| 406 | array | matmul float32 | 1 thread | 256 | 0.96 | numpy |
| 407 | sparse | vector matrix | 1 thread | 1e4 | 0.96 | scipy |
| 408 | array | matmul float64 | 1 thread | 1024 | 0.96 | numpy |
| 409 | array | log float64 | 10 threads | 1e7 | 0.96 | numexpr |
| 410 | sparse | select rows | 1 thread | 1e6 | 0.96 | scipy |
| 411 | array | gather points 2-D | 10 threads | 10 | 0.96 | numpy |
| 412 | array | matmul float32 | 10 threads | 256 | 0.96 | numpy |
| 413 | array | log1p float64 | 10 threads | 1e7 | 0.96 | numexpr |
| 414 | special | x_log_y | 1 thread | 1e7 | 0.96 | scipy |
| 415 | array | max int64 | 10 threads | 1e4 | 0.96 | numpy |
| 416 | array | concat matrices axis 1 | 1 thread | 1e5 | 0.96 | numpy |
| 417 | array | * complex64 | 1 thread | 1e7 | 0.96 | numpy |
| 418 | array | * float64 | 1 thread | 1e5 | 0.96 | numpy |
| 419 | array | cos float64 | 1 thread | 1e6 | 0.96 | numexpr |
| 420 | array | acos float64 | 1 thread | 1e7 | 0.96 | numexpr |
| 421 | linalg | cholesky complex128 | 10 threads | 1024 | 0.96 | scipy |
| 422 | array | sinh float64 | 1 thread | 1e5 | 0.96 | numexpr |
| 423 | array | acos float64 | 1 thread | 1e7 | 0.96 | numpy |
| 424 | array | isnan float64 | 1 thread | 1e6 | 0.96 | numpy |
| 425 | array | log float64 | 1 thread | 1e4 | 0.96 | numpy |
| 426 | strings | lexical_argsort string and int64 keys | 1 thread | 10 | 0.96 | numpy |
| 427 | array | asin float64 | 1 thread | 1e5 | 0.96 | numpy |
| 428 | linalg | cholesky complex128 | 1 thread | 2048 | 0.96 | scipy |
| 429 | linalg | eig general | 1 thread | 256 | 0.96 | numpy |
| 430 | array | acos float64 | 1 thread | 1e6 | 0.96 | numexpr |
| 431 | linalg | matrix_power 5 | 10 threads | 1024 | 0.96 | numpy |
| 432 | array | transpose copy 2-D | 10 threads | 10 | 0.96 | numpy |
| 433 | array | cosh float64 | 1 thread | 1e7 | 0.96 | numexpr |
| 434 | special | erf | 1 thread | 1e3 | 0.96 | scipy |
| 435 | array | * complex128 | 1 thread | 1e7 | 0.97 | numpy |
| 436 | array | matmul float64 tall-skinny | 1 thread | 1e5 | 0.97 | numpy |
| 437 | strings | slice | 1 thread | 1e6 | 0.97 | polars |
| 438 | array | atan2 float64 | 1 thread | 1e7 | 0.97 | numpy |
| 439 | array | atan2 float64 | 1 thread | 1e6 | 0.97 | numpy |
| 440 | array | atan float64 | 1 thread | 1e7 | 0.97 | numexpr |
| 441 | array | asin float64 | 1 thread | 1e7 | 0.97 | numexpr |
| 442 | array | searchsorted float64 right | 1 thread | 1e7 | 0.97 | numpy |
| 443 | linalg | eig general | 10 threads | 256 | 0.97 | scipy |
| 444 | array | median float64 | 1 thread | 1e4 | 0.97 | polars |
| 445 | special | erfc float32 | 1 thread | 1e3 | 0.97 | scipy |
| 446 | array | cos float64 | 1 thread | 1e5 | 0.97 | numexpr |
| 447 | linalg | matrix_norm fro | 10 threads | 2048 | 0.97 | scipy |
| 448 | linalg | eig general | 1 thread | 256 | 0.97 | scipy |
| 449 | array | + complex64 | 1 thread | 1e4 | 0.97 | numpy |
| 450 | linalg | cholesky | 1 thread | 4096 | 0.97 | scipy |
| 451 | array | * complex64 | 1 thread | 1e6 | 0.97 | numpy |
| 452 | fft | fft complex128 2-D | 1 thread | 1024 | 0.97 | scipy |
| 453 | array | exp float64 strided | 1 thread | 1e6 | 0.97 | numexpr |
| 454 | array | < int32 | 1 thread | 1e6 | 0.97 | numpy |
| 455 | array | cosh float64 | 1 thread | 1e5 | 0.97 | numexpr |
| 456 | array | sinh float64 | 1 thread | 1e7 | 0.97 | numexpr |
| 457 | linalg | cholesky complex128 | 10 threads | 4096 | 0.97 | scipy |
| 458 | strings | slice | 1 thread | 1e5 | 0.97 | polars |
| 459 | array | exp float64 out | 1 thread | 1e4 | 0.97 | numexpr |
| 460 | array | matmul complex128 | 10 threads | 256 | 0.97 | numpy |
| 461 | array | sum float64 strided | 1 thread | 1e6 | 0.97 | numpy |
| 462 | array | angle complex128 | 1 thread | 1e7 | 0.97 | numpy |
| 463 | array | cos float64 | 1 thread | 1e7 | 0.97 | numexpr |
| 464 | array | atan2 float64 | 1 thread | 1e5 | 0.97 | numexpr |
| 465 | array | angle complex128 | 1 thread | 1e6 | 0.97 | numpy |
| 466 | array | acos float64 | 10 threads | 1e7 | 0.97 | numexpr |
| 467 | fft | fft complex128 composite | 10 threads | 1e6 | 0.97 | scipy |
| 468 | special | log_beta | 10 threads | 1e3 | 0.97 | scipy |
| 469 | array | max int64 | 1 thread | 1e4 | 0.97 | numpy |
| 470 | fft | fft complex128 2-D odd | 10 threads | 1500 | 0.97 | scipy |
| 471 | array | argmax float64 axis 1 | 10 threads | 1e3 | 0.97 | numpy |
| 472 | array | * complex128 | 1 thread | 1e5 | 0.97 | numpy |
| 473 | array | atan float32 | 1 thread | 1e7 | 0.97 | numexpr |
| 474 | random | integers int32 | 1 thread | 1e4 | 0.97 | numpy_sfc64 |
| 475 | fft | fft complex128 ortho | 10 threads | 8388608 | 0.97 | scipy |
| 476 | strings | string to float64 | 10 threads | 1e3 | 0.97 | polars |
| 477 | strings | string to float64 | 1 thread | 1e7 | 0.97 | polars |
| 478 | linalg | eig general | 10 threads | 256 | 0.97 | numpy |
| 479 | array | atan float32 | 1 thread | 1e6 | 0.97 | numpy |
| 480 | linalg | hessenberg | 10 threads | 2048 | 0.97 | scipy |
| 481 | array | astype float64 to float32 | 1 thread | 1e6 | 0.97 | numpy |
| 482 | array | * complex128 | 1 thread | 1e6 | 0.97 | numpy |
| 483 | fft | rfft float64 2-D | 1 thread | 2048 | 0.98 | scipy |
| 484 | linalg | matrix_norm fro | 10 threads | 2048 | 0.98 | numpy |
| 485 | array | cos float64 | 10 threads | 1e7 | 0.98 | numexpr |
| 486 | special | erfc float32 | 10 threads | 1e3 | 0.98 | scipy |
| 487 | special | elliptic_e incomplete | 10 threads | 10 | 0.98 | scipy |
| 488 | array | atan float32 | 1 thread | 1e6 | 0.98 | numexpr |
| 489 | strings | slice | 1 thread | 1e7 | 0.98 | polars |
| 490 | array | + complex128 | 10 threads | 1e5 | 0.98 | numpy |
| 491 | array | cos float64 | 1 thread | 1e6 | 0.98 | numpy |
| 492 | linalg | sqrtm | 10 threads | 64 | 0.98 | scipy |
| 493 | special | elliptic_e incomplete | 1 thread | 10 | 0.98 | scipy |
| 494 | linalg | cholesky float32 | 1 thread | 256 | 0.98 | scipy |
| 495 | array | asin float64 | 1 thread | 1e6 | 0.98 | numexpr |
| 496 | special | bessel_y 1 | 1 thread | 10 | 0.98 | scipy |
| 497 | special | x_log_y | 1 thread | 1e5 | 0.98 | scipy |
| 498 | array | expm1 float64 | 1 thread | 1e6 | 0.98 | numexpr |
| 499 | linalg | lu packed | 1 thread | 64 | 0.98 | scipy |
| 500 | array | meshgrid two vectors | 1 thread | 1e7 | 0.98 | numpy |
| 501 | array | expm1 float64 | 1 thread | 1e7 | 0.98 | numexpr |
| 502 | linalg | sqrtm | 1 thread | 64 | 0.98 | scipy |
| 503 | array | atan float32 | 1 thread | 1e5 | 0.98 | numpy |
| 504 | sparse | solve positive_definite | 1 thread | 100 | 0.98 | cholmod |
| 505 | array | atan2 float64 | 1 thread | 1e6 | 0.98 | numexpr |
| 506 | sparse | to_dense | 10 threads | 1e3 | 0.98 | scipy |
| 507 | special | log_beta | 1 thread | 1e3 | 0.98 | scipy |
| 508 | array | astype float64 to complex128 | 1 thread | 1e7 | 0.98 | numpy |
| 509 | linalg | cholesky | 10 threads | 1024 | 0.98 | scipy |
| 510 | strings | hash | 1 thread | 1e6 | 0.98 | polars |
| 511 | array | cosh float64 | 1 thread | 1e4 | 0.98 | numexpr |
| 512 | array | log2 float64 | 1 thread | 1e7 | 0.98 | numpy |
| 513 | special | bessel_y 0 | 1 thread | 10 | 0.98 | scipy |
| 514 | sparse | sparse times sparse | 1 thread | 1e5 | 0.98 | scipy |
| 515 | random | permutation | 1 thread | 1e6 | 0.98 | numpy_pcg64 |
| 516 | sparse | matrix vector | 1 thread | 1e6 | 0.98 | scipy |
| 517 | array | atan float64 | 1 thread | 1e7 | 0.98 | numpy |
| 518 | linalg | cholesky complex128 | 10 threads | 256 | 0.98 | scipy |
| 519 | array | sin float64 | 1 thread | 1e4 | 0.98 | numexpr |
| 520 | special | bessel_y 0 | 10 threads | 10 | 0.98 | scipy |
| 521 | linalg | cholesky complex128 | 1 thread | 256 | 0.98 | scipy |
| 522 | array | minimum float64 | 10 threads | 1e5 | 0.98 | numpy |
| 523 | array | zeros then write | 1 thread | 1e6 | 0.98 | numpy |
| 524 | array | atan float32 | 1 thread | 1e7 | 0.98 | numpy |
| 525 | array | acos float64 | 1 thread | 1e5 | 0.98 | numpy |
| 526 | sparse | trace | 1 thread | 1e5 | 0.98 | scipy |
| 527 | linalg | eig hermitian generalized | 10 threads | 256 | 0.98 | scipy |
| 528 | strings | string to float64 | 1 thread | 1e3 | 0.98 | polars |
| 529 | array | matmul complex64 | 10 threads | 4096 | 0.98 | numpy |
| 530 | array | atan float64 | 1 thread | 1e6 | 0.98 | numexpr |
| 531 | strings | string to float64 | 1 thread | 1e6 | 0.98 | polars |
| 532 | sparse | from_diagonals | 1 thread | 1e5 | 0.98 | scipy |
| 533 | special | zeta hurwitz | 1 thread | 1e7 | 0.98 | scipy |
| 534 | array | einsum ij->j | 1 thread | 4096 | 0.98 | numpy |
| 535 | array | cosh float64 | 1 thread | 1e6 | 0.98 | numpy |
| 536 | array | atan float64 | 10 threads | 1e7 | 0.98 | numexpr |
| 537 | special | erfc | 1 thread | 1e3 | 0.98 | scipy |
| 538 | array | sin float64 | 1 thread | 1e6 | 0.98 | numexpr |
| 539 | array | + complex64 | 10 threads | 1e5 | 0.98 | numpy |
| 540 | array | / float64 | 1 thread | 1e5 | 0.98 | numpy |
| 541 | array | bincount weights | 10 threads | 1e3 | 0.98 | numpy |
| 542 | array | sinh float64 | 1 thread | 1e5 | 0.98 | numpy |
| 543 | array | astype float32 to float64 | 10 threads | 1e5 | 0.98 | numpy |
| 544 | linalg | matrix_norm 1 | 10 threads | 256 | 0.98 | numpy |
| 545 | array | gather int64 indices | 1 thread | 1e5 | 0.98 | numpy |
| 546 | linalg | cholesky | 1 thread | 1024 | 0.98 | scipy |
| 547 | array | searchsorted float64 right | 10 threads | 1e7 | 0.98 | numpy |
| 548 | array | expm1 float64 | 10 threads | 1e7 | 0.98 | numexpr |
| 549 | special | zeta hurwitz | 1 thread | 1e6 | 0.98 | scipy |
| 550 | array | cosh float64 | 1 thread | 1e7 | 0.98 | numpy |
| 551 | special | erfc | 10 threads | 1e3 | 0.98 | scipy |
| 552 | sparse | matrix_norm fro | 10 threads | 1e5 | 0.98 | scipy |
| 553 | array | atan float32 | 1 thread | 1e5 | 0.98 | numexpr |
| 554 | linalg | eig hermitian index_range | 1 thread | 256 | 0.98 | scipy |
| 555 | linalg | matrix_power 5 | 10 threads | 2048 | 0.98 | numpy |
| 556 | array | cosh float64 | 1 thread | 1e4 | 0.99 | numpy |
| 557 | array | nextafter float64 | 1 thread | 1e6 | 0.99 | numpy |
| 558 | array | cosh float64 | 10 threads | 1e7 | 0.99 | numexpr |
| 559 | array | cosh float64 | 1 thread | 1e5 | 0.99 | numpy |
| 560 | array | isnan float64 | 1 thread | 1e5 | 0.99 | numpy |
| 561 | array | nextafter float64 | 1 thread | 1e7 | 0.99 | numpy |
| 562 | random | permutation of columns independent | 1 thread | 1e7 | 0.99 | numpy_sfc64 |
| 563 | array | asinh float64 | 10 threads | 1e3 | 0.99 | numpy |
| 564 | special | bessel_y 1 | 10 threads | 10 | 0.99 | scipy |
| 565 | sparse | to_dense | 1 thread | 1e3 | 0.99 | scipy |
| 566 | linalg | null_space | 10 threads | 64 | 0.99 | scipy |
| 567 | array | atan float64 | 1 thread | 1e6 | 0.99 | numpy |
| 568 | array | * complex64 | 1 thread | 1e5 | 0.99 | numpy |
| 569 | linalg | svd batch 16x16 | 1 thread | 1e4 | 0.99 | numpy |
| 570 | array | atan2 float64 | 1 thread | 1e7 | 0.99 | numexpr |
| 571 | linalg | eig hermitian index_range | 1 thread | 1024 | 0.99 | scipy |
| 572 | array | + float32 float64 | 10 threads | 1e7 | 0.99 | numexpr |
| 573 | array | maximum float64 out | 1 thread | 1e7 | 0.99 | numpy |
| 574 | array | matmul float32 | 1 thread | 4096 | 0.99 | numpy |
| 575 | array | matmul float64 | 10 threads | 4096 | 0.99 | numpy |
| 576 | array | * complex128 | 1 thread | 1e3 | 0.99 | numpy |
| 577 | array | asin float64 | 1 thread | 1e6 | 0.99 | numpy |
| 578 | sparse | diagonal | 1 thread | 1e5 | 0.99 | scipy |
| 579 | array | stack eight vectors | 10 threads | 1e5 | 0.99 | numpy |
| 580 | array | log2 float64 | 10 threads | 1e7 | 0.99 | numexpr |
| 581 | array | arange | 1 thread | 1e5 | 0.99 | numpy |
| 582 | array | sinh float64 | 1 thread | 1e7 | 0.99 | numpy |
| 583 | array | exp float64 out | 1 thread | 1e5 | 0.99 | numexpr |
| 584 | linalg | eig general values | 1 thread | 256 | 0.99 | numpy |
| 585 | linalg | eig general | 1 thread | 1024 | 0.99 | numpy |
| 586 | special | erfc out | 10 threads | 1e3 | 0.99 | scipy |
| 587 | array | matmul float64 tall-skinny | 1 thread | 1e4 | 0.99 | numpy |
| 588 | linalg | svd full | 10 threads | 64 | 0.99 | scipy |
| 589 | array | sinh float64 | 1 thread | 1e6 | 0.99 | numpy |
| 590 | array | log2 float64 | 1 thread | 1e7 | 0.99 | numexpr |
| 591 | linalg | eig general | 10 threads | 1024 | 0.99 | numpy |
| 592 | linalg | cholesky float32 | 10 threads | 256 | 0.99 | scipy |
| 593 | linalg | lu | 1 thread | 64 | 0.99 | scipy |
| 594 | special | erfc scaled | 1 thread | 1e3 | 0.99 | scipy |
| 595 | linalg | eig general | 1 thread | 64 | 0.99 | numpy |
| 596 | array | exp float64 strided | 1 thread | 1e7 | 0.99 | numexpr |
| 597 | linalg | solve complex128 | 10 threads | 64 | 0.99 | numpy |
| 598 | linalg | matrix_power 5 | 1 thread | 4096 | 0.99 | numpy |
| 599 | linalg | schur | 1 thread | 256 | 0.99 | scipy |
| 600 | linalg | svd complex128 | 1 thread | 64 | 0.99 | scipy |
| 601 | array | asin float64 | 1 thread | 1e7 | 0.99 | numpy |
| 602 | linalg | svd complex128 | 10 threads | 64 | 0.99 | scipy |
| 603 | strings | hash | 1 thread | 1e7 | 0.99 | polars |
| 604 | array | ceil float64 | 1 thread | 1e7 | 0.99 | numpy |
| 605 | array | concat 100 pieces | 10 threads | 1e6 | 0.99 | numpy |
| 606 | array | exp float64 | 1 thread | 1e6 | 0.99 | numexpr |
| 607 | linalg | solve complex128 | 1 thread | 64 | 0.99 | numpy |
| 608 | array | asin float64 | 1 thread | 1e4 | 0.99 | numexpr |
| 609 | strings | lexical_argsort string and int64 keys | 10 threads | 10 | 0.99 | numpy |
| 610 | linalg | cholesky F-order | 1 thread | 2048 | 0.99 | scipy |
| 611 | array | conj complex128 | 1 thread | 1e6 | 0.99 | numpy |
| 612 | array | clip float64 | 1 thread | 1e5 | 0.99 | numpy |
| 613 | array | einsum ij,jk->ik | 10 threads | 256 | 0.99 | numpy |
| 614 | strings | find no match long texts | 10 threads | 1e4 | 0.99 | polars |
| 615 | strings | split on white space | 1 thread | 1e4 | 0.99 | pyarrow |
| 616 | array | partition float64 near the end | 1 thread | 1e3 | 0.99 | numpy |
| 617 | linalg | lu packed | 1 thread | 256 | 0.99 | scipy |
| 618 | special | erfc out | 1 thread | 1e3 | 0.99 | scipy |
| 619 | linalg | svd complex128 | 1 thread | 64 | 0.99 | numpy |
| 620 | array | log float64 | 1 thread | 1e7 | 0.99 | numpy |
| 621 | linalg | eig_tridiagonal | 1 thread | 100 | 0.99 | scipy |
| 622 | special | bessel_j 0 | 1 thread | 10 | 0.99 | scipy |
| 623 | array | stack eight vectors | 1 thread | 1e7 | 0.99 | numpy |
| 624 | array | + complex128 | 1 thread | 1e6 | 0.99 | numpy |
| 625 | linalg | cholesky pivoting | 10 threads | 256 | 0.99 | scipy |
| 626 | array | rint float64 | 1 thread | 1e6 | 0.99 | numpy |
| 627 | array | sinh float64 | 1 thread | 1e4 | 0.99 | numexpr |
| 628 | linalg | cholesky float32 | 10 threads | 2048 | 0.99 | scipy |
| 629 | array | asinh float64 | 1 thread | 1e3 | 0.99 | numpy |
| 630 | special | x_log1p_y | 1 thread | 1e6 | 0.99 | scipy |
| 631 | special | zeta hurwitz | 1 thread | 1e5 | 0.99 | scipy |
| 632 | array | exp float64 strided | 10 threads | 1e7 | 0.99 | numexpr |
| 633 | array | matmul float64 | 10 threads | 2048 | 0.99 | numpy |
| 634 | array | exp float64 | 1 thread | 1e7 | 0.99 | numexpr |
| 635 | special | erfc scaled | 10 threads | 1e3 | 0.99 | scipy |
| 636 | linalg | solve transpose | 10 threads | 1024 | 0.99 | numpy |
| 637 | array | sinh float64 | 1 thread | 1e6 | 0.99 | numexpr |
| 638 | linalg | eig_tridiagonal | 10 threads | 100 | 0.99 | scipy |
| 639 | linalg | qr complex128 | 10 threads | 64 | 0.99 | scipy |
| 640 | array | rint float64 | 1 thread | 1e7 | 0.99 | numpy |
| 641 | array | mask select | 1 thread | 10 | 0.99 | numpy |
| 642 | linalg | eig hermitian index_range | 10 threads | 1024 | 0.99 | scipy |
| 643 | special | x_log1p_y | 1 thread | 1e7 | 0.99 | scipy |
| 644 | array | cbrt float64 | 1 thread | 1e7 | 0.99 | numpy |
| 645 | linalg | solve complex128 | 10 threads | 1024 | 0.99 | numpy |
| 646 | array | maximum float64 | 1 thread | 1e7 | 0.99 | numpy |
| 647 | array | astype float64 to complex128 | 1 thread | 1e6 | 0.99 | numpy |
| 648 | random | integers int32 | 1 thread | 1e5 | 0.99 | numpy_sfc64 |
