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
Pro, release build, after eight optimization passes, the final review and the cases it added, with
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
`strings/length bytes` against pyarrow: pystat reads 16-byte string views and writes int64
lengths, about three times the memory traffic of Arrow's int32 offsets and int32 output.
`linalg/eig_tridiagonal` with vectors near 10^3: new arrays are always C-contiguous, so the
column-major eigenvectors from LAPACK are transposed, while scipy returns them F-ordered.

## Summary

| Module | Cases | Below 1.0 in a condition | 1.0 to 1.2 at worst | After pass 7 | Cases overhauled | After review 2 | After pass 6 | After pass 5 | After passes 2 to 4 | After pass 1 | Before |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| array | 291 | 6 | 41 | 11 / 41 | 41 / 55 | 5 / 5 | 4 / 7 | 4 / 7 | 5 / 24 | 23 / 44 | 64 / 43 |
| fft | 53 | 0 | 0 | 1 / 1 | 14 / 3 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 2 | 5 / 3 |
| linalg | 116 | 1 | 29 | 4 / 25 | 9 / 58 | 0 / 8 | 0 / 8 | 0 / 8 | 0 / 8 | 2 / 12 | 3 / 10 |
| random | 19 | 0 | 0 | 0 / 0 | 2 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 4 / 4 |
| sparse | 86 | 0 | 6 | 1 / 7 | 6 / 10 | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 2 | 2 / 4 | 10 / 4 |
| special | 88 | 2 | 11 | 3 / 17 | 29 / 22 | 2 / 12 | 2 / 12 | 7 / 10 | 15 / 9 | 36 / 7 | 41 / 3 |
| strings | 53 | 0 | 2 | 0 / 2 | 3 / 5 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 2 | 21 / 3 |

## Below 1.0 (12 rows), slowest first

| # | Module | Case | Condition | Ratio | Comparator | Ratio per size |
|---:|---|---|---|---:|---|---|
| 1 | special | hyp2f1 | 1 thread | 0.67 | scipy | 10: 0.61, 1e3: 0.72, 1e4: 0.71, 1e5: 0.65, 1e6: 0.66 |
| 2 | array | astype float64 to int32 | 1 thread | 0.92 | numpy | 10: 0.60, 1e3: 0.87, 1e4: 1.04, 1e5: 1.03, 1e6: 1.04, 1e7: 1.02 |
| 3 | array | einsum ij->j | 1 thread | 0.93 | numpy | 8: 1.64, 64: 1.99, 256: 0.86, 1024: 0.55, 2048: 0.42, 4096: 0.98 |
| 4 | array | astype float64 to uint8 | 1 thread | 0.93 | numpy | 10: 0.61, 1e3: 0.87, 1e4: 1.06, 1e5: 1.04, 1e6: 1.07, 1e7: 1.07 |
| 5 | array | scalar exp | 1 thread | 0.94 | math | 1: 0.94 |
| 6 | array | scalar exp | 10 threads | 0.96 | math | 1: 0.96 |
| 7 | special | erf scalar against math | 10 threads | 0.97 | math | 1: 0.97 |
| 8 | special | erf scalar against math | 1 thread | 0.98 | math | 1: 0.98 |
| 9 | array | scalar sin | 1 thread | 0.98 | math | 1: 0.98 |
| 10 | array | scalar sin | 10 threads | 0.99 | math | 1: 0.99 |
| 11 | linalg | eig hermitian batch 64x64 | 1 thread | 0.99 | numpy | 10: 0.99, 100: 0.98, 1e3: 0.99 |
| 12 | array | to_numpy | 10 threads | 0.99 | numpy | 10: 0.99, 1e3: 0.97, 1e4: 0.99, 1e5: 1.00, 1e6: 1.00, 1e7: 0.99 |

## Between 1.0 and 1.2 (118 rows)

| # | Module | Case | Condition | Ratio | Comparator | Ratio per size |
|---:|---|---|---|---:|---|---|
| 1 | array | to_numpy | 1 thread | 1.00 | numpy | 10: 1.00, 1e3: 1.00, 1e4: 1.00, 1e5: 1.00, 1e6: 0.99, 1e7: 1.00 |
| 2 | array | scalar atan2 | 1 thread | 1.00 | math | 1: 1.00 |
| 3 | array | scalar exp complex | 10 threads | 1.00 | cmath | 1: 1.00 |
| 4 | linalg | svd batch 64x64 | 1 thread | 1.01 | numpy | 10: 1.01, 100: 1.00, 1e3: 1.00 |
| 5 | linalg | svd batch 16x16 | 1 thread | 1.01 | numpy | 10: 1.04, 1e3: 0.99, 1e4: 0.99 |
| 6 | array | astype float64 to int64 | 1 thread | 1.01 | numpy | 10: 0.61, 1e3: 0.92, 1e4: 1.16, 1e5: 1.16, 1e6: 1.19, 1e7: 1.16 |
| 7 | linalg | eig hermitian batch 16x16 | 1 thread | 1.01 | numpy | 10: 1.03, 1e3: 1.00, 1e4: 1.00 |
| 8 | linalg | eig general | 10 threads | 1.02 | numpy, scipy 1.04 | 8: 1.15, 64: 0.99, 256: 0.97, 1024: 0.98 |
| 9 | array | scalar sqrt | 1 thread | 1.02 | math | 1: 1.02 |
| 10 | linalg | eig general | 1 thread | 1.03 | numpy, scipy 1.04 | 8: 1.18, 64: 0.99, 256: 0.97, 1024: 0.97 |
| 11 | array | scalar sqrt | 10 threads | 1.03 | math | 1: 1.03 |
| 12 | linalg | svd complex128 | 1 thread | 1.03 | scipy, numpy 1.04 | 8: 1.17, 64: 0.98, 256: 1.00, 1024: 1.00, 2048: 1.01 |
| 13 | array | scalar exp complex | 1 thread | 1.03 | cmath | 1: 1.03 |
| 14 | linalg | svd complex128 | 10 threads | 1.04 | scipy, numpy 1.05 | 8: 1.16, 64: 0.99, 256: 1.01, 1024: 1.03, 2048: 1.01 |
| 15 | array | scalar atan2 | 10 threads | 1.05 | math | 1: 1.05 |
| 16 | linalg | svd full | 1 thread | 1.05 | scipy, numpy 1.07 | 8: 1.15, 64: 1.00, 256: 1.04, 1024: 1.05, 2048: 1.01 |
| 17 | linalg | svd full | 10 threads | 1.05 | scipy, numpy 1.08 | 8: 1.14, 64: 0.99, 256: 1.02, 1024: 1.06, 2048: 1.04 |
| 18 | special | x_log_y | 1 thread | 1.06 | scipy | 10: 1.54, 1e3: 1.01, 1e4: 1.00, 1e5: 0.98, 1e6: 0.96, 1e7: 0.96 |
| 19 | linalg | det batch 64x64 | 1 thread | 1.06 | numpy | 10: 1.07, 100: 1.06, 1e3: 1.05 |
| 20 | linalg | eig general values | 1 thread | 1.07 | numpy, scipy 1.11 | 8: 1.31, 64: 1.01, 256: 0.99, 1024: 0.99 |
| 21 | array | bincount weights | 1 thread | 1.07 | numpy | 10: 1.52, 1e3: 1.02, 1e4: 0.92, 1e5: 0.99, 1e6: 1.08, 1e7: 0.97 |
| 22 | special | x_log1p_y | 1 thread | 1.07 | scipy | 10: 1.48, 1e3: 1.04, 1e4: 1.01, 1e5: 1.00, 1e6: 0.99, 1e7: 0.99 |
| 23 | linalg | qr complex128 | 1 thread | 1.08 | scipy | 8: 1.32, 64: 1.00, 256: 1.05, 1024: 1.02, 2048: 1.02 |
| 24 | array | atan2 float64 | 1 thread | 1.08 | numpy | 10: 1.68, 1e3: 1.07, 1e4: 1.05, 1e5: 0.92, 1e6: 0.97, 1e7: 0.95 |
| 25 | linalg | eig general values | 10 threads | 1.08 | numpy, scipy 1.13 | 8: 1.36, 64: 1.00, 256: 1.01, 1024: 1.00 |
| 26 | linalg | qr complex128 | 10 threads | 1.08 | scipy | 8: 1.32, 64: 1.00, 256: 1.02, 1024: 1.05, 2048: 1.06 |
| 27 | special | log_gamma | 1 thread | 1.09 | scipy | 10: 1.27, 1e3: 0.89, 1e4: 0.92, 1e5: 1.19, 1e6: 1.15, 1e7: 1.15 |
| 28 | linalg | least_squares svd | 1 thread | 1.09 | numpy | 8: 1.44, 64: 1.02, 256: 1.01, 1024: 1.00, 2048: 1.03 |
| 29 | linalg | least_squares svd | 10 threads | 1.10 | numpy | 8: 1.45, 64: 1.02, 256: 1.01, 1024: 1.01, 2048: 1.04 |
| 30 | linalg | det batch 16x16 | 1 thread | 1.10 | numpy | 10: 1.19, 1e3: 1.06, 1e4: 1.06 |
| 31 | special | bessel_y | 1 thread | 1.10 | scipy | 10: 1.48, 1e3: 1.02, 1e4: 1.04, 1e5: 1.02, 1e6: 1.02 |
| 32 | special | erfc | 1 thread | 1.10 | scipy | 10: 1.24, 1e3: 0.98, 1e4: 1.05, 1e5: 1.11, 1e6: 1.13, 1e7: 1.14 |
| 33 | array | bincount weights | 10 threads | 1.11 | numpy | 10: 1.64, 1e3: 1.01, 1e4: 0.93, 1e5: 0.99, 1e6: 1.13, 1e7: 1.06 |
| 34 | array | cosh float64 | 1 thread | 1.11 | numpy | 10: 1.94, 1e3: 1.03, 1e4: 1.00, 1e5: 0.99, 1e6: 0.97, 1e7: 0.97 |
| 35 | special | zeta hurwitz | 1 thread | 1.11 | scipy | 10: 0.92, 1e3: 1.42, 1e4: 1.43, 1e5: 1.01, 1e6: 0.99, 1e7: 0.99 |
| 36 | linalg | sqrtm | 1 thread | 1.11 | scipy | 8: 1.29, 64: 0.98, 256: 0.96, 1024: 1.24 |
| 37 | linalg | svd values | 10 threads | 1.11 | numpy, scipy 1.13 | 8: 1.59, 64: 1.02, 256: 1.01, 1024: 1.00, 2048: 1.04 |
| 38 | array | exp float64 strided | 1 thread | 1.11 | numpy | 10: 1.83, 1e3: 1.04, 1e4: 1.01, 1e5: 1.00, 1e6: 0.98, 1e7: 0.99 |
| 39 | linalg | svd values | 1 thread | 1.11 | numpy, scipy 1.13 | 8: 1.60, 64: 1.01, 256: 1.01, 1024: 1.00, 2048: 1.03 |
| 40 | special | erfc_inv | 1 thread | 1.12 | scipy | 10: 1.26, 1e3: 1.10, 1e4: 1.11, 1e5: 1.08, 1e6: 1.08, 1e7: 1.08 |
| 41 | special | erfc out | 1 thread | 1.12 | scipy | 10: 1.30, 1e3: 0.98, 1e4: 1.07, 1e5: 1.11, 1e6: 1.14, 1e7: 1.14 |
| 42 | array | sinh float64 | 1 thread | 1.12 | numpy | 10: 1.97, 1e3: 1.03, 1e4: 1.01, 1e5: 1.00, 1e6: 0.98, 1e7: 0.98 |
| 43 | array | * complex128 | 1 thread | 1.12 | numpy | 10: 2.31, 1e3: 0.98, 1e4: 1.02, 1e5: 0.91, 1e6: 0.97, 1e7: 0.96 |
| 44 | linalg | eig hermitian | 10 threads | 1.12 | numpy | 8: 1.54, 64: 1.00, 256: 1.05, 1024: 1.05, 2048: 1.04 |
| 45 | array | acosh float64 | 1 thread | 1.13 | numpy | 10: 1.92, 1e3: 1.04, 1e4: 1.01, 1e5: 1.01, 1e6: 1.00, 1e7: 1.00 |
| 46 | linalg | eig hermitian | 1 thread | 1.13 | numpy | 8: 1.59, 64: 1.00, 256: 1.05, 1024: 1.05, 2048: 1.04 |
| 47 | array | atan float64 | 1 thread | 1.13 | numpy | 10: 1.90, 1e3: 1.07, 1e4: 1.04, 1e5: 0.97, 1e6: 0.99, 1e7: 0.99 |
| 48 | array | gather int64 indices | 1 thread | 1.13 | numpy | 10: 1.53, 1e3: 1.07, 1e4: 1.10, 1e5: 1.02, 1e6: 1.00, 1e7: 1.11 |
| 49 | array | atan float32 | 1 thread | 1.13 | numpy | 10: 2.06, 1e3: 1.05, 1e4: 1.00, 1e5: 0.98, 1e6: 0.98, 1e7: 0.98 |
| 50 | array | log1p float64 | 1 thread | 1.13 | numpy | 10: 1.94, 1e3: 1.04, 1e4: 1.01, 1e5: 1.00, 1e6: 1.00, 1e7: 1.00 |
| 51 | array | log2 float64 | 1 thread | 1.13 | numpy | 10: 2.00, 1e3: 1.06, 1e4: 1.00, 1e5: 1.00, 1e6: 1.00, 1e7: 1.00 |
| 52 | linalg | qz | 10 threads | 1.13 | scipy | 8: 1.59, 32: 1.04, 128: 1.00, 256: 0.99 |
| 53 | array | log float32 | 1 thread | 1.13 | numpy | 10: 1.97, 1e3: 1.07, 1e4: 1.01, 1e5: 1.00, 1e6: 1.00, 1e7: 1.00 |
| 54 | linalg | qr complete | 1 thread | 1.13 | scipy | 8: 1.55, 64: 1.00, 256: 1.06, 1024: 1.11, 2048: 1.02 |
| 55 | array | acos float64 | 1 thread | 1.13 | numpy | 10: 1.95, 1e3: 1.09, 1e4: 1.09, 1e5: 0.98, 1e6: 0.97, 1e7: 0.97 |
| 56 | linalg | cholesky pivoting | 1 thread | 1.13 | scipy | 8: 1.71, 64: 1.02, 256: 1.01, 1024: 1.01, 2048: 1.06 |
| 57 | sparse | sparse times sparse | 1 thread | 1.14 | scipy | 100: 1.74, 1e4: 0.94, 1e5: 0.98, 1e6: 1.03 |
| 58 | array | exp float64 out | 1 thread | 1.14 | numpy | 10: 1.90, 1e3: 1.07, 1e4: 1.00, 1e5: 1.08, 1e6: 1.00, 1e7: 0.98 |
| 59 | array | asarray from DLPack | 10 threads | 1.14 | numpy | 10: 1.13, 1e3: 1.13, 1e4: 1.15, 1e5: 1.13, 1e6: 1.13, 1e7: 1.14 |
| 60 | array | cbrt float64 | 1 thread | 1.14 | numpy | 10: 2.05, 1e3: 1.06, 1e4: 1.00, 1e5: 1.00, 1e6: 1.00, 1e7: 1.00 |
| 61 | array | log float64 | 1 thread | 1.14 | numpy | 10: 2.03, 1e3: 1.07, 1e4: 1.00, 1e5: 1.00, 1e6: 1.00, 1e7: 1.01 |
| 62 | linalg | qz | 1 thread | 1.14 | scipy | 8: 1.59, 32: 1.04, 128: 1.00, 256: 1.01 |
| 63 | special | log_beta | 1 thread | 1.14 | scipy | 10: 0.97, 1e3: 0.98, 1e4: 1.26, 1e5: 1.23, 1e6: 1.23, 1e7: 1.22 |
| 64 | array | exp float64 | 1 thread | 1.14 | numpy | 10: 2.00, 1e3: 1.07, 1e4: 1.02, 1e5: 1.05, 1e6: 1.01, 1e7: 0.97 |
| 65 | array | expm1 float64 | 1 thread | 1.14 | numpy | 10: 1.96, 1e3: 1.05, 1e4: 1.00, 1e5: 1.00, 1e6: 1.01, 1e7: 1.07 |
| 66 | special | erfc float32 | 1 thread | 1.14 | scipy | 10: 1.23, 1e3: 1.04, 1e4: 1.09, 1e5: 1.16, 1e6: 1.18, 1e7: 1.18 |
| 67 | linalg | sqrtm | 10 threads | 1.15 | scipy | 8: 1.29, 64: 0.99, 256: 1.05, 1024: 1.28 |
| 68 | linalg | eig hermitian values | 1 thread | 1.15 | numpy | 8: 1.93, 64: 1.01, 256: 1.02, 1024: 1.00, 2048: 1.02 |
| 69 | array | maximum float64 | 1 thread | 1.15 | numpy | 10: 2.25, 1e3: 1.34, 1e4: 1.07, 1e5: 0.72, 1e6: 1.00, 1e7: 1.00 |
| 70 | array | asin float64 | 1 thread | 1.15 | numpy | 10: 1.97, 1e3: 1.07, 1e4: 1.08, 1e5: 1.06, 1e6: 0.98, 1e7: 0.98 |
| 71 | array | maximum float64 out | 1 thread | 1.15 | numpy | 10: 2.29, 1e3: 1.38, 1e4: 1.06, 1e5: 0.71, 1e6: 1.00, 1e7: 0.99 |
| 72 | linalg | qr complete | 10 threads | 1.15 | scipy | 8: 1.50, 64: 1.01, 256: 1.06, 1024: 1.15, 2048: 1.11 |
| 73 | linalg | eig hermitian values | 10 threads | 1.16 | numpy | 8: 1.97, 64: 1.01, 256: 1.01, 1024: 1.00, 2048: 1.02 |
| 74 | sparse | factorize qr | 1 thread | 1.16 | spqr | 10: 1.09, 30: 1.19, 100: 1.18, 200: 1.16 |
| 75 | array | cos float64 | 1 thread | 1.16 | numpy | 10: 2.14, 1e3: 1.10, 1e4: 1.04, 1e5: 1.00, 1e6: 0.99, 1e7: 0.98 |
| 76 | linalg | cond | 10 threads | 1.16 | numpy | 8: 2.03, 64: 1.04, 256: 1.02, 1024: 1.02, 2048: 0.95 |
| 77 | array | sin float64 | 1 thread | 1.16 | numpy | 10: 2.00, 1e3: 1.11, 1e4: 1.06, 1e5: 1.02, 1e6: 1.00, 1e7: 1.01 |
| 78 | array | asarray from DLPack | 1 thread | 1.16 | numpy | 10: 1.16, 1e3: 1.18, 1e4: 1.16, 1e5: 1.15, 1e6: 1.15, 1e7: 1.16 |
| 79 | linalg | eig hermitian generalized | 10 threads | 1.16 | scipy | 8: 2.13, 64: 1.00, 256: 0.98, 1024: 0.99, 2048: 1.02 |
| 80 | linalg | qr pivoting | 1 thread | 1.16 | scipy | 8: 1.55, 64: 1.02, 256: 1.12, 1024: 1.13, 2048: 1.06 |
| 81 | special | si and ci | 1 thread | 1.17 | scipy | 10: 1.56, 1e3: 0.87, 1e4: 1.00, 1e5: 1.21, 1e6: 1.24, 1e7: 1.24 |
| 82 | linalg | solve batch 64x64 | 1 thread | 1.17 | numpy | 10: 1.17, 100: 1.15, 1e3: 1.18 |
| 83 | array | concat 100 pieces | 1 thread | 1.17 | numpy | 10: 1.34, 1e3: 1.35, 1e4: 1.11, 1e5: 1.24, 1e6: 1.02, 1e7: 0.99 |
| 84 | linalg | cholesky pivoting | 10 threads | 1.17 | scipy | 8: 1.55, 64: 1.02, 256: 1.01, 1024: 1.09, 2048: 1.26 |
| 85 | linalg | solve_riccati discrete | 1 thread | 1.17 | scipy | 8: 1.73, 32: 1.05, 64: 1.02, 128: 1.02 |
| 86 | sparse | solve positive_definite | 1 thread | 1.17 | cholmod | 10: 1.93, 30: 0.86, 100: 1.04, 200: 1.09, 400: 1.15 |
| 87 | array | concat 100 pieces | 10 threads | 1.17 | numpy | 10: 1.37, 1e3: 1.44, 1e4: 1.14, 1e5: 1.13, 1e6: 1.01, 1e7: 1.00 |
| 88 | linalg | solve_riccati discrete | 10 threads | 1.17 | scipy | 8: 1.75, 32: 1.06, 64: 1.01, 128: 1.01 |
| 89 | linalg | eig hermitian generalized | 1 thread | 1.17 | scipy | 8: 2.13, 64: 1.02, 256: 1.01, 1024: 1.00, 2048: 1.01 |
| 90 | array | tanh complex128 | 1 thread | 1.17 | numpy | 10: 1.48, 1e3: 1.07, 1e4: 1.12, 1e5: 1.13, 1e6: 1.13, 1e7: 1.14 |
| 91 | linalg | solve_sylvester | 10 threads | 1.17 | scipy | 8: 1.54, 64: 1.02, 256: 1.06, 512: 1.15 |
| 92 | linalg | solve_sylvester | 1 thread | 1.17 | scipy | 8: 1.51, 64: 1.03, 256: 1.06, 512: 1.16 |
| 93 | sparse | solve hermitian | 10 threads | 1.18 | cholmod | 10: 1.30, 30: 0.68, 100: 0.94, 200: 1.37, 400: 1.98 |
| 94 | linalg | cond | 1 thread | 1.18 | numpy | 8: 2.08, 64: 1.03, 256: 1.01, 1024: 1.01, 2048: 1.02 |
| 95 | array | matmul float64 transposed | 1 thread | 1.18 | numpy | 8: 2.55, 64: 1.18, 256: 0.89, 1024: 1.01, 2048: 0.99, 4096: 0.99 |
| 96 | array | matmul float64 transposed | 10 threads | 1.18 | numpy | 8: 2.52, 64: 1.19, 256: 0.88, 1024: 1.01, 2048: 1.01, 4096: 1.00 |
| 97 | linalg | schur | 1 thread | 1.18 | scipy | 8: 1.78, 64: 1.01, 256: 0.99, 1024: 1.08 |
| 98 | sparse | solve hermitian | 1 thread | 1.18 | cholmod | 10: 1.32, 30: 0.67, 100: 0.93, 200: 1.40, 400: 1.98 |
| 99 | array | nextafter float64 | 1 thread | 1.18 | numpy | 10: 1.93, 1e3: 1.14, 1e4: 1.31, 1e5: 0.98, 1e6: 0.97, 1e7: 0.99 |
| 100 | array | scatter int64 indices | 10 threads | 1.18 | numpy | 10: 2.04, 1e3: 1.50, 1e4: 1.24, 1e5: 0.64, 1e6: 1.09, 1e7: 1.03 |
| 101 | linalg | solve_lyapunov | 1 thread | 1.18 | scipy | 8: 1.81, 64: 1.00, 256: 1.00, 512: 1.08 |
| 102 | array | log10 float64 | 1 thread | 1.18 | numpy | 10: 2.01, 1e3: 1.11, 1e4: 1.06, 1e5: 1.06, 1e6: 1.05, 1e7: 1.06 |
| 103 | array | matmul complex128 | 10 threads | 1.19 | numpy | 8: 3.26, 64: 1.06, 256: 0.95, 1024: 0.98, 2048: 1.00, 4096: 0.87 |
| 104 | array | / float64 | 1 thread | 1.19 | numpy | 10: 2.23, 1e3: 1.52, 1e4: 1.01, 1e5: 0.80, 1e6: 1.01, 1e7: 1.00 |
| 105 | linalg | schur | 10 threads | 1.19 | scipy | 8: 1.83, 64: 1.01, 256: 0.99, 1024: 1.09 |
| 106 | strings | normalize NFKD | 1 thread | 1.19 | pyarrow | 10: 2.40, 1e3: 1.03, 1e4: 1.06, 1e5: 1.05, 1e6: 1.00, 1e7: 1.04 |
| 107 | array | conj complex128 | 1 thread | 1.19 | numpy | 10: 2.59, 1e3: 1.46, 1e4: 0.96, 1e5: 0.80, 1e6: 0.99, 1e7: 1.00 |
| 108 | linalg | eig_tridiagonal | 1 thread | 1.20 | scipy | 10: 1.94, 100: 1.00, 1e3: 0.88 |
| 109 | array | astype float64 to float32 | 1 thread | 1.20 | numpy | 10: 2.15, 1e3: 1.71, 1e4: 1.23, 1e5: 0.74, 1e6: 0.96, 1e7: 0.90 |
| 110 | linalg | solve_lyapunov | 10 threads | 1.20 | scipy | 8: 1.84, 64: 1.02, 256: 1.01, 512: 1.07 |
| 111 | linalg | qr pivoting | 10 threads | 1.20 | scipy | 8: 1.63, 64: 1.02, 256: 1.13, 1024: 1.16, 2048: 1.13 |
| 112 | array | - float64 | 1 thread | 1.20 | numpy | 10: 2.34, 1e3: 1.73, 1e4: 0.88, 1e5: 1.01, 1e6: 0.82, 1e7: 1.01 |
| 113 | strings | length bytes | 1 thread | 1.20 | pyarrow | 10: 15.49, 1e3: 4.99, 1e4: 0.99, 1e5: 0.37, 1e6: 0.36, 1e7: 0.30 |
| 114 | linalg | qr | 1 thread | 1.20 | scipy | 8: 1.71, 64: 1.04, 256: 1.13, 1024: 1.14, 2048: 1.09 |
| 115 | sparse | factorize ldlt | 10 threads | 1.20 | cholmod | 10: 1.31, 30: 0.66, 100: 0.94, 200: 1.36, 400: 2.28 |
| 116 | sparse | factorize cholesky | 1 thread | 1.20 | cholmod | 10: 1.95, 30: 0.85, 100: 0.98, 200: 1.03, 400: 1.51 |
| 117 | linalg | cholesky batch 16x16 | 1 thread | 1.20 | numpy | 10: 1.44, 1e3: 1.09, 1e4: 1.11 |
| 118 | array | * complex64 | 1 thread | 1.20 | numpy | 10: 2.38, 1e3: 1.36, 1e4: 1.02, 1e5: 0.98, 1e6: 0.98, 1e7: 0.96 |

## Sizes below 1.0 in cases that pass on the geometric mean (486 rows)

| # | Module | Case | Condition | Size | Ratio | Comparator |
|---:|---|---|---|---:|---:|---|
| 1 | strings | length bytes | 1 thread | 1e7 | 0.30 | pyarrow |
| 2 | strings | length bytes | 1 thread | 1e6 | 0.36 | pyarrow |
| 3 | strings | length bytes | 1 thread | 1e5 | 0.37 | pyarrow |
| 4 | strings | length bytes | 10 threads | 1e5 | 0.42 | pyarrow |
| 5 | array | + float64 transposed | 10 threads | 1e7 | 0.42 | numexpr |
| 6 | array | any bool | 10 threads | 1e6 | 0.46 | numpy |
| 7 | array | all bool | 10 threads | 1e6 | 0.56 | numpy |
| 8 | linalg | solve_toeplitz | 1 thread | 256 | 0.59 | scipy |
| 9 | array | astype float64 to int64 | 10 threads | 10 | 0.59 | numpy |
| 10 | array | astype float64 to int32 | 10 threads | 10 | 0.60 | numpy |
| 11 | array | any bool axis 0 | 10 threads | 1e6 | 0.60 | numpy |
| 12 | array | astype float64 to uint8 | 10 threads | 10 | 0.60 | numpy |
| 13 | special | hyp2f1 | 10 threads | 10 | 0.61 | scipy |
| 14 | array | astype float64 to int64 | 1 thread | 10 | 0.61 | numpy |
| 15 | array | + float64 transposed | 1 thread | 1e6 | 0.63 | numexpr |
| 16 | strings | length bytes | 10 threads | 1e7 | 0.63 | pyarrow |
| 17 | array | scatter int64 indices | 10 threads | 1e5 | 0.64 | numpy |
| 18 | array | sum float32 axis 0 | 1 thread | 1e7 | 0.65 | numpy |
| 19 | sparse | select columns | 1 thread | 1e4 | 0.66 | scipy |
| 20 | sparse | factorize ldlt | 10 threads | 30 | 0.66 | cholmod |
| 21 | array | sum float64 3-D axis 1 | 1 thread | 1e7 | 0.66 | numpy |
| 22 | sparse | factorize ldlt | 1 thread | 30 | 0.67 | cholmod |
| 23 | sparse | solve hermitian | 1 thread | 30 | 0.67 | cholmod |
| 24 | array | unique float64 few distinct | 1 thread | 1e4 | 0.67 | polars |
| 25 | sparse | solve hermitian | 10 threads | 30 | 0.68 | cholmod |
| 26 | sparse | select rows csc | 1 thread | 1e4 | 0.69 | scipy |
| 27 | random | sobol | 1 thread | 1048576 | 0.69 | scipy |
| 28 | sparse | sum axis 0 | 1 thread | 1e6 | 0.70 | scipy |
| 29 | array | maximum float64 out | 1 thread | 1e5 | 0.71 | numpy |
| 30 | array | / complex128 | 1 thread | 1e6 | 0.71 | numexpr |
| 31 | array | / complex128 | 1 thread | 1e5 | 0.72 | numexpr |
| 32 | array | maximum float64 | 1 thread | 1e5 | 0.72 | numpy |
| 33 | array | abs float64 | 1 thread | 1e5 | 0.74 | numpy |
| 34 | array | floor float64 | 1 thread | 1e5 | 0.74 | numpy |
| 35 | array | trunc float64 | 1 thread | 1e5 | 0.74 | numpy |
| 36 | array | trunc float64 | 10 threads | 1e5 | 0.74 | numpy |
| 37 | array | astype float64 to float32 | 1 thread | 1e5 | 0.74 | numpy |
| 38 | array | astype int64 to int32 | 10 threads | 1e5 | 0.74 | numpy |
| 39 | array | abs float64 | 10 threads | 1e5 | 0.75 | numpy |
| 40 | array | where float64 out | 10 threads | 1e7 | 0.75 | numexpr |
| 41 | sparse | select rows csc | 1 thread | 1e5 | 0.75 | scipy |
| 42 | array | floor float64 | 10 threads | 1e5 | 0.75 | numpy |
| 43 | array | / complex128 | 1 thread | 1e7 | 0.75 | numexpr |
| 44 | array | / float64 | 10 threads | 1e5 | 0.75 | numpy |
| 45 | array | where float64 | 10 threads | 1e7 | 0.75 | numexpr |
| 46 | array | rint float64 | 1 thread | 1e5 | 0.76 | numpy |
| 47 | array | lexical_argsort two keys | 1 thread | 10 | 0.77 | numpy |
| 48 | array | maximum float64 | 10 threads | 1e5 | 0.77 | numpy |
| 49 | array | mean float64 axis 0 | 1 thread | 1e7 | 0.78 | numpy |
| 50 | array | sort float64 with nan | 1 thread | 1e3 | 0.78 | polars |
| 51 | array | sum float64 axis 0 | 1 thread | 1e7 | 0.78 | numpy |
| 52 | array | ceil float64 | 1 thread | 1e5 | 0.78 | numpy |
| 53 | array | lexical_argsort two keys | 10 threads | 10 | 0.79 | numpy |
| 54 | sparse | select columns | 1 thread | 1e5 | 0.79 | scipy |
| 55 | array | + float64 | 1 thread | 1e5 | 0.79 | numpy |
| 56 | array | eye | 1 thread | 1e7 | 0.80 | numpy |
| 57 | sparse | select columns | 10 threads | 1e4 | 0.80 | scipy |
| 58 | array | conj complex128 | 1 thread | 1e5 | 0.80 | numpy |
| 59 | special | log_add_exp | 10 threads | 1e3 | 0.80 | numpy |
| 60 | array | / float64 | 1 thread | 1e5 | 0.80 | numpy |
| 61 | array | conj complex128 | 10 threads | 1e4 | 0.80 | numpy |
| 62 | array | sort int64 | 1 thread | 1e3 | 0.81 | polars |
| 63 | array | median float64 | 1 thread | 10 | 0.81 | polars |
| 64 | array | + int64 | 10 threads | 1e5 | 0.82 | numpy |
| 65 | array | + uint8 | 1 thread | 1e5 | 0.82 | numpy |
| 66 | array | - float64 | 1 thread | 1e6 | 0.82 | numpy |
| 67 | special | log_add_exp | 1 thread | 1e3 | 0.82 | numpy |
| 68 | array | argsort float64 unstable | 1 thread | 1e3 | 0.82 | numpy |
| 69 | array | unique float64 few distinct | 10 threads | 1e4 | 0.83 | polars |
| 70 | sparse | select rows csc | 10 threads | 1e4 | 0.83 | scipy |
| 71 | array | + uint8 | 10 threads | 1e6 | 0.83 | numpy |
| 72 | array | sort float64 | 1 thread | 1e3 | 0.83 | polars |
| 73 | linalg | matrix_power 5 | 1 thread | 1024 | 0.83 | numpy |
| 74 | array | / complex128 | 1 thread | 1e4 | 0.84 | numexpr |
| 75 | array | median float64 | 10 threads | 10 | 0.84 | polars |
| 76 | array | sum float32 axis 0 | 1 thread | 1e6 | 0.84 | numpy |
| 77 | sparse | factorize cholesky | 10 threads | 30 | 0.84 | cholmod |
| 78 | array | * float32 | 1 thread | 1e5 | 0.84 | numpy |
| 79 | array | * int32 | 1 thread | 1e5 | 0.84 | numpy |
| 80 | sparse | select rows csc | 1 thread | 1e6 | 0.85 | scipy |
| 81 | array | + float32 | 1 thread | 1e5 | 0.85 | numpy |
| 82 | array | / float32 | 1 thread | 1e5 | 0.85 | numpy |
| 83 | array | maximum float64 | 10 threads | 1e4 | 0.85 | numpy |
| 84 | sparse | factorize cholesky | 1 thread | 30 | 0.85 | cholmod |
| 85 | array | + float64 transposed | 1 thread | 1e6 | 0.85 | numpy |
| 86 | array | + int32 | 1 thread | 1e5 | 0.85 | numpy |
| 87 | array | abs float32 | 1 thread | 1e5 | 0.85 | numpy |
| 88 | sparse | asformat csc | 1 thread | 1e5 | 0.85 | scipy |
| 89 | array | sin complex64 | 1 thread | 1e7 | 0.86 | numpy |
| 90 | array | astype float64 to uint8 | 10 threads | 1e3 | 0.86 | numpy |
| 91 | sparse | partial_svd | 1 thread | 200 | 0.86 | scipy |
| 92 | special | si and ci | 10 threads | 1e3 | 0.86 | scipy |
| 93 | array | expm1 float64 | 1 thread | 1e5 | 0.86 | numexpr |
| 94 | sparse | solve positive_definite | 1 thread | 30 | 0.86 | cholmod |
| 95 | array | acos complex128 | 10 threads | 1e3 | 0.86 | numpy |
| 96 | sparse | solve positive_definite | 10 threads | 30 | 0.86 | cholmod |
| 97 | array | * float32 | 10 threads | 1e5 | 0.87 | numpy |
| 98 | array | acos complex128 | 1 thread | 1e3 | 0.87 | numpy |
| 99 | sparse | sum axis 0 | 1 thread | 1e4 | 0.87 | scipy |
| 100 | sparse | sum axis 0 | 1 thread | 1e5 | 0.87 | scipy |
| 101 | array | argsort float64 unstable | 10 threads | 1e3 | 0.87 | numpy |
| 102 | array | sin complex64 | 1 thread | 1e6 | 0.87 | numpy |
| 103 | array | acosh complex128 | 10 threads | 1e3 | 0.87 | numpy |
| 104 | special | si and ci | 1 thread | 1e3 | 0.87 | scipy |
| 105 | array | max float64 axis 0 | 1 thread | 1e5 | 0.87 | numpy |
| 106 | array | max float64 axis 0 | 10 threads | 1e5 | 0.87 | numpy |
| 107 | array | matmul complex128 | 10 threads | 4096 | 0.87 | numpy |
| 108 | strings | length bytes | 1 thread | 1e6 | 0.87 | polars |
| 109 | array | matmul matrix vector | 10 threads | 1e6 | 0.87 | numpy |
| 110 | array | einsum ij->j | 10 threads | 256 | 0.87 | numpy |
| 111 | array | astype float64 to int32 | 10 threads | 1e3 | 0.87 | numpy |
| 112 | array | diff float64 | 1 thread | 1e5 | 0.88 | numpy |
| 113 | sparse | sum axis 0 | 10 threads | 1e4 | 0.88 | scipy |
| 114 | sparse | * dense row | 1 thread | 1e4 | 0.88 | scipy |
| 115 | array | - float64 | 1 thread | 1e4 | 0.88 | numpy |
| 116 | array | rint float64 | 10 threads | 1e5 | 0.88 | numpy |
| 117 | special | log_sub_exp | 1 thread | 1e6 | 0.88 | numpy |
| 118 | sparse | select columns | 1 thread | 1e6 | 0.88 | scipy |
| 119 | linalg | eig_tridiagonal | 1 thread | 1e3 | 0.88 | scipy |
| 120 | array | max float64 axis 0 | 1 thread | 1e6 | 0.88 | numpy |
| 121 | array | matmul float64 transposed | 10 threads | 256 | 0.88 | numpy |
| 122 | array | astype float32 to float64 | 10 threads | 1e5 | 0.88 | numpy |
| 123 | array | acosh complex128 | 1 thread | 1e3 | 0.88 | numpy |
| 124 | special | log_sub_exp | 1 thread | 1e5 | 0.88 | numpy |
| 125 | fft | dct type 2 axis 0 | 1 thread | 1024 | 0.89 | scipy |
| 126 | array | asinh complex128 | 10 threads | 1e3 | 0.89 | numpy |
| 127 | array | / complex128 | 1 thread | 1e4 | 0.89 | numpy |
| 128 | array | matmul float64 transposed | 1 thread | 256 | 0.89 | numpy |
| 129 | special | log_sub_exp | 1 thread | 1e7 | 0.89 | numpy |
| 130 | array | max float64 axis 0 | 1 thread | 1e7 | 0.89 | numpy |
| 131 | special | log_gamma | 1 thread | 1e3 | 0.89 | scipy |
| 132 | array | triu_indices | 1 thread | 1e7 | 0.89 | numpy |
| 133 | array | tan float64 | 10 threads | 1e3 | 0.90 | numpy |
| 134 | sparse | iterative_solve bicgstab convection-diffusion | 1 thread | 300 | 0.90 | scipy |
| 135 | array | partition float64 near the start | 1 thread | 1e4 | 0.90 | numpy |
| 136 | sparse | one_norm_estimate | 1 thread | 300 | 0.90 | scipy |
| 137 | array | triu_indices | 10 threads | 1e7 | 0.90 | numpy |
| 138 | array | / complex128 | 10 threads | 1e4 | 0.90 | numpy |
| 139 | sparse | matrix vector complex128 | 1 thread | 1e4 | 0.90 | scipy |
| 140 | array | astype float64 to float32 | 1 thread | 1e7 | 0.90 | numpy |
| 141 | array | tan float64 | 1 thread | 1e3 | 0.90 | numpy |
| 142 | linalg | eig_tridiagonal | 10 threads | 1e3 | 0.90 | scipy |
| 143 | array | hypot float64 | 1 thread | 1e6 | 0.90 | numexpr |
| 144 | special | log_gamma | 10 threads | 1e3 | 0.90 | scipy |
| 145 | array | - float64 | 10 threads | 1e5 | 0.90 | numpy |
| 146 | random | sobol | 1 thread | 65536 | 0.90 | scipy |
| 147 | fft | fft complex128 2-D | 1 thread | 2048 | 0.90 | scipy |
| 148 | array | asinh complex128 | 1 thread | 1e3 | 0.90 | numpy |
| 149 | array | astype float64 to int64 | 10 threads | 1e3 | 0.91 | numpy |
| 150 | array | asin complex128 | 1 thread | 1e3 | 0.91 | numpy |
| 151 | array | exp float32 | 1 thread | 1e7 | 0.91 | numexpr |
| 152 | array | exp float32 | 1 thread | 1e6 | 0.91 | numexpr |
| 153 | array | exp float64 strided | 1 thread | 1e5 | 0.91 | numexpr |
| 154 | sparse | matrix vector csc | 1 thread | 1e6 | 0.91 | scipy |
| 155 | random | permutation | 1 thread | 1e6 | 0.91 | numpy_sfc64 |
| 156 | array | astype float64 to float32 | 10 threads | 1e5 | 0.91 | numpy |
| 157 | array | * complex128 | 1 thread | 1e5 | 0.91 | numpy |
| 158 | array | hypot float64 | 1 thread | 1e7 | 0.91 | numexpr |
| 159 | array | tan float64 | 1 thread | 1e4 | 0.91 | numexpr |
| 160 | array | partition float64 near the start | 10 threads | 1e4 | 0.91 | numpy |
| 161 | array | asin complex128 | 10 threads | 1e3 | 0.91 | numpy |
| 162 | sparse | vector matrix | 1 thread | 1e6 | 0.91 | scipy |
| 163 | array | atan2 float64 | 1 thread | 1e5 | 0.92 | numpy |
| 164 | array | stack eight vectors | 1 thread | 1e6 | 0.92 | numpy |
| 165 | sparse | iterative_solve bicgstab | 1 thread | 1e6 | 0.92 | scipy |
| 166 | array | + int64 | 10 threads | 1e4 | 0.92 | numpy |
| 167 | special | zeta hurwitz | 1 thread | 10 | 0.92 | scipy |
| 168 | array | exp float32 | 1 thread | 1e5 | 0.92 | numexpr |
| 169 | array | clip float64 | 1 thread | 1e7 | 0.92 | numpy |
| 170 | linalg | cholesky complex128 | 1 thread | 2048 | 0.92 | scipy |
| 171 | array | astype float64 to int64 | 1 thread | 1e3 | 0.92 | numpy |
| 172 | sparse | var axis 0 | 1 thread | 1e6 | 0.92 | scipy |
| 173 | special | log_gamma | 1 thread | 1e4 | 0.92 | scipy |
| 174 | linalg | solve transpose | 1 thread | 1024 | 0.92 | numpy |
| 175 | array | bincount weights | 1 thread | 1e4 | 0.92 | numpy |
| 176 | strings | find no match long texts | 1 thread | 1e6 | 0.93 | polars |
| 177 | sparse | solve hermitian | 1 thread | 100 | 0.93 | cholmod |
| 178 | array | sort float64 with nan | 10 threads | 1e4 | 0.93 | polars |
| 179 | array | log1p float64 | 1 thread | 1e5 | 0.93 | numexpr |
| 180 | sparse | matrix vector complex128 | 1 thread | 1e5 | 0.93 | scipy |
| 181 | array | bincount weights | 10 threads | 1e4 | 0.93 | numpy |
| 182 | special | zeta hurwitz | 10 threads | 10 | 0.93 | scipy |
| 183 | array | astype int64 to int32 | 1 thread | 1e7 | 0.93 | numpy |
| 184 | array | matmul float64 | 1 thread | 256 | 0.93 | numpy |
| 185 | sparse | iterative_solve gmres | 1 thread | 1e6 | 0.93 | scipy |
| 186 | fft | rfft float64 2-D | 10 threads | 2048 | 0.93 | scipy |
| 187 | sparse | asformat csc | 10 threads | 1e4 | 0.93 | scipy |
| 188 | strings | find no match long texts | 1 thread | 1e5 | 0.93 | polars |
| 189 | linalg | solve F-order | 1 thread | 1024 | 0.93 | numpy |
| 190 | array | hypot float64 | 1 thread | 1e5 | 0.94 | numexpr |
| 191 | sparse | iterative_solve cg jacobi | 1 thread | 300 | 0.94 | scipy |
| 192 | sparse | factorize ldlt | 10 threads | 100 | 0.94 | cholmod |
| 193 | array | log1p float64 | 1 thread | 1e4 | 0.94 | numexpr |
| 194 | array | clip float64 | 1 thread | 1e6 | 0.94 | numpy |
| 195 | array | nextafter float64 | 10 threads | 1e7 | 0.94 | numexpr |
| 196 | array | stack eight vectors | 10 threads | 1e6 | 0.94 | numpy |
| 197 | fft | next_fast_len real | 10 threads | 13 | 0.94 | scipy |
| 198 | array | cos float64 | 1 thread | 1e5 | 0.94 | numexpr |
| 199 | sparse | solve hermitian | 10 threads | 100 | 0.94 | cholmod |
| 200 | strings | set_intersection strings | 1 thread | 1e6 | 0.94 | polars |
| 201 | array | sin complex64 | 1 thread | 1e5 | 0.94 | numpy |
| 202 | sparse | sparse times sparse | 1 thread | 1e4 | 0.94 | scipy |
| 203 | array | * float64 | 10 threads | 1e5 | 0.94 | numpy |
| 204 | array | matmul float64 | 10 threads | 256 | 0.94 | numpy |
| 205 | array | matmul complex128 | 1 thread | 256 | 0.95 | numpy |
| 206 | linalg | cholesky complex128 | 1 thread | 1024 | 0.95 | scipy |
| 207 | array | minimum float64 | 1 thread | 1e5 | 0.95 | numpy |
| 208 | array | expm1 float64 | 1 thread | 1e4 | 0.95 | numexpr |
| 209 | linalg | cond | 10 threads | 2048 | 0.95 | numpy |
| 210 | linalg | matrix_norm 2 | 10 threads | 2048 | 0.95 | scipy |
| 211 | array | log1p float64 | 1 thread | 1e7 | 0.95 | numexpr |
| 212 | array | exp float64 strided | 1 thread | 1e6 | 0.95 | numexpr |
| 213 | linalg | det F-order | 1 thread | 256 | 0.95 | numpy |
| 214 | strings | slice | 1 thread | 1e6 | 0.95 | polars |
| 215 | array | matmul float32 | 10 threads | 256 | 0.95 | numpy |
| 216 | sparse | factorize ldlt | 1 thread | 100 | 0.95 | cholmod |
| 217 | array | matmul complex128 | 10 threads | 256 | 0.95 | numpy |
| 218 | array | angle complex128 | 1 thread | 1e6 | 0.95 | numpy |
| 219 | sparse | asformat csc | 1 thread | 1e4 | 0.95 | scipy |
| 220 | sparse | factorize qr tall | 1 thread | 10 | 0.95 | spqr |
| 221 | array | log1p float64 | 1 thread | 1e6 | 0.95 | numexpr |
| 222 | linalg | det F-order | 10 threads | 256 | 0.95 | numpy |
| 223 | array | matmul float32 | 1 thread | 256 | 0.95 | numpy |
| 224 | linalg | matrix_norm 2 | 10 threads | 2048 | 0.95 | numpy |
| 225 | special | log_beta | 10 threads | 10 | 0.95 | scipy |
| 226 | array | atan2 float64 | 1 thread | 1e7 | 0.95 | numpy |
| 227 | array | sin float64 | 1 thread | 1e5 | 0.96 | numexpr |
| 228 | array | concat matrices axis 1 | 1 thread | 1e5 | 0.96 | numpy |
| 229 | array | * complex64 | 1 thread | 1e7 | 0.96 | numpy |
| 230 | array | asin float64 | 1 thread | 1e6 | 0.96 | numexpr |
| 231 | array | * complex128 | 10 threads | 1e3 | 0.96 | numpy |
| 232 | array | exp float32 | 10 threads | 1e7 | 0.96 | numexpr |
| 233 | array | matmul float64 tall-skinny | 10 threads | 1e6 | 0.96 | numpy |
| 234 | special | x_log_y | 1 thread | 1e6 | 0.96 | scipy |
| 235 | sparse | iterative_solve bicgstab | 1 thread | 1e5 | 0.96 | scipy |
| 236 | sparse | factorize qr tall | 10 threads | 10 | 0.96 | spqr |
| 237 | array | exp float64 | 1 thread | 1e7 | 0.96 | numexpr |
| 238 | array | log1p float64 | 10 threads | 1e7 | 0.96 | numexpr |
| 239 | special | x_log_y | 1 thread | 1e7 | 0.96 | scipy |
| 240 | strings | slice | 1 thread | 1e7 | 0.96 | polars |
| 241 | strings | slice | 1 thread | 1e5 | 0.96 | polars |
| 242 | sparse | select rows | 1 thread | 1e6 | 0.96 | scipy |
| 243 | array | einsum ij,jk->ik | 10 threads | 1024 | 0.96 | numpy |
| 244 | array | exp float64 out | 1 thread | 1e6 | 0.96 | numexpr |
| 245 | array | astype float64 to complex128 | 10 threads | 1e5 | 0.96 | numpy |
| 246 | sparse | factor_solve ldlt | 1 thread | 400 | 0.96 | cholmod |
| 247 | array | conj complex128 | 1 thread | 1e4 | 0.96 | numpy |
| 248 | linalg | matrix_norm nuc | 10 threads | 2048 | 0.96 | numpy |
| 249 | array | full | 1 thread | 1e7 | 0.96 | numpy |
| 250 | array | asin float64 | 1 thread | 1e7 | 0.96 | numexpr |
| 251 | linalg | matrix_power 5 | 10 threads | 4096 | 0.96 | numpy |
| 252 | fft | fft complex128 2-D | 10 threads | 2048 | 0.96 | scipy |
| 253 | array | astype float64 to float32 | 1 thread | 1e6 | 0.96 | numpy |
| 254 | linalg | matrix_norm nuc | 10 threads | 2048 | 0.96 | scipy |
| 255 | linalg | sqrtm | 1 thread | 256 | 0.96 | scipy |
| 256 | array | matmul float64 tall-skinny | 10 threads | 1e4 | 0.96 | numpy |
| 257 | array | acos float64 | 1 thread | 1e7 | 0.96 | numexpr |
| 258 | array | cosh float64 | 1 thread | 1e7 | 0.96 | numexpr |
| 259 | array | exp float64 out | 1 thread | 1e7 | 0.96 | numexpr |
| 260 | array | * complex128 | 1 thread | 1e7 | 0.96 | numpy |
| 261 | strings | hash two columns | 1 thread | 1e6 | 0.97 | polars |
| 262 | array | astype int64 to int32 | 1 thread | 1e6 | 0.97 | numpy |
| 263 | array | nextafter float64 | 1 thread | 1e6 | 0.97 | numexpr |
| 264 | array | atan2 float64 | 1 thread | 1e6 | 0.97 | numpy |
| 265 | linalg | det F-order | 10 threads | 2048 | 0.97 | numpy |
| 266 | array | cosh float64 | 1 thread | 1e5 | 0.97 | numexpr |
| 267 | array | angle complex128 | 1 thread | 1e7 | 0.97 | numpy |
| 268 | array | matmul float64 tall-skinny | 1 thread | 1e5 | 0.97 | numpy |
| 269 | linalg | lu | 10 threads | 64 | 0.97 | scipy |
| 270 | array | exp float64 out | 10 threads | 1e7 | 0.97 | numexpr |
| 271 | sparse | to_dense | 1 thread | 1e3 | 0.97 | scipy |
| 272 | array | cosh float64 | 1 thread | 1e6 | 0.97 | numexpr |
| 273 | array | cosh float64 | 1 thread | 1e7 | 0.97 | numpy |
| 274 | linalg | eig general | 1 thread | 256 | 0.97 | numpy |
| 275 | array | exp float64 | 1 thread | 1e5 | 0.97 | numexpr |
| 276 | array | astype float32 to float64 | 1 thread | 1e7 | 0.97 | numpy |
| 277 | fft | fft complex128 2-D odd | 10 threads | 1500 | 0.97 | scipy |
| 278 | array | acos float64 | 1 thread | 1e6 | 0.97 | numexpr |
| 279 | linalg | eig general | 10 threads | 256 | 0.97 | numpy |
| 280 | array | + int32 | 10 threads | 1e5 | 0.97 | numpy |
| 281 | array | exp float64 out | 1 thread | 1e4 | 0.97 | numexpr |
| 282 | array | matmul matrix vector | 1 thread | 1e6 | 0.97 | numpy |
| 283 | array | exp float64 strided | 1 thread | 1e7 | 0.97 | numexpr |
| 284 | array | cosh float64 | 1 thread | 1e6 | 0.97 | numpy |
| 285 | array | concat matrices axis 0 | 1 thread | 1e6 | 0.97 | numpy |
| 286 | linalg | eig general | 1 thread | 1024 | 0.97 | numpy |
| 287 | sparse | least_squares tall | 1 thread | 10 | 0.97 | spqr |
| 288 | array | exp float64 | 1 thread | 1e6 | 0.97 | numexpr |
| 289 | array | exp float64 | 1 thread | 1e7 | 0.97 | numpy |
| 290 | fft | fft complex128 3-D | 1 thread | 256 | 0.97 | scipy |
| 291 | array | isfinite float64 | 1 thread | 1e7 | 0.97 | numpy |
| 292 | array | angle complex128 | 1 thread | 1e5 | 0.97 | numpy |
| 293 | linalg | hessenberg | 10 threads | 2048 | 0.97 | scipy |
| 294 | linalg | det F-order | 10 threads | 1024 | 0.97 | numpy |
| 295 | array | * complex128 | 1 thread | 1e6 | 0.97 | numpy |
| 296 | special | log_beta | 1 thread | 10 | 0.97 | scipy |
| 297 | special | log_beta | 10 threads | 1e3 | 0.97 | scipy |
| 298 | array | acos float64 | 1 thread | 1e6 | 0.97 | numpy |
| 299 | array | atan float64 | 1 thread | 1e5 | 0.97 | numpy |
| 300 | array | asin float64 | 10 threads | 1e7 | 0.97 | numexpr |
| 301 | fft | fft complex128 rows of 16 | 10 threads | 524288 | 0.97 | scipy |
| 302 | array | cos float64 | 1 thread | 1e6 | 0.97 | numexpr |
| 303 | array | nextafter float64 | 1 thread | 1e5 | 0.97 | numexpr |
| 304 | sparse | matrix vector complex128 | 1 thread | 1e6 | 0.97 | scipy |
| 305 | linalg | cholesky | 10 threads | 2048 | 0.97 | scipy |
| 306 | array | arange | 1 thread | 1e6 | 0.97 | numpy |
| 307 | array | exp float64 out | 1 thread | 1e5 | 0.97 | numexpr |
| 308 | linalg | eig general | 1 thread | 256 | 0.97 | scipy |
| 309 | array | nextafter float64 | 1 thread | 1e6 | 0.97 | numpy |
| 310 | array | concat two vectors | 1 thread | 1e6 | 0.97 | numpy |
| 311 | array | acos float64 | 1 thread | 1e7 | 0.97 | numpy |
| 312 | array | bincount weights | 1 thread | 1e7 | 0.97 | numpy |
| 313 | array | concat matrices axis 1 | 10 threads | 1e5 | 0.97 | numpy |
| 314 | array | sum float64 strided | 1 thread | 1e6 | 0.98 | numpy |
| 315 | array | atan float32 | 1 thread | 1e6 | 0.98 | numpy |
| 316 | array | exp float64 out | 1 thread | 1e7 | 0.98 | numpy |
| 317 | special | x_log_y | 1 thread | 1e5 | 0.98 | scipy |
| 318 | array | asin float64 | 1 thread | 1e7 | 0.98 | numpy |
| 319 | random | permutation of columns independent | 1 thread | 1e7 | 0.98 | numpy_sfc64 |
| 320 | array | matmul complex128 | 10 threads | 1024 | 0.98 | numpy |
| 321 | array | astype int64 to int32 | 1 thread | 1e5 | 0.98 | numpy |
| 322 | linalg | det F-order | 1 thread | 1024 | 0.98 | numpy |
| 323 | sparse | diagonal | 1 thread | 1e5 | 0.98 | scipy |
| 324 | array | atan float32 | 1 thread | 1e6 | 0.98 | numexpr |
| 325 | array | concat matrices axis 0 | 10 threads | 1e5 | 0.98 | numpy |
| 326 | array | astype float32 to float64 | 1 thread | 1e5 | 0.98 | numpy |
| 327 | sparse | factor_solve ldlt | 10 threads | 400 | 0.98 | cholmod |
| 328 | linalg | lu | 1 thread | 64 | 0.98 | scipy |
| 329 | array | expm1 float64 | 1 thread | 1e7 | 0.98 | numexpr |
| 330 | strings | string to float64 | 10 threads | 1e3 | 0.98 | polars |
| 331 | linalg | cholesky | 1 thread | 256 | 0.98 | scipy |
| 332 | sparse | least_squares tall | 10 threads | 10 | 0.98 | spqr |
| 333 | sparse | iterative_solve cg | 1 thread | 300 | 0.98 | scipy |
| 334 | array | cos float64 | 1 thread | 1e7 | 0.98 | numexpr |
| 335 | special | erfc out | 1 thread | 1e3 | 0.98 | scipy |
| 336 | array | matmul complex64 | 10 threads | 256 | 0.98 | numpy |
| 337 | array | acos float64 | 1 thread | 1e5 | 0.98 | numpy |
| 338 | array | sinh float64 | 1 thread | 1e6 | 0.98 | numpy |
| 339 | array | atan2 float64 | 1 thread | 1e5 | 0.98 | numexpr |
| 340 | special | erfc | 10 threads | 1e3 | 0.98 | scipy |
| 341 | sparse | matrix vector csc | 1 thread | 1e5 | 0.98 | scipy |
| 342 | array | * complex64 | 1 thread | 1e6 | 0.98 | numpy |
| 343 | array | sin float64 | 1 thread | 1e6 | 0.98 | numexpr |
| 344 | sparse | factorize cholesky | 1 thread | 100 | 0.98 | cholmod |
| 345 | linalg | eig hermitian index_range | 1 thread | 256 | 0.98 | scipy |
| 346 | array | exp float64 | 10 threads | 1e7 | 0.98 | numexpr |
| 347 | array | * complex64 | 1 thread | 1e5 | 0.98 | numpy |
| 348 | array | atan float32 | 1 thread | 1e7 | 0.98 | numpy |
| 349 | sparse | sparse times sparse | 1 thread | 1e5 | 0.98 | scipy |
| 350 | array | exp float64 strided | 1 thread | 1e6 | 0.98 | numpy |
| 351 | array | asin float64 | 1 thread | 1e6 | 0.98 | numpy |
| 352 | array | * complex128 | 1 thread | 1e3 | 0.98 | numpy |
| 353 | array | abs float32 | 1 thread | 1e6 | 0.98 | numpy |
| 354 | array | sum int64 | 1 thread | 1e6 | 0.98 | numpy |
| 355 | linalg | eig general | 10 threads | 256 | 0.98 | scipy |
| 356 | special | log_beta | 1 thread | 1e3 | 0.98 | scipy |
| 357 | array | matmul float64 | 1 thread | 2048 | 0.98 | numpy |
| 358 | array | matmul float64 tall-skinny | 1 thread | 1e6 | 0.98 | numpy |
| 359 | linalg | cholesky complex128 | 1 thread | 256 | 0.98 | scipy |
| 360 | array | nextafter float64 | 1 thread | 1e7 | 0.98 | numexpr |
| 361 | linalg | eig general | 10 threads | 1024 | 0.98 | numpy |
| 362 | array | sinh float64 | 1 thread | 1e7 | 0.98 | numexpr |
| 363 | array | einsum ij,jk->ik | 1 thread | 256 | 0.98 | numpy |
| 364 | linalg | svd complex128 | 1 thread | 64 | 0.98 | scipy |
| 365 | array | atan float64 | 1 thread | 1e7 | 0.98 | numexpr |
| 366 | array | acos float64 | 10 threads | 1e7 | 0.98 | numexpr |
| 367 | array | nextafter float64 | 1 thread | 1e5 | 0.98 | numpy |
| 368 | array | atan float32 | 1 thread | 1e5 | 0.98 | numpy |
| 369 | array | sin float64 | 1 thread | 1e7 | 0.98 | numexpr |
| 370 | fft | dct type 2 axis 0 | 10 threads | 8192 | 0.98 | scipy |
| 371 | array | cos float64 | 1 thread | 1e7 | 0.98 | numpy |
| 372 | linalg | eig hermitian generalized | 10 threads | 256 | 0.98 | scipy |
| 373 | special | bessel_y 1 | 1 thread | 10 | 0.98 | scipy |
| 374 | special | erfc | 1 thread | 1e3 | 0.98 | scipy |
| 375 | array | atan float32 | 1 thread | 1e7 | 0.98 | numexpr |
| 376 | array | sinh float64 | 1 thread | 1e7 | 0.98 | numpy |
| 377 | linalg | sqrtm | 1 thread | 64 | 0.98 | scipy |
| 378 | array | matmul float32 | 10 threads | 4096 | 0.98 | numpy |
| 379 | linalg | cholesky complex128 | 10 threads | 256 | 0.98 | scipy |
| 380 | linalg | svd batch 16x16 | 1 thread | 1e3 | 0.99 | numpy |
| 381 | array | cosh float64 | 1 thread | 1e5 | 0.99 | numpy |
| 382 | special | bessel_y 0 | 1 thread | 10 | 0.99 | scipy |
| 383 | array | atan float64 | 1 thread | 1e7 | 0.99 | numpy |
| 384 | array | astype float64 to complex128 | 1 thread | 1e6 | 0.99 | numpy |
| 385 | special | erfc scaled | 1 thread | 1e3 | 0.99 | scipy |
| 386 | array | sinh float64 | 1 thread | 1e6 | 0.99 | numexpr |
| 387 | linalg | svd complex128 | 10 threads | 64 | 0.99 | scipy |
| 388 | array | sqrt float64 | 10 threads | 1e5 | 0.99 | numpy |
| 389 | array | + uint8 | 1 thread | 1e7 | 0.99 | numpy |
| 390 | array | + int64 | 1 thread | 1e6 | 0.99 | numpy |
| 391 | array | atan float32 | 1 thread | 1e5 | 0.99 | numexpr |
| 392 | strings | length bytes | 1 thread | 1e4 | 0.99 | pyarrow |
| 393 | sparse | iterative_solve gmres | 1 thread | 1e5 | 0.99 | scipy |
| 394 | random | permutation | 1 thread | 1e6 | 0.99 | numpy_pcg64 |
| 395 | array | * float64 | 1 thread | 1e5 | 0.99 | numpy |
| 396 | array | bincount weights | 10 threads | 1e5 | 0.99 | numpy |
| 397 | array | clip float64 | 10 threads | 1e5 | 0.99 | numpy |
| 398 | linalg | eig hermitian index_range | 1 thread | 1024 | 0.99 | scipy |
| 399 | linalg | sqrtm | 10 threads | 64 | 0.99 | scipy |
| 400 | array | expm1 float64 | 1 thread | 1e6 | 0.99 | numexpr |
| 401 | linalg | matrix_power 5 | 1 thread | 2048 | 0.99 | numpy |
| 402 | special | bessel_y 1 | 10 threads | 10 | 0.99 | scipy |
| 403 | array | exp float64 strided | 10 threads | 1e7 | 0.99 | numexpr |
| 404 | array | atan2 float64 | 1 thread | 1e6 | 0.99 | numexpr |
| 405 | linalg | eig general | 1 thread | 64 | 0.99 | scipy |
| 406 | special | log_sub_exp | 1 thread | 1e4 | 0.99 | numpy |
| 407 | array | cos float64 | 1 thread | 1e6 | 0.99 | numpy |
| 408 | array | matmul float64 | 10 threads | 4096 | 0.99 | numpy |
| 409 | special | zeta hurwitz | 1 thread | 1e7 | 0.99 | scipy |
| 410 | array | atan2 float64 | 1 thread | 1e7 | 0.99 | numexpr |
| 411 | array | bincount weights | 1 thread | 1e5 | 0.99 | numpy |
| 412 | sparse | max | 1 thread | 1e6 | 0.99 | scipy |
| 413 | array | sinh float64 | 1 thread | 1e5 | 0.99 | numexpr |
| 414 | array | isfinite float64 | 10 threads | 1e5 | 0.99 | numpy |
| 415 | special | bessel_y 0 | 10 threads | 10 | 0.99 | scipy |
| 416 | array | expm1 float64 | 10 threads | 1e7 | 0.99 | numexpr |
| 417 | linalg | matrix_power 5 | 10 threads | 2048 | 0.99 | numpy |
| 418 | array | atan float64 | 1 thread | 1e6 | 0.99 | numexpr |
| 419 | linalg | qz | 10 threads | 256 | 0.99 | scipy |
| 420 | array | matmul complex64 | 10 threads | 4096 | 0.99 | numpy |
| 421 | linalg | svd complex128 | 1 thread | 64 | 0.99 | numpy |
| 422 | special | bessel_j 1 | 1 thread | 10 | 0.99 | scipy |
| 423 | special | bessel_j 1 | 10 threads | 10 | 0.99 | scipy |
| 424 | special | bessel_j 0 | 10 threads | 10 | 0.99 | scipy |
| 425 | array | argmax float64 axis 1 | 1 thread | 1e3 | 0.99 | numpy |
| 426 | array | exp float64 strided | 1 thread | 1e7 | 0.99 | numpy |
| 427 | array | astype float32 to float64 | 1 thread | 1e6 | 0.99 | numpy |
| 428 | array | matmul float64 transposed | 1 thread | 4096 | 0.99 | numpy |
| 429 | array | clip float64 | 1 thread | 1e5 | 0.99 | numpy |
| 430 | random | integers int64 | 1 thread | 1e7 | 0.99 | numpy_sfc64 |
| 431 | sparse | matrix vector | 1 thread | 1e6 | 0.99 | scipy |
| 432 | array | sum float32 axis 0 | 1 thread | 1e5 | 0.99 | numpy |
| 433 | linalg | schur | 1 thread | 256 | 0.99 | scipy |
| 434 | linalg | eig hermitian generalized | 10 threads | 1024 | 0.99 | scipy |
| 435 | array | acos float64 | 1 thread | 1e4 | 0.99 | numexpr |
| 436 | array | isinf float64 | 1 thread | 1e5 | 0.99 | numpy |
| 437 | linalg | eig general values | 1 thread | 256 | 0.99 | numpy |
| 438 | array | matmul float32 | 1 thread | 4096 | 0.99 | numpy |
| 439 | array | atan2 float64 | 10 threads | 1e7 | 0.99 | numexpr |
| 440 | linalg | svd full | 1 thread | 64 | 0.99 | numpy |
| 441 | sparse | trace | 1 thread | 1e5 | 0.99 | scipy |
| 442 | special | gamma_inc | 1 thread | 1e3 | 0.99 | scipy |
| 443 | array | hypot float64 | 10 threads | 1e7 | 0.99 | numexpr |
| 444 | linalg | eig hermitian index_range | 10 threads | 256 | 0.99 | scipy |
| 445 | special | erfc out | 10 threads | 1e3 | 0.99 | scipy |
| 446 | array | rint float64 | 1 thread | 1e6 | 0.99 | numpy |
| 447 | special | zeta hurwitz | 1 thread | 1e6 | 0.99 | scipy |
| 448 | array | nextafter float64 | 1 thread | 1e7 | 0.99 | numpy |
| 449 | linalg | svd complex128 | 10 threads | 64 | 0.99 | numpy |
| 450 | linalg | solve transpose | 10 threads | 1024 | 0.99 | numpy |
| 451 | linalg | eig general | 10 threads | 64 | 0.99 | numpy |
| 452 | array | transpose copy 2-D | 10 threads | 10 | 0.99 | numpy |
| 453 | linalg | eig general values | 1 thread | 1024 | 0.99 | numpy |
| 454 | fft | fft complex128 long | 10 threads | 4194304 | 0.99 | scipy |
| 455 | linalg | schur | 10 threads | 256 | 0.99 | scipy |
| 456 | linalg | eig general | 10 threads | 64 | 0.99 | scipy |
| 457 | array | matmul float64 transposed | 1 thread | 2048 | 0.99 | numpy |
| 458 | array | to_numpy | 1 thread | 1e6 | 0.99 | numpy |
| 459 | array | roll float64 matrix axis 1 | 1 thread | 1e7 | 0.99 | numpy |
| 460 | array | concat 100 pieces | 1 thread | 1e7 | 0.99 | numpy |
| 461 | linalg | svd | 10 threads | 64 | 0.99 | scipy |
| 462 | array | atan float64 | 1 thread | 1e6 | 0.99 | numpy |
| 463 | array | cos float64 | 10 threads | 1e7 | 0.99 | numexpr |
| 464 | array | atan float32 | 10 threads | 1e7 | 0.99 | numexpr |
| 465 | array | sort float64 with nan | 1 thread | 1e4 | 0.99 | polars |
| 466 | array | einsum ij,jk->ik | 10 threads | 256 | 0.99 | numpy |
| 467 | linalg | svd full | 10 threads | 64 | 0.99 | scipy |
| 468 | array | arange | 1 thread | 1e5 | 0.99 | numpy |
| 469 | array | + int64 | 1 thread | 1e7 | 0.99 | numpy |
| 470 | linalg | eig general | 1 thread | 64 | 0.99 | numpy |
| 471 | special | x_log1p_y | 1 thread | 1e6 | 0.99 | scipy |
| 472 | linalg | matrix_power 5 | 1 thread | 4096 | 0.99 | numpy |
| 473 | array | cosh float64 | 10 threads | 1e7 | 0.99 | numexpr |
| 474 | fft | fft complex128 2-D | 1 thread | 1024 | 0.99 | scipy |
| 475 | sparse | trace | 1 thread | 1e6 | 0.99 | scipy |
| 476 | linalg | svd batch 16x16 | 1 thread | 1e4 | 0.99 | numpy |
| 477 | array | atan float64 | 1 thread | 1e4 | 0.99 | numexpr |
| 478 | array | isnan float64 | 10 threads | 1e5 | 0.99 | numpy |
| 479 | array | maximum float64 out | 1 thread | 1e7 | 0.99 | numpy |
| 480 | array | conj complex128 | 1 thread | 1e6 | 0.99 | numpy |
| 481 | special | x_log1p_y | 1 thread | 1e7 | 0.99 | scipy |
| 482 | array | argmax float64 axis 1 | 10 threads | 1e3 | 0.99 | numpy |
| 483 | linalg | svd | 1 thread | 64 | 0.99 | scipy |
| 484 | array | sin float64 | 10 threads | 1e7 | 0.99 | numexpr |
| 485 | array | cos float64 | 1 thread | 1e4 | 0.99 | numexpr |
| 486 | array | log float64 | 10 threads | 1e7 | 0.99 | numexpr |
