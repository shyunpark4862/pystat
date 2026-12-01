# L0 benchmark shortfalls

The cases of `bench/cases/` whose geometric-mean speed ratio (comparator time / pystat time
over the size sweep) is below 1.0, and those between 1.0 and 1.2 (no clear margin), for the
1-thread and 10-thread conditions. Each row is one case in one condition; the ratio is that of
its slowest comparison, and other comparators below 1.2 are listed after it. The last column
gives the ratio of the slowest comparison at each size. The baselines are in
`bench/baselines/`; `tools/bench_table.py` writes this file from them.

A size below 1.0 is a shortfall of its own (docs/process.md 5.4, rule 6): the last section lists
every size below 1.0 in a case whose geometric mean is at least 1.0.

Measured with `tools/bench.py --rounds 3 --promote` (minimum of three rounds per size, each size
timed on up to eight independently drawn inputs cycled call by call), Apple M4 Pro on AC power,
release build, after nine optimization passes, the final review and the cases it added, with no
other heavy process running. The history columns timed one input per size.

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
`linalg/cholesky complex128` at 1024 to 2048, 1 thread: the recursive factorization is 3 to 9%
slower than one zpotrf call at 1 thread but 13 to 36% faster at 10 threads, and the bits may
not depend on the thread count, so one algorithm serves both.

## Summary

| Module | Cases | Below 1.0 in a condition | 1.0 to 1.2 at worst | After pass 9, one input | After pass 7 | Cases overhauled | After review 2 | After pass 6 | After pass 5 | After passes 2 to 4 | After pass 1 | Before |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| array | 291 | 6 | 38 | 6 / 41 | 11 / 41 | 41 / 55 | 5 / 5 | 4 / 7 | 4 / 7 | 5 / 24 | 23 / 44 | 64 / 43 |
| fft | 53 | 0 | 0 | 0 / 0 | 1 / 1 | 14 / 3 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 2 | 5 / 3 |
| linalg | 116 | 0 | 28 | 1 / 29 | 4 / 25 | 9 / 58 | 0 / 8 | 0 / 8 | 0 / 8 | 0 / 8 | 2 / 12 | 3 / 10 |
| random | 19 | 0 | 0 | 0 / 0 | 0 / 0 | 2 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 4 / 4 |
| sparse | 86 | 0 | 5 | 0 / 6 | 1 / 7 | 6 / 10 | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 2 | 2 / 4 | 10 / 4 |
| special | 88 | 2 | 8 | 2 / 11 | 3 / 17 | 29 / 22 | 2 / 12 | 2 / 12 | 7 / 10 | 15 / 9 | 36 / 7 | 41 / 3 |
| strings | 53 | 0 | 3 | 0 / 2 | 0 / 2 | 3 / 5 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 2 | 21 / 3 |

## Below 1.0 (11 rows), slowest first

| # | Module | Case | Condition | Ratio | Comparator | Ratio per size |
|---:|---|---|---|---:|---|---|
| 1 | special | hyp2f1 | 1 thread | 0.71 | scipy | 10: 0.81, 1e3: 0.78, 1e4: 0.67, 1e5: 0.66, 1e6: 0.66 |
| 2 | special | erf scalar against math | 10 threads | 0.92 | math | 1: 0.92 |
| 3 | array | astype float64 to int32 | 1 thread | 0.93 | numpy | 10: 0.63, 1e3: 0.89, 1e4: 1.04, 1e5: 1.02, 1e6: 1.05, 1e7: 1.02 |
| 4 | special | erf scalar against math | 1 thread | 0.93 | math | 1: 0.93 |
| 5 | array | astype float64 to uint8 | 1 thread | 0.93 | numpy | 10: 0.58, 1e3: 0.87, 1e4: 1.06, 1e5: 1.06, 1e6: 1.09, 1e7: 1.05 |
| 6 | array | scalar exp | 10 threads | 0.95 | math | 1: 0.95 |
| 7 | array | scalar exp | 1 thread | 0.97 | math | 1: 0.97 |
| 8 | array | scalar sin | 1 thread | 0.98 | math | 1: 0.98 |
| 9 | array | astype float64 to int64 | 1 thread | 0.99 | numpy | 10: 0.58, 1e3: 0.90, 1e4: 1.13, 1e5: 1.14, 1e6: 1.17, 1e7: 1.15 |
| 10 | array | scalar sin | 10 threads | 0.99 | math | 1: 0.99 |
| 11 | array | to_numpy | 1 thread | 0.99 | numpy | 10: 0.99, 1e3: 0.99, 1e4: 1.01, 1e5: 0.98, 1e6: 1.01, 1e7: 0.98 |

## Between 1.0 and 1.2 (110 rows)

| # | Module | Case | Condition | Ratio | Comparator | Ratio per size |
|---:|---|---|---|---:|---|---|
| 1 | linalg | svd batch 64x64 | 1 thread | 1.00 | numpy | 10: 1.00, 100: 1.00, 1e3: 1.00 |
| 2 | array | to_numpy | 10 threads | 1.00 | numpy | 10: 0.98, 1e3: 0.99, 1e4: 0.99, 1e5: 1.01, 1e6: 1.00, 1e7: 1.03 |
| 3 | linalg | svd full | 1 thread | 1.01 | scipy, numpy 1.03 | 8: 0.99, 64: 0.98, 256: 1.02, 1024: 1.04, 2048: 0.99 |
| 4 | linalg | eig hermitian batch 64x64 | 1 thread | 1.01 | numpy | 10: 0.99, 100: 1.00, 1e3: 1.05 |
| 5 | linalg | eig hermitian batch 16x16 | 1 thread | 1.01 | numpy | 10: 1.03, 1e3: 1.01, 1e4: 1.01 |
| 6 | linalg | svd complex128 | 10 threads | 1.02 | scipy, numpy 1.03 | 8: 1.14, 64: 0.99, 256: 0.99, 1024: 1.01, 2048: 1.00 |
| 7 | array | scalar exp complex | 1 thread | 1.03 | cmath | 1: 1.03 |
| 8 | linalg | svd complex128 | 1 thread | 1.03 | scipy, numpy 1.05 | 8: 1.14, 64: 0.99, 256: 1.00, 1024: 1.01, 2048: 1.01 |
| 9 | linalg | svd full | 10 threads | 1.03 | scipy, numpy 1.06 | 8: 1.00, 64: 1.00, 256: 1.03, 1024: 1.06, 2048: 1.05 |
| 10 | array | scalar sqrt | 1 thread | 1.03 | math | 1: 1.03 |
| 11 | array | scalar sqrt | 10 threads | 1.03 | math | 1: 1.03 |
| 12 | linalg | eig general | 1 thread | 1.03 | numpy, scipy 1.05 | 8: 1.17, 64: 0.99, 256: 0.99, 1024: 1.00 |
| 13 | linalg | eig general | 10 threads | 1.04 | numpy, scipy 1.05 | 8: 1.21, 64: 0.99, 256: 0.98, 1024: 0.99 |
| 14 | special | bessel_y | 1 thread | 1.04 | scipy | 10: 1.08, 1e3: 1.05, 1e4: 1.03, 1e5: 1.03, 1e6: 1.03 |
| 15 | array | scalar atan2 | 10 threads | 1.05 | math | 1: 1.05 |
| 16 | array | scalar atan2 | 1 thread | 1.05 | math | 1: 1.05 |
| 17 | array | scalar exp complex | 10 threads | 1.05 | cmath | 1: 1.05 |
| 18 | special | erfc | 1 thread | 1.05 | scipy | 10: 1.22, 1e3: 0.96, 1e4: 1.01, 1e5: 1.03, 1e6: 1.06, 1e7: 1.05 |
| 19 | array | * complex128 | 1 thread | 1.06 | numpy | 10: 2.24, 1e3: 1.09, 1e4: 0.75, 1e5: 0.98, 1e6: 0.81, 1e7: 0.99 |
| 20 | linalg | least_squares svd | 1 thread | 1.06 | numpy | 8: 1.29, 64: 1.01, 256: 1.01, 1024: 1.02, 2048: 1.03 |
| 21 | linalg | qr complex128 | 1 thread | 1.06 | scipy | 8: 1.29, 64: 0.97, 256: 0.98, 1024: 1.09, 2048: 1.02 |
| 22 | linalg | least_squares svd | 10 threads | 1.07 | numpy | 8: 1.28, 64: 1.01, 256: 1.01, 1024: 1.02, 2048: 1.04 |
| 23 | array | atan2 float64 | 1 thread | 1.07 | numpy | 10: 1.65, 1e3: 1.10, 1e4: 0.94, 1e5: 0.97, 1e6: 0.95, 1e7: 0.94 |
| 24 | linalg | eig general values | 10 threads | 1.07 | numpy, scipy 1.12 | 8: 1.31, 64: 1.00, 256: 1.01, 1024: 1.00 |
| 25 | linalg | det batch 16x16 | 1 thread | 1.07 | numpy | 10: 1.13, 1e3: 1.06, 1e4: 1.04 |
| 26 | special | erfc out | 1 thread | 1.07 | scipy | 10: 1.31, 1e3: 0.99, 1e4: 1.02, 1e5: 1.04, 1e6: 1.05, 1e7: 1.06 |
| 27 | linalg | eig general values | 1 thread | 1.08 | numpy, scipy 1.12 | 8: 1.33, 64: 1.01, 256: 1.00, 1024: 1.00 |
| 28 | linalg | det batch 64x64 | 1 thread | 1.08 | numpy | 10: 1.10, 100: 1.04, 1e3: 1.09 |
| 29 | array | exp float64 strided | 1 thread | 1.08 | numpy | 10: 1.61, 1e3: 1.04, 1e4: 1.03, 1e5: 0.97, 1e6: 0.95, 1e7: 0.99 |
| 30 | array | bincount weights | 1 thread | 1.08 | numpy | 10: 1.59, 1e3: 1.02, 1e4: 0.94, 1e5: 0.99, 1e6: 1.08, 1e7: 0.99 |
| 31 | special | erfc float32 | 1 thread | 1.09 | scipy | 10: 1.21, 1e3: 1.02, 1e4: 1.06, 1e5: 1.09, 1e6: 1.10, 1e7: 1.09 |
| 32 | special | zeta hurwitz | 1 thread | 1.10 | scipy | 10: 1.26, 1e3: 1.45, 1e4: 1.01, 1e5: 1.00, 1e6: 0.97, 1e7: 0.98 |
| 33 | array | maximum float64 | 1 thread | 1.10 | numpy | 10: 2.29, 1e3: 1.43, 1e4: 0.91, 1e5: 0.72, 1e6: 0.83, 1e7: 1.00 |
| 34 | linalg | qr complex128 | 10 threads | 1.10 | scipy | 8: 1.34, 64: 0.98, 256: 1.04, 1024: 1.09, 2048: 1.08 |
| 35 | linalg | svd values | 1 thread | 1.11 | numpy, scipy 1.14 | 8: 1.54, 64: 1.02, 256: 1.02, 1024: 1.02, 2048: 1.03 |
| 36 | linalg | cholesky pivoting | 1 thread | 1.11 | scipy | 8: 1.61, 64: 1.00, 256: 1.01, 1024: 1.00, 2048: 1.04 |
| 37 | array | gather int64 indices | 1 thread | 1.11 | numpy | 10: 1.52, 1e3: 1.13, 1e4: 1.04, 1e5: 0.94, 1e6: 1.01, 1e7: 1.12 |
| 38 | linalg | svd values | 10 threads | 1.12 | numpy, scipy 1.13 | 8: 1.57, 64: 1.01, 256: 1.01, 1024: 1.02, 2048: 1.05 |
| 39 | array | atan float64 | 1 thread | 1.12 | numpy | 10: 1.88, 1e3: 1.08, 1e4: 0.98, 1e5: 1.02, 1e6: 0.98, 1e7: 0.97 |
| 40 | array | bincount weights | 10 threads | 1.12 | numpy | 10: 1.65, 1e3: 1.02, 1e4: 0.94, 1e5: 1.00, 1e6: 1.14, 1e7: 1.07 |
| 41 | array | cosh float64 | 1 thread | 1.12 | numpy | 10: 2.03, 1e3: 1.04, 1e4: 0.99, 1e5: 0.98, 1e6: 0.97, 1e7: 0.97 |
| 42 | array | atan float32 | 1 thread | 1.12 | numpy | 10: 2.09, 1e3: 1.02, 1e4: 0.98, 1e5: 0.97, 1e6: 0.98, 1e7: 0.97 |
| 43 | array | sinh float64 | 1 thread | 1.12 | numpy | 10: 1.95, 1e3: 1.04, 1e4: 1.00, 1e5: 0.99, 1e6: 0.98, 1e7: 0.99 |
| 44 | linalg | eig hermitian | 1 thread | 1.12 | numpy | 8: 1.53, 64: 1.00, 256: 1.06, 1024: 1.05, 2048: 1.04 |
| 45 | linalg | qr complete | 1 thread | 1.12 | scipy | 8: 1.49, 64: 0.99, 256: 1.07, 1024: 1.09, 2048: 1.02 |
| 46 | array | acosh float64 | 1 thread | 1.12 | numpy | 10: 1.90, 1e3: 1.03, 1e4: 1.01, 1e5: 1.00, 1e6: 1.00, 1e7: 1.00 |
| 47 | array | asin float64 | 1 thread | 1.12 | numpy | 10: 1.90, 1e3: 1.11, 1e4: 0.98, 1e5: 1.04, 1e6: 0.98, 1e7: 0.96 |
| 48 | array | sin complex64 | 1 thread | 1.13 | numpy | 10: 1.99, 1e3: 1.60, 1e4: 0.96, 1e5: 0.91, 1e6: 0.86, 1e7: 0.86 |
| 49 | linalg | qz | 10 threads | 1.13 | scipy | 8: 1.57, 32: 1.03, 128: 1.00, 256: 1.00 |
| 50 | linalg | sqrtm | 10 threads | 1.13 | scipy | 8: 1.23, 64: 0.98, 256: 1.05, 1024: 1.28 |
| 51 | linalg | eig hermitian | 10 threads | 1.13 | numpy | 8: 1.56, 64: 1.00, 256: 1.06, 1024: 1.05, 2048: 1.04 |
| 52 | array | nextafter float64 | 1 thread | 1.13 | numpy | 10: 1.93, 1e3: 1.03, 1e4: 0.93, 1e5: 1.04, 1e6: 1.04, 1e7: 1.03 |
| 53 | linalg | qz | 1 thread | 1.13 | scipy | 8: 1.57, 32: 1.02, 128: 1.01, 256: 1.00 |
| 54 | sparse | factorize qr | 1 thread | 1.13 | spqr | 10: 1.08, 30: 1.18, 100: 1.15, 200: 1.11 |
| 55 | linalg | sqrtm | 1 thread | 1.13 | scipy | 8: 1.20, 64: 0.99, 256: 1.07, 1024: 1.29 |
| 56 | array | log1p float64 | 1 thread | 1.13 | numpy | 10: 2.03, 1e3: 1.05, 1e4: 0.99, 1e5: 1.01, 1e6: 1.00, 1e7: 1.01 |
| 57 | array | asarray from DLPack | 10 threads | 1.13 | numpy | 10: 1.12, 1e3: 1.14, 1e4: 1.13, 1e5: 1.13, 1e6: 1.13, 1e7: 1.15 |
| 58 | linalg | eig hermitian values | 10 threads | 1.14 | numpy | 8: 1.90, 64: 1.00, 256: 0.99, 1024: 0.99, 2048: 1.02 |
| 59 | array | log2 float64 | 1 thread | 1.14 | numpy | 10: 2.06, 1e3: 1.06, 1e4: 1.00, 1e5: 1.00, 1e6: 1.00, 1e7: 1.00 |
| 60 | array | exp float64 out | 1 thread | 1.14 | numpy | 10: 1.94, 1e3: 1.10, 1e4: 1.01, 1e5: 1.06, 1e6: 1.00, 1e7: 0.97 |
| 61 | array | log float32 | 1 thread | 1.14 | numpy | 10: 2.12, 1e3: 1.07, 1e4: 1.00, 1e5: 1.00, 1e6: 1.00, 1e7: 1.00 |
| 62 | linalg | eig hermitian values | 1 thread | 1.15 | numpy | 8: 1.83, 64: 1.02, 256: 1.04, 1024: 1.00, 2048: 1.02 |
| 63 | array | expm1 float64 | 1 thread | 1.15 | numpy | 10: 2.05, 1e3: 1.07, 1e4: 1.01, 1e5: 1.02, 1e6: 1.01, 1e7: 1.01 |
| 64 | array | log float64 | 1 thread | 1.15 | numpy | 10: 2.18, 1e3: 1.06, 1e4: 1.00, 1e5: 1.00, 1e6: 0.99, 1e7: 1.00 |
| 65 | array | cbrt float64 | 1 thread | 1.15 | numpy | 10: 2.16, 1e3: 1.07, 1e4: 1.01, 1e5: 1.00, 1e6: 1.00, 1e7: 0.99 |
| 66 | array | maximum float64 out | 1 thread | 1.15 | numpy | 10: 2.02, 1e3: 1.42, 1e4: 1.35, 1e5: 0.81, 1e6: 0.76, 1e7: 0.98 |
| 67 | linalg | eig_tridiagonal | 1 thread | 1.15 | scipy | 10: 1.76, 100: 0.99, 1e3: 0.87 |
| 68 | array | acos float64 | 1 thread | 1.15 | numpy | 10: 2.05, 1e3: 1.09, 1e4: 1.08, 1e5: 1.03, 1e6: 0.99, 1e7: 0.96 |
| 69 | linalg | cholesky batch 16x16 | 1 thread | 1.15 | numpy | 10: 1.36, 1e3: 1.05, 1e4: 1.07 |
| 70 | array | scatter int64 indices | 10 threads | 1.16 | numpy | 10: 2.01, 1e3: 1.54, 1e4: 1.11, 1e5: 0.64, 1e6: 1.05, 1e7: 1.03 |
| 71 | linalg | qr complete | 10 threads | 1.16 | scipy | 8: 1.51, 64: 1.00, 256: 1.06, 1024: 1.16, 2048: 1.11 |
| 72 | array | minimum float64 | 1 thread | 1.16 | numpy | 10: 2.28, 1e3: 1.44, 1e4: 1.03, 1e5: 0.72, 1e6: 0.99, 1e7: 1.00 |
| 73 | linalg | qr pivoting | 1 thread | 1.16 | scipy | 8: 1.51, 64: 1.01, 256: 1.13, 1024: 1.12, 2048: 1.08 |
| 74 | array | cos float64 | 1 thread | 1.16 | numpy | 10: 1.94, 1e3: 1.12, 1e4: 1.02, 1e5: 1.14, 1e6: 0.99, 1e7: 0.98 |
| 75 | array | concat 100 pieces | 10 threads | 1.16 | numpy | 10: 1.39, 1e3: 1.36, 1e4: 1.13, 1e5: 1.15, 1e6: 1.01, 1e7: 1.00 |
| 76 | sparse | solve positive_definite | 1 thread | 1.17 | cholmod | 10: 2.00, 30: 0.90, 100: 1.04, 200: 1.04, 400: 1.11 |
| 77 | linalg | cond | 10 threads | 1.17 | numpy | 8: 2.11, 64: 1.03, 256: 1.02, 1024: 1.02, 2048: 0.96 |
| 78 | linalg | eig hermitian generalized | 1 thread | 1.17 | scipy | 8: 2.03, 64: 1.02, 256: 1.02, 1024: 1.01, 2048: 1.02 |
| 79 | strings | length bytes | 1 thread | 1.17 | pyarrow | 10: 14.30, 1e3: 4.51, 1e4: 0.91, 1e5: 0.42, 1e6: 0.35, 1e7: 0.29 |
| 80 | linalg | solve_riccati discrete | 1 thread | 1.17 | scipy | 8: 1.77, 32: 1.03, 64: 1.02, 128: 1.01 |
| 81 | array | sin float64 | 1 thread | 1.17 | numpy | 10: 2.06, 1e3: 1.10, 1e4: 1.12, 1e5: 1.02, 1e6: 1.00, 1e7: 0.99 |
| 82 | array | matmul float64 transposed | 1 thread | 1.17 | numpy | 8: 2.60, 64: 1.19, 256: 0.88, 1024: 0.96, 2048: 1.00, 4096: 0.99 |
| 83 | array | exp float64 | 1 thread | 1.17 | numpy | 10: 2.03, 1e3: 1.11, 1e4: 1.07, 1e5: 1.07, 1e6: 1.02, 1e7: 0.98 |
| 84 | linalg | eig hermitian generalized | 10 threads | 1.17 | scipy | 8: 2.05, 64: 0.99, 256: 1.04, 1024: 1.02, 2048: 1.02 |
| 85 | linalg | solve_riccati discrete | 10 threads | 1.18 | scipy | 8: 1.78, 32: 1.04, 64: 1.02, 128: 1.01 |
| 86 | linalg | cholesky pivoting | 10 threads | 1.18 | scipy | 8: 1.60, 64: 1.03, 256: 1.01, 1024: 1.09, 2048: 1.24 |
| 87 | linalg | eig_tridiagonal | 10 threads | 1.18 | scipy | 10: 1.81, 100: 0.99, 1e3: 0.91 |
| 88 | array | matmul float64 transposed | 10 threads | 1.18 | numpy | 8: 2.55, 64: 1.19, 256: 0.88, 1024: 1.02, 2048: 0.99, 4096: 0.99 |
| 89 | array | asarray from DLPack | 1 thread | 1.18 | numpy | 10: 1.14, 1e3: 1.18, 1e4: 1.18, 1e5: 1.20, 1e6: 1.17, 1e7: 1.20 |
| 90 | linalg | schur | 10 threads | 1.18 | scipy | 8: 1.83, 64: 0.99, 256: 0.99, 1024: 1.08 |
| 91 | array | zeros then write | 1 thread | 1.18 | numpy | 10: 1.82, 1e3: 1.31, 1e4: 1.22, 1e5: 1.01, 1e6: 0.96, 1e7: 0.95 |
| 92 | linalg | cond | 1 thread | 1.18 | numpy | 8: 2.10, 64: 1.04, 256: 1.02, 1024: 1.02, 2048: 1.03 |
| 93 | special | x_log_y | 1 thread | 1.18 | scipy | 10: 1.61, 1e3: 1.16, 1e4: 1.15, 1e5: 1.15, 1e6: 1.07, 1e7: 1.04 |
| 94 | array | ravel_index 2-D | 1 thread | 1.18 | numpy | 10: 1.42, 1e3: 1.34, 1e4: 1.25, 1e5: 1.25, 1e6: 0.76, 1e7: 1.21 |
| 95 | strings | normalize NFKD | 1 thread | 1.18 | pyarrow | 10: 2.19, 1e3: 1.11, 1e4: 0.97, 1e5: 1.04, 1e6: 1.03, 1e7: 1.09 |
| 96 | linalg | qr | 1 thread | 1.18 | scipy | 8: 1.62, 64: 1.02, 256: 1.13, 1024: 1.14, 2048: 1.08 |
| 97 | linalg | schur | 1 thread | 1.18 | scipy | 8: 1.83, 64: 0.99, 256: 1.00, 1024: 1.08 |
| 98 | array | concat 100 pieces | 1 thread | 1.18 | numpy | 10: 1.41, 1e3: 1.42, 1e4: 1.12, 1e5: 1.22, 1e6: 1.01, 1e7: 1.00 |
| 99 | array | * complex64 | 1 thread | 1.19 | numpy | 10: 2.21, 1e3: 1.34, 1e4: 1.05, 1e5: 0.99, 1e6: 0.94, 1e7: 0.96 |
| 100 | linalg | solve_lyapunov | 10 threads | 1.19 | scipy | 8: 1.82, 64: 1.00, 256: 1.00, 512: 1.09 |
| 101 | linalg | qr pivoting | 10 threads | 1.19 | scipy | 8: 1.55, 64: 1.00, 256: 1.14, 1024: 1.18, 2048: 1.14 |
| 102 | special | log_beta | 1 thread | 1.19 | scipy | 10: 0.99, 1e3: 1.27, 1e4: 1.26, 1e5: 1.22, 1e6: 1.22, 1e7: 1.20 |
| 103 | linalg | solve batch 64x64 | 1 thread | 1.19 | numpy | 10: 1.22, 100: 1.17, 1e3: 1.19 |
| 104 | sparse | solve hermitian | 10 threads | 1.19 | cholmod | 10: 1.34, 30: 0.70, 100: 0.96, 200: 1.38, 400: 1.95 |
| 105 | linalg | solve_lyapunov | 1 thread | 1.20 | scipy | 8: 1.87, 64: 1.01, 256: 1.01, 512: 1.07 |
| 106 | array | log10 float64 | 1 thread | 1.20 | numpy | 10: 2.17, 1e3: 1.11, 1e4: 1.06, 1e5: 1.06, 1e6: 1.03, 1e7: 1.06 |
| 107 | special | x_log1p_y | 1 thread | 1.20 | scipy | 10: 1.50, 1e3: 1.18, 1e4: 1.17, 1e5: 1.16, 1e6: 1.12, 1e7: 1.09 |
| 108 | strings | string to float64 | 1 thread | 1.20 | polars | 10: 2.86, 1e3: 1.02, 1e4: 0.97, 1e5: 1.02, 1e6: 1.02, 1e7: 1.00 |
| 109 | sparse | factorize cholesky | 1 thread | 1.20 | cholmod | 10: 1.92, 30: 0.87, 100: 0.99, 200: 1.02, 400: 1.47 |
| 110 | sparse | factorize ldlt | 1 thread | 1.20 | cholmod | 10: 1.31, 30: 0.69, 100: 0.94, 200: 1.33, 400: 2.23 |

## Sizes below 1.0 in cases that pass on the geometric mean (450 rows)

| # | Module | Case | Condition | Size | Ratio | Comparator |
|---:|---|---|---|---:|---:|---|
| 1 | array | pad float64 constant | 1 thread | 1e7 | 0.20 | numpy |
| 2 | strings | length bytes | 1 thread | 1e7 | 0.29 | pyarrow |
| 3 | strings | length bytes | 1 thread | 1e6 | 0.35 | pyarrow |
| 4 | array | any bool | 10 threads | 1e6 | 0.40 | numpy |
| 5 | strings | length bytes | 1 thread | 1e5 | 0.42 | pyarrow |
| 6 | strings | length bytes | 10 threads | 1e5 | 0.42 | pyarrow |
| 7 | array | all bool | 10 threads | 1e6 | 0.51 | numpy |
| 8 | array | any bool axis 0 | 10 threads | 1e6 | 0.55 | numpy |
| 9 | array | astype float64 to uint8 | 10 threads | 10 | 0.60 | numpy |
| 10 | array | astype float64 to int64 | 10 threads | 10 | 0.60 | numpy |
| 11 | linalg | matrix_norm fro | 10 threads | 1024 | 0.60 | numpy |
| 12 | linalg | matrix_norm fro | 10 threads | 1024 | 0.62 | scipy |
| 13 | random | sobol | 1 thread | 1048576 | 0.63 | scipy |
| 14 | array | astype float64 to int32 | 10 threads | 10 | 0.63 | numpy |
| 15 | array | scatter int64 indices | 10 threads | 1e5 | 0.64 | numpy |
| 16 | strings | length bytes | 10 threads | 1e7 | 0.65 | pyarrow |
| 17 | array | + uint8 | 10 threads | 1e6 | 0.66 | numpy |
| 18 | array | & bool | 10 threads | 1e6 | 0.67 | numpy |
| 19 | array | unique float64 few distinct | 1 thread | 1e4 | 0.67 | polars |
| 20 | array | where float64 | 10 threads | 1e7 | 0.69 | numexpr |
| 21 | sparse | factorize ldlt | 1 thread | 30 | 0.69 | cholmod |
| 22 | sparse | solve hermitian | 10 threads | 30 | 0.70 | cholmod |
| 23 | sparse | sum axis 0 | 1 thread | 1e6 | 0.71 | scipy |
| 24 | sparse | solve hermitian | 1 thread | 30 | 0.71 | cholmod |
| 25 | sparse | factorize ldlt | 10 threads | 30 | 0.71 | cholmod |
| 26 | array | / complex128 | 1 thread | 1e6 | 0.71 | numexpr |
| 27 | array | / complex128 | 1 thread | 1e5 | 0.71 | numexpr |
| 28 | array | maximum float64 | 1 thread | 1e5 | 0.72 | numpy |
| 29 | array | + uint8 | 1 thread | 1e6 | 0.72 | numpy |
| 30 | array | minimum float64 | 1 thread | 1e5 | 0.72 | numpy |
| 31 | array | + int64 | 1 thread | 1e5 | 0.72 | numpy |
| 32 | array | sort float64 | 10 threads | 1e5 | 0.73 | polars |
| 33 | array | / float32 | 1 thread | 1e5 | 0.73 | numpy |
| 34 | array | lexical_argsort two keys | 1 thread | 10 | 0.74 | numpy |
| 35 | array | abs float64 | 1 thread | 1e6 | 0.74 | numpy |
| 36 | array | * complex128 | 1 thread | 1e4 | 0.75 | numpy |
| 37 | strings | length bytes | 1 thread | 1e6 | 0.75 | polars |
| 38 | array | where float64 out | 10 threads | 1e7 | 0.75 | numexpr |
| 39 | array | maximum float64 out | 1 thread | 1e6 | 0.76 | numpy |
| 40 | array | / complex128 | 1 thread | 1e7 | 0.76 | numexpr |
| 41 | array | ravel_index 2-D | 1 thread | 1e6 | 0.76 | numpy |
| 42 | array | lexical_argsort two keys | 10 threads | 10 | 0.77 | numpy |
| 43 | array | triu_indices | 1 thread | 1e7 | 0.78 | numpy |
| 44 | sparse | partial_svd | 1 thread | 200 | 0.79 | scipy |
| 45 | array | trunc float64 | 1 thread | 1e6 | 0.80 | numpy |
| 46 | array | - float64 | 1 thread | 1e6 | 0.80 | numpy |
| 47 | array | maximum float64 out | 1 thread | 1e5 | 0.81 | numpy |
| 48 | array | * complex128 | 1 thread | 1e6 | 0.81 | numpy |
| 49 | special | hyp2f1 | 10 threads | 10 | 0.81 | scipy |
| 50 | array | conj complex128 | 10 threads | 1e4 | 0.81 | numpy |
| 51 | fft | rfft float64 2-D | 10 threads | 2048 | 0.81 | scipy |
| 52 | sparse | select rows csc | 1 thread | 1e4 | 0.81 | scipy |
| 53 | array | triu_indices | 10 threads | 1e7 | 0.82 | numpy |
| 54 | array | sort float64 with nan | 1 thread | 1e3 | 0.82 | polars |
| 55 | array | + float64 transposed | 10 threads | 1e6 | 0.82 | numexpr |
| 56 | array | minimum float64 | 10 threads | 1e5 | 0.83 | numpy |
| 57 | array | / float32 | 10 threads | 1e5 | 0.83 | numpy |
| 58 | array | + float64 | 10 threads | 1e5 | 0.83 | numpy |
| 59 | array | maximum float64 | 1 thread | 1e6 | 0.83 | numpy |
| 60 | array | sort int64 | 1 thread | 1e3 | 0.84 | polars |
| 61 | sparse | sum axis 0 | 1 thread | 1e5 | 0.84 | scipy |
| 62 | fft | fft complex128 axis 0 | 1 thread | 1024 | 0.84 | scipy |
| 63 | array | sort float64 | 1 thread | 1e3 | 0.84 | polars |
| 64 | array | / complex128 | 1 thread | 1e4 | 0.85 | numexpr |
| 65 | linalg | solve F-order | 1 thread | 1024 | 0.85 | numpy |
| 66 | array | unique float64 few distinct | 10 threads | 1e4 | 0.85 | polars |
| 67 | array | sin complex64 | 1 thread | 1e7 | 0.86 | numpy |
| 68 | array | sin complex64 | 1 thread | 1e6 | 0.86 | numpy |
| 69 | array | matmul float32 | 10 threads | 256 | 0.86 | numpy |
| 70 | array | maximum float64 | 10 threads | 1e4 | 0.86 | numpy |
| 71 | array | maximum float64 out | 10 threads | 1e5 | 0.86 | numpy |
| 72 | array | - float64 | 10 threads | 1e4 | 0.87 | numpy |
| 73 | linalg | eig_tridiagonal | 1 thread | 1e3 | 0.87 | scipy |
| 74 | sparse | factorize cholesky | 1 thread | 30 | 0.87 | cholmod |
| 75 | array | astype float64 to int32 | 10 threads | 1e3 | 0.87 | numpy |
| 76 | sparse | matrix vector complex128 | 1 thread | 1e5 | 0.88 | scipy |
| 77 | sparse | factorize cholesky | 10 threads | 30 | 0.88 | cholmod |
| 78 | special | log_sub_exp | 1 thread | 1e6 | 0.88 | numpy |
| 79 | fft | fft complex128 3-D | 10 threads | 256 | 0.88 | scipy |
| 80 | array | matmul float64 transposed | 10 threads | 256 | 0.88 | numpy |
| 81 | array | expm1 float64 | 1 thread | 1e5 | 0.88 | numexpr |
| 82 | sparse | one_norm_estimate | 1 thread | 300 | 0.88 | scipy |
| 83 | sparse | asformat csc | 1 thread | 1e5 | 0.88 | scipy |
| 84 | array | astype float64 to uint8 | 10 threads | 1e3 | 0.88 | numpy |
| 85 | array | sum float64 3-D axis 1 | 1 thread | 1e7 | 0.88 | numpy |
| 86 | array | matmul float64 transposed | 1 thread | 256 | 0.88 | numpy |
| 87 | special | log_sub_exp | 1 thread | 1e5 | 0.89 | numpy |
| 88 | special | log_sub_exp | 1 thread | 1e7 | 0.89 | numpy |
| 89 | array | matmul float64 | 1 thread | 256 | 0.89 | numpy |
| 90 | array | hypot float64 | 1 thread | 1e7 | 0.89 | numexpr |
| 91 | array | + uint8 | 1 thread | 1e7 | 0.89 | numpy |
| 92 | array | astype float64 to int64 | 10 threads | 1e3 | 0.89 | numpy |
| 93 | array | + float64 transposed | 1 thread | 1e6 | 0.89 | numexpr |
| 94 | array | astype int64 to int32 | 10 threads | 1e5 | 0.89 | numpy |
| 95 | array | astype float64 to float32 | 1 thread | 1e7 | 0.89 | numpy |
| 96 | fft | fft complex128 2-D | 1 thread | 2048 | 0.90 | scipy |
| 97 | array | * int32 | 10 threads | 1e5 | 0.90 | numpy |
| 98 | array | stack eight vectors | 10 threads | 1e6 | 0.90 | numpy |
| 99 | array | + complex64 | 1 thread | 1e5 | 0.90 | numpy |
| 100 | array | hypot float64 | 1 thread | 1e6 | 0.90 | numexpr |
| 101 | sparse | matrix vector csc | 1 thread | 1e6 | 0.90 | scipy |
| 102 | array | exp float64 strided | 1 thread | 1e6 | 0.90 | numexpr |
| 103 | sparse | solve positive_definite | 1 thread | 30 | 0.90 | cholmod |
| 104 | array | exp float32 | 1 thread | 1e7 | 0.90 | numexpr |
| 105 | sparse | solve positive_definite | 10 threads | 30 | 0.90 | cholmod |
| 106 | fft | dct type 2 axis 0 | 10 threads | 8192 | 0.90 | scipy |
| 107 | array | exp float32 | 1 thread | 1e6 | 0.91 | numexpr |
| 108 | sparse | matrix vector complex128 | 1 thread | 1e4 | 0.91 | scipy |
| 109 | random | sobol | 1 thread | 65536 | 0.91 | scipy |
| 110 | linalg | solve transpose | 1 thread | 1024 | 0.91 | numpy |
| 111 | array | maximum float64 | 1 thread | 1e4 | 0.91 | numpy |
| 112 | array | mean float64 axis 0 | 10 threads | 1e7 | 0.91 | numpy |
| 113 | array | concat matrices axis 0 | 1 thread | 1e4 | 0.91 | numpy |
| 114 | random | permutation | 1 thread | 1e6 | 0.91 | numpy_sfc64 |
| 115 | array | atan2 float64 | 1 thread | 1e5 | 0.91 | numexpr |
| 116 | linalg | eig_tridiagonal | 10 threads | 1e3 | 0.91 | scipy |
| 117 | array | astype float64 to complex128 | 10 threads | 1e5 | 0.91 | numpy |
| 118 | array | sin complex64 | 1 thread | 1e5 | 0.91 | numpy |
| 119 | fft | fft complex128 rows of 16 | 10 threads | 524288 | 0.91 | scipy |
| 120 | strings | length bytes | 1 thread | 1e4 | 0.91 | pyarrow |
| 121 | sparse | iterative_solve bicgstab convection-diffusion | 1 thread | 300 | 0.92 | scipy |
| 122 | sparse | partial_svd | 10 threads | 200 | 0.92 | scipy |
| 123 | array | argmax float64 axis 1 | 10 threads | 1e3 | 0.92 | numpy |
| 124 | sparse | iterative_solve bicgstab | 1 thread | 1e6 | 0.92 | scipy |
| 125 | array | clip float64 | 1 thread | 1e7 | 0.92 | numpy |
| 126 | sparse | vector matrix | 1 thread | 1e6 | 0.92 | scipy |
| 127 | array | cos float64 | 1 thread | 1e4 | 0.92 | numexpr |
| 128 | array | exp float32 | 1 thread | 1e5 | 0.92 | numexpr |
| 129 | fft | fft complex128 2-D | 10 threads | 2048 | 0.92 | scipy |
| 130 | array | asin float64 | 1 thread | 1e4 | 0.92 | numexpr |
| 131 | strings | lexical_argsort string and int64 keys | 10 threads | 10 | 0.92 | numpy |
| 132 | linalg | cholesky complex128 | 1 thread | 2048 | 0.92 | scipy |
| 133 | array | concat matrices axis 0 | 10 threads | 1e4 | 0.92 | numpy |
| 134 | sparse | sum axis 0 | 10 threads | 1e4 | 0.92 | scipy |
| 135 | array | exp float64 strided | 1 thread | 1e5 | 0.93 | numexpr |
| 136 | array | hypot float64 | 1 thread | 1e5 | 0.93 | numexpr |
| 137 | array | move_axis copy 3-D | 1 thread | 1e7 | 0.93 | numpy |
| 138 | sparse | iterative_solve gmres | 1 thread | 1e6 | 0.93 | scipy |
| 139 | sparse | sum axis 0 | 1 thread | 1e4 | 0.93 | scipy |
| 140 | array | sum float64 axis 0 | 10 threads | 1e7 | 0.93 | numpy |
| 141 | array | nextafter float64 | 1 thread | 1e4 | 0.93 | numpy |
| 142 | sparse | var axis 0 | 1 thread | 1e6 | 0.93 | scipy |
| 143 | array | matmul complex64 | 10 threads | 4096 | 0.93 | numpy |
| 144 | array | * complex64 | 10 threads | 1e5 | 0.93 | numpy |
| 145 | array | astype float32 to float64 | 1 thread | 1e7 | 0.93 | numpy |
| 146 | sparse | asformat csc | 10 threads | 1e4 | 0.93 | scipy |
| 147 | strings | length bytes | 10 threads | 1e4 | 0.93 | pyarrow |
| 148 | array | stack eight vectors | 1 thread | 1e6 | 0.93 | numpy |
| 149 | array | atan2 float64 | 1 thread | 1e4 | 0.94 | numpy |
| 150 | sparse | factorize ldlt | 10 threads | 100 | 0.94 | cholmod |
| 151 | linalg | det F-order | 1 thread | 2048 | 0.94 | numpy |
| 152 | array | nextafter float64 | 10 threads | 1e7 | 0.94 | numexpr |
| 153 | array | log1p float64 | 1 thread | 1e5 | 0.94 | numexpr |
| 154 | fft | fft complex128 3-D | 1 thread | 256 | 0.94 | scipy |
| 155 | linalg | det F-order | 10 threads | 256 | 0.94 | numpy |
| 156 | array | abs float32 | 1 thread | 1e7 | 0.94 | numpy |
| 157 | array | bincount weights | 1 thread | 1e4 | 0.94 | numpy |
| 158 | array | expm1 float64 | 1 thread | 1e4 | 0.94 | numexpr |
| 159 | strings | slice | 1 thread | 1e5 | 0.94 | polars |
| 160 | array | atan2 float64 | 1 thread | 1e7 | 0.94 | numpy |
| 161 | array | bincount weights | 10 threads | 1e4 | 0.94 | numpy |
| 162 | sparse | asformat csc | 1 thread | 1e4 | 0.94 | scipy |
| 163 | sparse | factorize ldlt | 1 thread | 100 | 0.94 | cholmod |
| 164 | array | astype int64 to int32 | 1 thread | 1e7 | 0.94 | numpy |
| 165 | array | matmul float64 | 10 threads | 256 | 0.94 | numpy |
| 166 | sparse | factor_solve ldlt | 1 thread | 400 | 0.94 | cholmod |
| 167 | array | * complex64 | 1 thread | 1e6 | 0.94 | numpy |
| 168 | array | gather int64 indices | 1 thread | 1e5 | 0.94 | numpy |
| 169 | sparse | iterative_solve bicgstab | 1 thread | 1e5 | 0.94 | scipy |
| 170 | strings | find no match long texts | 1 thread | 1e6 | 0.94 | polars |
| 171 | array | abs float64 | 10 threads | 1e5 | 0.95 | numpy |
| 172 | linalg | lu | 1 thread | 64 | 0.95 | scipy |
| 173 | array | exp float64 strided | 1 thread | 1e6 | 0.95 | numpy |
| 174 | array | astype int64 to int32 | 1 thread | 1e6 | 0.95 | numpy |
| 175 | linalg | solve complex128 | 10 threads | 1024 | 0.95 | numpy |
| 176 | fft | rfft float64 2-D | 1 thread | 2048 | 0.95 | scipy |
| 177 | array | argsort float64 unstable | 1 thread | 1e3 | 0.95 | numpy |
| 178 | array | sum float32 axis 0 | 1 thread | 1e6 | 0.95 | numpy |
| 179 | array | nextafter float64 | 1 thread | 1e7 | 0.95 | numexpr |
| 180 | array | atan2 float64 | 1 thread | 1e6 | 0.95 | numpy |
| 181 | array | rint float64 | 10 threads | 1e5 | 0.95 | numpy |
| 182 | array | log1p float64 | 1 thread | 1e4 | 0.95 | numexpr |
| 183 | array | asin float64 | 1 thread | 1e7 | 0.95 | numexpr |
| 184 | linalg | cholesky complex128 | 1 thread | 1024 | 0.95 | scipy |
| 185 | array | clip float64 | 1 thread | 1e6 | 0.95 | numpy |
| 186 | sparse | factor_solve ldlt | 10 threads | 100 | 0.95 | cholmod |
| 187 | array | zeros then write | 1 thread | 1e7 | 0.95 | numpy |
| 188 | array | log1p float64 | 10 threads | 1e7 | 0.95 | numexpr |
| 189 | array | += float64 | 10 threads | 1e7 | 0.95 | numexpr |
| 190 | sparse | matrix_norm fro | 1 thread | 1e6 | 0.95 | scipy |
| 191 | array | matmul float64 tall-skinny | 1 thread | 1e5 | 0.95 | numpy |
| 192 | array | atan float64 | 1 thread | 1e4 | 0.95 | numexpr |
| 193 | array | concat two vectors | 10 threads | 1e5 | 0.95 | numpy |
| 194 | array | log1p float64 | 1 thread | 1e7 | 0.95 | numexpr |
| 195 | array | matmul float64 transposed | 1 thread | 1024 | 0.96 | numpy |
| 196 | sparse | select rows | 1 thread | 1e6 | 0.96 | scipy |
| 197 | array | exp float64 out | 1 thread | 1e4 | 0.96 | numexpr |
| 198 | sparse | factorize qr tall | 1 thread | 10 | 0.96 | spqr |
| 199 | array | sum float32 axis 0 | 1 thread | 1e7 | 0.96 | numpy |
| 200 | sparse | sparse times sparse | 1 thread | 1e4 | 0.96 | scipy |
| 201 | linalg | det F-order | 1 thread | 256 | 0.96 | numpy |
| 202 | linalg | matrix_norm 2 | 10 threads | 2048 | 0.96 | scipy |
| 203 | array | tan float64 | 10 threads | 1e3 | 0.96 | numpy |
| 204 | fft | dct type 2 axis 0 | 1 thread | 1024 | 0.96 | scipy |
| 205 | array | cosh float64 | 1 thread | 1e7 | 0.96 | numexpr |
| 206 | special | erfc | 1 thread | 1e3 | 0.96 | scipy |
| 207 | array | concat matrices axis 1 | 1 thread | 1e5 | 0.96 | numpy |
| 208 | linalg | matrix_norm 2 | 10 threads | 2048 | 0.96 | numpy |
| 209 | strings | slice | 1 thread | 1e6 | 0.96 | polars |
| 210 | sparse | factor_solve ldlt | 1 thread | 100 | 0.96 | cholmod |
| 211 | array | log1p float64 | 1 thread | 1e6 | 0.96 | numexpr |
| 212 | array | exp float32 | 10 threads | 1e7 | 0.96 | numexpr |
| 213 | array | acos float64 | 1 thread | 1e5 | 0.96 | numexpr |
| 214 | array | concat matrices axis 1 | 10 threads | 1e5 | 0.96 | numpy |
| 215 | array | cos float64 | 1 thread | 1e6 | 0.96 | numexpr |
| 216 | array | * complex64 | 1 thread | 1e7 | 0.96 | numpy |
| 217 | array | asin float64 | 1 thread | 1e6 | 0.96 | numexpr |
| 218 | array | sin complex64 | 1 thread | 1e4 | 0.96 | numpy |
| 219 | linalg | cond | 10 threads | 2048 | 0.96 | numpy |
| 220 | array | astype float64 to complex128 | 1 thread | 1e7 | 0.96 | numpy |
| 221 | sparse | matrix vector csc | 1 thread | 1e5 | 0.96 | scipy |
| 222 | linalg | det F-order | 10 threads | 1024 | 0.96 | numpy |
| 223 | array | astype int64 to int32 | 1 thread | 1e5 | 0.96 | numpy |
| 224 | array | acos float64 | 1 thread | 1e7 | 0.96 | numpy |
| 225 | array | sin float64 | 1 thread | 1e5 | 0.96 | numexpr |
| 226 | special | si and ci | 10 threads | 1e3 | 0.96 | scipy |
| 227 | array | argmax float64 axis 1 | 1 thread | 1e3 | 0.96 | numpy |
| 228 | array | matmul float64 tall-skinny | 1 thread | 1e6 | 0.96 | numpy |
| 229 | array | zeros then write | 1 thread | 1e6 | 0.96 | numpy |
| 230 | array | atan float64 | 1 thread | 1e7 | 0.96 | numexpr |
| 231 | array | diff float64 | 10 threads | 1e5 | 0.96 | numpy |
| 232 | array | matmul float32 | 1 thread | 256 | 0.96 | numpy |
| 233 | array | asin float64 | 1 thread | 1e7 | 0.96 | numpy |
| 234 | sparse | iterative_solve gmres | 1 thread | 1e5 | 0.96 | scipy |
| 235 | array | exp float64 out | 1 thread | 1e7 | 0.96 | numexpr |
| 236 | array | acos float64 | 1 thread | 1e7 | 0.96 | numexpr |
| 237 | sparse | solve hermitian | 10 threads | 100 | 0.96 | cholmod |
| 238 | strings | find no match long texts | 1 thread | 1e5 | 0.96 | polars |
| 239 | array | atan float64 | 1 thread | 1e7 | 0.97 | numpy |
| 240 | array | tan float64 | 1 thread | 1e3 | 0.97 | numpy |
| 241 | strings | set_intersection strings | 1 thread | 1e6 | 0.97 | polars |
| 242 | array | exp float64 | 1 thread | 1e5 | 0.97 | numexpr |
| 243 | array | astype float32 to float64 | 1 thread | 1e4 | 0.97 | numpy |
| 244 | linalg | hessenberg | 10 threads | 2048 | 0.97 | scipy |
| 245 | array | cosh float64 | 1 thread | 1e5 | 0.97 | numexpr |
| 246 | sparse | solve hermitian | 1 thread | 100 | 0.97 | cholmod |
| 247 | array | exp float64 out | 10 threads | 1e7 | 0.97 | numexpr |
| 248 | array | exp float64 out | 1 thread | 1e6 | 0.97 | numexpr |
| 249 | array | cosh float64 | 1 thread | 1e6 | 0.97 | numexpr |
| 250 | sparse | least_squares tall | 10 threads | 10 | 0.97 | spqr |
| 251 | array | atan float32 | 1 thread | 1e6 | 0.97 | numexpr |
| 252 | linalg | lu | 10 threads | 64 | 0.97 | scipy |
| 253 | array | atan float32 | 1 thread | 1e7 | 0.97 | numexpr |
| 254 | strings | normalize NFKD | 1 thread | 1e4 | 0.97 | pyarrow |
| 255 | array | cos float64 | 1 thread | 1e7 | 0.97 | numexpr |
| 256 | sparse | matrix vector complex128 | 1 thread | 1e6 | 0.97 | scipy |
| 257 | array | angle complex128 | 1 thread | 1e7 | 0.97 | numpy |
| 258 | array | angle complex128 | 1 thread | 1e5 | 0.97 | numpy |
| 259 | linalg | qr complex128 | 1 thread | 64 | 0.97 | scipy |
| 260 | array | sin float64 | 1 thread | 1e6 | 0.97 | numexpr |
| 261 | array | atan float32 | 1 thread | 1e7 | 0.97 | numpy |
| 262 | array | + float64 | 1 thread | 1e7 | 0.97 | numpy |
| 263 | array | exp float64 strided | 1 thread | 1e5 | 0.97 | numpy |
| 264 | random | permutation | 1 thread | 1e6 | 0.97 | numpy_pcg64 |
| 265 | array | atan2 float64 | 1 thread | 1e5 | 0.97 | numpy |
| 266 | fft | fft complex128 rows | 10 threads | 8192 | 0.97 | scipy |
| 267 | array | concat matrices axis 1 | 1 thread | 1e6 | 0.97 | numpy |
| 268 | array | matmul float64 | 1 thread | 1024 | 0.97 | numpy |
| 269 | array | cosh float64 | 1 thread | 1e7 | 0.97 | numpy |
| 270 | array | atan float64 | 1 thread | 1e6 | 0.97 | numexpr |
| 271 | fft | fft complex128 ortho | 10 threads | 8388608 | 0.97 | scipy |
| 272 | special | zeta hurwitz | 1 thread | 1e6 | 0.97 | scipy |
| 273 | fft | fft complex128 2-D | 1 thread | 1024 | 0.97 | scipy |
| 274 | array | concat matrices axis 0 | 1 thread | 1e5 | 0.97 | numpy |
| 275 | array | cosh float64 | 1 thread | 1e6 | 0.97 | numpy |
| 276 | array | atan float32 | 10 threads | 1e7 | 0.97 | numexpr |
| 277 | sparse | least_squares tall | 1 thread | 10 | 0.97 | spqr |
| 278 | special | erfc | 10 threads | 1e3 | 0.97 | scipy |
| 279 | strings | string to float64 | 1 thread | 1e4 | 0.97 | polars |
| 280 | array | atan float32 | 1 thread | 1e5 | 0.97 | numpy |
| 281 | linalg | det F-order | 10 threads | 2048 | 0.97 | numpy |
| 282 | array | exp float64 out | 1 thread | 1e7 | 0.97 | numpy |
| 283 | sparse | factorize qr tall | 10 threads | 10 | 0.97 | spqr |
| 284 | fft | fft complex128 2-D odd | 10 threads | 1500 | 0.97 | scipy |
| 285 | random | permutation of columns independent | 1 thread | 1e6 | 0.97 | numpy_sfc64 |
| 286 | special | log_sub_exp | 10 threads | 1e3 | 0.97 | numpy |
| 287 | array | matmul complex128 | 10 threads | 4096 | 0.98 | numpy |
| 288 | array | maximum float64 out | 1 thread | 1e7 | 0.98 | numpy |
| 289 | array | matmul matrix vector | 1 thread | 1e6 | 0.98 | numpy |
| 290 | linalg | qr complex128 | 1 thread | 256 | 0.98 | scipy |
| 291 | sparse | iterative_solve cg jacobi | 1 thread | 300 | 0.98 | scipy |
| 292 | array | astype float64 to float32 | 1 thread | 1e6 | 0.98 | numpy |
| 293 | array | exp float64 | 1 thread | 1e7 | 0.98 | numpy |
| 294 | array | + int32 | 1 thread | 1e7 | 0.98 | numpy |
| 295 | special | zeta hurwitz | 1 thread | 1e7 | 0.98 | scipy |
| 296 | special | erfc out | 10 threads | 1e3 | 0.98 | scipy |
| 297 | array | atan float32 | 1 thread | 1e5 | 0.98 | numexpr |
| 298 | array | astype float64 to float32 | 10 threads | 1e5 | 0.98 | numpy |
| 299 | array | asin float64 | 1 thread | 1e4 | 0.98 | numpy |
| 300 | array | asin float64 | 1 thread | 1e6 | 0.98 | numpy |
| 301 | array | nextafter float64 | 1 thread | 1e5 | 0.98 | numexpr |
| 302 | array | * complex128 | 1 thread | 1e5 | 0.98 | numpy |
| 303 | array | trunc float64 | 1 thread | 1e7 | 0.98 | numpy |
| 304 | strings | slice | 1 thread | 1e7 | 0.98 | polars |
| 305 | array | isinf float64 | 1 thread | 1e7 | 0.98 | numpy |
| 306 | array | acos float64 | 1 thread | 1e6 | 0.98 | numexpr |
| 307 | sparse | to_dense | 1 thread | 1e3 | 0.98 | scipy |
| 308 | array | concat two vectors | 1 thread | 1e6 | 0.98 | numpy |
| 309 | array | matmul float64 tall-skinny | 10 threads | 1e6 | 0.98 | numpy |
| 310 | array | rint float64 | 1 thread | 1e7 | 0.98 | numpy |
| 311 | random | permutation of columns independent | 1 thread | 1e7 | 0.98 | numpy_sfc64 |
| 312 | array | atan float32 | 10 threads | 1e4 | 0.98 | numpy |
| 313 | array | atan float64 | 1 thread | 1e4 | 0.98 | numpy |
| 314 | array | log float64 | 10 threads | 1e4 | 0.98 | numpy |
| 315 | array | isfinite float64 | 1 thread | 1e7 | 0.98 | numpy |
| 316 | array | tile float64 | 1 thread | 1e7 | 0.98 | numpy |
| 317 | linalg | eig general | 10 threads | 256 | 0.98 | scipy |
| 318 | array | atan2 float64 | 1 thread | 1e4 | 0.98 | numexpr |
| 319 | array | matmul complex128 | 10 threads | 1024 | 0.98 | numpy |
| 320 | linalg | cholesky | 1 thread | 256 | 0.98 | scipy |
| 321 | linalg | sqrtm | 10 threads | 64 | 0.98 | scipy |
| 322 | array | sin float64 | 1 thread | 1e7 | 0.98 | numexpr |
| 323 | linalg | eig general | 10 threads | 256 | 0.98 | numpy |
| 324 | special | log_sub_exp | 1 thread | 1e4 | 0.98 | numpy |
| 325 | array | astype float32 to float64 | 1 thread | 1e5 | 0.98 | numpy |
| 326 | array | exp float64 strided | 10 threads | 1e7 | 0.98 | numexpr |
| 327 | linalg | svd complex128 | 10 threads | 1024 | 0.98 | numpy |
| 328 | array | astype float32 to float64 | 1 thread | 1e6 | 0.98 | numpy |
| 329 | linalg | svd full | 1 thread | 64 | 0.98 | scipy |
| 330 | array | matmul complex128 | 1 thread | 256 | 0.98 | numpy |
| 331 | linalg | matrix_norm nuc | 10 threads | 1024 | 0.98 | scipy |
| 332 | array | to_numpy | 10 threads | 10 | 0.98 | numpy |
| 333 | array | atan float64 | 1 thread | 1e6 | 0.98 | numpy |
| 334 | array | cosh float64 | 10 threads | 1e7 | 0.98 | numexpr |
| 335 | array | ravel_index 2-D | 10 threads | 1e7 | 0.98 | numpy |
| 336 | array | cosh float64 | 1 thread | 1e5 | 0.98 | numpy |
| 337 | array | sinh float64 | 1 thread | 1e6 | 0.98 | numpy |
| 338 | array | isfinite float64 | 10 threads | 1e5 | 0.98 | numpy |
| 339 | linalg | qr complex128 | 10 threads | 64 | 0.98 | scipy |
| 340 | array | atan float32 | 1 thread | 1e4 | 0.98 | numpy |
| 341 | linalg | cholesky | 10 threads | 256 | 0.98 | scipy |
| 342 | special | si and ci | 1 thread | 1e3 | 0.98 | scipy |
| 343 | array | atan float32 | 1 thread | 1e6 | 0.98 | numpy |
| 344 | linalg | cholesky complex128 | 1 thread | 256 | 0.98 | scipy |
| 345 | array | + int64 | 1 thread | 1e6 | 0.98 | numpy |
| 346 | array | asin float64 | 10 threads | 1e7 | 0.98 | numexpr |
| 347 | array | cos float64 | 1 thread | 1e7 | 0.98 | numpy |
| 348 | sparse | iterative_solve cg | 1 thread | 300 | 0.98 | scipy |
| 349 | array | matmul complex64 | 1 thread | 4096 | 0.98 | numpy |
| 350 | linalg | cholesky complex128 | 10 threads | 256 | 0.98 | scipy |
| 351 | sparse | to_dense | 10 threads | 1e3 | 0.98 | scipy |
| 352 | array | clip float64 | 10 threads | 1e5 | 0.99 | numpy |
| 353 | array | cos float64 | 10 threads | 1e7 | 0.99 | numexpr |
| 354 | array | exp float64 strided | 1 thread | 1e7 | 0.99 | numexpr |
| 355 | array | sinh float64 | 1 thread | 1e6 | 0.99 | numexpr |
| 356 | array | angle complex128 | 1 thread | 1e6 | 0.99 | numpy |
| 357 | array | log1p float64 | 1 thread | 1e4 | 0.99 | numpy |
| 358 | special | log_beta | 1 thread | 10 | 0.99 | scipy |
| 359 | special | erfc out | 1 thread | 1e3 | 0.99 | scipy |
| 360 | array | acos float64 | 1 thread | 1e6 | 0.99 | numpy |
| 361 | array | einsum ij,jk->ik | 10 threads | 1024 | 0.99 | numpy |
| 362 | array | bincount weights | 1 thread | 1e5 | 0.99 | numpy |
| 363 | array | sinh float64 | 1 thread | 1e7 | 0.99 | numexpr |
| 364 | array | * complex64 | 1 thread | 1e5 | 0.99 | numpy |
| 365 | linalg | schur | 1 thread | 64 | 0.99 | scipy |
| 366 | fft | fft complex128 2-D | 10 threads | 1024 | 0.99 | scipy |
| 367 | array | sinh float64 | 1 thread | 1e5 | 0.99 | numexpr |
| 368 | array | matmul float64 tall-skinny | 1 thread | 1e4 | 0.99 | numpy |
| 369 | array | sum float64 strided | 1 thread | 1e6 | 0.99 | numpy |
| 370 | linalg | eig hermitian index_range | 10 threads | 256 | 0.99 | scipy |
| 371 | linalg | eig general | 10 threads | 64 | 0.99 | numpy |
| 372 | array | matmul float32 matrix vector | 10 threads | 1e6 | 0.99 | numpy |
| 373 | linalg | matrix_power 5 | 10 threads | 2048 | 0.99 | numpy |
| 374 | array | bincount weights | 1 thread | 1e7 | 0.99 | numpy |
| 375 | array | cosh float64 | 1 thread | 1e4 | 0.99 | numpy |
| 376 | array | concat two vectors | 10 threads | 1e4 | 0.99 | numpy |
| 377 | array | eye | 1 thread | 1e7 | 0.99 | numpy |
| 378 | linalg | eig hermitian batch 64x64 | 1 thread | 10 | 0.99 | numpy |
| 379 | array | * complex128 | 1 thread | 1e7 | 0.99 | numpy |
| 380 | array | sinh float64 | 1 thread | 1e7 | 0.99 | numpy |
| 381 | linalg | svd full | 1 thread | 64 | 0.99 | numpy |
| 382 | linalg | svd complex128 | 10 threads | 64 | 0.99 | scipy |
| 383 | array | clip float64 | 1 thread | 1e5 | 0.99 | numpy |
| 384 | linalg | schur | 10 threads | 256 | 0.99 | scipy |
| 385 | array | to_numpy | 10 threads | 1e4 | 0.99 | numpy |
| 386 | linalg | eig general | 10 threads | 1024 | 0.99 | numpy |
| 387 | linalg | det F-order | 1 thread | 1024 | 0.99 | numpy |
| 388 | array | exp float64 | 1 thread | 1e6 | 0.99 | numexpr |
| 389 | array | matmul float64 transposed | 10 threads | 4096 | 0.99 | numpy |
| 390 | array | + int64 | 10 threads | 1e5 | 0.99 | numpy |
| 391 | linalg | sqrtm | 1 thread | 64 | 0.99 | scipy |
| 392 | array | concat two vectors | 1 thread | 1e4 | 0.99 | numpy |
| 393 | linalg | eig general | 1 thread | 64 | 0.99 | scipy |
| 394 | linalg | svd complex128 | 1 thread | 64 | 0.99 | scipy |
| 395 | array | sin float64 | 1 thread | 1e7 | 0.99 | numpy |
| 396 | array | expm1 float64 | 1 thread | 1e7 | 0.99 | numexpr |
| 397 | strings | hash | 1 thread | 1e7 | 0.99 | polars |
| 398 | array | acos float64 | 10 threads | 1e7 | 0.99 | numexpr |
| 399 | array | matmul complex128 | 10 threads | 256 | 0.99 | numpy |
| 400 | array | matmul float64 transposed | 1 thread | 4096 | 0.99 | numpy |
| 401 | array | concat matrices axis 0 | 1 thread | 1e6 | 0.99 | numpy |
| 402 | linalg | svd full | 1 thread | 8 | 0.99 | scipy |
| 403 | array | / float64 | 1 thread | 1e6 | 0.99 | numpy |
| 404 | array | astype float64 to complex128 | 10 threads | 1e4 | 0.99 | numpy |
| 405 | array | exp float64 | 1 thread | 1e7 | 0.99 | numexpr |
| 406 | linalg | eig general | 10 threads | 64 | 0.99 | scipy |
| 407 | array | einsum ij,jk->ik | 10 threads | 256 | 0.99 | numpy |
| 408 | array | isfinite float64 | 1 thread | 1e5 | 0.99 | numpy |
| 409 | array | - float64 | 1 thread | 1e5 | 0.99 | numpy |
| 410 | array | expm1 float64 | 1 thread | 1e6 | 0.99 | numexpr |
| 411 | array | matmul float64 transposed | 10 threads | 2048 | 0.99 | numpy |
| 412 | linalg | eig general | 1 thread | 64 | 0.99 | numpy |
| 413 | array | atan2 float64 | 10 threads | 1e7 | 0.99 | numexpr |
| 414 | linalg | eig hermitian index_range | 10 threads | 1024 | 0.99 | scipy |
| 415 | array | atan float64 | 10 threads | 1e7 | 0.99 | numexpr |
| 416 | linalg | svd complex128 | 10 threads | 256 | 0.99 | scipy |
| 417 | array | hypot float64 | 10 threads | 1e7 | 0.99 | numexpr |
| 418 | linalg | matrix_norm nuc | 10 threads | 2048 | 0.99 | numpy |
| 419 | array | roll float64 matrix axis 1 | 1 thread | 1e7 | 0.99 | numpy |
| 420 | array | exp float64 | 10 threads | 1e6 | 0.99 | numexpr |
| 421 | array | cbrt float64 | 1 thread | 1e7 | 0.99 | numpy |
| 422 | array | += float64 | 1 thread | 1e6 | 0.99 | numpy |
| 423 | linalg | eig hermitian values | 10 threads | 256 | 0.99 | numpy |
| 424 | array | atan2 float64 | 1 thread | 1e7 | 0.99 | numexpr |
| 425 | linalg | qr complete | 1 thread | 64 | 0.99 | scipy |
| 426 | sparse | matrix_norm fro | 10 threads | 1e6 | 0.99 | scipy |
| 427 | array | matmul float64 | 1 thread | 4096 | 0.99 | numpy |
| 428 | sparse | factorize cholesky | 1 thread | 100 | 0.99 | cholmod |
| 429 | array | matmul float32 | 1 thread | 4096 | 0.99 | numpy |
| 430 | array | concat two vectors | 1 thread | 1e5 | 0.99 | numpy |
| 431 | linalg | eig_tridiagonal | 10 threads | 100 | 0.99 | scipy |
| 432 | linalg | eig_tridiagonal | 1 thread | 100 | 0.99 | scipy |
| 433 | array | log float64 | 1 thread | 1e6 | 0.99 | numpy |
| 434 | linalg | eig_tridiagonal values | 10 threads | 4000 | 0.99 | scipy |
| 435 | linalg | svd full | 1 thread | 2048 | 0.99 | scipy |
| 436 | array | atan2 float64 | 1 thread | 1e6 | 0.99 | numexpr |
| 437 | linalg | matrix_power 5 | 1 thread | 4096 | 0.99 | numpy |
| 438 | linalg | eig general | 1 thread | 256 | 0.99 | numpy |
| 439 | linalg | eig hermitian generalized | 10 threads | 64 | 0.99 | scipy |
| 440 | linalg | matrix_power 5 | 10 threads | 4096 | 0.99 | numpy |
| 441 | array | minimum float64 | 1 thread | 1e6 | 0.99 | numpy |
| 442 | linalg | schur | 10 threads | 64 | 0.99 | scipy |
| 443 | array | to_numpy | 10 threads | 1e3 | 0.99 | numpy |
| 444 | array | exp float64 strided | 1 thread | 1e7 | 0.99 | numpy |
| 445 | array | cos float64 | 1 thread | 1e6 | 0.99 | numpy |
| 446 | array | sinh float64 | 1 thread | 1e5 | 0.99 | numpy |
| 447 | array | matmul complex64 | 1 thread | 256 | 0.99 | numpy |
| 448 | linalg | eig hermitian values | 10 threads | 1024 | 0.99 | numpy |
| 449 | array | sinh float64 | 10 threads | 1e7 | 0.99 | numexpr |
| 450 | linalg | solve transpose | 10 threads | 1024 | 0.99 | numpy |
