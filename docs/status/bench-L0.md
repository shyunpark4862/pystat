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
release build, after eleven optimization passes, with no other heavy process running. The
history columns from "After pass 9, one input" on timed one input per size.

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

| Module | Cases | Below 1.0 in a condition | 1.0 to 1.2 at worst | After pass 9 | After pass 9, one input | After pass 7 | Cases overhauled | After review 2 | After pass 6 | After pass 5 | After passes 2 to 4 | After pass 1 | Before |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| array | 291 | 7 | 43 | 6 / 38 | 6 / 41 | 11 / 41 | 41 / 55 | 5 / 5 | 4 / 7 | 4 / 7 | 5 / 24 | 23 / 44 | 64 / 43 |
| fft | 53 | 0 | 0 | 0 / 0 | 0 / 0 | 1 / 1 | 14 / 3 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 2 | 5 / 3 |
| linalg | 116 | 1 | 15 | 0 / 28 | 1 / 29 | 4 / 25 | 9 / 58 | 0 / 8 | 0 / 8 | 0 / 8 | 0 / 8 | 2 / 12 | 3 / 10 |
| random | 19 | 0 | 0 | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 4 / 4 |
| sparse | 86 | 0 | 0 | 0 / 5 | 0 / 6 | 1 / 7 | 6 / 10 | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 2 | 2 / 4 | 10 / 4 |
| special | 88 | 2 | 2 | 2 / 8 | 2 / 11 | 3 / 17 | 29 / 22 | 2 / 12 | 2 / 12 | 7 / 10 | 15 / 9 | 36 / 7 | 41 / 3 |
| strings | 53 | 0 | 3 | 0 / 3 | 0 / 2 | 0 / 2 | 3 / 5 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 2 | 21 / 3 |

## Below 1.0 (11 rows), slowest first

| # | Module | Case | Condition | Ratio | Comparator | Ratio per size |
|---:|---|---|---|---:|---|---|
| 1 | special | hyp2f1 | 1 thread | 0.69 | scipy | 10: 0.78, 1e3: 0.70, 1e4: 0.66, 1e5: 0.66, 1e6: 0.66 |
| 2 | array | astype float64 to int32 | 1 thread | 0.93 | numpy | 10: 0.63, 1e3: 0.89, 1e4: 1.03, 1e5: 1.05, 1e6: 1.04, 1e7: 1.03 |
| 3 | array | astype float64 to uint8 | 1 thread | 0.93 | numpy | 10: 0.59, 1e3: 0.88, 1e4: 1.05, 1e5: 1.07, 1e6: 1.06, 1e7: 1.06 |
| 4 | array | scalar exp | 10 threads | 0.95 | math | 1: 0.95 |
| 5 | array | scalar sin | 1 thread | 0.96 | math | 1: 0.96 |
| 6 | array | scalar exp | 1 thread | 0.98 | math | 1: 0.98 |
| 7 | special | erf scalar against math | 10 threads | 0.98 | math | 1: 0.98 |
| 8 | array | scalar sqrt | 1 thread | 0.99 | math | 1: 0.99 |
| 9 | array | to_numpy | 1 thread | 0.99 | numpy | 10: 1.01, 1e3: 0.97, 1e4: 0.99, 1e5: 1.00, 1e6: 0.99, 1e7: 0.99 |
| 10 | array | astype float64 to int64 | 1 thread | 0.99 | numpy | 10: 0.60, 1e3: 0.92, 1e4: 1.12, 1e5: 1.16, 1e6: 1.18, 1e7: 1.13 |
| 11 | linalg | eig hermitian batch 64x64 | 1 thread | 0.99 | numpy | 10: 0.99, 100: 1.00, 1e3: 1.00 |

## Between 1.0 and 1.2 (79 rows)

| # | Module | Case | Condition | Ratio | Comparator | Ratio per size |
|---:|---|---|---|---:|---|---|
| 1 | array | to_numpy | 10 threads | 1.00 | numpy | 10: 1.00, 1e3: 1.00, 1e4: 0.99, 1e5: 1.00, 1e6: 0.98, 1e7: 1.00 |
| 2 | special | erf scalar against math | 1 thread | 1.00 | math | 1: 1.00 |
| 3 | linalg | svd batch 64x64 | 1 thread | 1.00 | numpy | 10: 1.01, 100: 1.00, 1e3: 1.00 |
| 4 | linalg | eig hermitian batch 16x16 | 1 thread | 1.00 | numpy | 10: 1.02, 1e3: 0.99, 1e4: 1.00 |
| 5 | array | scalar sin | 10 threads | 1.02 | math | 1: 1.02 |
| 6 | array | scalar sqrt | 10 threads | 1.02 | math | 1: 1.02 |
| 7 | array | scalar exp complex | 10 threads | 1.02 | cmath | 1: 1.02 |
| 8 | array | scalar atan2 | 1 thread | 1.03 | math | 1: 1.03 |
| 9 | array | scalar exp complex | 1 thread | 1.03 | cmath | 1: 1.03 |
| 10 | linalg | svd complex128 | 1 thread | 1.04 | scipy, numpy 1.05 | 8: 1.14, 64: 0.98, 256: 1.02, 1024: 1.04, 2048: 1.02 |
| 11 | strings | replace first | 1 thread | 1.04 | pyarrow | 10: 2.71, 1e3: 0.85, 1e4: 0.86, 1e5: 0.84, 1e6: 0.89, 1e7: 0.86 |
| 12 | linalg | svd complex128 | 10 threads | 1.04 | scipy, numpy 1.06 | 8: 1.14, 64: 0.99, 256: 1.03, 1024: 1.05, 2048: 1.02 |
| 13 | special | bessel_y | 1 thread | 1.05 | scipy | 10: 1.08, 1e3: 1.04, 1e4: 1.05, 1e5: 1.04, 1e6: 1.04 |
| 14 | array | scalar atan2 | 10 threads | 1.05 | math | 1: 1.05 |
| 15 | array | atan2 float64 | 1 thread | 1.06 | numpy | 10: 1.64, 1e3: 1.23, 1e4: 0.89, 1e5: 0.85, 1e6: 0.96, 1e7: 0.96 |
| 16 | linalg | least_squares svd | 10 threads | 1.07 | numpy | 8: 1.29, 64: 1.01, 256: 1.01, 1024: 1.02, 2048: 1.04 |
| 17 | array | ravel_index 2-D | 1 thread | 1.07 | numpy | 10: 1.40, 1e3: 1.14, 1e4: 1.20, 1e5: 1.12, 1e6: 1.03, 1e7: 0.69 |
| 18 | strings | replace | 1 thread | 1.08 | pyarrow | 10: 2.66, 1e3: 0.95, 1e4: 0.89, 1e5: 0.89, 1e6: 0.90, 1e7: 0.88 |
| 19 | linalg | least_squares svd | 1 thread | 1.08 | numpy | 8: 1.40, 64: 1.01, 256: 1.01, 1024: 1.02, 2048: 1.02 |
| 20 | array | bincount weights | 1 thread | 1.08 | numpy | 10: 1.53, 1e3: 1.06, 1e4: 0.93, 1e5: 0.99, 1e6: 1.08, 1e7: 1.00 |
| 21 | array | exp float64 strided | 1 thread | 1.08 | numpy | 10: 1.57, 1e3: 1.02, 1e4: 1.05, 1e5: 1.00, 1e6: 0.99, 1e7: 0.97 |
| 22 | array | asin float64 | 1 thread | 1.09 | numpy | 10: 1.87, 1e3: 1.06, 1e4: 0.91, 1e5: 1.01, 1e6: 0.96, 1e7: 0.97 |
| 23 | special | zeta hurwitz | 1 thread | 1.09 | scipy | 10: 1.42, 1e3: 1.27, 1e4: 1.00, 1e5: 0.99, 1e6: 0.97, 1e7: 0.98 |
| 24 | array | gather int64 indices | 1 thread | 1.09 | numpy | 10: 1.46, 1e3: 1.09, 1e4: 1.05, 1e5: 0.92, 1e6: 1.00, 1e7: 1.11 |
| 25 | linalg | svd full | 1 thread | 1.10 | scipy, numpy 1.12 | 8: 1.10, 64: 0.98, 256: 1.12, 1024: 1.17, 2048: 1.11 |
| 26 | linalg | det batch 64x64 | 1 thread | 1.10 | numpy | 10: 1.10, 100: 1.08, 1e3: 1.11 |
| 27 | linalg | svd full | 10 threads | 1.10 | scipy, numpy 1.13 | 8: 1.08, 64: 0.98, 256: 1.09, 1024: 1.20, 2048: 1.18 |
| 28 | linalg | qr complex128 | 1 thread | 1.11 | scipy | 8: 1.32, 64: 1.00, 256: 1.08, 1024: 1.10, 2048: 1.05 |
| 29 | array | bincount weights | 10 threads | 1.11 | numpy | 10: 1.67, 1e3: 1.01, 1e4: 0.94, 1e5: 0.99, 1e6: 1.14, 1e7: 1.07 |
| 30 | array | cosh float64 | 1 thread | 1.12 | numpy | 10: 2.02, 1e3: 1.03, 1e4: 0.99, 1e5: 0.99, 1e6: 0.97, 1e7: 0.97 |
| 31 | array | atan float32 | 1 thread | 1.12 | numpy | 10: 2.09, 1e3: 1.03, 1e4: 0.97, 1e5: 0.98, 1e6: 0.99, 1e7: 0.97 |
| 32 | linalg | qr complex128 | 10 threads | 1.12 | scipy | 8: 1.32, 64: 1.00, 256: 1.08, 1024: 1.14, 2048: 1.09 |
| 33 | array | maximum float64 | 1 thread | 1.12 | numpy | 10: 2.34, 1e3: 1.40, 1e4: 0.86, 1e5: 0.72, 1e6: 1.00, 1e7: 1.00 |
| 34 | array | atan float64 | 1 thread | 1.12 | numpy | 10: 1.86, 1e3: 1.13, 1e4: 1.04, 1e5: 0.96, 1e6: 0.98, 1e7: 0.98 |
| 35 | array | log1p float64 | 1 thread | 1.13 | numpy | 10: 1.99, 1e3: 1.03, 1e4: 1.00, 1e5: 0.99, 1e6: 1.01, 1e7: 0.99 |
| 36 | array | exp float64 out | 1 thread | 1.13 | numpy | 10: 1.86, 1e3: 1.12, 1e4: 1.05, 1e5: 0.98, 1e6: 0.99, 1e7: 0.97 |
| 37 | array | acosh float64 | 1 thread | 1.13 | numpy | 10: 1.95, 1e3: 1.05, 1e4: 1.01, 1e5: 1.00, 1e6: 1.00, 1e7: 1.00 |
| 38 | array | - float64 | 1 thread | 1.13 | numpy | 10: 2.35, 1e3: 1.41, 1e4: 0.86, 1e5: 0.71, 1e6: 1.02, 1e7: 1.00 |
| 39 | array | cos float64 | 1 thread | 1.13 | numpy | 10: 1.87, 1e3: 1.04, 1e4: 0.98, 1e5: 1.08, 1e6: 1.00, 1e7: 1.00 |
| 40 | array | sinh float64 | 1 thread | 1.13 | numpy | 10: 2.08, 1e3: 1.04, 1e4: 1.01, 1e5: 0.99, 1e6: 0.98, 1e7: 0.98 |
| 41 | array | nextafter float64 | 1 thread | 1.13 | numpy | 10: 1.95, 1e3: 1.11, 1e4: 1.01, 1e5: 1.00, 1e6: 0.99, 1e7: 0.98 |
| 42 | array | + int64 | 1 thread | 1.14 | numpy | 10: 2.31, 1e3: 1.49, 1e4: 0.87, 1e5: 0.73, 1e6: 1.00, 1e7: 1.01 |
| 43 | linalg | eig_tridiagonal | 1 thread | 1.14 | scipy | 10: 1.72, 100: 0.98, 1e3: 0.88 |
| 44 | array | minimum float64 | 1 thread | 1.14 | numpy | 10: 2.27, 1e3: 1.31, 1e4: 1.03, 1e5: 0.72, 1e6: 1.00, 1e7: 1.00 |
| 45 | array | log float64 | 1 thread | 1.14 | numpy | 10: 2.12, 1e3: 1.05, 1e4: 1.00, 1e5: 1.00, 1e6: 0.99, 1e7: 1.00 |
| 46 | array | * complex128 | 1 thread | 1.14 | numpy | 10: 2.18, 1e3: 1.18, 1e4: 1.01, 1e5: 0.92, 1e6: 0.97, 1e7: 0.96 |
| 47 | array | log2 float64 | 1 thread | 1.14 | numpy | 10: 2.11, 1e3: 1.07, 1e4: 1.01, 1e5: 1.00, 1e6: 0.99, 1e7: 1.00 |
| 48 | array | acos float64 | 1 thread | 1.15 | numpy | 10: 1.96, 1e3: 1.15, 1e4: 1.03, 1e5: 1.03, 1e6: 0.99, 1e7: 0.96 |
| 49 | array | cbrt float64 | 1 thread | 1.15 | numpy | 10: 2.20, 1e3: 1.05, 1e4: 1.01, 1e5: 1.00, 1e6: 0.99, 1e7: 0.99 |
| 50 | array | expm1 float64 | 1 thread | 1.15 | numpy | 10: 2.07, 1e3: 1.04, 1e4: 1.08, 1e5: 1.01, 1e6: 1.00, 1e7: 0.99 |
| 51 | array | / float64 | 1 thread | 1.15 | numpy | 10: 2.23, 1e3: 1.41, 1e4: 0.86, 1e5: 0.86, 1e6: 1.01, 1e7: 1.01 |
| 52 | array | log float32 | 1 thread | 1.16 | numpy | 10: 2.23, 1e3: 1.07, 1e4: 1.01, 1e5: 1.00, 1e6: 1.00, 1e7: 1.00 |
| 53 | array | exp float64 | 1 thread | 1.16 | numpy | 10: 1.98, 1e3: 1.16, 1e4: 1.07, 1e5: 1.04, 1e6: 0.98, 1e7: 0.96 |
| 54 | array | astype int64 to int32 | 1 thread | 1.16 | numpy | 10: 2.22, 1e3: 1.56, 1e4: 1.08, 1e5: 0.84, 1e6: 0.82, 1e7: 0.94 |
| 55 | linalg | eig_tridiagonal | 10 threads | 1.16 | scipy | 10: 1.74, 100: 0.99, 1e3: 0.91 |
| 56 | linalg | solve batch 64x64 | 1 thread | 1.17 | numpy | 10: 1.17, 100: 1.15, 1e3: 1.18 |
| 57 | array | matmul float64 transposed | 1 thread | 1.17 | numpy | 8: 2.41, 64: 1.23, 256: 0.92, 1024: 0.93, 2048: 1.00, 4096: 0.99 |
| 58 | array | sin float64 | 1 thread | 1.17 | numpy | 10: 1.89, 1e3: 1.15, 1e4: 1.05, 1e5: 1.07, 1e6: 1.02, 1e7: 1.01 |
| 59 | linalg | solve_lyapunov | 1 thread | 1.17 | scipy | 8: 1.74, 64: 1.00, 256: 1.00, 512: 1.07 |
| 60 | linalg | eig hermitian generalized | 1 thread | 1.17 | scipy | 8: 2.04, 64: 1.01, 256: 1.02, 1024: 1.02, 2048: 1.02 |
| 61 | linalg | solve_lyapunov | 10 threads | 1.17 | scipy | 8: 1.72, 64: 1.01, 256: 0.99, 512: 1.07 |
| 62 | array | matmul float64 transposed | 10 threads | 1.17 | numpy | 8: 2.39, 64: 1.19, 256: 0.89, 1024: 1.02, 2048: 1.00, 4096: 0.99 |
| 63 | array | asarray from DLPack | 10 threads | 1.17 | numpy | 10: 1.15, 1e3: 1.19, 1e4: 1.16, 1e5: 1.17, 1e6: 1.19, 1e7: 1.17 |
| 64 | array | concat 100 pieces | 1 thread | 1.17 | numpy | 10: 1.41, 1e3: 1.41, 1e4: 1.14, 1e5: 1.13, 1e6: 1.01, 1e7: 1.00 |
| 65 | array | astype float64 to complex128 | 1 thread | 1.17 | numpy | 10: 2.36, 1e3: 1.40, 1e4: 1.09, 1e5: 0.82, 1e6: 0.88, 1e7: 1.00 |
| 66 | linalg | cholesky batch 16x16 | 1 thread | 1.17 | numpy | 10: 1.38, 1e3: 1.09, 1e4: 1.08 |
| 67 | array | angle complex128 | 1 thread | 1.17 | numpy | 10: 3.24, 1e3: 0.87, 1e4: 0.92, 1e5: 1.07, 1e6: 0.97, 1e7: 0.98 |
| 68 | linalg | eig hermitian generalized | 10 threads | 1.18 | scipy | 8: 2.02, 64: 1.02, 256: 1.02, 1024: 1.03, 2048: 1.03 |
| 69 | strings | length bytes | 1 thread | 1.18 | pyarrow | 10: 14.19, 1e3: 4.46, 1e4: 0.92, 1e5: 0.43, 1e6: 0.37, 1e7: 0.29 |
| 70 | array | + complex128 | 1 thread | 1.18 | numpy | 10: 2.28, 1e3: 1.20, 1e4: 1.04, 1e5: 0.93, 1e6: 1.00, 1e7: 1.00 |
| 71 | array | + complex64 | 1 thread | 1.18 | numpy | 10: 2.31, 1e3: 1.48, 1e4: 1.08, 1e5: 0.73, 1e6: 1.01, 1e7: 1.01 |
| 72 | array | * complex64 | 1 thread | 1.19 | numpy | 10: 2.25, 1e3: 1.37, 1e4: 1.06, 1e5: 0.94, 1e6: 0.97, 1e7: 0.96 |
| 73 | linalg | eig hermitian | 1 thread | 1.20 | numpy | 8: 1.52, 64: 1.01, 256: 1.05, 1024: 1.12, 2048: 1.37 |
| 74 | array | astype float64 to float32 | 1 thread | 1.20 | numpy | 10: 2.10, 1e3: 1.66, 1e4: 1.06, 1e5: 0.90, 1e6: 0.98, 1e7: 0.91 |
| 75 | array | concat two vectors | 1 thread | 1.20 | numpy | 10: 2.11, 1e3: 1.50, 1e4: 0.98, 1e5: 0.99, 1e6: 0.97, 1e7: 1.00 |
| 76 | linalg | eig general | 10 threads | 1.20 | numpy | 8: 1.17, 64: 1.00, 256: 1.01, 1024: 1.75 |
| 77 | linalg | eig general | 1 thread | 1.20 | numpy | 8: 1.16, 64: 0.99, 256: 1.02, 1024: 1.76 |
| 78 | linalg | solve_sylvester | 10 threads | 1.20 | scipy | 8: 1.63, 64: 1.02, 256: 1.08, 512: 1.16 |
| 79 | array | log10 float64 | 1 thread | 1.20 | numpy | 10: 2.17, 1e3: 1.11, 1e4: 1.06, 1e5: 1.06, 1e6: 1.05, 1e7: 1.05 |

## Sizes below 1.0 in cases that pass on the geometric mean (319 rows)

| # | Module | Case | Condition | Size | Ratio | Comparator |
|---:|---|---|---|---:|---:|---|
| 1 | strings | length bytes | 1 thread | 1e7 | 0.29 | pyarrow |
| 2 | strings | length bytes | 1 thread | 1e6 | 0.37 | pyarrow |
| 3 | strings | length bytes | 10 threads | 1e5 | 0.42 | pyarrow |
| 4 | strings | length bytes | 1 thread | 1e5 | 0.43 | pyarrow |
| 5 | array | astype float64 to uint8 | 10 threads | 10 | 0.59 | numpy |
| 6 | array | astype float64 to int64 | 10 threads | 10 | 0.60 | numpy |
| 7 | array | astype float64 to int32 | 10 threads | 10 | 0.63 | numpy |
| 8 | linalg | matrix_norm fro | 1 thread | 1024 | 0.63 | numpy |
| 9 | strings | length bytes | 10 threads | 1e7 | 0.65 | pyarrow |
| 10 | array | ravel_index 2-D | 1 thread | 1e7 | 0.69 | numpy |
| 11 | sparse | sum axis 0 | 1 thread | 1e6 | 0.70 | scipy |
| 12 | array | - float64 | 1 thread | 1e5 | 0.71 | numpy |
| 13 | array | minimum float64 | 1 thread | 1e5 | 0.72 | numpy |
| 14 | array | maximum float64 | 1 thread | 1e5 | 0.72 | numpy |
| 15 | array | + float64 | 1 thread | 1e5 | 0.73 | numpy |
| 16 | array | + complex64 | 1 thread | 1e5 | 0.73 | numpy |
| 17 | linalg | matrix_norm fro | 1 thread | 1024 | 0.73 | scipy |
| 18 | array | + int64 | 1 thread | 1e5 | 0.73 | numpy |
| 19 | array | argpartition float64 | 1 thread | 1e3 | 0.74 | numpy |
| 20 | array | + uint8 | 1 thread | 1e6 | 0.74 | numpy |
| 21 | array | trunc float64 | 1 thread | 1e5 | 0.74 | numpy |
| 22 | array | rint float64 | 1 thread | 1e5 | 0.74 | numpy |
| 23 | array | floor float64 | 1 thread | 1e5 | 0.74 | numpy |
| 24 | array | partition float64 | 10 threads | 1e3 | 0.75 | numpy |
| 25 | array | abs float64 | 1 thread | 1e6 | 0.75 | numpy |
| 26 | array | where float64 | 10 threads | 1e7 | 0.75 | numexpr |
| 27 | array | where float64 out | 10 threads | 1e7 | 0.76 | numexpr |
| 28 | array | * complex128 | 10 threads | 1e4 | 0.76 | numpy |
| 29 | array | ceil float64 | 1 thread | 1e5 | 0.77 | numpy |
| 30 | special | hyp2f1 | 10 threads | 10 | 0.77 | scipy |
| 31 | strings | replace first | 10 threads | 1e3 | 0.81 | pyarrow |
| 32 | array | astype float64 to complex128 | 1 thread | 1e5 | 0.82 | numpy |
| 33 | array | argmax float64 axis 1 | 10 threads | 1e3 | 0.82 | numpy |
| 34 | array | astype int64 to int32 | 1 thread | 1e6 | 0.82 | numpy |
| 35 | sparse | sum axis 0 | 1 thread | 1e5 | 0.83 | scipy |
| 36 | array | argmax float64 axis 1 | 1 thread | 1e3 | 0.83 | numpy |
| 37 | array | argpartition float64 | 10 threads | 1e3 | 0.83 | numpy |
| 38 | array | / float32 | 1 thread | 1e5 | 0.83 | numpy |
| 39 | array | partition float64 | 1 thread | 1e3 | 0.84 | numpy |
| 40 | array | astype int64 to int32 | 1 thread | 1e5 | 0.84 | numpy |
| 41 | strings | replace first | 1 thread | 1e5 | 0.84 | pyarrow |
| 42 | array | + int32 | 1 thread | 1e5 | 0.84 | numpy |
| 43 | array | + float32 | 1 thread | 1e5 | 0.84 | numpy |
| 44 | array | * float32 | 1 thread | 1e5 | 0.85 | numpy |
| 45 | strings | replace first | 1 thread | 1e3 | 0.85 | pyarrow |
| 46 | array | * int32 | 1 thread | 1e5 | 0.85 | numpy |
| 47 | array | maximum float64 out | 10 threads | 1e4 | 0.85 | numpy |
| 48 | array | atan2 float64 | 1 thread | 1e5 | 0.85 | numpy |
| 49 | array | diff float64 | 1 thread | 1e5 | 0.86 | numpy |
| 50 | strings | replace first | 1 thread | 1e7 | 0.86 | pyarrow |
| 51 | array | / float64 | 1 thread | 1e4 | 0.86 | numpy |
| 52 | array | / float64 | 1 thread | 1e5 | 0.86 | numpy |
| 53 | array | * float64 | 10 threads | 1e4 | 0.86 | numpy |
| 54 | array | - float64 | 1 thread | 1e4 | 0.86 | numpy |
| 55 | array | maximum float64 | 1 thread | 1e4 | 0.86 | numpy |
| 56 | strings | replace first | 1 thread | 1e4 | 0.86 | pyarrow |
| 57 | array | expm1 float64 | 1 thread | 1e5 | 0.86 | numexpr |
| 58 | array | angle complex128 | 1 thread | 1e3 | 0.87 | numpy |
| 59 | fft | dct type 2 axis 0 | 1 thread | 1024 | 0.87 | scipy |
| 60 | array | astype float64 to uint8 | 10 threads | 1e3 | 0.87 | numpy |
| 61 | array | - float64 | 10 threads | 1e4 | 0.87 | numpy |
| 62 | array | + int64 | 1 thread | 1e4 | 0.87 | numpy |
| 63 | strings | length bytes | 1 thread | 1e6 | 0.87 | polars |
| 64 | array | + float64 transposed | 1 thread | 1e6 | 0.88 | numexpr |
| 65 | linalg | eig_tridiagonal | 1 thread | 1e3 | 0.88 | scipy |
| 66 | array | atan2 float64 | 1 thread | 1e5 | 0.88 | numexpr |
| 67 | strings | replace | 1 thread | 1e7 | 0.88 | pyarrow |
| 68 | array | astype float64 to int32 | 10 threads | 1e3 | 0.88 | numpy |
| 69 | array | astype float64 to complex128 | 1 thread | 1e6 | 0.88 | numpy |
| 70 | strings | replace | 10 threads | 1e3 | 0.88 | pyarrow |
| 71 | array | exp float64 out | 1 thread | 1e5 | 0.88 | numexpr |
| 72 | strings | replace | 1 thread | 1e5 | 0.89 | pyarrow |
| 73 | strings | replace first | 1 thread | 1e6 | 0.89 | pyarrow |
| 74 | array | atan2 float64 | 1 thread | 1e4 | 0.89 | numpy |
| 75 | array | matmul float64 transposed | 10 threads | 256 | 0.89 | numpy |
| 76 | linalg | eig general values | 1 thread | 256 | 0.89 | numpy |
| 77 | strings | replace | 1 thread | 1e4 | 0.89 | pyarrow |
| 78 | array | astype float64 to float32 | 1 thread | 1e5 | 0.90 | numpy |
| 79 | random | permutation | 1 thread | 1e6 | 0.90 | numpy_sfc64 |
| 80 | array | hypot float64 | 1 thread | 1e6 | 0.90 | numexpr |
| 81 | strings | replace | 1 thread | 1e6 | 0.90 | pyarrow |
| 82 | linalg | eig general values | 1 thread | 256 | 0.90 | scipy |
| 83 | array | concat matrices axis 0 | 10 threads | 1e4 | 0.90 | numpy |
| 84 | linalg | eig_tridiagonal | 10 threads | 1e3 | 0.91 | scipy |
| 85 | array | asin float64 | 1 thread | 1e4 | 0.91 | numpy |
| 86 | random | sobol | 1 thread | 1048576 | 0.91 | scipy |
| 87 | array | exp float32 | 1 thread | 1e6 | 0.91 | numexpr |
| 88 | array | exp float32 | 1 thread | 1e7 | 0.91 | numexpr |
| 89 | array | hypot float64 | 1 thread | 1e7 | 0.91 | numexpr |
| 90 | array | astype float64 to int64 | 10 threads | 1e3 | 0.91 | numpy |
| 91 | array | exp float64 strided | 1 thread | 1e5 | 0.91 | numexpr |
| 92 | array | hypot float64 | 1 thread | 1e5 | 0.91 | numexpr |
| 93 | array | astype float64 to float32 | 1 thread | 1e7 | 0.91 | numpy |
| 94 | array | clip float64 | 1 thread | 1e7 | 0.91 | numpy |
| 95 | sparse | matrix vector csc | 1 thread | 1e6 | 0.91 | scipy |
| 96 | array | concat matrices axis 0 | 1 thread | 1e4 | 0.92 | numpy |
| 97 | strings | length bytes | 1 thread | 1e4 | 0.92 | pyarrow |
| 98 | array | exp float32 | 1 thread | 1e5 | 0.92 | numexpr |
| 99 | linalg | cholesky complex128 | 1 thread | 2048 | 0.92 | scipy |
| 100 | array | angle complex128 | 1 thread | 1e4 | 0.92 | numpy |
| 101 | array | * complex128 | 1 thread | 1e5 | 0.92 | numpy |
| 102 | array | matmul float64 transposed | 1 thread | 256 | 0.92 | numpy |
| 103 | sparse | factorize ldlt | 10 threads | 30 | 0.92 | cholmod |
| 104 | array | asin float64 | 1 thread | 1e4 | 0.92 | numexpr |
| 105 | array | gather int64 indices | 1 thread | 1e5 | 0.92 | numpy |
| 106 | sparse | diagonal | 1 thread | 1e6 | 0.93 | scipy |
| 107 | strings | length bytes | 10 threads | 1e4 | 0.93 | pyarrow |
| 108 | sparse | var axis 0 | 1 thread | 1e6 | 0.93 | scipy |
| 109 | array | log1p float64 | 1 thread | 1e5 | 0.93 | numexpr |
| 110 | fft | fft complex128 rows of 16 | 10 threads | 524288 | 0.93 | scipy |
| 111 | array | bincount weights | 1 thread | 1e4 | 0.93 | numpy |
| 112 | array | matmul float64 transposed | 1 thread | 1024 | 0.93 | numpy |
| 113 | array | + complex128 | 1 thread | 1e5 | 0.93 | numpy |
| 114 | array | stack eight vectors | 1 thread | 1e6 | 0.93 | numpy |
| 115 | array | sum float32 axis 0 | 1 thread | 1e7 | 0.94 | numpy |
| 116 | array | bincount weights | 10 threads | 1e4 | 0.94 | numpy |
| 117 | array | floor float64 | 1 thread | 1e6 | 0.94 | numpy |
| 118 | sparse | factorize ldlt | 1 thread | 30 | 0.94 | cholmod |
| 119 | array | * complex64 | 1 thread | 1e5 | 0.94 | numpy |
| 120 | array | astype int64 to int32 | 1 thread | 1e7 | 0.94 | numpy |
| 121 | array | astype float32 to float64 | 1 thread | 1e5 | 0.94 | numpy |
| 122 | strings | ends_with | 1 thread | 1e7 | 0.94 | pyarrow |
| 123 | sparse | solve hermitian | 1 thread | 30 | 0.94 | cholmod |
| 124 | linalg | cholesky complex128 | 1 thread | 1024 | 0.95 | scipy |
| 125 | sparse | solve hermitian | 10 threads | 30 | 0.95 | cholmod |
| 126 | array | clip float64 | 1 thread | 1e6 | 0.95 | numpy |
| 127 | array | log1p float64 | 1 thread | 1e7 | 0.95 | numexpr |
| 128 | array | gather rows | 1 thread | 1e7 | 0.95 | numpy |
| 129 | random | permutation | 1 thread | 1e6 | 0.95 | numpy_pcg64 |
| 130 | sparse | vector matrix | 1 thread | 1e6 | 0.95 | scipy |
| 131 | strings | replace | 1 thread | 1e3 | 0.95 | pyarrow |
| 132 | sparse | trace | 1 thread | 1e6 | 0.95 | scipy |
| 133 | array | exp float64 strided | 1 thread | 1e6 | 0.95 | numexpr |
| 134 | array | nextafter float64 | 10 threads | 1e7 | 0.95 | numexpr |
| 135 | array | triu_indices | 1 thread | 1e7 | 0.95 | numpy |
| 136 | array | sum float32 axis 0 | 1 thread | 1e6 | 0.95 | numpy |
| 137 | array | < int32 | 1 thread | 1e5 | 0.95 | numpy |
| 138 | array | asin float64 | 1 thread | 1e6 | 0.95 | numexpr |
| 139 | sparse | sum axis 0 | 1 thread | 1e4 | 0.95 | scipy |
| 140 | array | exp float64 | 1 thread | 1e6 | 0.95 | numexpr |
| 141 | array | matmul float32 | 10 threads | 256 | 0.95 | numpy |
| 142 | sparse | asformat csc | 1 thread | 1e5 | 0.95 | scipy |
| 143 | array | matmul matrix vector | 1 thread | 1e6 | 0.96 | numpy |
| 144 | sparse | diagonal | 1 thread | 1e5 | 0.96 | scipy |
| 145 | array | sin float64 | 1 thread | 1e5 | 0.96 | numexpr |
| 146 | array | * complex64 | 1 thread | 1e7 | 0.96 | numpy |
| 147 | array | exp float64 | 1 thread | 1e7 | 0.96 | numexpr |
| 148 | array | asin float64 | 1 thread | 1e6 | 0.96 | numpy |
| 149 | array | exp float32 | 10 threads | 1e7 | 0.96 | numexpr |
| 150 | array | cos float64 | 1 thread | 1e5 | 0.96 | numexpr |
| 151 | array | matmul complex128 | 10 threads | 256 | 0.96 | numpy |
| 152 | array | exp float64 out | 1 thread | 1e6 | 0.96 | numexpr |
| 153 | array | matmul float32 | 1 thread | 256 | 0.96 | numpy |
| 154 | array | nextafter float64 | 1 thread | 1e6 | 0.96 | numexpr |
| 155 | array | matmul float64 | 1 thread | 256 | 0.96 | numpy |
| 156 | array | exp float64 strided | 1 thread | 1e4 | 0.96 | numexpr |
| 157 | array | asin float64 | 1 thread | 1e7 | 0.96 | numexpr |
| 158 | array | log1p float64 | 1 thread | 1e6 | 0.96 | numexpr |
| 159 | array | exp float64 strided | 1 thread | 1e7 | 0.96 | numexpr |
| 160 | array | nextafter float64 | 1 thread | 1e7 | 0.96 | numexpr |
| 161 | array | * complex128 | 1 thread | 1e7 | 0.96 | numpy |
| 162 | array | exp float64 out | 1 thread | 1e7 | 0.96 | numexpr |
| 163 | array | acos float64 | 1 thread | 1e7 | 0.96 | numpy |
| 164 | array | atan2 float64 | 1 thread | 1e6 | 0.96 | numpy |
| 165 | array | atan2 float64 | 1 thread | 1e7 | 0.96 | numpy |
| 166 | array | exp float64 | 1 thread | 1e7 | 0.96 | numpy |
| 167 | array | matmul float64 tall-skinny | 1 thread | 1e6 | 0.96 | numpy |
| 168 | array | isnan float64 | 1 thread | 1e6 | 0.96 | numpy |
| 169 | array | atan float64 | 1 thread | 1e5 | 0.96 | numpy |
| 170 | array | log1p float64 | 10 threads | 1e7 | 0.96 | numexpr |
| 171 | array | matmul float64 | 10 threads | 256 | 0.97 | numpy |
| 172 | sparse | matrix vector csc | 1 thread | 1e5 | 0.97 | scipy |
| 173 | array | cosh float64 | 1 thread | 1e6 | 0.97 | numexpr |
| 174 | array | atan float64 | 1 thread | 1e6 | 0.97 | numexpr |
| 175 | array | matmul float32 matrix vector | 10 threads | 1e6 | 0.97 | numpy |
| 176 | array | acos float64 | 1 thread | 1e7 | 0.97 | numexpr |
| 177 | sparse | sum axis 0 | 10 threads | 1e4 | 0.97 | scipy |
| 178 | array | concat two vectors | 1 thread | 1e6 | 0.97 | numpy |
| 179 | fft | fft complex128 rows | 10 threads | 8192 | 0.97 | scipy |
| 180 | array | cosh float64 | 1 thread | 1e7 | 0.97 | numexpr |
| 181 | array | exp float64 out | 1 thread | 1e7 | 0.97 | numpy |
| 182 | array | log1p float64 | 1 thread | 1e4 | 0.97 | numexpr |
| 183 | array | exp float64 | 10 threads | 1e7 | 0.97 | numexpr |
| 184 | array | angle complex128 | 1 thread | 1e6 | 0.97 | numpy |
| 185 | array | cosh float64 | 1 thread | 1e6 | 0.97 | numpy |
| 186 | array | matmul matrix vector | 10 threads | 1e6 | 0.97 | numpy |
| 187 | array | matmul float64 tall-skinny | 10 threads | 1e6 | 0.97 | numpy |
| 188 | fft | fft complex128 2-D | 1 thread | 2048 | 0.97 | scipy |
| 189 | array | atan float32 | 1 thread | 1e7 | 0.97 | numpy |
| 190 | array | atan float32 | 1 thread | 1e6 | 0.97 | numexpr |
| 191 | array | exp float64 out | 10 threads | 1e7 | 0.97 | numexpr |
| 192 | array | concat matrices axis 1 | 1 thread | 1e6 | 0.97 | numpy |
| 193 | array | cosh float64 | 1 thread | 1e5 | 0.97 | numexpr |
| 194 | array | matmul float32 | 1 thread | 4096 | 0.97 | numpy |
| 195 | array | asin float64 | 1 thread | 1e7 | 0.97 | numpy |
| 196 | array | acos float64 | 1 thread | 1e6 | 0.97 | numexpr |
| 197 | array | cosh float64 | 1 thread | 1e7 | 0.97 | numpy |
| 198 | array | asin float64 | 10 threads | 1e3 | 0.97 | numpy |
| 199 | sparse | trace | 1 thread | 1e5 | 0.97 | scipy |
| 200 | array | atan float32 | 1 thread | 1e4 | 0.97 | numpy |
| 201 | array | * complex128 | 1 thread | 1e6 | 0.97 | numpy |
| 202 | special | zeta hurwitz | 1 thread | 1e6 | 0.97 | scipy |
| 203 | array | * complex64 | 1 thread | 1e6 | 0.97 | numpy |
| 204 | array | exp float64 strided | 1 thread | 1e7 | 0.97 | numpy |
| 205 | array | atan float32 | 1 thread | 1e7 | 0.97 | numexpr |
| 206 | array | cos float64 | 1 thread | 1e6 | 0.98 | numexpr |
| 207 | array | atan float64 | 1 thread | 1e7 | 0.98 | numpy |
| 208 | array | sinh float64 | 1 thread | 1e7 | 0.98 | numexpr |
| 209 | array | atan float64 | 1 thread | 1e6 | 0.98 | numpy |
| 210 | linalg | cholesky | 1 thread | 256 | 0.98 | scipy |
| 211 | array | concat matrices axis 0 | 1 thread | 1e6 | 0.98 | numpy |
| 212 | sparse | to_dense | 1 thread | 1e3 | 0.98 | scipy |
| 213 | array | atan float64 | 1 thread | 1e7 | 0.98 | numexpr |
| 214 | array | sum float64 strided | 1 thread | 1e6 | 0.98 | numpy |
| 215 | linalg | svd full | 10 threads | 64 | 0.98 | scipy |
| 216 | linalg | cholesky | 10 threads | 256 | 0.98 | scipy |
| 217 | strings | hash | 1 thread | 1e6 | 0.98 | polars |
| 218 | array | atan float32 | 1 thread | 1e5 | 0.98 | numpy |
| 219 | array | einsum ij,jk->ik | 10 threads | 1024 | 0.98 | numpy |
| 220 | array | expm1 float64 | 1 thread | 1e6 | 0.98 | numexpr |
| 221 | array | sin float64 | 1 thread | 1e7 | 0.98 | numexpr |
| 222 | array | astype float64 to float32 | 1 thread | 1e6 | 0.98 | numpy |
| 223 | sparse | factor_solve ldlt | 1 thread | 400 | 0.98 | cholmod |
| 224 | array | asin float64 | 10 threads | 1e7 | 0.98 | numexpr |
| 225 | array | expm1 float64 | 1 thread | 1e7 | 0.98 | numexpr |
| 226 | array | exp float64 strided | 10 threads | 1e7 | 0.98 | numexpr |
| 227 | array | matmul float64 tall-skinny | 1 thread | 1e5 | 0.98 | numpy |
| 228 | array | abs float32 | 1 thread | 1e6 | 0.98 | numpy |
| 229 | array | isfinite float64 | 1 thread | 1e7 | 0.98 | numpy |
| 230 | array | exp float64 out | 1 thread | 1e5 | 0.98 | numpy |
| 231 | array | to_numpy | 10 threads | 1e6 | 0.98 | numpy |
| 232 | array | sinh float64 | 1 thread | 1e7 | 0.98 | numpy |
| 233 | special | zeta hurwitz | 1 thread | 1e7 | 0.98 | scipy |
| 234 | array | angle complex128 | 1 thread | 1e7 | 0.98 | numpy |
| 235 | linalg | cholesky complex128 | 10 threads | 256 | 0.98 | scipy |
| 236 | linalg | svd complex128 | 1 thread | 64 | 0.98 | scipy |
| 237 | array | cos float64 | 1 thread | 1e4 | 0.98 | numpy |
| 238 | array | matmul float32 | 10 threads | 4096 | 0.98 | numpy |
| 239 | sparse | matrix_norm fro | 1 thread | 1e6 | 0.98 | scipy |
| 240 | array | isinf float64 | 1 thread | 1e5 | 0.98 | numpy |
| 241 | array | cos float64 | 1 thread | 1e7 | 0.98 | numexpr |
| 242 | array | exp float64 | 1 thread | 1e6 | 0.98 | numpy |
| 243 | array | sinh float64 | 1 thread | 1e5 | 0.98 | numexpr |
| 244 | array | matmul float64 | 10 threads | 4096 | 0.98 | numpy |
| 245 | linalg | svd full | 1 thread | 64 | 0.98 | scipy |
| 246 | array | nextafter float64 | 1 thread | 1e7 | 0.98 | numpy |
| 247 | linalg | svd complex128 | 1 thread | 64 | 0.98 | numpy |
| 248 | array | matmul float32 matrix vector | 1 thread | 1e6 | 0.98 | numpy |
| 249 | array | maximum float64 out | 1 thread | 1e5 | 0.98 | numpy |
| 250 | array | sinh float64 | 1 thread | 1e6 | 0.98 | numexpr |
| 251 | array | atan float32 | 1 thread | 1e5 | 0.98 | numexpr |
| 252 | linalg | cholesky complex128 | 1 thread | 256 | 0.98 | scipy |
| 253 | linalg | eig_tridiagonal | 1 thread | 100 | 0.98 | scipy |
| 254 | array | concat two vectors | 1 thread | 1e4 | 0.98 | numpy |
| 255 | linalg | svd full | 1 thread | 64 | 0.98 | numpy |
| 256 | array | sinh float64 | 1 thread | 1e6 | 0.98 | numpy |
| 257 | array | acos float64 | 1 thread | 1e6 | 0.99 | numpy |
| 258 | array | astype float32 to float64 | 1 thread | 1e7 | 0.99 | numpy |
| 259 | array | exp float64 out | 1 thread | 1e6 | 0.99 | numpy |
| 260 | array | exp float64 out | 1 thread | 1e4 | 0.99 | numexpr |
| 261 | linalg | svd full | 10 threads | 64 | 0.99 | numpy |
| 262 | array | sin float64 | 1 thread | 1e6 | 0.99 | numexpr |
| 263 | array | bincount weights | 1 thread | 1e5 | 0.99 | numpy |
| 264 | special | zeta hurwitz | 1 thread | 1e5 | 0.99 | scipy |
| 265 | array | atan float32 | 1 thread | 1e6 | 0.99 | numpy |
| 266 | sparse | to_dense | 10 threads | 1e3 | 0.99 | scipy |
| 267 | array | cosh float64 | 1 thread | 1e5 | 0.99 | numpy |
| 268 | array | concat matrices axis 1 | 1 thread | 1e5 | 0.99 | numpy |
| 269 | linalg | svd complex128 | 10 threads | 64 | 0.99 | scipy |
| 270 | array | roll float64 | 1 thread | 1e6 | 0.99 | numpy |
| 271 | array | nextafter float64 | 1 thread | 1e6 | 0.99 | numpy |
| 272 | array | clip float64 | 1 thread | 1e5 | 0.99 | numpy |
| 273 | array | sum int64 | 1 thread | 1e6 | 0.99 | numpy |
| 274 | linalg | sqrtm | 1 thread | 64 | 0.99 | scipy |
| 275 | array | matmul float64 transposed | 1 thread | 4096 | 0.99 | numpy |
| 276 | array | matmul complex128 | 10 threads | 1024 | 0.99 | numpy |
| 277 | linalg | eig_tridiagonal | 10 threads | 100 | 0.99 | scipy |
| 278 | random | permutation of columns independent | 1 thread | 1e6 | 0.99 | numpy_sfc64 |
| 279 | linalg | sqrtm | 10 threads | 64 | 0.99 | scipy |
| 280 | linalg | eig general | 1 thread | 64 | 0.99 | scipy |
| 281 | array | matmul float64 transposed | 10 threads | 4096 | 0.99 | numpy |
| 282 | array | log1p float64 | 1 thread | 1e7 | 0.99 | numpy |
| 283 | linalg | eig hermitian batch 16x16 | 1 thread | 1e3 | 0.99 | numpy |
| 284 | array | atan2 float64 | 1 thread | 1e7 | 0.99 | numexpr |
| 285 | array | cosh float64 | 10 threads | 1e7 | 0.99 | numexpr |
| 286 | array | sinh float64 | 1 thread | 1e5 | 0.99 | numpy |
| 287 | array | concat two vectors | 1 thread | 1e5 | 0.99 | numpy |
| 288 | array | sin float64 | 1 thread | 1e4 | 0.99 | numexpr |
| 289 | array | arange | 10 threads | 1e7 | 0.99 | numpy |
| 290 | array | cbrt float64 | 1 thread | 1e7 | 0.99 | numpy |
| 291 | array | astype float32 to float64 | 1 thread | 1e6 | 0.99 | numpy |
| 292 | array | cosh float64 | 1 thread | 1e4 | 0.99 | numpy |
| 293 | array | exp float64 strided | 1 thread | 1e6 | 0.99 | numpy |
| 294 | array | nextafter float64 | 1 thread | 1e5 | 0.99 | numexpr |
| 295 | array | concat matrices axis 0 | 1 thread | 1e5 | 0.99 | numpy |
| 296 | array | sum int64 | 1 thread | 1e7 | 0.99 | numpy |
| 297 | array | concat two vectors | 10 threads | 1e5 | 0.99 | numpy |
| 298 | array | acos float64 | 10 threads | 1e7 | 0.99 | numexpr |
| 299 | array | bincount weights | 10 threads | 1e5 | 0.99 | numpy |
| 300 | array | abs float32 | 1 thread | 1e5 | 0.99 | numpy |
| 301 | array | sum float64 3-D axis 1 | 1 thread | 1e7 | 0.99 | numpy |
| 302 | array | atan2 float64 | 1 thread | 1e6 | 0.99 | numexpr |
| 303 | array | log1p float64 | 1 thread | 1e5 | 0.99 | numpy |
| 304 | strings | hash | 1 thread | 1e7 | 0.99 | polars |
| 305 | linalg | det F-order | 10 threads | 256 | 0.99 | numpy |
| 306 | array | to_numpy | 10 threads | 1e4 | 0.99 | numpy |
| 307 | array | matmul complex64 | 10 threads | 4096 | 0.99 | numpy |
| 308 | linalg | eig general | 1 thread | 64 | 0.99 | numpy |
| 309 | array | roll float64 matrix axis 1 | 1 thread | 1e7 | 0.99 | numpy |
| 310 | linalg | solve_lyapunov | 10 threads | 256 | 0.99 | scipy |
| 311 | array | log2 float64 | 1 thread | 1e6 | 0.99 | numpy |
| 312 | array | matmul matrix vector | 1 thread | 1e7 | 0.99 | numpy |
| 313 | array | trunc float64 | 1 thread | 1e7 | 0.99 | numpy |
| 314 | array | cbrt float64 | 1 thread | 1e6 | 0.99 | numpy |
| 315 | random | permutation of columns independent | 1 thread | 1e7 | 0.99 | numpy_sfc64 |
| 316 | array | log float64 | 1 thread | 1e6 | 0.99 | numpy |
| 317 | array | matmul float64 tall-skinny | 1 thread | 1e4 | 0.99 | numpy |
| 318 | sparse | min | 1 thread | 1e6 | 0.99 | scipy |
| 319 | array | expm1 float64 | 1 thread | 1e7 | 0.99 | numpy |
