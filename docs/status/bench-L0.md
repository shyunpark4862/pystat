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
| array | 291 | 24 | 44 | 5 / 5 | 4 / 7 | 4 / 7 | 5 / 24 | 23 / 44 | 64 / 43 |
| fft | 53 | 9 | 1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 2 | 5 / 3 |
| linalg | 112 | 8 | 31 | 0 / 8 | 0 / 8 | 0 / 8 | 0 / 8 | 2 / 12 | 3 / 10 |
| random | 19 | 1 | 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 4 / 4 |
| sparse | 86 | 3 | 9 | 0 / 2 | 0 / 2 | 0 / 2 | 0 / 2 | 2 / 4 | 10 / 4 |
| special | 88 | 18 | 21 | 2 / 12 | 2 / 12 | 7 / 10 | 15 / 9 | 36 / 7 | 41 / 3 |
| strings | 53 | 3 | 5 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 2 | 21 / 3 |

## Below 1.0 (104 rows), slowest first

| # | Module | Case | Condition | Ratio | Comparator | Ratio per size |
|---:|---|---|---|---:|---|---|
| 1 | array | repeat float64 scalar | 10 threads | 0.01 | numpy | 10: 0.25, 1e3: 0.01, 1e4: 0.01, 1e5: 0.00, 1e6: 0.00, 1e7: 0.00 |
| 2 | array | repeat float64 scalar | 1 thread | 0.01 | numpy | 10: 0.26, 1e3: 0.01, 1e4: 0.01, 1e5: 0.00, 1e6: 0.00, 1e7: 0.00 |
| 3 | fft | next_fast_len real | 1 thread | 0.01 | scipy | 13: 0.01, 1001: 0.01, 100003: 0.02, 10000019: 0.02 |
| 4 | fft | next_fast_len real | 10 threads | 0.01 | scipy | 13: 0.01, 1001: 0.01, 100003: 0.02, 10000019: 0.02 |
| 5 | special | bessel_y 0 | 1 thread | 0.01 | scipy | 10: 0.02, 1e3: 0.01, 1e4: 0.01, 1e5: 0.01, 1e6: 0.02 |
| 6 | special | bessel_y 1 | 1 thread | 0.01 | scipy | 10: 0.02, 1e3: 0.01, 1e4: 0.01, 1e5: 0.01, 1e6: 0.02 |
| 7 | fft | next_fast_len | 1 thread | 0.03 | scipy | 13: 0.01, 1001: 0.02, 100003: 0.06, 10000019: 0.14 |
| 8 | fft | next_fast_len | 10 threads | 0.03 | scipy | 13: 0.01, 1001: 0.02, 100003: 0.06, 10000019: 0.14 |
| 9 | array | repeat float64 counts | 1 thread | 0.05 | numpy | 10: 0.42, 1e3: 0.02, 1e4: 0.02, 1e5: 0.03, 1e6: 0.05, 1e7: 0.06 |
| 10 | array | repeat float64 counts | 10 threads | 0.05 | numpy | 10: 0.41, 1e3: 0.02, 1e4: 0.02, 1e5: 0.04, 1e6: 0.05, 1e7: 0.06 |
| 11 | special | bessel_y 1 | 10 threads | 0.07 | scipy | 10: 0.02, 1e3: 0.06, 1e4: 0.10, 1e5: 0.13, 1e6: 0.13 |
| 12 | special | bessel_y 0 | 10 threads | 0.07 | scipy | 10: 0.02, 1e3: 0.06, 1e4: 0.10, 1e5: 0.13, 1e6: 0.13 |
| 13 | special | bessel_k scaled 1 | 1 thread | 0.10 | scipy | 10: 0.18, 1e3: 0.10, 1e4: 0.09, 1e5: 0.09, 1e6: 0.09, 1e7: 0.09 |
| 14 | special | bessel_k scaled 0 | 1 thread | 0.10 | scipy | 10: 0.18, 1e3: 0.10, 1e4: 0.09, 1e5: 0.09, 1e6: 0.09, 1e7: 0.09 |
| 15 | special | bessel_k 0 | 1 thread | 0.11 | scipy | 10: 0.19, 1e3: 0.11, 1e4: 0.10, 1e5: 0.10, 1e6: 0.10, 1e7: 0.10 |
| 16 | special | bessel_k 1 | 1 thread | 0.11 | scipy | 10: 0.19, 1e3: 0.11, 1e4: 0.10, 1e5: 0.10, 1e6: 0.10, 1e7: 0.10 |
| 17 | array | sort float64 sorted | 1 thread | 0.13 | polars | 10: 2.77, 1e3: 0.09, 1e4: 0.06, 1e5: 0.05, 1e6: 0.08, 1e7: 0.08 |
| 18 | array | median float64 | 10 threads | 0.14 | polars | 10: 0.37, 1e3: 0.29, 1e4: 0.38, 1e5: 0.20, 1e6: 0.05, 1e7: 0.02 |
| 19 | special | bessel_i scaled 0 | 1 thread | 0.15 | scipy | 10: 0.38, 1e3: 0.13, 1e4: 0.12, 1e5: 0.12, 1e6: 0.12, 1e7: 0.12 |
| 20 | special | bessel_i scaled 1 | 1 thread | 0.15 | scipy | 10: 0.39, 1e3: 0.14, 1e4: 0.12, 1e5: 0.12, 1e6: 0.12, 1e7: 0.12 |
| 21 | array | sort float64 reversed | 1 thread | 0.15 | polars | 10: 2.52, 1e3: 0.10, 1e4: 0.07, 1e5: 0.06, 1e6: 0.10, 1e7: 0.10 |
| 22 | special | bessel_i 0 | 1 thread | 0.17 | scipy | 10: 0.39, 1e3: 0.15, 1e4: 0.14, 1e5: 0.14, 1e6: 0.14, 1e7: 0.14 |
| 23 | special | bessel_i 1 | 1 thread | 0.17 | scipy | 10: 0.39, 1e3: 0.15, 1e4: 0.14, 1e5: 0.14, 1e6: 0.14, 1e7: 0.14 |
| 24 | array | // float64 | 1 thread | 0.23 | numexpr, numpy 1.19 | 10: 10.67, 1e3: 0.51, 1e4: 0.15, 1e5: 0.06, 1e6: 0.05, 1e7: 0.07 |
| 25 | array | quantile float64 | 10 threads | 0.28 | polars | 10: 8.59, 1e3: 0.72, 1e4: 0.37, 1e5: 0.19, 1e6: 0.05, 1e7: 0.02 |
| 26 | array | % float64 | 1 thread | 0.30 | numexpr | 10: 11.25, 1e3: 0.58, 1e4: 0.20, 1e5: 0.08, 1e6: 0.07, 1e7: 0.09 |
| 27 | array | median float64 | 1 thread | 0.31 | polars | 10: 0.36, 1e3: 0.29, 1e4: 0.38, 1e5: 0.28, 1e6: 0.28, 1e7: 0.27 |
| 28 | fft | rfft_frequencies | 10 threads | 0.34 | numpy | 10: 7.93, 1e3: 0.44, 1e4: 0.19, 1e5: 0.14, 1e6: 0.13, 1e7: 0.13 |
| 29 | fft | rfft_frequencies | 1 thread | 0.35 | numpy | 10: 8.13, 1e3: 0.51, 1e4: 0.19, 1e5: 0.14, 1e6: 0.13, 1e7: 0.13 |
| 30 | special | elliptic_pi | 1 thread | 0.39 | scipy | 10: 0.89, 1e3: 0.32, 1e4: 0.32, 1e5: 0.31, 1e6: 0.32 |
| 31 | sparse | factorize lu unsymmetric pattern | 1 thread | 0.39 | scipy | 10: 0.98, 30: 0.54, 100: 0.28, 200: 0.16 |
| 32 | sparse | factorize lu unsymmetric pattern | 10 threads | 0.40 | scipy | 10: 0.99, 30: 0.58, 100: 0.28, 200: 0.16 |
| 33 | fft | fft_frequencies | 1 thread | 0.41 | numpy | 10: 11.14, 1e3: 0.49, 1e4: 0.23, 1e5: 0.17, 1e6: 0.16, 1e7: 0.14 |
| 34 | sparse | factor_solve ldlt | 10 threads | 0.42 | scipy, cholmod 0.65 | 10: 1.07, 30: 0.54, 100: 0.30, 200: 0.24, 400: 0.30 |
| 35 | sparse | factor_solve ldlt | 1 thread | 0.42 | scipy, cholmod 0.72 | 10: 1.08, 30: 0.55, 100: 0.30, 200: 0.25, 400: 0.29 |
| 36 | fft | fft_frequencies | 10 threads | 0.44 | numpy | 10: 12.11, 1e3: 0.51, 1e4: 0.26, 1e5: 0.17, 1e6: 0.16, 1e7: 0.17 |
| 37 | array | mask select 1% | 1 thread | 0.46 | numpy | 10: 0.48, 1e3: 0.62, 1e4: 0.36, 1e5: 0.36, 1e6: 0.46, 1e7: 0.55 |
| 38 | array | histogram 100 bins | 1 thread | 0.47 | polars, numpy 1.05 | 10: 31.11, 1e3: 1.23, 1e4: 0.22, 1e5: 0.12, 1e6: 0.11, 1e7: 0.11 |
| 39 | special | airy all four | 1 thread | 0.47 | scipy | 10: 3.10, 1e3: 0.29, 1e4: 0.29, 1e5: 0.30, 1e6: 0.30 |
| 40 | array | histogram 100 bins | 10 threads | 0.48 | polars, numpy 1.06 | 10: 31.31, 1e3: 1.21, 1e4: 0.22, 1e5: 0.12, 1e6: 0.11, 1e7: 0.11 |
| 41 | array | astype float64 to uint8 | 1 thread | 0.50 | numpy | 10: 0.44, 1e3: 0.50, 1e4: 0.52, 1e5: 0.51, 1e6: 0.52, 1e7: 0.51 |
| 42 | special | elliptic_pi incomplete | 1 thread | 0.51 | scipy | 10: 1.22, 1e3: 0.40, 1e4: 0.40, 1e5: 0.41, 1e6: 0.41 |
| 43 | strings | lower fold | 1 thread | 0.52 | pyarrow, polars 1.08 | 10: 1.50, 1e3: 0.43, 1e4: 0.44, 1e5: 0.42, 1e6: 0.41, 1e7: 0.41 |
| 44 | special | bessel_k scaled 0 | 10 threads | 0.54 | scipy | 10: 0.18, 1e3: 0.36, 1e4: 0.72, 1e5: 0.80, 1e6: 0.80, 1e7: 0.80 |
| 45 | special | bessel_k scaled 1 | 10 threads | 0.54 | scipy | 10: 0.18, 1e3: 0.38, 1e4: 0.73, 1e5: 0.80, 1e6: 0.80, 1e7: 0.80 |
| 46 | array | unravel_index 2-D | 10 threads | 0.55 | numpy | 10: 1.14, 1e3: 0.54, 1e4: 0.45, 1e5: 0.46, 1e6: 0.48, 1e7: 0.47 |
| 47 | array | unravel_index 2-D | 1 thread | 0.56 | numpy | 10: 1.21, 1e3: 0.55, 1e4: 0.46, 1e5: 0.46, 1e6: 0.45, 1e7: 0.46 |
| 48 | strings | string to int64 | 1 thread | 0.56 | polars, pyarrow 1.02 | 10: 2.66, 1e3: 0.34, 1e4: 0.34, 1e5: 0.44, 1e6: 0.48, 1e7: 0.48 |
| 49 | fft | fft complex128 padded to 2m | 10 threads | 0.58 | scipy | 1024: 1.55, 16384: 1.57, 131072: 0.20, 1048576: 0.23 |
| 50 | special | bessel_k 0 | 10 threads | 0.60 | scipy | 10: 0.19, 1e3: 0.43, 1e4: 0.80, 1e5: 0.89, 1e6: 0.89, 1e7: 0.90 |
| 51 | linalg | vector_norm inf | 1 thread | 0.60 | numpy | 10: 8.07, 1e3: 0.98, 1e4: 0.41, 1e5: 0.24, 1e6: 0.23, 1e7: 0.26 |
| 52 | special | bessel_k 1 | 10 threads | 0.60 | scipy | 10: 0.19, 1e3: 0.42, 1e4: 0.81, 1e5: 0.90, 1e6: 0.91, 1e7: 0.90 |
| 53 | special | gcd int32 with a scalar | 1 thread | 0.60 | numpy | 10: 1.84, 1e3: 0.34, 1e4: 0.32, 1e5: 0.61, 1e6: 0.63, 1e7: 0.63 |
| 54 | array | quantile float64 | 1 thread | 0.61 | polars | 10: 8.79, 1e3: 0.71, 1e4: 0.37, 1e5: 0.28, 1e6: 0.30, 1e7: 0.28 |
| 55 | array | sort float64 few distinct | 1 thread | 0.63 | polars | 10: 2.61, 1e3: 0.48, 1e4: 0.44, 1e5: 0.44, 1e6: 0.51, 1e7: 0.52 |
| 56 | special | si and ci | 1 thread | 0.63 | scipy | 10: 1.24, 1e3: 0.48, 1e4: 0.51, 1e5: 0.58, 1e6: 0.61, 1e7: 0.60 |
| 57 | array | zeros then write | 10 threads | 0.66 | numpy | 10: 1.77, 1e3: 1.40, 1e4: 0.99, 1e5: 0.62, 1e6: 0.23, 1e7: 0.24 |
| 58 | special | hyp2f1 | 1 thread | 0.67 | scipy | 10: 0.61, 1e3: 0.72, 1e4: 0.70, 1e5: 0.66, 1e6: 0.66 |
| 59 | linalg | eig hermitian complex128 | 10 threads | 0.70 | scipy, numpy 1.06 | 8: 2.61, 64: 1.10, 256: 0.61, 1024: 0.36, 2048: 0.27 |
| 60 | fft | fft complex128 transposed | 10 threads | 0.71 | scipy | 4: 1.15, 64: 0.59, 1024: 0.95, 8192: 0.40 |
| 61 | special | logistic float32 | 1 thread | 0.71 | scipy | 10: 1.45, 1e3: 0.65, 1e4: 0.61, 1e5: 0.61, 1e6: 0.61, 1e7: 0.61 |
| 62 | linalg | eig hermitian complex128 | 1 thread | 0.72 | scipy, numpy 1.07 | 8: 2.62, 64: 1.06, 256: 0.60, 1024: 0.36, 2048: 0.31 |
| 63 | array | mask assign 1% | 1 thread | 0.72 | numpy | 10: 1.28, 1e3: 1.02, 1e4: 0.56, 1e5: 0.49, 1e6: 0.56, 1e7: 0.69 |
| 64 | random | choice weighted without replacement 1 percent | 1 thread | 0.73 | numpy_pcg64, numpy_sfc64 0.74 | 1e3: 1.14, 1e4: 0.51, 1e5: 0.55, 1e6: 0.72, 1e7: 0.91 |
| 65 | fft | fft complex128 padded to 4m/3 | 10 threads | 0.73 | scipy | 1024: 1.99, 16384: 1.44, 131072: 0.31, 1048576: 0.33 |
| 66 | array | zeros then write | 1 thread | 0.74 | numpy | 10: 1.74, 1e3: 1.30, 1e4: 1.01, 1e5: 1.12, 1e6: 0.25, 1e7: 0.25 |
| 67 | array | sort float64 sorted | 10 threads | 0.75 | polars | 10: 108.08, 1e3: 1.93, 1e4: 0.21, 1e5: 0.07, 1e6: 0.23, 1e7: 0.25 |
| 68 | special | bessel_i scaled 0 | 10 threads | 0.75 | scipy | 10: 0.37, 1e3: 0.40, 1e4: 0.96, 1e5: 1.07, 1e6: 1.06, 1e7: 1.07 |
| 69 | special | bessel_i scaled 1 | 10 threads | 0.76 | scipy | 10: 0.38, 1e3: 0.41, 1e4: 0.97, 1e5: 1.08, 1e6: 1.09, 1e7: 1.08 |
| 70 | array | bincount weights | 1 thread | 0.79 | numpy | 10: 1.33, 1e3: 0.75, 1e4: 0.63, 1e5: 0.67, 1e6: 0.79, 1e7: 0.74 |
| 71 | array | quantile float64 three | 10 threads | 0.80 | polars | 10: 44.84, 1e3: 2.67, 1e4: 0.83, 1e5: 0.41, 1e6: 0.11, 1e7: 0.06 |
| 72 | array | sort float64 reversed | 10 threads | 0.82 | polars | 10: 93.56, 1e3: 1.89, 1e4: 0.23, 1e5: 0.09, 1e6: 0.28, 1e7: 0.31 |
| 73 | array | bincount weights | 10 threads | 0.83 | numpy | 10: 1.35, 1e3: 0.72, 1e4: 0.63, 1e5: 0.67, 1e6: 0.90, 1e7: 0.84 |
| 74 | array | mask select 1% | 10 threads | 0.84 | numpy | 10: 0.52, 1e3: 0.63, 1e4: 0.36, 1e5: 0.34, 1e6: 2.21, 1e7: 4.04 |
| 75 | special | bessel_i 0 | 10 threads | 0.86 | scipy | 10: 0.39, 1e3: 0.48, 1e4: 1.11, 1e5: 1.24, 1e6: 1.24, 1e7: 1.24 |
| 76 | fft | fft complex128 medium primes | 10 threads | 0.86 | scipy | 437: 2.09, 10403: 1.75, 87381: 0.44, 1398101: 0.35 |
| 77 | fft | rfft float64 rows of 64 | 1 thread | 0.87 | scipy, numpy 1.04 | 16: 2.04, 1024: 0.67, 16384: 0.65, 131072: 0.65 |
| 78 | special | bessel_i 1 | 10 threads | 0.88 | scipy | 10: 0.40, 1e3: 0.51, 1e4: 1.12, 1e5: 1.25, 1e6: 1.27, 1e7: 1.26 |
| 79 | array | triu float64 | 10 threads | 0.88 | numpy | 10: 24.31, 1e3: 1.71, 1e4: 0.44, 1e5: 0.28, 1e6: 0.30, 1e7: 0.31 |
| 80 | special | erf scalar against math | 1 thread | 0.89 | math | 1: 0.89 |
| 81 | fft | fft complex128 padded to 4m/3 | 1 thread | 0.89 | scipy | 1024: 1.96, 16384: 0.95, 131072: 0.53, 1048576: 0.65 |
| 82 | linalg | cholesky batch 16x16 | 1 thread | 0.90 | numpy | 10: 1.06, 1e3: 0.81, 1e4: 0.83 |
| 83 | random | choice weighted without replacement 1 percent | 10 threads | 0.90 | numpy_sfc64, numpy_pcg64 0.92 | 1e3: 1.17, 1e4: 0.50, 1e5: 0.65, 1e6: 1.14, 1e7: 1.33 |
| 84 | strings | slice negative | 1 thread | 0.90 | pyarrow | 10: 4.94, 1e3: 1.02, 1e4: 0.78, 1e5: 0.51, 1e6: 0.50, 1e7: 0.52 |
| 85 | array | matmul float64 transposed | 1 thread | 0.91 | numpy | 8: 2.69, 64: 0.52, 256: 0.59, 1024: 0.93, 2048: 0.84, 4096: 0.86 |
| 86 | array | triu float64 | 1 thread | 0.92 | numpy | 10: 23.71, 1e3: 1.82, 1e4: 0.47, 1e5: 0.33, 1e6: 0.31, 1e7: 0.29 |
| 87 | linalg | cholesky_update | 10 threads | 0.92 | scipy | 16: 3.92, 64: 1.77, 256: 0.47, 1024: 0.58, 2048: 0.47, 4096: 0.69 |
| 88 | array | matmul float64 transposed | 10 threads | 0.93 | numpy | 8: 2.63, 64: 0.51, 256: 0.60, 1024: 0.90, 2048: 0.93, 4096: 0.96 |
| 89 | special | erf scalar against math | 10 threads | 0.93 | math | 1: 0.93 |
| 90 | sparse | solve hermitian | 1 thread | 0.94 | cholmod, scipy 1.10 | 10: 1.10, 30: 0.47, 100: 0.73, 200: 1.12, 400: 1.70 |
| 91 | sparse | solve hermitian | 10 threads | 0.95 | cholmod, scipy 1.11 | 10: 1.07, 30: 0.48, 100: 0.72, 200: 1.18, 400: 1.76 |
| 92 | array | scalar exp | 1 thread | 0.96 | math | 1: 0.96 |
| 93 | array | scalar exp | 10 threads | 0.96 | math | 1: 0.96 |
| 94 | linalg | cholesky pivoting | 1 thread | 0.97 | scipy | 8: 1.08, 64: 0.77, 256: 0.98, 1024: 1.05, 2048: 0.97 |
| 95 | array | // float64 | 10 threads | 0.97 | numexpr | 10: 10.73, 1e3: 0.51, 1e4: 2.75, 1e5: 1.35, 1e6: 0.20, 1e7: 0.20 |
| 96 | array | astype float64 to uint8 | 10 threads | 0.97 | numpy | 10: 0.44, 1e3: 0.51, 1e4: 0.52, 1e5: 0.52, 1e6: 3.05, 1e7: 4.46 |
| 97 | array | scalar sin | 1 thread | 0.98 | math | 1: 0.98 |
| 98 | array | partition float64 near the start | 1 thread | 0.98 | numpy | 10: 2.34, 1e3: 0.74, 1e4: 0.45, 1e5: 0.91, 1e6: 1.02, 1e7: 1.24 |
| 99 | linalg | eig hermitian batch 64x64 | 1 thread | 0.98 | numpy | 10: 1.00, 100: 0.97, 1e3: 0.99 |
| 100 | linalg | svd batch 16x16 | 1 thread | 0.99 | numpy | 10: 1.00, 1e3: 0.97, 1e4: 0.99 |
| 101 | linalg | eig hermitian batch 16x16 | 1 thread | 0.99 | numpy | 10: 1.01, 1e3: 0.98, 1e4: 0.98 |
| 102 | array | to_numpy | 1 thread | 0.99 | numpy | 10: 0.98, 1e3: 0.99, 1e4: 1.01, 1e5: 0.98, 1e6: 0.98, 1e7: 0.99 |
| 103 | array | scalar exp complex | 10 threads | 0.99 | cmath | 1: 0.99 |
| 104 | array | to_numpy | 10 threads | 0.99 | numpy | 10: 1.01, 1e3: 0.99, 1e4: 1.00, 1e5: 0.98, 1e6: 0.99, 1e7: 0.99 |

## Between 1.0 and 1.2 (153 rows)

| # | Module | Case | Condition | Ratio | Comparator | Ratio per size |
|---:|---|---|---|---:|---|---|
| 1 | linalg | svd batch 64x64 | 1 thread | 1.00 | numpy | 10: 1.03, 100: 0.97, 1e3: 1.00 |
| 2 | special | erfc float32 | 1 thread | 1.00 | scipy | 10: 1.28, 1e3: 0.97, 1e4: 0.99, 1e5: 1.01, 1e6: 0.90, 1e7: 0.90 |
| 3 | fft | fft complex128 transposed | 1 thread | 1.00 | numpy, scipy 1.04 | 4: 1.05, 64: 0.80, 1024: 1.43, 8192: 0.84 |
| 4 | array | scalar sin | 10 threads | 1.00 | math | 1: 1.00 |
| 5 | array | scalar sqrt | 10 threads | 1.00 | math | 1: 1.00 |
| 6 | array | gather points 2-D | 1 thread | 1.00 | numpy | 10: 0.94, 1e3: 0.78, 1e4: 0.92, 1e5: 0.83, 1e6: 0.89, 1e7: 2.05 |
| 7 | special | erfc | 1 thread | 1.01 | scipy | 10: 1.30, 1e3: 0.96, 1e4: 1.01, 1e5: 1.01, 1e6: 0.91, 1e7: 0.90 |
| 8 | array | scalar sqrt | 1 thread | 1.02 | math | 1: 1.02 |
| 9 | strings | string to float64 | 1 thread | 1.02 | polars | 10: 2.91, 1e3: 0.76, 1e4: 0.80, 1e5: 0.84, 1e6: 0.86, 1e7: 0.85 |
| 10 | special | erfc out | 1 thread | 1.02 | scipy | 10: 1.35, 1e3: 0.96, 1e4: 1.02, 1e5: 1.02, 1e6: 0.91, 1e7: 0.90 |
| 11 | sparse | factorize ldlt | 10 threads | 1.02 | cholmod, scipy 1.17 | 10: 1.08, 30: 0.50, 100: 0.79, 200: 1.19, 400: 2.14 |
| 12 | special | erfc_inv | 1 thread | 1.02 | scipy | 10: 1.33, 1e3: 0.99, 1e4: 0.98, 1e5: 0.96, 1e6: 0.95, 1e7: 0.96 |
| 13 | array | histogram 100 bins range | 10 threads | 1.02 | numpy | 10: 32.39, 1e3: 1.70, 1e4: 0.48, 1e5: 0.36, 1e6: 0.35, 1e7: 0.34 |
| 14 | sparse | factorize ldlt | 1 thread | 1.02 | cholmod, scipy 1.16 | 10: 1.11, 30: 0.49, 100: 0.79, 200: 1.22, 400: 2.11 |
| 15 | array | * complex64 | 1 thread | 1.02 | numpy | 10: 2.29, 1e3: 1.16, 1e4: 0.85, 1e5: 0.80, 1e6: 0.80, 1e7: 0.79 |
| 16 | linalg | eig general | 1 thread | 1.03 | numpy, scipy 1.04 | 8: 1.17, 64: 1.00, 256: 0.96, 1024: 0.98 |
| 17 | array | scalar exp complex | 1 thread | 1.03 | cmath | 1: 1.03 |
| 18 | special | log_gamma float32 | 1 thread | 1.03 | scipy | 10: 1.26, 1e3: 0.82, 1e4: 0.82, 1e5: 1.14, 1e6: 1.12, 1e7: 1.12 |
| 19 | array | histogram 100 bins range | 1 thread | 1.03 | numpy | 10: 33.41, 1e3: 1.72, 1e4: 0.50, 1e5: 0.35, 1e6: 0.34, 1e7: 0.35 |
| 20 | linalg | eig general | 10 threads | 1.03 | numpy, scipy 1.04 | 8: 1.19, 64: 1.00, 256: 0.97, 1024: 0.98 |
| 21 | linalg | svd complex128 | 1 thread | 1.03 | scipy, numpy 1.05 | 8: 1.17, 64: 0.98, 256: 1.00, 1024: 1.01, 2048: 1.01 |
| 22 | linalg | cholesky pivoting | 10 threads | 1.03 | scipy | 8: 1.05, 64: 0.80, 256: 1.00, 1024: 1.12, 2048: 1.24 |
| 23 | array | partition float64 near the start | 10 threads | 1.04 | numpy | 10: 2.35, 1e3: 0.79, 1e4: 0.44, 1e5: 1.17, 1e6: 1.02, 1e7: 1.27 |
| 24 | linalg | svd complex128 | 10 threads | 1.04 | scipy, numpy 1.05 | 8: 1.15, 64: 0.99, 256: 1.00, 1024: 1.04, 2048: 1.01 |
| 25 | sparse | matrix vector complex128 | 1 thread | 1.04 | scipy | 10: 5.11, 100: 1.70, 1e3: 0.71, 1e4: 0.55, 1e5: 0.65, 1e6: 0.56 |
| 26 | array | scalar atan2 | 10 threads | 1.04 | math | 1: 1.04 |
| 27 | linalg | svd full | 1 thread | 1.05 | scipy, numpy 1.08 | 8: 1.13, 64: 0.99, 256: 1.03, 1024: 1.06, 2048: 1.05 |
| 28 | array | scalar atan2 | 1 thread | 1.05 | math | 1: 1.05 |
| 29 | array | einsum ij->j | 1 thread | 1.05 | numpy | 8: 1.68, 64: 1.52, 256: 1.22, 1024: 1.13, 2048: 0.99, 4096: 0.39 |
| 30 | special | x_log1p_y | 1 thread | 1.06 | scipy | 10: 1.47, 1e3: 1.02, 1e4: 0.99, 1e5: 0.98, 1e6: 0.97, 1e7: 0.97 |
| 31 | sparse | sparse times sparse | 1 thread | 1.06 | scipy | 100: 1.76, 1e4: 0.93, 1e5: 0.84, 1e6: 0.91 |
| 32 | linalg | solve complex128 | 10 threads | 1.06 | numpy | 8: 2.08, 64: 0.75, 256: 0.92, 1024: 0.78, 2048: 1.14, 4096: 1.10 |
| 33 | linalg | det batch 64x64 | 1 thread | 1.06 | numpy | 10: 1.05, 100: 1.04, 1e3: 1.09 |
| 34 | sparse | factorize qr | 1 thread | 1.06 | spqr | 10: 0.94, 30: 1.07, 100: 1.13, 200: 1.11 |
| 35 | special | elliptic_e incomplete | 1 thread | 1.06 | scipy | 10: 0.98, 1e3: 0.81, 1e4: 1.10, 1e5: 1.18, 1e6: 1.18, 1e7: 1.18 |
| 36 | array | % float64 | 10 threads | 1.06 | numexpr | 10: 10.85, 1e3: 0.60, 1e4: 2.85, 1e5: 1.55, 1e6: 0.23, 1e7: 0.22 |
| 37 | array | histogram sturges | 1 thread | 1.06 | numpy | 10: 42.47, 1e3: 2.10, 1e4: 0.64, 1e5: 0.28, 1e6: 0.26, 1e7: 0.35 |
| 38 | linalg | qr complex128 | 1 thread | 1.07 | scipy | 8: 1.31, 64: 0.99, 256: 1.03, 1024: 1.02, 2048: 1.02 |
| 39 | special | x_log_y | 1 thread | 1.07 | scipy | 10: 1.58, 1e3: 1.02, 1e4: 1.01, 1e5: 0.98, 1e6: 0.97, 1e7: 0.97 |
| 40 | linalg | svd full | 10 threads | 1.07 | scipy, numpy 1.09 | 8: 1.15, 64: 1.06, 256: 1.03, 1024: 1.07, 2048: 1.05 |
| 41 | array | astype float64 to int32 | 1 thread | 1.07 | numpy | 10: 0.46, 1e3: 0.84, 1e4: 1.32, 1e5: 1.42, 1e6: 1.45, 1e7: 1.45 |
| 42 | array | histogram sturges | 10 threads | 1.07 | numpy | 10: 44.58, 1e3: 2.07, 1e4: 0.63, 1e5: 0.28, 1e6: 0.27, 1e7: 0.35 |
| 43 | special | log_gamma | 1 thread | 1.07 | scipy | 10: 1.31, 1e3: 0.88, 1e4: 0.90, 1e5: 1.13, 1e6: 1.15, 1e7: 1.14 |
| 44 | array | isfinite float64 | 1 thread | 1.07 | numpy | 10: 2.50, 1e3: 1.53, 1e4: 0.72, 1e5: 0.79, 1e6: 0.76, 1e7: 0.93 |
| 45 | sparse | solve positive_definite | 1 thread | 1.08 | cholmod | 10: 1.67, 30: 0.78, 100: 0.96, 200: 1.04, 400: 1.11 |
| 46 | linalg | qr complex128 | 10 threads | 1.08 | scipy | 8: 1.29, 64: 0.99, 256: 1.03, 1024: 1.05, 2048: 1.06 |
| 47 | linalg | sqrtm | 1 thread | 1.08 | scipy | 8: 1.16, 64: 0.98, 256: 0.96, 1024: 1.24 |
| 48 | array | atan2 float64 | 1 thread | 1.08 | numpy | 10: 1.70, 1e3: 1.05, 1e4: 1.02, 1e5: 0.94, 1e6: 0.98, 1e7: 0.96 |
| 49 | linalg | cholesky F-order | 1 thread | 1.08 | scipy | 8: 6.33, 64: 0.97, 256: 0.72, 1024: 0.71, 2048: 0.66, 4096: 0.77 |
| 50 | linalg | eig general values | 1 thread | 1.08 | numpy, scipy 1.13 | 8: 1.36, 64: 1.02, 256: 0.99, 1024: 1.01 |
| 51 | linalg | eig general values | 10 threads | 1.08 | numpy, scipy 1.12 | 8: 1.36, 64: 1.01, 256: 0.99, 1024: 1.02 |
| 52 | linalg | solve batch 64x64 | 1 thread | 1.09 | numpy | 10: 1.08, 100: 1.07, 1e3: 1.11 |
| 53 | linalg | least_squares svd | 10 threads | 1.09 | numpy | 8: 1.44, 64: 1.01, 256: 1.01, 1024: 1.00, 2048: 1.04 |
| 54 | special | zeta hurwitz | 1 thread | 1.09 | scipy | 10: 0.91, 1e3: 1.43, 1e4: 1.35, 1e5: 1.00, 1e6: 0.97, 1e7: 0.98 |
| 55 | strings | hash | 1 thread | 1.09 | polars | 10: 63.07, 1e3: 1.83, 1e4: 0.34, 1e5: 0.31, 1e6: 0.37, 1e7: 0.38 |
| 56 | linalg | least_squares svd | 1 thread | 1.09 | numpy | 8: 1.49, 64: 0.99, 256: 1.02, 1024: 1.02, 2048: 1.02 |
| 57 | linalg | vector_norm inf | 10 threads | 1.09 | numpy | 10: 9.11, 1e3: 0.98, 1e4: 0.40, 1e5: 0.20, 1e6: 1.05, 1e7: 2.25 |
| 58 | sparse | factorize cholesky | 1 thread | 1.10 | cholmod | 10: 1.60, 30: 0.75, 100: 0.94, 200: 0.99, 400: 1.42 |
| 59 | linalg | solve complex128 | 1 thread | 1.10 | numpy | 8: 2.13, 64: 0.75, 256: 0.93, 1024: 1.03, 2048: 1.07, 4096: 1.05 |
| 60 | special | logit float32 | 1 thread | 1.10 | scipy | 10: 1.39, 1e3: 0.77, 1e4: 0.90, 1e5: 1.23, 1e6: 1.22, 1e7: 1.21 |
| 61 | array | diag vector to matrix | 10 threads | 1.10 | numpy | 10: 7.53, 1e3: 3.12, 1e4: 1.98, 1e5: 1.30, 1e6: 0.15, 1e7: 0.21 |
| 62 | array | exp float64 strided | 1 thread | 1.11 | numpy | 10: 1.76, 1e3: 1.03, 1e4: 1.04, 1e5: 0.98, 1e6: 1.00, 1e7: 1.00 |
| 63 | array | / float64 | 1 thread | 1.11 | numpy | 10: 2.28, 1e3: 1.58, 1e4: 0.85, 1e5: 0.76, 1e6: 0.78, 1e7: 1.01 |
| 64 | array | asarray from DLPack | 10 threads | 1.11 | numpy | 10: 1.14, 1e3: 1.13, 1e4: 1.16, 1e5: 1.12, 1e6: 1.12, 1e7: 1.00 |
| 65 | special | elliptic_e | 1 thread | 1.11 | scipy | 10: 1.44, 1e3: 1.28, 1e4: 1.29, 1e5: 0.97, 1e6: 0.90, 1e7: 0.90 |
| 66 | array | gather int64 indices | 1 thread | 1.12 | numpy | 10: 1.54, 1e3: 1.07, 1e4: 1.11, 1e5: 0.94, 1e6: 1.01, 1e7: 1.11 |
| 67 | array | log1p float64 | 1 thread | 1.12 | numpy | 10: 1.92, 1e3: 1.03, 1e4: 1.00, 1e5: 1.00, 1e6: 0.99, 1e7: 0.99 |
| 68 | array | diag vector to matrix | 1 thread | 1.12 | numpy | 10: 7.71, 1e3: 3.36, 1e4: 2.01, 1e5: 1.26, 1e6: 0.14, 1e7: 0.20 |
| 69 | linalg | eig hermitian | 1 thread | 1.12 | numpy | 8: 1.57, 64: 1.00, 256: 1.04, 1024: 1.04, 2048: 1.04 |
| 70 | linalg | sqrtm | 10 threads | 1.12 | scipy | 8: 1.19, 64: 0.98, 256: 1.06, 1024: 1.27 |
| 71 | array | sinh float64 | 1 thread | 1.12 | numpy | 10: 1.94, 1e3: 1.02, 1e4: 1.01, 1e5: 1.00, 1e6: 0.99, 1e7: 0.98 |
| 72 | linalg | eig hermitian | 10 threads | 1.12 | numpy | 8: 1.55, 64: 1.01, 256: 1.04, 1024: 1.04, 2048: 1.04 |
| 73 | special | bessel_y | 1 thread | 1.12 | scipy | 10: 1.51, 1e3: 1.04, 1e4: 1.03, 1e5: 1.05, 1e6: 1.03 |
| 74 | array | acosh float64 | 1 thread | 1.12 | numpy | 10: 1.91, 1e3: 1.03, 1e4: 1.00, 1e5: 1.00, 1e6: 1.00, 1e7: 1.00 |
| 75 | array | cosh float64 | 1 thread | 1.12 | numpy | 10: 2.06, 1e3: 1.02, 1e4: 0.99, 1e5: 1.01, 1e6: 0.97, 1e7: 0.98 |
| 76 | linalg | det batch 16x16 | 1 thread | 1.12 | numpy | 10: 1.20, 1e3: 1.08, 1e4: 1.09 |
| 77 | linalg | svd values | 1 thread | 1.12 | numpy, scipy 1.14 | 8: 1.61, 64: 1.02, 256: 1.01, 1024: 1.04, 2048: 1.03 |
| 78 | linalg | svd values | 10 threads | 1.12 | numpy, scipy 1.13 | 8: 1.63, 64: 1.02, 256: 1.01, 1024: 1.03, 2048: 1.04 |
| 79 | linalg | qr complete | 1 thread | 1.12 | scipy | 8: 1.47, 64: 1.00, 256: 1.08, 1024: 1.10, 2048: 1.03 |
| 80 | linalg | solve F-order | 1 thread | 1.13 | numpy | 8: 3.36, 64: 1.06, 256: 0.80, 1024: 0.74, 2048: 0.96, 4096: 1.01 |
| 81 | array | * complex128 | 1 thread | 1.13 | numpy | 10: 2.26, 1e3: 0.97, 1e4: 1.04, 1e5: 0.98, 1e6: 0.97, 1e7: 0.96 |
| 82 | linalg | qz | 10 threads | 1.13 | scipy | 8: 1.55, 32: 1.05, 128: 1.01, 256: 1.00 |
| 83 | special | bessel_j 1 | 1 thread | 1.13 | scipy | 10: 0.98, 1e3: 0.87, 1e4: 1.06, 1e5: 1.29, 1e6: 1.34, 1e7: 1.34 |
| 84 | array | expm1 float64 | 1 thread | 1.13 | numpy | 10: 2.03, 1e3: 1.05, 1e4: 1.01, 1e5: 0.98, 1e6: 1.00, 1e7: 1.00 |
| 85 | array | concat 100 pieces | 10 threads | 1.13 | numpy | 10: 1.36, 1e3: 1.32, 1e4: 1.18, 1e5: 1.14, 1e6: 1.00, 1e7: 0.88 |
| 86 | array | log2 float64 | 1 thread | 1.13 | numpy | 10: 2.04, 1e3: 1.06, 1e4: 1.00, 1e5: 1.00, 1e6: 1.00, 1e7: 1.00 |
| 87 | array | log float64 | 1 thread | 1.13 | numpy | 10: 2.04, 1e3: 1.05, 1e4: 1.00, 1e5: 1.00, 1e6: 1.00, 1e7: 1.00 |
| 88 | array | isinf float64 | 1 thread | 1.14 | numpy | 10: 2.67, 1e3: 1.58, 1e4: 0.83, 1e5: 0.79, 1e6: 0.78, 1e7: 0.99 |
| 89 | linalg | eig hermitian values | 1 thread | 1.14 | numpy | 8: 1.83, 64: 1.01, 256: 1.01, 1024: 1.00, 2048: 1.01 |
| 90 | array | cbrt float64 | 1 thread | 1.14 | numpy | 10: 2.06, 1e3: 1.06, 1e4: 1.00, 1e5: 1.00, 1e6: 1.00, 1e7: 1.00 |
| 91 | array | atan float64 | 1 thread | 1.14 | numpy | 10: 1.98, 1e3: 1.10, 1e4: 1.04, 1e5: 0.98, 1e6: 0.99, 1e7: 0.98 |
| 92 | array | log float32 | 1 thread | 1.14 | numpy | 10: 2.02, 1e3: 1.08, 1e4: 1.00, 1e5: 1.00, 1e6: 1.00, 1e7: 1.00 |
| 93 | array | atan float32 | 1 thread | 1.14 | numpy | 10: 2.15, 1e3: 1.07, 1e4: 1.00, 1e5: 0.99, 1e6: 0.97, 1e7: 0.99 |
| 94 | linalg | qz | 1 thread | 1.14 | scipy | 8: 1.60, 32: 1.04, 128: 1.01, 256: 1.01 |
| 95 | linalg | eig hermitian values | 10 threads | 1.14 | numpy | 8: 1.84, 64: 1.01, 256: 1.01, 1024: 1.01, 2048: 1.03 |
| 96 | linalg | solve_riccati discrete | 1 thread | 1.15 | scipy | 8: 1.82, 32: 0.93, 64: 1.02, 128: 1.01 |
| 97 | linalg | qr complete | 10 threads | 1.15 | scipy | 8: 1.49, 64: 1.02, 256: 1.04, 1024: 1.13, 2048: 1.11 |
| 98 | linalg | qr pivoting | 1 thread | 1.15 | scipy | 8: 1.56, 64: 0.97, 256: 1.11, 1024: 1.11, 2048: 1.06 |
| 99 | special | log_beta | 1 thread | 1.15 | scipy | 10: 0.97, 1e3: 0.98, 1e4: 1.29, 1e5: 1.27, 1e6: 1.22, 1e7: 1.23 |
| 100 | array | maximum float64 | 1 thread | 1.15 | numpy | 10: 2.21, 1e3: 1.33, 1e4: 1.09, 1e5: 0.73, 1e6: 1.00, 1e7: 1.00 |
| 101 | sparse | trace | 1 thread | 1.15 | scipy | 10: 3.82, 100: 2.27, 1e3: 1.39, 1e4: 0.91, 1e5: 0.52, 1e6: 0.41 |
| 102 | array | cos float64 | 1 thread | 1.15 | numpy | 10: 2.04, 1e3: 1.10, 1e4: 1.00, 1e5: 1.07, 1e6: 1.00, 1e7: 0.98 |
| 103 | array | acos float64 | 1 thread | 1.15 | numpy | 10: 2.01, 1e3: 1.08, 1e4: 1.08, 1e5: 1.02, 1e6: 0.99, 1e7: 0.99 |
| 104 | array | sin float64 | 1 thread | 1.15 | numpy | 10: 1.99, 1e3: 1.12, 1e4: 1.04, 1e5: 0.99, 1e6: 1.02, 1e7: 1.01 |
| 105 | linalg | partial_svd randomized | 10 threads | 1.15 | sklearn | 16: 5.29, 64: 2.23, 256: 1.12, 1024: 0.49, 2048: 0.31 |
| 106 | array | asarray from DLPack | 1 thread | 1.16 | numpy | 10: 1.13, 1e3: 1.17, 1e4: 1.16, 1e5: 1.16, 1e6: 1.14, 1e7: 1.18 |
| 107 | array | exp float64 out | 1 thread | 1.16 | numpy | 10: 1.89, 1e3: 1.07, 1e4: 1.04, 1e5: 1.09, 1e6: 1.03, 1e7: 1.01 |
| 108 | linalg | qr pivoting | 10 threads | 1.16 | scipy | 8: 1.51, 64: 0.98, 256: 1.12, 1024: 1.15, 2048: 1.10 |
| 109 | array | asin float64 | 1 thread | 1.16 | numpy | 10: 1.99, 1e3: 1.08, 1e4: 1.20, 1e5: 1.00, 1e6: 0.97, 1e7: 0.98 |
| 110 | array | sum float32 axis 0 | 1 thread | 1.16 | numpy | 10: 3.72, 1e3: 2.70, 1e4: 1.67, 1e5: 0.76, 1e6: 0.63, 1e7: 0.30 |
| 111 | fft | fft complex128 medium primes | 1 thread | 1.16 | scipy | 437: 2.09, 10403: 1.75, 87381: 0.75, 1398101: 0.66 |
| 112 | array | concat 100 pieces | 1 thread | 1.16 | numpy | 10: 1.37, 1e3: 1.35, 1e4: 1.16, 1e5: 1.14, 1e6: 1.00, 1e7: 1.00 |
| 113 | array | tanh complex128 | 1 thread | 1.16 | numpy | 10: 1.51, 1e3: 1.06, 1e4: 1.09, 1e5: 1.12, 1e6: 1.13, 1e7: 1.13 |
| 114 | linalg | cond | 10 threads | 1.16 | numpy | 8: 2.12, 64: 1.04, 256: 1.01, 1024: 1.01, 2048: 0.95 |
| 115 | special | bessel_j 0 | 1 thread | 1.16 | scipy | 10: 0.97, 1e3: 0.92, 1e4: 1.07, 1e5: 1.33, 1e6: 1.40, 1e7: 1.40 |
| 116 | linalg | eig_tridiagonal | 1 thread | 1.17 | scipy | 10: 1.92, 100: 0.98, 1e3: 0.84 |
| 117 | array | exp float64 | 1 thread | 1.17 | numpy | 10: 2.00, 1e3: 1.07, 1e4: 1.08, 1e5: 1.06, 1e6: 1.03, 1e7: 1.01 |
| 118 | array | nextafter float64 | 1 thread | 1.17 | numpy | 10: 2.03, 1e3: 1.37, 1e4: 0.89, 1e5: 1.05, 1e6: 1.01, 1e7: 0.99 |
| 119 | linalg | solve_riccati discrete | 10 threads | 1.17 | scipy | 8: 1.76, 32: 1.05, 64: 1.02, 128: 1.01 |
| 120 | linalg | solve_lyapunov | 1 thread | 1.17 | scipy | 8: 1.72, 64: 1.02, 256: 1.02, 512: 1.07 |
| 121 | linalg | eig hermitian generalized | 10 threads | 1.17 | scipy | 8: 2.08, 64: 1.02, 256: 1.01, 1024: 1.03, 2048: 1.01 |
| 122 | array | scatter int64 indices | 10 threads | 1.18 | numpy | 10: 2.07, 1e3: 1.50, 1e4: 1.22, 1e5: 0.64, 1e6: 1.07, 1e7: 1.03 |
| 123 | linalg | qr | 1 thread | 1.18 | scipy | 8: 1.62, 64: 1.00, 256: 1.14, 1024: 1.13, 2048: 1.08 |
| 124 | linalg | schur | 1 thread | 1.18 | scipy | 8: 1.79, 64: 1.01, 256: 0.99, 1024: 1.08 |
| 125 | linalg | cond | 1 thread | 1.18 | numpy | 8: 2.13, 64: 1.03, 256: 1.01, 1024: 1.01, 2048: 1.01 |
| 126 | linalg | qr F-order | 1 thread | 1.18 | scipy | 8: 1.61, 64: 0.97, 256: 1.16, 1024: 1.15, 2048: 1.10 |
| 127 | linalg | partial_svd randomized | 1 thread | 1.18 | sklearn | 16: 5.32, 64: 2.22, 256: 1.11, 1024: 0.58, 2048: 0.30 |
| 128 | linalg | eig hermitian generalized | 1 thread | 1.18 | scipy | 8: 2.19, 64: 1.03, 256: 1.00, 1024: 1.00, 2048: 1.02 |
| 129 | linalg | matrix_power 5 | 1 thread | 1.18 | numpy | 8: 4.97, 64: 0.65, 256: 0.86, 1024: 0.97, 2048: 1.00, 4096: 1.00 |
| 130 | strings | hash two columns | 1 thread | 1.18 | polars | 10: 50.93, 1e3: 2.10, 1e4: 0.42, 1e5: 0.34, 1e6: 0.42, 1e7: 0.42 |
| 131 | linalg | matrix_power 5 | 10 threads | 1.18 | numpy | 8: 5.01, 64: 0.70, 256: 0.87, 1024: 0.94, 2048: 0.97, 4096: 0.98 |
| 132 | strings | length bytes | 1 thread | 1.18 | pyarrow | 10: 14.06, 1e3: 4.70, 1e4: 0.93, 1e5: 0.42, 1e6: 0.36, 1e7: 0.30 |
| 133 | sparse | least_squares tall | 1 thread | 1.18 | spqr | 10: 0.89, 30: 1.32, 100: 1.31, 200: 1.27 |
| 134 | sparse | diagonal | 1 thread | 1.19 | scipy | 10: 4.29, 100: 2.28, 1e3: 1.43, 1e4: 0.95, 1e5: 0.50, 1e6: 0.42 |
| 135 | linalg | solve_sylvester | 10 threads | 1.19 | scipy | 8: 1.56, 64: 1.03, 256: 1.08, 512: 1.15 |
| 136 | array | + float64 | 1 thread | 1.19 | numpy | 10: 2.35, 1e3: 1.77, 1e4: 0.89, 1e5: 0.75, 1e6: 1.01, 1e7: 1.00 |
| 137 | linalg | solve_sylvester | 1 thread | 1.19 | scipy | 8: 1.59, 64: 1.01, 256: 1.07, 512: 1.15 |
| 138 | fft | fft complex128 rows of 16 | 1 thread | 1.19 | scipy | 16: 3.64, 1024: 0.87, 65536: 0.79, 524288: 0.80 |
| 139 | array | log10 float64 | 1 thread | 1.19 | numpy | 10: 2.03, 1e3: 1.11, 1e4: 1.06, 1e5: 1.06, 1e6: 1.06, 1e7: 1.06 |
| 140 | special | gcd int32 with a scalar | 10 threads | 1.19 | numpy | 10: 1.92, 1e3: 0.33, 1e4: 0.20, 1e5: 0.94, 1e6: 4.28, 1e7: 5.41 |
| 141 | linalg | cholesky_update | 1 thread | 1.19 | scipy | 16: 3.91, 64: 1.77, 256: 0.48, 1024: 0.60, 2048: 0.90, 4096: 1.59 |
| 142 | linalg | solve_lyapunov | 10 threads | 1.19 | scipy | 8: 1.84, 64: 1.02, 256: 1.00, 512: 1.08 |
| 143 | strings | normalize NFKD | 1 thread | 1.19 | pyarrow | 10: 2.41, 1e3: 1.03, 1e4: 1.08, 1e5: 1.00, 1e6: 1.04, 1e7: 1.04 |
| 144 | array | asinh float64 | 1 thread | 1.19 | numpy | 10: 1.74, 1e3: 0.98, 1e4: 1.08, 1e5: 1.13, 1e6: 1.18, 1e7: 1.18 |
| 145 | linalg | qr | 10 threads | 1.20 | scipy | 8: 1.62, 64: 1.00, 256: 1.13, 1024: 1.18, 2048: 1.14 |
| 146 | linalg | solve F-order | 10 threads | 1.20 | numpy | 8: 3.29, 64: 0.99, 256: 0.80, 1024: 0.91, 2048: 1.03, 4096: 1.22 |
| 147 | special | erf float32 | 1 thread | 1.20 | scipy | 10: 1.31, 1e3: 0.93, 1e4: 1.09, 1e5: 1.38, 1e6: 1.27, 1e7: 1.27 |
| 148 | special | erf | 1 thread | 1.20 | scipy | 10: 1.31, 1e3: 0.95, 1e4: 1.06, 1e5: 1.39, 1e6: 1.28, 1e7: 1.27 |
| 149 | special | log_add_exp | 1 thread | 1.20 | numpy | 10: 1.39, 1e3: 0.77, 1e4: 1.05, 1e5: 1.36, 1e6: 1.41, 1e7: 1.40 |
| 150 | array | += float64 | 1 thread | 1.20 | numpy | 10: 1.97, 1e3: 1.49, 1e4: 1.01, 1e5: 1.01, 1e6: 1.01, 1e7: 1.00 |
| 151 | linalg | schur | 10 threads | 1.20 | scipy | 8: 1.84, 64: 1.01, 256: 1.04, 1024: 1.08 |
| 152 | special | elliptic_k | 1 thread | 1.20 | scipy | 10: 1.52, 1e3: 1.51, 1e4: 1.41, 1e5: 1.02, 1e6: 0.96, 1e7: 0.95 |
| 153 | special | gamma_inc | 1 thread | 1.20 | scipy | 10: 1.24, 1e3: 1.00, 1e4: 1.33, 1e5: 1.23, 1e6: 1.23, 1e7: 1.22 |

## Sizes below 1.0 in cases that pass on the geometric mean (906 rows)

| # | Module | Case | Condition | Size | Ratio | Comparator |
|---:|---|---|---|---:|---:|---|
| 1 | array | diag vector to matrix | 1 thread | 1e6 | 0.14 | numpy |
| 2 | array | diag vector to matrix | 10 threads | 1e6 | 0.15 | numpy |
| 3 | special | gcd int32 with a scalar | 10 threads | 1e4 | 0.20 | numpy |
| 4 | array | diag vector to matrix | 1 thread | 1e7 | 0.20 | numpy |
| 5 | linalg | vector_norm inf | 10 threads | 1e5 | 0.20 | numpy |
| 6 | array | diag vector to matrix | 10 threads | 1e7 | 0.21 | numpy |
| 7 | array | % float64 | 10 threads | 1e7 | 0.22 | numexpr |
| 8 | array | unique float64 few distinct | 10 threads | 1e5 | 0.23 | polars |
| 9 | array | % float64 | 10 threads | 1e6 | 0.23 | numexpr |
| 10 | array | histogram sturges | 1 thread | 1e6 | 0.26 | numpy |
| 11 | array | histogram sturges | 10 threads | 1e6 | 0.27 | numpy |
| 12 | array | histogram sturges | 1 thread | 1e5 | 0.28 | numpy |
| 13 | array | histogram sturges | 10 threads | 1e5 | 0.28 | numpy |
| 14 | strings | length bytes | 1 thread | 1e7 | 0.30 | pyarrow |
| 15 | linalg | partial_svd randomized | 1 thread | 2048 | 0.30 | sklearn |
| 16 | array | sum float32 axis 0 | 1 thread | 1e7 | 0.30 | numpy |
| 17 | strings | hash | 1 thread | 1e5 | 0.31 | polars |
| 18 | linalg | partial_svd randomized | 10 threads | 2048 | 0.31 | sklearn |
| 19 | array | quantile float64 axis 1 | 10 threads | 1e4 | 0.32 | numpy |
| 20 | array | quantile float64 axis 1 | 1 thread | 1e4 | 0.32 | numpy |
| 21 | array | any bool axis 0 | 10 threads | 1e5 | 0.32 | numpy |
| 22 | special | gcd int32 with a scalar | 10 threads | 1e3 | 0.33 | numpy |
| 23 | array | histogram scott | 1 thread | 1e7 | 0.33 | numpy |
| 24 | strings | hash | 10 threads | 1e4 | 0.34 | polars |
| 25 | array | histogram 100 bins | 1 thread | 1e6 | 0.34 | numpy |
| 26 | strings | hash | 1 thread | 1e4 | 0.34 | polars |
| 27 | strings | string to int64 | 10 threads | 1e3 | 0.34 | polars |
| 28 | strings | hash two columns | 1 thread | 1e5 | 0.34 | polars |
| 29 | array | histogram scott | 10 threads | 1e7 | 0.34 | numpy |
| 30 | array | histogram scott | 1 thread | 1e6 | 0.34 | numpy |
| 31 | array | histogram 100 bins range | 10 threads | 1e7 | 0.34 | numpy |
| 32 | array | histogram 100 bins range | 1 thread | 1e6 | 0.34 | numpy |
| 33 | array | histogram 100 bins range | 1 thread | 1e7 | 0.35 | numpy |
| 34 | array | histogram 100 bins | 1 thread | 1e7 | 0.35 | numpy |
| 35 | array | histogram 100 bins | 10 threads | 1e7 | 0.35 | numpy |
| 36 | array | histogram sturges | 1 thread | 1e7 | 0.35 | numpy |
| 37 | array | histogram 100 bins range | 10 threads | 1e6 | 0.35 | numpy |
| 38 | array | histogram sturges | 10 threads | 1e7 | 0.35 | numpy |
| 39 | array | histogram scott | 10 threads | 1e6 | 0.35 | numpy |
| 40 | array | histogram 100 bins | 10 threads | 1e6 | 0.35 | numpy |
| 41 | array | histogram 100 bins range | 1 thread | 1e5 | 0.35 | numpy |
| 42 | array | histogram 100 bins | 10 threads | 1e5 | 0.36 | numpy |
| 43 | array | quantile float64 axis 1 | 1 thread | 1e7 | 0.36 | polars |
| 44 | array | histogram 100 bins range | 10 threads | 1e5 | 0.36 | numpy |
| 45 | strings | length bytes | 1 thread | 1e6 | 0.36 | pyarrow |
| 46 | array | histogram 100 bins | 1 thread | 1e5 | 0.36 | numpy |
| 47 | strings | hash | 1 thread | 1e6 | 0.37 | polars |
| 48 | array | histogram scott | 1 thread | 1e5 | 0.38 | numpy |
| 49 | array | histogram scott | 10 threads | 1e5 | 0.38 | numpy |
| 50 | strings | hash | 1 thread | 1e7 | 0.38 | polars |
| 51 | array | einsum ij->j | 1 thread | 4096 | 0.39 | numpy |
| 52 | linalg | vector_norm inf | 10 threads | 1e4 | 0.40 | numpy |
| 53 | array | unique float64 few distinct | 10 threads | 1e6 | 0.40 | polars |
| 54 | sparse | from_components | 1 thread | 1e6 | 0.40 | scipy |
| 55 | array | sum float64 axis 0 | 1 thread | 1e7 | 0.40 | numpy |
| 56 | array | sum float64 3-D axis 1 | 1 thread | 1e7 | 0.40 | numpy |
| 57 | sparse | trace | 1 thread | 1e6 | 0.41 | scipy |
| 58 | array | mean float64 axis 0 | 1 thread | 1e7 | 0.41 | numpy |
| 59 | strings | hash two columns | 1 thread | 1e6 | 0.42 | polars |
| 60 | strings | length bytes | 1 thread | 1e5 | 0.42 | pyarrow |
| 61 | sparse | diagonal | 1 thread | 1e6 | 0.42 | scipy |
| 62 | strings | hash two columns | 1 thread | 1e4 | 0.42 | polars |
| 63 | strings | length bytes | 10 threads | 1e5 | 0.42 | pyarrow |
| 64 | strings | hash two columns | 1 thread | 1e7 | 0.42 | polars |
| 65 | sparse | from_components | 1 thread | 1e5 | 0.43 | scipy |
| 66 | array | astype float64 to int64 | 10 threads | 10 | 0.44 | numpy |
| 67 | array | partition float64 near the start | 10 threads | 1e4 | 0.44 | numpy |
| 68 | array | unique float64 few distinct | 1 thread | 1e6 | 0.44 | polars |
| 69 | sparse | from_diagonals | 1 thread | 1e6 | 0.45 | scipy |
| 70 | sparse | from_diagonals | 1 thread | 1e5 | 0.45 | scipy |
| 71 | array | unique float64 few distinct | 1 thread | 1e5 | 0.45 | polars |
| 72 | array | sort float64 few distinct | 10 threads | 1e5 | 0.45 | polars |
| 73 | array | astype float64 to int32 | 10 threads | 10 | 0.45 | numpy |
| 74 | strings | slice negative | 1 thread | 1e5 | 0.46 | polars |
| 75 | array | astype float64 to int32 | 1 thread | 10 | 0.46 | numpy |
| 76 | array | unique float64 few distinct | 1 thread | 1e7 | 0.46 | polars |
| 77 | array | sort float64 with nan | 10 threads | 1e5 | 0.46 | polars |
| 78 | array | any bool | 10 threads | 1e6 | 0.46 | numpy |
| 79 | array | astype float64 to int64 | 1 thread | 10 | 0.47 | numpy |
| 80 | sparse | from_components | 10 threads | 1e6 | 0.47 | scipy |
| 81 | array | histogram explicit edges | 10 threads | 1e7 | 0.47 | polars |
| 82 | strings | lower fold | 10 threads | 1e3 | 0.47 | pyarrow |
| 83 | random | sobol | 1 thread | 1048576 | 0.47 | scipy |
| 84 | sparse | from_components | 10 threads | 1e5 | 0.47 | scipy |
| 85 | array | histogram 100 bins range | 10 threads | 1e7 | 0.47 | polars |
| 86 | array | histogram 100 bins range | 10 threads | 1e6 | 0.48 | polars |
| 87 | strings | slice negative | 1 thread | 1e7 | 0.48 | polars |
| 88 | array | histogram explicit edges | 10 threads | 1e6 | 0.48 | polars |
| 89 | strings | slice negative | 1 thread | 1e6 | 0.48 | polars |
| 90 | array | histogram 100 bins range | 10 threads | 1e4 | 0.48 | numpy |
| 91 | special | si and ci | 10 threads | 1e3 | 0.48 | scipy |
| 92 | linalg | cholesky_update | 1 thread | 256 | 0.48 | scipy |
| 93 | array | sum float32 axis 0 | 10 threads | 1e5 | 0.48 | numpy |
| 94 | array | sort float64 | 10 threads | 1e5 | 0.49 | polars |
| 95 | sparse | factorize ldlt | 1 thread | 30 | 0.49 | cholmod |
| 96 | linalg | partial_svd randomized | 10 threads | 1024 | 0.49 | sklearn |
| 97 | array | histogram 100 bins range | 1 thread | 1e4 | 0.50 | numpy |
| 98 | sparse | diagonal | 1 thread | 1e5 | 0.50 | scipy |
| 99 | array | + float64 transposed | 10 threads | 1e7 | 0.50 | numexpr |
| 100 | sparse | from_components | 10 threads | 1e4 | 0.50 | scipy |
| 101 | array | max float64 axis 0 | 10 threads | 1e5 | 0.50 | numpy |
| 102 | sparse | from_components | 1 thread | 1e4 | 0.50 | scipy |
| 103 | sparse | factorize ldlt | 10 threads | 30 | 0.50 | cholmod |
| 104 | array | histogram 100 bins | 10 threads | 1e4 | 0.50 | numpy |
| 105 | array | histogram 100 bins | 1 thread | 1e4 | 0.51 | numpy |
| 106 | array | / complex128 | 10 threads | 1e4 | 0.51 | numpy |
| 107 | sparse | trace | 1 thread | 1e5 | 0.52 | scipy |
| 108 | strings | hash two columns | 10 threads | 1e6 | 0.52 | polars |
| 109 | array | histogram explicit edges | 10 threads | 1e5 | 0.52 | polars |
| 110 | array | unique float64 few distinct | 10 threads | 1e7 | 0.53 | polars |
| 111 | array | histogram 100 bins range | 10 threads | 1e5 | 0.53 | polars |
| 112 | strings | equal element-wise | 1 thread | 1e5 | 0.54 | pyarrow |
| 113 | array | quantile float64 three | 1 thread | 1e6 | 0.54 | polars |
| 114 | array | tanh float32 | 10 threads | 1e4 | 0.55 | numpy |
| 115 | array | mask assign 1% | 10 threads | 1e5 | 0.55 | numpy |
| 116 | sparse | matrix vector complex128 | 1 thread | 1e4 | 0.55 | scipy |
| 117 | array | mask assign 1% | 10 threads | 1e4 | 0.55 | numpy |
| 118 | array | all bool | 10 threads | 1e6 | 0.55 | numpy |
| 119 | linalg | matrix_norm inf | 10 threads | 2048 | 0.55 | numpy |
| 120 | array | full | 10 threads | 1e5 | 0.55 | numpy |
| 121 | linalg | matrix_norm inf | 1 thread | 2048 | 0.56 | numpy |
| 122 | array | quantile float64 three | 1 thread | 1e5 | 0.56 | polars |
| 123 | array | partition float64 near the end | 10 threads | 1e4 | 0.56 | numpy |
| 124 | sparse | matrix vector complex128 | 1 thread | 1e6 | 0.56 | scipy |
| 125 | array | partition float64 near the end | 1 thread | 1e4 | 0.56 | numpy |
| 126 | strings | equal element-wise | 10 threads | 1e5 | 0.57 | pyarrow |
| 127 | strings | hash two columns | 10 threads | 1e7 | 0.57 | polars |
| 128 | array | quantile float64 axis 1 | 1 thread | 1e6 | 0.57 | polars |
| 129 | array | quantile float64 three | 1 thread | 1e7 | 0.57 | polars |
| 130 | array | searchsorted float64 right | 1 thread | 1e3 | 0.58 | numpy |
| 131 | linalg | partial_svd randomized | 1 thread | 1024 | 0.58 | sklearn |
| 132 | array | max int64 | 10 threads | 1e5 | 0.58 | numpy |
| 133 | array | unique float64 | 10 threads | 1e5 | 0.58 | polars |
| 134 | strings | string to int64 | 1 thread | 1e4 | 0.59 | pyarrow |
| 135 | array | searchsorted float64 right | 10 threads | 1e3 | 0.59 | numpy |
| 136 | array | % float64 | 10 threads | 1e3 | 0.60 | numexpr |
| 137 | linalg | cholesky_update | 1 thread | 1024 | 0.60 | scipy |
| 138 | strings | find no match long texts | 1 thread | 1e6 | 0.60 | polars |
| 139 | special | hyp2f1 | 10 threads | 10 | 0.60 | scipy |
| 140 | linalg | matrix_norm inf | 1 thread | 1024 | 0.60 | numpy |
| 141 | array | any bool axis 0 | 10 threads | 1e6 | 0.61 | numpy |
| 142 | linalg | matrix_norm inf | 10 threads | 1024 | 0.61 | numpy |
| 143 | strings | find no match long texts | 1 thread | 1e5 | 0.61 | polars |
| 144 | array | quantile float64 axis 1 | 1 thread | 1e5 | 0.61 | numpy |
| 145 | array | sum int64 | 10 threads | 1e5 | 0.62 | numpy |
| 146 | strings | equal element-wise | 1 thread | 1e4 | 0.62 | pyarrow |
| 147 | array | + float64 transposed | 1 thread | 1e6 | 0.62 | numexpr |
| 148 | strings | hash two columns | 10 threads | 1e5 | 0.62 | polars |
| 149 | sparse | sum axis 0 | 1 thread | 1e6 | 0.62 | scipy |
| 150 | array | var float64 axis 0 | 1 thread | 1e7 | 0.63 | numpy |
| 151 | strings | set_union strings | 1 thread | 1e5 | 0.63 | polars |
| 152 | strings | set_intersection strings | 1 thread | 1e5 | 0.63 | polars |
| 153 | sparse | to_dense | 1 thread | 1e3 | 0.63 | scipy |
| 154 | array | histogram sturges | 10 threads | 1e4 | 0.63 | numpy |
| 155 | array | sum float32 axis 0 | 1 thread | 1e6 | 0.63 | numpy |
| 156 | strings | length bytes | 10 threads | 1e7 | 0.63 | pyarrow |
| 157 | array | scatter int64 indices | 10 threads | 1e5 | 0.64 | numpy |
| 158 | array | max int64 | 1 thread | 1e6 | 0.64 | numpy |
| 159 | array | histogram sturges | 1 thread | 1e4 | 0.64 | numpy |
| 160 | strings | lower fold | 1 thread | 1e4 | 0.64 | polars |
| 161 | strings | string to int64 | 1 thread | 1e6 | 0.64 | pyarrow |
| 162 | array | min float64 | 10 threads | 1e5 | 0.64 | numpy |
| 163 | strings | string to int64 | 1 thread | 1e7 | 0.65 | pyarrow |
| 164 | sparse | matrix vector complex128 | 1 thread | 1e5 | 0.65 | scipy |
| 165 | strings | equal element-wise | 1 thread | 1e6 | 0.65 | pyarrow |
| 166 | strings | set_union strings | 1 thread | 1e6 | 0.65 | polars |
| 167 | linalg | matrix_power 5 | 1 thread | 64 | 0.65 | numpy |
| 168 | strings | string to int64 | 1 thread | 1e5 | 0.65 | pyarrow |
| 169 | special | logistic float32 | 10 threads | 1e3 | 0.65 | scipy |
| 170 | array | max float64 axis 0 | 1 thread | 1e7 | 0.66 | numpy |
| 171 | array | median float64 | 1 thread | 1e4 | 0.66 | numpy |
| 172 | linalg | solve upper | 10 threads | 1024 | 0.66 | scipy |
| 173 | strings | equal element-wise | 10 threads | 1e4 | 0.66 | pyarrow |
| 174 | linalg | cholesky F-order | 1 thread | 2048 | 0.66 | scipy |
| 175 | strings | set_union strings | 10 threads | 1e5 | 0.66 | polars |
| 176 | array | max float64 | 10 threads | 1e5 | 0.66 | numpy |
| 177 | sparse | select columns | 1 thread | 1e4 | 0.66 | scipy |
| 178 | linalg | solve upper | 1 thread | 1024 | 0.66 | scipy |
| 179 | fft | fft complex128 medium primes | 1 thread | 1398101 | 0.66 | scipy |
| 180 | strings | string to int64 | 10 threads | 1e3 | 0.66 | pyarrow |
| 181 | array | median float64 | 10 threads | 1e4 | 0.67 | numpy |
| 182 | strings | find long texts | 1 thread | 1e4 | 0.67 | polars |
| 183 | sparse | any axis 0 | 1 thread | 1e6 | 0.67 | scipy |
| 184 | array | histogram fd | 10 threads | 1e5 | 0.67 | numpy |
| 185 | strings | slice negative | 1 thread | 1e4 | 0.67 | polars |
| 186 | sparse | max | 10 threads | 1e4 | 0.67 | scipy |
| 187 | linalg | solve_banded tridiagonal positive_definite | 10 threads | 1e6 | 0.68 | scipy |
| 188 | array | max float64 axis 0 | 1 thread | 1e6 | 0.68 | numpy |
| 189 | linalg | solve upper | 10 threads | 2048 | 0.68 | scipy |
| 190 | strings | string to int64 | 1 thread | 1e3 | 0.68 | pyarrow |
| 191 | array | histogram fd | 1 thread | 1e4 | 0.68 | numpy |
| 192 | array | histogram fd | 10 threads | 1e4 | 0.68 | numpy |
| 193 | linalg | solve upper | 1 thread | 2048 | 0.68 | scipy |
| 194 | array | histogram scott | 1 thread | 1e4 | 0.69 | numpy |
| 195 | array | max int64 | 1 thread | 1e5 | 0.69 | numpy |
| 196 | linalg | solve_banded tridiagonal positive_definite | 10 threads | 1e5 | 0.69 | scipy |
| 197 | array | unique float64 few distinct | 1 thread | 1e4 | 0.69 | polars |
| 198 | strings | find no match long texts | 1 thread | 1e4 | 0.69 | polars |
| 199 | sparse | drop_zeros | 1 thread | 1e3 | 0.69 | scipy |
| 200 | linalg | solve lower | 1 thread | 1024 | 0.69 | scipy |
| 201 | strings | lower fold | 1 thread | 1e3 | 0.69 | polars |
| 202 | sparse | min | 10 threads | 1e4 | 0.69 | scipy |
| 203 | array | sort int64 | 10 threads | 1e5 | 0.69 | polars |
| 204 | array | histogram scott | 10 threads | 1e4 | 0.69 | numpy |
| 205 | array | histogram fd | 1 thread | 1e5 | 0.70 | numpy |
| 206 | random | sobol | 1 thread | 65536 | 0.70 | scipy |
| 207 | strings | set_difference strings | 1 thread | 1e5 | 0.70 | polars |
| 208 | linalg | solve_banded tridiagonal positive_definite | 1 thread | 1e5 | 0.70 | scipy |
| 209 | array | mean float64 axis 0 | 10 threads | 1e5 | 0.70 | numpy |
| 210 | sparse | select rows csc | 1 thread | 1e4 | 0.70 | scipy |
| 211 | linalg | solve lower | 1 thread | 2048 | 0.70 | scipy |
| 212 | strings | lower fold | 1 thread | 1e6 | 0.70 | polars |
| 213 | linalg | solve lower | 10 threads | 2048 | 0.70 | scipy |
| 214 | linalg | matrix_power 5 | 10 threads | 64 | 0.70 | numpy |
| 215 | random | sobol unscrambled | 1 thread | 1048576 | 0.70 | scipy |
| 216 | array | sum float64 axis 0 | 10 threads | 1e5 | 0.70 | numpy |
| 217 | array | maximum float64 out | 10 threads | 1e5 | 0.70 | numpy |
| 218 | strings | lower fold | 1 thread | 1e7 | 0.70 | polars |
| 219 | linalg | solve lower | 10 threads | 1024 | 0.70 | scipy |
| 220 | linalg | solve_banded tridiagonal positive_definite | 1 thread | 1e6 | 0.71 | scipy |
| 221 | array | isfinite float64 | 10 threads | 1e4 | 0.71 | numpy |
| 222 | linalg | cholesky F-order | 1 thread | 1024 | 0.71 | scipy |
| 223 | strings | lower fold | 1 thread | 1e5 | 0.71 | polars |
| 224 | array | lexical_argsort two keys | 10 threads | 10 | 0.71 | numpy |
| 225 | sparse | drop_zeros | 10 threads | 1e3 | 0.71 | scipy |
| 226 | linalg | cholesky F-order | 10 threads | 256 | 0.71 | scipy |
| 227 | array | median float64 | 1 thread | 1e5 | 0.71 | numpy |
| 228 | sparse | matrix vector complex128 | 1 thread | 1e3 | 0.71 | scipy |
| 229 | sparse | matrix vector complex128 | 10 threads | 1e3 | 0.71 | scipy |
| 230 | array | / complex128 | 1 thread | 1e6 | 0.72 | numexpr |
| 231 | array | isfinite float64 | 1 thread | 1e4 | 0.72 | numpy |
| 232 | strings | contains no match long texts | 1 thread | 1e6 | 0.72 | polars |
| 233 | array | nextafter float64 | 1 thread | 1e4 | 0.72 | numexpr |
| 234 | linalg | cholesky F-order | 1 thread | 256 | 0.72 | scipy |
| 235 | array | / complex128 | 1 thread | 1e5 | 0.72 | numexpr |
| 236 | sparse | drop_zeros | 1 thread | 1e4 | 0.72 | scipy |
| 237 | array | concat matrices axis 0 | 10 threads | 1e5 | 0.72 | numpy |
| 238 | array | rint float64 | 10 threads | 1e5 | 0.72 | numpy |
| 239 | linalg | solve upper | 1 thread | 256 | 0.72 | scipy |
| 240 | array | conj complex128 | 10 threads | 1e5 | 0.72 | numpy |
| 241 | fft | fft_shift 2-D | 1 thread | 2048 | 0.73 | scipy |
| 242 | linalg | solve upper | 10 threads | 256 | 0.73 | scipy |
| 243 | array | - float64 | 1 thread | 1e5 | 0.73 | numpy |
| 244 | array | minimum float64 | 10 threads | 1e5 | 0.73 | numpy |
| 245 | strings | equal element-wise | 1 thread | 1e7 | 0.73 | polars |
| 246 | fft | ifft_shift 2-D | 1 thread | 2048 | 0.73 | scipy |
| 247 | fft | ifft_shift 2-D | 1 thread | 2048 | 0.73 | numpy |
| 248 | array | trunc float64 | 1 thread | 1e5 | 0.73 | numpy |
| 249 | fft | fft_shift 2-D | 1 thread | 2048 | 0.73 | numpy |
| 250 | sparse | factorize cholesky | 10 threads | 30 | 0.73 | cholmod |
| 251 | array | histogram fd | 1 thread | 1e6 | 0.73 | numpy |
| 252 | array | maximum float64 | 1 thread | 1e5 | 0.73 | numpy |
| 253 | strings | find no match long texts | 10 threads | 1e4 | 0.74 | polars |
| 254 | array | histogram fd | 10 threads | 1e6 | 0.74 | numpy |
| 255 | strings | contains no match long texts | 1 thread | 1e5 | 0.74 | polars |
| 256 | array | rint float64 | 1 thread | 1e6 | 0.74 | numpy |
| 257 | sparse | to_dense | 10 threads | 300 | 0.74 | scipy |
| 258 | sparse | sum axis 0 | 1 thread | 1e5 | 0.74 | scipy |
| 259 | array | max float64 axis 0 | 1 thread | 1e5 | 0.74 | numpy |
| 260 | array | / complex128 | 1 thread | 1e7 | 0.74 | numexpr |
| 261 | strings | set_difference strings | 1 thread | 1e6 | 0.74 | polars |
| 262 | array | astype float64 to float32 | 1 thread | 1e5 | 0.74 | numpy |
| 263 | sparse | select columns | 10 threads | 1e4 | 0.74 | scipy |
| 264 | array | astype float64 to float32 | 10 threads | 1e5 | 0.74 | numpy |
| 265 | linalg | solve F-order | 1 thread | 1024 | 0.74 | numpy |
| 266 | sparse | drop_zeros | 1 thread | 1e6 | 0.75 | scipy |
| 267 | strings | length out | 1 thread | 1e5 | 0.75 | polars |
| 268 | strings | equal element-wise | 1 thread | 1e5 | 0.75 | polars |
| 269 | sparse | factorize cholesky | 1 thread | 30 | 0.75 | cholmod |
| 270 | array | where float64 | 10 threads | 1e7 | 0.75 | numexpr |
| 271 | sparse | drop_zeros | 1 thread | 1e5 | 0.75 | scipy |
| 272 | array | where float64 out | 10 threads | 1e7 | 0.75 | numexpr |
| 273 | fft | fft complex128 medium primes | 1 thread | 87381 | 0.75 | scipy |
| 274 | linalg | solve complex128 | 10 threads | 64 | 0.75 | numpy |
| 275 | array | + float64 | 1 thread | 1e5 | 0.75 | numpy |
| 276 | linalg | solve complex128 | 1 thread | 64 | 0.75 | numpy |
| 277 | array | - float64 | 10 threads | 1e5 | 0.75 | numpy |
| 278 | linalg | solve_banded tridiagonal positive_definite | 1 thread | 1e4 | 0.76 | scipy |
| 279 | sparse | solve positive_definite | 10 threads | 30 | 0.76 | cholmod |
| 280 | array | sum float32 axis 0 | 1 thread | 1e5 | 0.76 | numpy |
| 281 | linalg | solve_banded tridiagonal positive_definite | 10 threads | 1e4 | 0.76 | scipy |
| 282 | strings | lower fold | 10 threads | 1e3 | 0.76 | polars |
| 283 | strings | length | 1 thread | 1e6 | 0.76 | polars |
| 284 | fft | fft complex128 padded to 4m/3 | 1 thread | 131072 | 0.76 | numpy |
| 285 | array | histogram fd | 1 thread | 1e7 | 0.76 | numpy |
| 286 | array | isfinite float64 | 1 thread | 1e6 | 0.76 | numpy |
| 287 | strings | string to float64 | 1 thread | 1e3 | 0.76 | polars |
| 288 | sparse | select rows csc | 1 thread | 1e5 | 0.76 | scipy |
| 289 | sparse | to_dense | 1 thread | 3000 | 0.76 | scipy |
| 290 | array | / float64 | 1 thread | 1e5 | 0.76 | numpy |
| 291 | linalg | solve lower | 1 thread | 256 | 0.76 | scipy |
| 292 | special | logit float32 | 1 thread | 1e3 | 0.77 | scipy |
| 293 | special | log_add_exp | 1 thread | 1e3 | 0.77 | numpy |
| 294 | array | gather points 2-D | 10 threads | 1e3 | 0.77 | numpy |
| 295 | array | lexical_argsort two keys | 1 thread | 10 | 0.77 | numpy |
| 296 | special | logit float32 | 10 threads | 1e3 | 0.77 | scipy |
| 297 | linalg | solve lower | 10 threads | 256 | 0.77 | scipy |
| 298 | sparse | factorize cholesky 3-D | 1 thread | 10 | 0.77 | cholmod |
| 299 | linalg | cholesky F-order | 1 thread | 4096 | 0.77 | scipy |
| 300 | array | histogram fd | 10 threads | 1e7 | 0.77 | numpy |
| 301 | special | log_add_exp | 10 threads | 1e3 | 0.78 | numpy |
| 302 | linalg | solve complex128 | 10 threads | 1024 | 0.78 | numpy |
| 303 | strings | length | 1 thread | 1e5 | 0.78 | polars |
| 304 | sparse | matrix vector csc | 10 threads | 1e4 | 0.78 | scipy |
| 305 | array | max int64 | 1 thread | 1e7 | 0.78 | numpy |
| 306 | strings | string to float64 | 10 threads | 1e3 | 0.78 | polars |
| 307 | array | isinf float64 | 1 thread | 1e6 | 0.78 | numpy |
| 308 | array | gather points 2-D | 1 thread | 1e3 | 0.78 | numpy |
| 309 | strings | length out | 1 thread | 1e6 | 0.78 | polars |
| 310 | strings | set_intersection strings | 1 thread | 1e6 | 0.78 | polars |
| 311 | sparse | solve positive_definite | 1 thread | 30 | 0.78 | cholmod |
| 312 | strings | find long texts | 10 threads | 1e4 | 0.78 | polars |
| 313 | array | / float64 | 1 thread | 1e6 | 0.78 | numpy |
| 314 | sparse | select columns | 1 thread | 1e5 | 0.78 | scipy |
| 315 | array | stack eight vectors | 10 threads | 1e6 | 0.79 | numpy |
| 316 | strings | lexical_argsort string and int64 keys | 10 threads | 1e5 | 0.79 | polars |
| 317 | sparse | factorize ldlt | 10 threads | 100 | 0.79 | cholmod |
| 318 | strings | sort | 10 threads | 1e5 | 0.79 | polars |
| 319 | array | isfinite float64 | 1 thread | 1e5 | 0.79 | numpy |
| 320 | array | * complex64 | 1 thread | 1e7 | 0.79 | numpy |
| 321 | array | partition float64 near the start | 10 threads | 1e3 | 0.79 | numpy |
| 322 | fft | fft complex128 rows of 16 | 1 thread | 65536 | 0.79 | scipy |
| 323 | array | isinf float64 | 1 thread | 1e5 | 0.79 | numpy |
| 324 | sparse | matrix vector csc | 1 thread | 1e4 | 0.79 | scipy |
| 325 | sparse | factorize ldlt | 1 thread | 100 | 0.79 | cholmod |
| 326 | fft | rfft float64 rows of 64 | 1 thread | 131072 | 0.79 | numpy |
| 327 | strings | find long texts | 1 thread | 1e5 | 0.79 | polars |
| 328 | array | trunc float64 | 1 thread | 1e6 | 0.79 | numpy |
| 329 | special | gcd | 1 thread | 1e3 | 0.80 | numpy |
| 330 | array | isinf float64 | 10 threads | 1e5 | 0.80 | numpy |
| 331 | fft | rfft float64 rows of 64 | 1 thread | 16384 | 0.80 | numpy |
| 332 | fft | fft complex128 transposed | 1 thread | 64 | 0.80 | numpy |
| 333 | linalg | solve F-order | 1 thread | 256 | 0.80 | numpy |
| 334 | array | sin float32 | 10 threads | 1e4 | 0.80 | numpy |
| 335 | strings | string to float64 | 1 thread | 1e4 | 0.80 | polars |
| 336 | fft | fft complex128 rows of 16 | 1 thread | 524288 | 0.80 | scipy |
| 337 | array | + uint8 | 1 thread | 1e5 | 0.80 | numpy |
| 338 | array | isfinite float64 | 10 threads | 1e5 | 0.80 | numpy |
| 339 | strings | equal element-wise | 1 thread | 1e6 | 0.80 | polars |
| 340 | linalg | solve F-order | 10 threads | 256 | 0.80 | numpy |
| 341 | linalg | cholesky pivoting | 10 threads | 64 | 0.80 | scipy |
| 342 | array | sort float32 | 10 threads | 1e5 | 0.80 | polars |
| 343 | array | * complex64 | 1 thread | 1e6 | 0.80 | numpy |
| 344 | array | * complex64 | 1 thread | 1e5 | 0.80 | numpy |
| 345 | special | softplus float32 | 1 thread | 1e3 | 0.80 | scipy |
| 346 | sparse | sum axis 0 | 10 threads | 1e6 | 0.80 | scipy |
| 347 | special | softplus float32 | 10 threads | 1e3 | 0.81 | scipy |
| 348 | strings | find long texts | 1 thread | 1e6 | 0.81 | polars |
| 349 | sparse | sum axis 0 | 1 thread | 1e4 | 0.81 | scipy |
| 350 | sparse | sum axis 0 | 10 threads | 1e4 | 0.81 | scipy |
| 351 | sparse | iterative_solve bicgstab | 1 thread | 1e6 | 0.81 | scipy |
| 352 | array | lexical_argsort two keys | 10 threads | 1e5 | 0.81 | polars |
| 353 | array | exp float32 | 10 threads | 1e4 | 0.81 | numpy |
| 354 | special | elliptic_e incomplete | 1 thread | 1e3 | 0.81 | scipy |
| 355 | array | abs float32 | 1 thread | 1e5 | 0.81 | numpy |
| 356 | array | max float64 axis 1 | 10 threads | 1e5 | 0.81 | numpy |
| 357 | strings | set_difference strings | 10 threads | 1e5 | 0.81 | polars |
| 358 | array | sum int64 | 1 thread | 1e6 | 0.81 | numpy |
| 359 | strings | length out | 1 thread | 1e7 | 0.81 | polars |
| 360 | strings | length | 1 thread | 1e7 | 0.81 | polars |
| 361 | special | gcd | 10 threads | 1e3 | 0.82 | numpy |
| 362 | special | log_gamma float32 | 1 thread | 1e4 | 0.82 | scipy |
| 363 | special | log_gamma float32 | 1 thread | 1e3 | 0.82 | scipy |
| 364 | array | tile float64 | 10 threads | 1e5 | 0.82 | numpy |
| 365 | special | log_sub_exp | 1 thread | 1e5 | 0.82 | numpy |
| 366 | array | median float64 | 10 threads | 1e5 | 0.82 | numpy |
| 367 | strings | find | 1 thread | 1e5 | 0.82 | polars |
| 368 | fft | rfft float64 rows of 64 | 1 thread | 1024 | 0.82 | numpy |
| 369 | fft | dct type 2 axis 0 | 1 thread | 1024 | 0.83 | scipy |
| 370 | fft | fft complex128 medium primes | 1 thread | 87381 | 0.83 | numpy |
| 371 | special | log_gamma float32 | 10 threads | 1e3 | 0.83 | scipy |
| 372 | sparse | from_diagonals | 1 thread | 1e4 | 0.83 | scipy |
| 373 | array | gather points 2-D | 1 thread | 1e5 | 0.83 | numpy |
| 374 | array | astype float32 to float64 | 1 thread | 1e6 | 0.83 | numpy |
| 375 | special | softplus float32 | 1 thread | 1e4 | 0.83 | scipy |
| 376 | sparse | partial_svd | 1 thread | 200 | 0.83 | scipy |
| 377 | array | move_axis copy 3-D | 1 thread | 1e7 | 0.83 | numpy |
| 378 | strings | find | 1 thread | 1e6 | 0.83 | polars |
| 379 | array | isinf float64 | 1 thread | 1e4 | 0.83 | numpy |
| 380 | special | elliptic_e incomplete | 10 threads | 1e3 | 0.83 | scipy |
| 381 | sparse | from_diagonals | 10 threads | 1e4 | 0.84 | scipy |
| 382 | array | quantile float64 three | 1 thread | 1e4 | 0.84 | polars |
| 383 | array | astype float64 to int32 | 10 threads | 1e3 | 0.84 | numpy |
| 384 | strings | contains no match long texts | 1 thread | 1e4 | 0.84 | polars |
| 385 | array | maximum float64 | 10 threads | 1e5 | 0.84 | numpy |
| 386 | array | sort float64 few distinct | 10 threads | 1e6 | 0.84 | polars |
| 387 | array | isinf float64 | 10 threads | 1e4 | 0.84 | numpy |
| 388 | sparse | sparse times sparse | 1 thread | 1e5 | 0.84 | scipy |
| 389 | array | unique float64 few distinct | 10 threads | 1e4 | 0.84 | polars |
| 390 | fft | fft complex128 transposed | 1 thread | 64 | 0.84 | scipy |
| 391 | array | astype float64 to int32 | 1 thread | 1e3 | 0.84 | numpy |
| 392 | array | + int32 | 10 threads | 1e5 | 0.84 | numpy |
| 393 | fft | fft complex128 transposed | 1 thread | 8192 | 0.84 | numpy |
| 394 | linalg | eig_tridiagonal | 1 thread | 1e3 | 0.84 | scipy |
| 395 | array | * complex64 | 10 threads | 1e4 | 0.84 | numpy |
| 396 | strings | string to float64 | 1 thread | 1e5 | 0.84 | polars |
| 397 | array | einsum ij->j | 10 threads | 256 | 0.84 | numpy |
| 398 | array | + float32 | 1 thread | 1e5 | 0.85 | numpy |
| 399 | array | abs float32 | 10 threads | 1e5 | 0.85 | numpy |
| 400 | linalg | cholesky | 10 threads | 2048 | 0.85 | scipy |
| 401 | strings | equal element-wise | 10 threads | 1e5 | 0.85 | polars |
| 402 | strings | find | 1 thread | 1e7 | 0.85 | polars |
| 403 | array | triu_indices | 10 threads | 1e7 | 0.85 | numpy |
| 404 | array | * float32 | 10 threads | 1e5 | 0.85 | numpy |
| 405 | array | * complex64 | 1 thread | 1e4 | 0.85 | numpy |
| 406 | array | / float64 | 1 thread | 1e4 | 0.85 | numpy |
| 407 | array | / complex128 | 1 thread | 1e4 | 0.85 | numexpr |
| 408 | sparse | select rows csc | 10 threads | 1e4 | 0.85 | scipy |
| 409 | array | + float64 transposed | 1 thread | 1e6 | 0.85 | numpy |
| 410 | sparse | var axis 0 | 1 thread | 1e6 | 0.85 | scipy |
| 411 | strings | string to float64 | 1 thread | 1e7 | 0.85 | polars |
| 412 | linalg | solve lower | 1 thread | 4096 | 0.85 | scipy |
| 413 | array | sinh float64 | 10 threads | 1e4 | 0.85 | numpy |
| 414 | sparse | * dense row | 1 thread | 1e4 | 0.85 | scipy |
| 415 | sparse | iterative_solve gmres | 1 thread | 1e6 | 0.85 | scipy |
| 416 | sparse | iterative_solve bicgstab convection-diffusion | 1 thread | 300 | 0.85 | scipy |
| 417 | array | sum float32 | 10 threads | 1e5 | 0.86 | numpy |
| 418 | array | cos float32 | 10 threads | 1e4 | 0.86 | numpy |
| 419 | array | sum int64 | 1 thread | 1e5 | 0.86 | numpy |
| 420 | linalg | solve transpose | 1 thread | 1024 | 0.86 | numpy |
| 421 | linalg | solve lower | 10 threads | 4096 | 0.86 | scipy |
| 422 | array | sort float64 with nan | 1 thread | 1e3 | 0.86 | polars |
| 423 | array | sin complex64 | 1 thread | 1e7 | 0.86 | numpy |
| 424 | array | acosh complex128 | 1 thread | 1e3 | 0.86 | numpy |
| 425 | array | acos complex128 | 10 threads | 1e3 | 0.86 | numpy |
| 426 | sparse | iterative_solve bicgstab | 1 thread | 1e5 | 0.86 | scipy |
| 427 | array | + int32 | 1 thread | 1e5 | 0.86 | numpy |
| 428 | special | gcd | 10 threads | 1e4 | 0.86 | numpy |
| 429 | sparse | factorize qr tall | 1 thread | 10 | 0.86 | spqr |
| 430 | array | argsort float64 unstable | 10 threads | 1e3 | 0.86 | numpy |
| 431 | strings | length bytes | 1 thread | 1e6 | 0.86 | polars |
| 432 | strings | string to float64 | 1 thread | 1e6 | 0.86 | polars |
| 433 | sparse | select rows csc | 1 thread | 1e6 | 0.86 | scipy |
| 434 | array | triu_indices | 1 thread | 1e7 | 0.86 | numpy |
| 435 | strings | contains no match long texts | 10 threads | 1e4 | 0.86 | polars |
| 436 | sparse | select rows | 1 thread | 1e6 | 0.86 | scipy |
| 437 | sparse | vector matrix | 1 thread | 1e6 | 0.86 | scipy |
| 438 | linalg | matrix_power 5 | 1 thread | 256 | 0.86 | numpy |
| 439 | array | astype float64 to int64 | 10 threads | 1e3 | 0.86 | numpy |
| 440 | sparse | asformat csc | 1 thread | 1e5 | 0.87 | scipy |
| 441 | fft | fft complex128 rows of 16 | 10 threads | 1024 | 0.87 | scipy |
| 442 | array | sin complex64 | 1 thread | 1e6 | 0.87 | numpy |
| 443 | linalg | matrix_power 5 | 10 threads | 256 | 0.87 | numpy |
| 444 | fft | fft complex128 rows of 16 | 1 thread | 1024 | 0.87 | scipy |
| 445 | special | bessel_j 1 | 1 thread | 1e3 | 0.87 | scipy |
| 446 | linalg | cholesky | 1 thread | 256 | 0.87 | scipy |
| 447 | array | quantile float64 three | 10 threads | 1e4 | 0.87 | numpy |
| 448 | strings | isin vocabulary | 1 thread | 1e7 | 0.87 | polars |
| 449 | special | logistic float32 | 10 threads | 1e4 | 0.87 | scipy |
| 450 | array | log float32 | 10 threads | 1e4 | 0.87 | numpy |
| 451 | special | gcd | 1 thread | 1e4 | 0.87 | numpy |
| 452 | array | argsort float64 unstable | 1 thread | 1e3 | 0.87 | numpy |
| 453 | array | concat 100 pieces | 10 threads | 1e7 | 0.88 | numpy |
| 454 | sparse | factorize qr tall | 10 threads | 10 | 0.88 | spqr |
| 455 | array | tan float64 | 1 thread | 1e4 | 0.88 | numexpr |
| 456 | array | partition float64 near the end | 1 thread | 1e7 | 0.88 | numpy |
| 457 | linalg | solve transpose | 10 threads | 1024 | 0.88 | numpy |
| 458 | special | elliptic_pi | 10 threads | 10 | 0.88 | scipy |
| 459 | array | * float32 | 1 thread | 1e5 | 0.88 | numpy |
| 460 | strings | split on white space | 1 thread | 1e6 | 0.88 | pyarrow |
| 461 | array | quantile float64 three | 1 thread | 1e4 | 0.88 | numpy |
| 462 | array | acos complex128 | 1 thread | 1e3 | 0.88 | numpy |
| 463 | sparse | select columns | 1 thread | 1e6 | 0.88 | scipy |
| 464 | array | ceil float64 | 1 thread | 1e5 | 0.88 | numpy |
| 465 | array | nextafter float64 | 1 thread | 1e5 | 0.88 | numexpr |
| 466 | special | log_gamma | 1 thread | 1e3 | 0.88 | scipy |
| 467 | special | log_gamma | 10 threads | 1e3 | 0.88 | scipy |
| 468 | sparse | factorize lu | 1 thread | 10 | 0.88 | scipy |
| 469 | linalg | cholesky | 10 threads | 256 | 0.89 | scipy |
| 470 | array | acosh complex128 | 10 threads | 1e3 | 0.89 | numpy |
| 471 | array | + float64 | 1 thread | 1e4 | 0.89 | numpy |
| 472 | array | stack eight vectors | 1 thread | 1e6 | 0.89 | numpy |
| 473 | array | gather points 2-D | 1 thread | 1e6 | 0.89 | numpy |
| 474 | array | asinh complex128 | 1 thread | 1e3 | 0.89 | numpy |
| 475 | strings | split on white space | 1 thread | 1e5 | 0.89 | pyarrow |
| 476 | strings | hash two columns | 10 threads | 1e4 | 0.89 | polars |
| 477 | random | permutation | 1 thread | 1e6 | 0.89 | numpy_sfc64 |
| 478 | array | nextafter float64 | 1 thread | 1e4 | 0.89 | numpy |
| 479 | sparse | least_squares tall | 10 threads | 10 | 0.89 | spqr |
| 480 | linalg | cholesky float32 | 10 threads | 4096 | 0.89 | scipy |
| 481 | fft | fft complex128 2-D | 1 thread | 2048 | 0.89 | scipy |
| 482 | array | meshgrid two vectors | 10 threads | 1e5 | 0.89 | numpy |
| 483 | strings | split on white space | 1 thread | 1e7 | 0.89 | pyarrow |
| 484 | array | + float64 | 10 threads | 1e4 | 0.89 | numpy |
| 485 | special | si | 1 thread | 1e3 | 0.89 | scipy |
| 486 | linalg | cholesky | 1 thread | 1024 | 0.89 | scipy |
| 487 | linalg | cholesky | 10 threads | 4096 | 0.89 | scipy |
| 488 | special | log_sub_exp | 1 thread | 1e6 | 0.89 | numpy |
| 489 | array | roll float64 | 10 threads | 1e5 | 0.89 | numpy |
| 490 | sparse | least_squares tall | 1 thread | 10 | 0.89 | spqr |
| 491 | sparse | factorize lu | 10 threads | 10 | 0.89 | scipy |
| 492 | sparse | one_norm_estimate | 1 thread | 300 | 0.89 | scipy |
| 493 | array | concat matrices axis 1 | 10 threads | 1e5 | 0.89 | numpy |
| 494 | sparse | iterative_solve gmres | 1 thread | 1e5 | 0.89 | scipy |
| 495 | array | asinh complex128 | 10 threads | 1e3 | 0.89 | numpy |
| 496 | linalg | cholesky | 10 threads | 1024 | 0.89 | scipy |
| 497 | array | / complex128 | 1 thread | 1e4 | 0.89 | numpy |
| 498 | special | log_gamma | 1 thread | 1e4 | 0.90 | scipy |
| 499 | array | exp float32 | 1 thread | 1e7 | 0.90 | numexpr |
| 500 | special | log_sub_exp | 1 thread | 1e7 | 0.90 | numpy |
| 501 | special | erfc float32 | 1 thread | 1e6 | 0.90 | scipy |
| 502 | fft | dst type 1 | 1 thread | 65537 | 0.90 | scipy |
| 503 | special | bessel_j 1 | 10 threads | 1e3 | 0.90 | scipy |
| 504 | special | elliptic_e | 1 thread | 1e7 | 0.90 | scipy |
| 505 | special | elliptic_e | 1 thread | 1e6 | 0.90 | scipy |
| 506 | array | tan float64 | 10 threads | 1e3 | 0.90 | numpy |
| 507 | linalg | cholesky float32 | 10 threads | 1024 | 0.90 | scipy |
| 508 | linalg | cholesky F-order | 10 threads | 1024 | 0.90 | scipy |
| 509 | linalg | solve transpose | 10 threads | 256 | 0.90 | numpy |
| 510 | linalg | cholesky | 1 thread | 2048 | 0.90 | scipy |
| 511 | special | erfc float32 | 1 thread | 1e7 | 0.90 | scipy |
| 512 | array | * int32 | 1 thread | 1e5 | 0.90 | numpy |
| 513 | array | tan float64 | 1 thread | 1e3 | 0.90 | numpy |
| 514 | fft | fft complex128 3-D | 10 threads | 256 | 0.90 | scipy |
| 515 | array | astype float64 to float32 | 1 thread | 1e7 | 0.90 | numpy |
| 516 | special | erfc out | 1 thread | 1e7 | 0.90 | scipy |
| 517 | array | astype float64 to int64 | 1 thread | 1e3 | 0.90 | numpy |
| 518 | array | partition float64 near the end | 10 threads | 1e7 | 0.90 | numpy |
| 519 | special | erfc | 1 thread | 1e7 | 0.90 | scipy |
| 520 | linalg | cholesky float32 | 1 thread | 1024 | 0.90 | scipy |
| 521 | array | exp float32 | 1 thread | 1e6 | 0.90 | numexpr |
| 522 | linalg | cholesky_update | 1 thread | 2048 | 0.90 | scipy |
| 523 | array | hypot float64 | 1 thread | 1e6 | 0.90 | numexpr |
| 524 | special | logit float32 | 1 thread | 1e4 | 0.90 | scipy |
| 525 | array | searchsorted float64 | 10 threads | 1e3 | 0.91 | numpy |
| 526 | array | * complex64 | 10 threads | 1e5 | 0.91 | numpy |
| 527 | array | sum int64 | 1 thread | 1e7 | 0.91 | numpy |
| 528 | linalg | cholesky float32 | 10 threads | 256 | 0.91 | scipy |
| 529 | array | sort float64 | 1 thread | 1e3 | 0.91 | polars |
| 530 | array | asin complex128 | 10 threads | 1e3 | 0.91 | numpy |
| 531 | special | si | 10 threads | 1e3 | 0.91 | scipy |
| 532 | linalg | cholesky float32 | 1 thread | 256 | 0.91 | scipy |
| 533 | linalg | solve F-order | 10 threads | 1024 | 0.91 | numpy |
| 534 | special | erfc out | 1 thread | 1e6 | 0.91 | scipy |
| 535 | sparse | sparse times sparse | 1 thread | 1e6 | 0.91 | scipy |
| 536 | array | partition float64 near the end | 1 thread | 1e6 | 0.91 | numpy |
| 537 | special | erfc | 1 thread | 1e6 | 0.91 | scipy |
| 538 | array | hypot float64 | 1 thread | 1e7 | 0.91 | numexpr |
| 539 | array | sort int64 | 1 thread | 1e3 | 0.91 | polars |
| 540 | sparse | trace | 1 thread | 1e4 | 0.91 | scipy |
| 541 | special | zeta hurwitz | 1 thread | 10 | 0.91 | scipy |
| 542 | sparse | solve general | 1 thread | 10 | 0.91 | scipy |
| 543 | sparse | iterative_solve cg jacobi | 1 thread | 300 | 0.91 | scipy |
| 544 | sparse | matrix vector csc | 1 thread | 1e5 | 0.91 | scipy |
| 545 | sparse | solve general | 10 threads | 10 | 0.91 | scipy |
| 546 | array | partition float64 near the end | 10 threads | 1e6 | 0.91 | numpy |
| 547 | array | hypot float64 | 1 thread | 1e5 | 0.91 | numexpr |
| 548 | array | clip float64 | 1 thread | 1e7 | 0.91 | numpy |
| 549 | strings | slice | 1 thread | 1e5 | 0.91 | polars |
| 550 | array | sin float64 | 1 thread | 1e5 | 0.92 | numexpr |
| 551 | sparse | factorize lu 3-D | 10 threads | 5 | 0.92 | scipy |
| 552 | sparse | matrix vector csc | 1 thread | 1e6 | 0.92 | scipy |
| 553 | linalg | cholesky complex128 | 10 threads | 2048 | 0.92 | scipy |
| 554 | strings | isin vocabulary | 1 thread | 1e6 | 0.92 | polars |
| 555 | array | gather points 2-D | 1 thread | 1e4 | 0.92 | numpy |
| 556 | sparse | factorize lu 3-D | 1 thread | 5 | 0.92 | scipy |
| 557 | linalg | solve_banded tridiagonal | 10 threads | 1e6 | 0.92 | scipy |
| 558 | linalg | solve transpose | 1 thread | 256 | 0.92 | numpy |
| 559 | array | gather points 2-D | 10 threads | 1e4 | 0.92 | numpy |
| 560 | special | bessel_j 0 | 10 threads | 1e3 | 0.92 | scipy |
| 561 | linalg | cholesky complex128 | 10 threads | 1024 | 0.92 | scipy |
| 562 | linalg | solve complex128 | 10 threads | 256 | 0.92 | numpy |
| 563 | sparse | iterative_solve minres | 1 thread | 300 | 0.92 | scipy |
| 564 | linalg | solve_banded tridiagonal | 1 thread | 1e6 | 0.92 | scipy |
| 565 | linalg | cholesky complex128 | 1 thread | 1024 | 0.92 | scipy |
| 566 | strings | equal element-wise | 1 thread | 1e4 | 0.92 | polars |
| 567 | special | bessel_j 0 | 1 thread | 1e3 | 0.92 | scipy |
| 568 | sparse | iterative_solve cg | 1 thread | 300 | 0.93 | scipy |
| 569 | array | log1p float64 | 1 thread | 1e4 | 0.93 | numexpr |
| 570 | fft | idst type 1 | 1 thread | 65537 | 0.93 | scipy |
| 571 | linalg | cholesky float32 | 1 thread | 2048 | 0.93 | scipy |
| 572 | special | erf float32 | 10 threads | 1e3 | 0.93 | scipy |
| 573 | linalg | solve_riccati discrete | 1 thread | 32 | 0.93 | scipy |
| 574 | strings | lexical_argsort string and int64 keys | 10 threads | 10 | 0.93 | numpy |
| 575 | fft | dct type 2 axis 0 | 10 threads | 8192 | 0.93 | scipy |
| 576 | array | log1p float64 | 1 thread | 1e5 | 0.93 | numexpr |
| 577 | special | zeta hurwitz | 10 threads | 10 | 0.93 | scipy |
| 578 | linalg | pinv | 1 thread | 64 | 0.93 | numpy |
| 579 | array | isfinite float64 | 1 thread | 1e7 | 0.93 | numpy |
| 580 | strings | length bytes | 1 thread | 1e4 | 0.93 | pyarrow |
| 581 | array | searchsorted float64 | 1 thread | 1e3 | 0.93 | numpy |
| 582 | sparse | sparse times sparse | 1 thread | 1e4 | 0.93 | scipy |
| 583 | sparse | factorize qr | 10 threads | 10 | 0.93 | spqr |
| 584 | array | asin complex128 | 1 thread | 1e3 | 0.93 | numpy |
| 585 | array | exp float32 | 1 thread | 1e5 | 0.93 | numexpr |
| 586 | array | / float32 | 1 thread | 1e5 | 0.93 | numpy |
| 587 | special | erf float32 | 1 thread | 1e3 | 0.93 | scipy |
| 588 | linalg | solve complex128 | 1 thread | 256 | 0.93 | numpy |
| 589 | sparse | mean axis 0 | 1 thread | 1e6 | 0.93 | scipy |
| 590 | array | sin complex64 | 1 thread | 1e5 | 0.93 | numpy |
| 591 | array | mask select | 10 threads | 10 | 0.94 | numpy |
| 592 | array | matmul float64 | 10 threads | 256 | 0.94 | numpy |
| 593 | array | expm1 float64 | 1 thread | 1e4 | 0.94 | numexpr |
| 594 | array | astype int64 to int32 | 1 thread | 1e7 | 0.94 | numpy |
| 595 | array | cos float64 | 1 thread | 1e4 | 0.94 | numexpr |
| 596 | fft | rfft float64 2-D | 10 threads | 2048 | 0.94 | scipy |
| 597 | sparse | factorize qr | 1 thread | 10 | 0.94 | spqr |
| 598 | array | asin float64 | 1 thread | 1e5 | 0.94 | numexpr |
| 599 | array | log1p float64 | 1 thread | 1e7 | 0.94 | numexpr |
| 600 | array | log1p float64 | 1 thread | 1e6 | 0.94 | numexpr |
| 601 | array | gather points 2-D | 10 threads | 10 | 0.94 | numpy |
| 602 | fft | fft complex128 3-D | 1 thread | 256 | 0.94 | scipy |
| 603 | array | matmul float64 | 1 thread | 256 | 0.94 | numpy |
| 604 | sparse | factorize cholesky | 1 thread | 100 | 0.94 | cholmod |
| 605 | array | astype int64 to int32 | 10 threads | 1e4 | 0.94 | numpy |
| 606 | array | exp float32 | 10 threads | 1e7 | 0.94 | numexpr |
| 607 | array | + complex128 | 1 thread | 1e5 | 0.94 | numpy |
| 608 | linalg | matrix_power 5 | 10 threads | 1024 | 0.94 | numpy |
| 609 | strings | string to float64 | 1 thread | 1e4 | 0.94 | pyarrow |
| 610 | array | gather points 2-D | 1 thread | 10 | 0.94 | numpy |
| 611 | array | atan2 float64 | 1 thread | 1e5 | 0.94 | numexpr |
| 612 | array | atan float64 | 1 thread | 1e5 | 0.94 | numexpr |
| 613 | array | gather int64 indices | 1 thread | 1e5 | 0.94 | numpy |
| 614 | array | atan2 float64 | 1 thread | 1e5 | 0.94 | numpy |
| 615 | linalg | cholesky complex128 | 10 threads | 256 | 0.94 | scipy |
| 616 | array | matmul complex128 | 1 thread | 256 | 0.94 | numpy |
| 617 | sparse | vector matrix | 1 thread | 1e4 | 0.94 | scipy |
| 618 | special | gcd int32 with a scalar | 10 threads | 1e5 | 0.94 | numpy |
| 619 | fft | fft complex128 2-D odd | 10 threads | 1500 | 0.94 | scipy |
| 620 | linalg | cholesky complex128 | 1 thread | 256 | 0.94 | scipy |
| 621 | strings | slice | 1 thread | 1e7 | 0.95 | polars |
| 622 | linalg | cholesky complex128 | 1 thread | 2048 | 0.95 | scipy |
| 623 | strings | slice | 1 thread | 1e6 | 0.95 | polars |
| 624 | special | erf | 1 thread | 1e3 | 0.95 | scipy |
| 625 | linalg | pinv | 1 thread | 64 | 0.95 | scipy |
| 626 | array | astype int64 to int32 | 1 thread | 1e4 | 0.95 | numpy |
| 627 | strings | set_intersection strings | 1 thread | 1e4 | 0.95 | polars |
| 628 | array | nextafter float64 | 10 threads | 1e7 | 0.95 | numexpr |
| 629 | sparse | diagonal | 1 thread | 1e4 | 0.95 | scipy |
| 630 | sparse | asformat csc | 1 thread | 1e4 | 0.95 | scipy |
| 631 | array | conj complex128 | 1 thread | 1e4 | 0.95 | numpy |
| 632 | array | + uint8 | 10 threads | 1e6 | 0.95 | numpy |
| 633 | linalg | solve_banded tridiagonal | 1 thread | 1e5 | 0.95 | scipy |
| 634 | array | clip float64 | 1 thread | 1e6 | 0.95 | numpy |
| 635 | array | quantile float64 axis 1 | 1 thread | 1e6 | 0.95 | numpy |
| 636 | array | matmul complex128 | 10 threads | 256 | 0.95 | numpy |
| 637 | special | erfc float32 | 10 threads | 1e3 | 0.95 | scipy |
| 638 | fft | fft complex128 transposed | 1 thread | 8192 | 0.95 | scipy |
| 639 | special | log_sub_exp | 1 thread | 1e4 | 0.95 | numpy |
| 640 | special | erfc_inv | 1 thread | 1e6 | 0.95 | scipy |
| 641 | sparse | solve hermitian | 1 thread | 30 | 0.95 | scipy |
| 642 | linalg | qr F-order | 1 thread | 2048 | 0.95 | numpy |
| 643 | linalg | cholesky float32 | 1 thread | 4096 | 0.95 | scipy |
| 644 | special | erf | 10 threads | 1e3 | 0.95 | scipy |
| 645 | special | elliptic_k | 1 thread | 1e7 | 0.95 | scipy |
| 646 | array | sum float64 axis 0 | 1 thread | 1e6 | 0.95 | numpy |
| 647 | linalg | cond | 10 threads | 2048 | 0.95 | numpy |
| 648 | sparse | vector matrix | 1 thread | 1e5 | 0.95 | scipy |
| 649 | array | sin float64 | 1 thread | 1e4 | 0.95 | numexpr |
| 650 | linalg | eig_tridiagonal | 10 threads | 1e3 | 0.95 | scipy |
| 651 | array | matmul float32 | 1 thread | 256 | 0.95 | numpy |
| 652 | linalg | cholesky complex128 | 1 thread | 4096 | 0.95 | scipy |
| 653 | linalg | cholesky | 1 thread | 4096 | 0.95 | scipy |
| 654 | array | conj complex128 | 10 threads | 1e4 | 0.95 | numpy |
| 655 | array | log1p float64 | 10 threads | 1e7 | 0.95 | numexpr |
| 656 | random | permutation of columns independent | 1 thread | 1e6 | 0.95 | numpy_sfc64 |
| 657 | random | discrepancy centered | 10 threads | 100 | 0.95 | scipy |
| 658 | strings | length bytes | 10 threads | 1e4 | 0.95 | pyarrow |
| 659 | special | erfc out | 10 threads | 1e3 | 0.96 | scipy |
| 660 | array | astype float64 to complex128 | 10 threads | 1e5 | 0.96 | numpy |
| 661 | special | erfc_inv | 1 thread | 1e5 | 0.96 | scipy |
| 662 | array | quantile float64 | 1 thread | 1e4 | 0.96 | numpy |
| 663 | special | bessel_j 1 | 10 threads | 10 | 0.96 | scipy |
| 664 | special | erfc_inv | 1 thread | 1e7 | 0.96 | scipy |
| 665 | array | atan2 float64 | 1 thread | 1e7 | 0.96 | numpy |
| 666 | sparse | asformat csc | 10 threads | 1e4 | 0.96 | scipy |
| 667 | linalg | cholesky complex128 | 10 threads | 4096 | 0.96 | scipy |
| 668 | array | expm1 float64 | 1 thread | 1e5 | 0.96 | numexpr |
| 669 | sparse | solve positive_definite | 1 thread | 100 | 0.96 | cholmod |
| 670 | array | asin float64 | 1 thread | 1e6 | 0.96 | numexpr |
| 671 | array | sort float64 few distinct | 10 threads | 1e7 | 0.96 | polars |
| 672 | array | cos float64 | 1 thread | 1e7 | 0.96 | numexpr |
| 673 | sparse | vector matrix | 10 threads | 1e4 | 0.96 | scipy |
| 674 | special | erfc out | 1 thread | 1e3 | 0.96 | scipy |
| 675 | fft | fft complex128 2-D | 10 threads | 2048 | 0.96 | scipy |
| 676 | array | mean float64 axis 0 | 1 thread | 1e6 | 0.96 | numpy |
| 677 | array | asin float64 | 1 thread | 1e7 | 0.96 | numexpr |
| 678 | array | matmul float32 | 10 threads | 256 | 0.96 | numpy |
| 679 | linalg | solve upper | 1 thread | 4096 | 0.96 | scipy |
| 680 | special | erfc | 1 thread | 1e3 | 0.96 | scipy |
| 681 | linalg | sqrtm | 1 thread | 256 | 0.96 | scipy |
| 682 | special | log_beta | 10 threads | 10 | 0.96 | scipy |
| 683 | array | * complex128 | 1 thread | 1e7 | 0.96 | numpy |
| 684 | linalg | solve F-order | 1 thread | 2048 | 0.96 | numpy |
| 685 | array | quantile float64 | 10 threads | 1e4 | 0.96 | numpy |
| 686 | sparse | solve complex conjugate transpose | 10 threads | 10 | 0.96 | scipy |
| 687 | special | elliptic_k | 1 thread | 1e6 | 0.96 | scipy |
| 688 | fft | idst type 1 | 1 thread | 8388609 | 0.96 | scipy |
| 689 | array | matmul float64 tall-skinny | 10 threads | 1e6 | 0.96 | numpy |
| 690 | fft | dst type 1 | 1 thread | 8388609 | 0.96 | scipy |
| 691 | random | permutation | 1 thread | 1e6 | 0.96 | numpy_pcg64 |
| 692 | array | angle complex128 | 1 thread | 1e6 | 0.96 | numpy |
| 693 | sparse | solve hermitian | 10 threads | 30 | 0.96 | scipy |
| 694 | linalg | eig general | 1 thread | 256 | 0.96 | numpy |
| 695 | array | tan float64 | 1 thread | 1e4 | 0.96 | numpy |
| 696 | linalg | eig general | 1 thread | 256 | 0.96 | scipy |
| 697 | array | - float64 | 10 threads | 1e4 | 0.96 | numpy |
| 698 | special | log_beta | 10 threads | 1e3 | 0.97 | scipy |
| 699 | special | log_beta | 1 thread | 10 | 0.97 | scipy |
| 700 | special | erfc | 10 threads | 1e3 | 0.97 | scipy |
| 701 | linalg | hessenberg | 10 threads | 2048 | 0.97 | scipy |
| 702 | array | * complex128 | 1 thread | 1e3 | 0.97 | numpy |
| 703 | linalg | qr F-order | 1 thread | 64 | 0.97 | scipy |
| 704 | array | partition float64 near the end | 1 thread | 1e3 | 0.97 | numpy |
| 705 | array | // int64 | 10 threads | 1e7 | 0.97 | numexpr |
| 706 | array | acos float64 | 1 thread | 1e5 | 0.97 | numexpr |
| 707 | array | nextafter float64 | 1 thread | 1e7 | 0.97 | numexpr |
| 708 | special | x_log_y | 1 thread | 1e7 | 0.97 | scipy |
| 709 | array | < int32 | 1 thread | 1e5 | 0.97 | numpy |
| 710 | special | x_log_y | 1 thread | 1e6 | 0.97 | scipy |
| 711 | linalg | matrix_power 5 | 10 threads | 2048 | 0.97 | numpy |
| 712 | special | elliptic_e | 1 thread | 1e5 | 0.97 | scipy |
| 713 | linalg | eig general | 10 threads | 256 | 0.97 | scipy |
| 714 | array | concat matrices axis 1 | 1 thread | 1e5 | 0.97 | numpy |
| 715 | strings | string to float64 | 1 thread | 1e5 | 0.97 | pyarrow |
| 716 | special | bessel_j 0 | 1 thread | 10 | 0.97 | scipy |
| 717 | array | argmax float64 axis 1 | 10 threads | 1e3 | 0.97 | numpy |
| 718 | linalg | svd batch 64x64 | 1 thread | 100 | 0.97 | numpy |
| 719 | array | max int64 | 1 thread | 1e4 | 0.97 | numpy |
| 720 | array | einsum ij,jk->ik | 10 threads | 1024 | 0.97 | numpy |
| 721 | array | cosh float64 | 1 thread | 1e6 | 0.97 | numpy |
| 722 | linalg | cholesky float32 | 10 threads | 2048 | 0.97 | scipy |
| 723 | array | concat matrices axis 1 | 1 thread | 1e6 | 0.97 | numpy |
| 724 | special | x_log1p_y | 1 thread | 1e6 | 0.97 | scipy |
| 725 | special | erfc float32 | 1 thread | 1e3 | 0.97 | scipy |
| 726 | array | matmul float64 tall-skinny | 1 thread | 1e6 | 0.97 | numpy |
| 727 | array | atan float32 | 1 thread | 1e7 | 0.97 | numexpr |
| 728 | array | exp float64 strided | 1 thread | 1e5 | 0.97 | numexpr |
| 729 | array | < int32 | 10 threads | 1e5 | 0.97 | numpy |
| 730 | array | astype int64 to int32 | 1 thread | 1e6 | 0.97 | numpy |
| 731 | linalg | eig general | 10 threads | 256 | 0.97 | numpy |
| 732 | linalg | matrix_norm nuc | 1 thread | 2048 | 0.97 | scipy |
| 733 | special | x_log1p_y | 10 threads | 1e4 | 0.97 | scipy |
| 734 | special | x_log1p_y | 1 thread | 1e7 | 0.97 | scipy |
| 735 | array | asin float64 | 1 thread | 1e6 | 0.97 | numpy |
| 736 | linalg | cholesky F-order | 10 threads | 64 | 0.97 | scipy |
| 737 | array | matmul matrix vector | 1 thread | 1e6 | 0.97 | numpy |
| 738 | array | + complex64 | 10 threads | 1e5 | 0.97 | numpy |
| 739 | linalg | matrix_norm 2 | 10 threads | 2048 | 0.97 | numpy |
| 740 | array | sort float64 with nan | 10 threads | 1e4 | 0.97 | polars |
| 741 | linalg | matrix_power 5 | 1 thread | 1024 | 0.97 | numpy |
| 742 | linalg | solve upper | 10 threads | 4096 | 0.97 | scipy |
| 743 | array | angle complex128 | 1 thread | 1e7 | 0.97 | numpy |
| 744 | array | nextafter float64 | 1 thread | 1e6 | 0.97 | numexpr |
| 745 | linalg | qr pivoting | 1 thread | 64 | 0.97 | scipy |
| 746 | array | atan float32 | 1 thread | 1e6 | 0.97 | numpy |
| 747 | array | expm1 float64 | 1 thread | 1e7 | 0.97 | numexpr |
| 748 | linalg | lu | 10 threads | 64 | 0.97 | scipy |
| 749 | special | zeta hurwitz | 1 thread | 1e6 | 0.97 | scipy |
| 750 | linalg | cholesky F-order | 1 thread | 64 | 0.97 | scipy |
| 751 | array | quantile float64 median_unbiased | 1 thread | 1e4 | 0.97 | numpy |
| 752 | array | * complex128 | 1 thread | 1e6 | 0.97 | numpy |
| 753 | array | minimum float64 | 1 thread | 1e5 | 0.97 | numpy |
| 754 | array | exp float64 | 1 thread | 1e5 | 0.97 | numexpr |
| 755 | array | arange | 10 threads | 1e7 | 0.98 | numpy |
| 756 | array | atan2 float64 | 1 thread | 1e7 | 0.98 | numexpr |
| 757 | linalg | eig_tridiagonal values | 1 thread | 4000 | 0.98 | scipy |
| 758 | array | expm1 float64 | 1 thread | 1e6 | 0.98 | numexpr |
| 759 | strings | string to float64 | 1 thread | 1e6 | 0.98 | pyarrow |
| 760 | array | exp float64 strided | 1 thread | 1e6 | 0.98 | numexpr |
| 761 | array | cos float64 | 1 thread | 1e6 | 0.98 | numexpr |
| 762 | array | gather points 2-D | 10 threads | 1e5 | 0.98 | numpy |
| 763 | array | roll float64 | 1 thread | 1e6 | 0.98 | numpy |
| 764 | linalg | matrix_norm 2 | 10 threads | 2048 | 0.98 | scipy |
| 765 | array | * complex128 | 1 thread | 1e5 | 0.98 | numpy |
| 766 | strings | ends_with | 1 thread | 1e7 | 0.98 | pyarrow |
| 767 | special | bessel_j 1 | 1 thread | 10 | 0.98 | scipy |
| 768 | array | astype float32 to float64 | 1 thread | 1e7 | 0.98 | numpy |
| 769 | array | exp float64 strided | 1 thread | 1e5 | 0.98 | numpy |
| 770 | special | erfc_inv | 1 thread | 1e4 | 0.98 | scipy |
| 771 | linalg | sqrtm | 10 threads | 64 | 0.98 | scipy |
| 772 | array | astype int64 to int32 | 1 thread | 1e5 | 0.98 | numpy |
| 773 | special | elliptic_e incomplete | 1 thread | 10 | 0.98 | scipy |
| 774 | linalg | eig hermitian index_range | 1 thread | 256 | 0.98 | scipy |
| 775 | fft | fft complex128 2-D | 1 thread | 1024 | 0.98 | scipy |
| 776 | array | atan2 float64 | 1 thread | 1e6 | 0.98 | numpy |
| 777 | array | matmul complex64 | 10 threads | 256 | 0.98 | numpy |
| 778 | strings | string to float64 | 1 thread | 1e7 | 0.98 | pyarrow |
| 779 | array | asinh float64 | 1 thread | 1e3 | 0.98 | numpy |
| 780 | linalg | eig_tridiagonal values | 1 thread | 1e3 | 0.98 | scipy |
| 781 | array | cos float64 | 1 thread | 1e7 | 0.98 | numpy |
| 782 | array | einsum ij,jk,k->i | 1 thread | 1024 | 0.98 | numpy |
| 783 | sparse | factorize ldlt | 1 thread | 30 | 0.98 | scipy |
| 784 | special | elliptic_e incomplete | 10 threads | 10 | 0.98 | scipy |
| 785 | array | atan float64 | 10 threads | 1e7 | 0.98 | numexpr |
| 786 | array | sinh float64 | 1 thread | 1e7 | 0.98 | numexpr |
| 787 | array | asin float64 | 1 thread | 1e7 | 0.98 | numpy |
| 788 | array | matmul complex128 | 1 thread | 1024 | 0.98 | numpy |
| 789 | array | cosh float64 | 1 thread | 1e7 | 0.98 | numpy |
| 790 | array | cosh float64 | 1 thread | 1e5 | 0.98 | numexpr |
| 791 | array | cosh float64 | 1 thread | 1e6 | 0.98 | numexpr |
| 792 | array | atan float64 | 1 thread | 1e5 | 0.98 | numpy |
| 793 | fft | rfft float64 2-D | 1 thread | 2048 | 0.98 | scipy |
| 794 | array | cosh float64 | 1 thread | 1e7 | 0.98 | numexpr |
| 795 | array | hypot float64 | 10 threads | 1e7 | 0.98 | numexpr |
| 796 | array | atan float32 | 1 thread | 1e6 | 0.98 | numexpr |
| 797 | special | log_beta | 1 thread | 1e3 | 0.98 | scipy |
| 798 | special | x_log1p_y | 1 thread | 1e5 | 0.98 | scipy |
| 799 | array | sinh float64 | 1 thread | 1e5 | 0.98 | numexpr |
| 800 | special | lcm | 1 thread | 1e3 | 0.98 | numpy |
| 801 | array | acos float64 | 1 thread | 1e6 | 0.98 | numexpr |
| 802 | array | atan float64 | 1 thread | 1e7 | 0.98 | numpy |
| 803 | array | sum float64 strided | 1 thread | 1e6 | 0.98 | numpy |
| 804 | array | astype int64 to int32 | 10 threads | 1e5 | 0.98 | numpy |
| 805 | special | x_log_y | 1 thread | 1e5 | 0.98 | scipy |
| 806 | linalg | qr pivoting | 10 threads | 64 | 0.98 | scipy |
| 807 | linalg | sqrtm | 1 thread | 64 | 0.98 | scipy |
| 808 | special | zeta hurwitz | 1 thread | 1e7 | 0.98 | scipy |
| 809 | linalg | eig_tridiagonal | 1 thread | 100 | 0.98 | scipy |
| 810 | linalg | eig general | 10 threads | 1024 | 0.98 | numpy |
| 811 | array | matmul complex128 | 10 threads | 1024 | 0.98 | numpy |
| 812 | linalg | vector_norm inf | 10 threads | 1e3 | 0.98 | numpy |
| 813 | array | atan float32 | 1 thread | 1e5 | 0.98 | numexpr |
| 814 | array | expm1 float64 | 1 thread | 1e5 | 0.98 | numpy |
| 815 | linalg | matrix_power 5 | 10 threads | 4096 | 0.98 | numpy |
| 816 | array | exp float64 out | 1 thread | 1e5 | 0.98 | numexpr |
| 817 | array | arange | 1 thread | 1e5 | 0.98 | numpy |
| 818 | array | matmul float64 tall-skinny | 1 thread | 1e5 | 0.98 | numpy |
| 819 | array | atan float64 | 1 thread | 1e4 | 0.98 | numexpr |
| 820 | array | sin float64 | 1 thread | 1e7 | 0.98 | numexpr |
| 821 | linalg | svd complex128 | 1 thread | 64 | 0.98 | scipy |
| 822 | linalg | eig general | 1 thread | 1024 | 0.98 | numpy |
| 823 | array | sinh float64 | 1 thread | 1e7 | 0.98 | numpy |
| 824 | array | atan2 float64 | 10 threads | 1e7 | 0.99 | numexpr |
| 825 | array | atan float32 | 1 thread | 1e7 | 0.99 | numpy |
| 826 | array | cbrt float64 | 10 threads | 1e4 | 0.99 | numpy |
| 827 | array | atan float64 | 1 thread | 1e7 | 0.99 | numexpr |
| 828 | array | log1p float64 | 1 thread | 1e7 | 0.99 | numpy |
| 829 | array | asinh float64 | 10 threads | 1e3 | 0.99 | numpy |
| 830 | array | isinf float64 | 1 thread | 1e7 | 0.99 | numpy |
| 831 | array | arange | 10 threads | 1e6 | 0.99 | numpy |
| 832 | array | matmul float64 | 10 threads | 4096 | 0.99 | numpy |
| 833 | array | nextafter float64 | 10 threads | 1e4 | 0.99 | numpy |
| 834 | array | acos float64 | 1 thread | 1e7 | 0.99 | numexpr |
| 835 | array | astype float32 to float64 | 1 thread | 1e5 | 0.99 | numpy |
| 836 | sparse | matrix vector | 1 thread | 1e6 | 0.99 | scipy |
| 837 | array | max int64 | 10 threads | 1e4 | 0.99 | numpy |
| 838 | linalg | svd full | 1 thread | 64 | 0.99 | scipy |
| 839 | linalg | eig general values | 1 thread | 256 | 0.99 | numpy |
| 840 | array | full | 1 thread | 1e7 | 0.99 | numpy |
| 841 | linalg | eig general values | 10 threads | 256 | 0.99 | numpy |
| 842 | array | clip float64 | 1 thread | 1e5 | 0.99 | numpy |
| 843 | array | sin float64 | 1 thread | 1e5 | 0.99 | numpy |
| 844 | linalg | qr complex128 | 1 thread | 64 | 0.99 | scipy |
| 845 | array | sum float64 | 10 threads | 1e5 | 0.99 | numpy |
| 846 | array | rint float64 | 1 thread | 1e7 | 0.99 | numpy |
| 847 | array | nextafter float64 | 1 thread | 1e7 | 0.99 | numpy |
| 848 | array | matmul float32 | 1 thread | 4096 | 0.99 | numpy |
| 849 | strings | lexical_argsort string and int64 keys | 1 thread | 10 | 0.99 | numpy |
| 850 | array | mask select | 1 thread | 10 | 0.99 | numpy |
| 851 | array | asin float64 | 1 thread | 1e4 | 0.99 | numexpr |
| 852 | linalg | svd complex128 | 10 threads | 64 | 0.99 | scipy |
| 853 | array | log float64 | 10 threads | 1e7 | 0.99 | numexpr |
| 854 | array | sinh float64 | 1 thread | 1e6 | 0.99 | numpy |
| 855 | linalg | schur | 1 thread | 256 | 0.99 | scipy |
| 856 | array | acos float64 | 1 thread | 1e6 | 0.99 | numpy |
| 857 | array | sum float64 strided | 10 threads | 1e5 | 0.99 | numpy |
| 858 | array | cos float64 | 10 threads | 1e7 | 0.99 | numexpr |
| 859 | linalg | svd complex128 | 1 thread | 64 | 0.99 | numpy |
| 860 | linalg | solve F-order | 10 threads | 64 | 0.99 | numpy |
| 861 | array | exp float64 strided | 1 thread | 1e7 | 0.99 | numexpr |
| 862 | linalg | qr r | 10 threads | 64 | 0.99 | scipy |
| 863 | array | acos float64 | 1 thread | 1e7 | 0.99 | numpy |
| 864 | array | exp float64 | 1 thread | 1e7 | 0.99 | numexpr |
| 865 | array | sin float64 | 1 thread | 1e6 | 0.99 | numexpr |
| 866 | linalg | eig hermitian index_range | 10 threads | 1024 | 0.99 | scipy |
| 867 | array | clip float64 | 10 threads | 1e5 | 0.99 | numpy |
| 868 | array | sinh float64 | 1 thread | 1e6 | 0.99 | numexpr |
| 869 | array | atan float32 | 1 thread | 1e5 | 0.99 | numpy |
| 870 | array | log1p float64 | 1 thread | 1e6 | 0.99 | numpy |
| 871 | array | einsum ij,jk->ik | 10 threads | 256 | 0.99 | numpy |
| 872 | array | atan float64 | 1 thread | 1e6 | 0.99 | numexpr |
| 873 | fft | rfft float64 rows of 64 | 10 threads | 131072 | 0.99 | scipy |
| 874 | linalg | qr complex128 | 10 threads | 64 | 0.99 | scipy |
| 875 | linalg | eig general values | 1 thread | 256 | 0.99 | scipy |
| 876 | special | lcm | 10 threads | 1e3 | 0.99 | numpy |
| 877 | sparse | matrix_norm fro | 1 thread | 1e6 | 0.99 | scipy |
| 878 | sparse | max | 1 thread | 1e6 | 0.99 | scipy |
| 879 | array | cosh float64 | 1 thread | 1e4 | 0.99 | numpy |
| 880 | linalg | solve_banded tridiagonal | 1 thread | 1e4 | 0.99 | scipy |
| 881 | array | exp float64 strided | 10 threads | 1e7 | 0.99 | numexpr |
| 882 | array | cosh float64 | 1 thread | 1e4 | 0.99 | numexpr |
| 883 | array | einsum ij,jk->ik | 1 thread | 256 | 0.99 | numpy |
| 884 | array | astype float64 to complex128 | 1 thread | 1e6 | 0.99 | numpy |
| 885 | special | erfc_inv | 1 thread | 1e3 | 0.99 | scipy |
| 886 | array | conj complex128 | 1 thread | 1e5 | 0.99 | numpy |
| 887 | array | atan float32 | 10 threads | 1e7 | 0.99 | numexpr |
| 888 | special | x_log1p_y | 1 thread | 1e4 | 0.99 | scipy |
| 889 | array | sin float64 | 10 threads | 1e7 | 0.99 | numexpr |
| 890 | array | matmul complex64 | 10 threads | 4096 | 0.99 | numpy |
| 891 | array | atan float64 | 1 thread | 1e6 | 0.99 | numpy |
| 892 | linalg | qr r | 1 thread | 64 | 0.99 | scipy |
| 893 | array | any bool | 1 thread | 1e7 | 0.99 | numpy |
| 894 | special | erfc float32 | 1 thread | 1e4 | 0.99 | scipy |
| 895 | array | mean float32 | 10 threads | 1e5 | 0.99 | numpy |
| 896 | strings | string to float64 | 10 threads | 1e3 | 0.99 | pyarrow |
| 897 | fft | fft complex128 2-D odd | 1 thread | 1500 | 0.99 | scipy |
| 898 | linalg | least_squares svd | 1 thread | 64 | 0.99 | numpy |
| 899 | sparse | trace | 10 threads | 1e4 | 0.99 | scipy |
| 900 | array | matmul float32 matrix vector | 1 thread | 1e6 | 0.99 | numpy |
| 901 | sparse | factorize cholesky | 1 thread | 200 | 0.99 | cholmod |
| 902 | linalg | svd complex128 | 10 threads | 64 | 0.99 | numpy |
| 903 | array | concat two vectors | 1 thread | 1e6 | 0.99 | numpy |
| 904 | linalg | eig general | 1 thread | 64 | 0.99 | scipy |
| 905 | array | matmul matrix vector | 1 thread | 1e7 | 0.99 | numpy |
| 906 | array | einsum ij->j | 1 thread | 2048 | 0.99 | numpy |
