# L0 benchmark shortfalls

The cases of `bench/cases/` whose geometric-mean speed ratio (comparator time / pystat time
over the size sweep) is below 1.0, and those between 1.0 and 1.2 (no clear margin), for the
1-thread and 10-thread conditions. Each row is one case in one condition; the ratio is that of
its slowest comparison, and other comparators below 1.2 are listed after it. The baselines
are in `bench/baselines/`.

Measured with `tools/bench.py --rounds 3` (minimum of three rounds per size), Apple M4 Pro, release
build; the whole suite (both conditions) takes 29.5 minutes. Cases between 0.85 and 1.25 in array
and strings were measured a second time and their per-size minimum over both runs is used; the other
modules were run twice with ratios within 15%. Other sessions were active on the machine but load
stayed low; medians exceeded minima by more than 25% in 6 of 5880 measurements.

## Summary

| Module | Cases | Below 1.0 in a condition | 1.0 to 1.2 at worst |
|---|---:|---:|---:|
| array | 199 | 64 | 43 |
| fft | 28 | 5 | 3 |
| linalg | 40 | 3 | 10 |
| random | 14 | 4 | 4 |
| sparse | 38 | 10 | 4 |
| special | 59 | 41 | 3 |
| strings | 31 | 21 | 3 |

## Below 1.0 (247 rows), slowest first

| # | Module | Case | Condition | Ratio | Comparator |
|---:|---|---|---|---:|---|
| 1 | special | bessel_j 0 | 1 thread | 0.01 | scipy |
| 2 | special | bessel_j 0 | 10 threads | 0.01 | scipy |
| 3 | special | gamma_inc_inv | 1 thread | 0.02 | scipy |
| 4 | special | gamma_inc_inv | 10 threads | 0.02 | scipy |
| 5 | special | hyp2f1 | 1 thread | 0.02 | scipy |
| 6 | special | beta_inc_inv | 10 threads | 0.02 | scipy |
| 7 | special | beta_inc_inv | 1 thread | 0.02 | scipy |
| 8 | special | hyp2f1 | 10 threads | 0.02 | scipy |
| 9 | special | gamma_inc | 1 thread | 0.02 | scipy |
| 10 | array | einsum ij,jk->ik | 1 thread | 0.02 | numpy |
| 11 | special | gamma_inc | 10 threads | 0.03 | scipy |
| 12 | array | einsum ij,jk->ik | 10 threads | 0.03 | numpy |
| 13 | special | elliptic_k | 1 thread | 0.03 | scipy |
| 14 | special | erf complex128 | 1 thread | 0.03 | scipy |
| 15 | special | log_beta | 1 thread | 0.03 | scipy |
| 16 | special | elliptic_e | 1 thread | 0.03 | scipy |
| 17 | special | beta | 1 thread | 0.03 | scipy |
| 18 | special | erf complex128 | 10 threads | 0.03 | scipy |
| 19 | special | elliptic_k | 10 threads | 0.04 | scipy |
| 20 | special | log_beta | 10 threads | 0.04 | scipy |
| 21 | special | pochhammer | 1 thread | 0.04 | scipy |
| 22 | special | elliptic_e | 10 threads | 0.04 | scipy |
| 23 | special | beta | 10 threads | 0.04 | scipy |
| 24 | special | pochhammer | 10 threads | 0.04 | scipy |
| 25 | special | binomial | 1 thread | 0.04 | scipy |
| 26 | special | beta_inc | 1 thread | 0.05 | scipy |
| 27 | special | gamma | 1 thread | 0.05 | scipy |
| 28 | special | reciprocal_gamma | 1 thread | 0.05 | scipy |
| 29 | special | gamma complex128 | 1 thread | 0.05 | scipy |
| 30 | special | binomial | 10 threads | 0.05 | scipy |
| 31 | special | beta_inc | 10 threads | 0.05 | scipy |
| 32 | special | gamma | 10 threads | 0.05 | scipy |
| 33 | special | gamma complex128 | 10 threads | 0.06 | scipy |
| 34 | special | reciprocal_gamma | 10 threads | 0.06 | scipy |
| 35 | special | zeta | 1 thread | 0.06 | scipy |
| 36 | array | einsum bij,bjk->bik | 10 threads | 0.06 | numpy |
| 37 | special | gamma_inc upper | 1 thread | 0.07 | scipy |
| 38 | special | bessel_i | 1 thread | 0.07 | scipy |
| 39 | special | zeta | 10 threads | 0.07 | scipy |
| 40 | array | any bool | 1 thread | 0.07 | numpy |
| 41 | special | en | 1 thread | 0.07 | scipy |
| 42 | special | gamma_inc upper | 10 threads | 0.08 | scipy |
| 43 | special | bessel_i | 10 threads | 0.08 | scipy |
| 44 | special | en | 10 threads | 0.08 | scipy |
| 45 | sparse | matrix_norm fro | 10 threads | 0.08 | scipy |
| 46 | sparse | matrix_norm fro | 1 thread | 0.08 | scipy |
| 47 | special | hyp1f1 | 1 thread | 0.09 | scipy |
| 48 | special | hyp1f1 | 10 threads | 0.10 | scipy |
| 49 | sparse | max | 1 thread | 0.10 | scipy |
| 50 | strings | concat arrays | 1 thread | 0.11 | pyarrow (also polars 0.51) |
| 51 | array | einsum ij->j | 10 threads | 0.11 | numpy |
| 52 | array | einsum ij,ij->i | 10 threads | 0.13 | numpy |
| 53 | strings | length | 1 thread | 0.13 | pyarrow (also polars 0.19) |
| 54 | strings | length | 10 threads | 0.13 | pyarrow (also polars 0.20) |
| 55 | array | any bool | 10 threads | 0.14 | numpy |
| 56 | special | bessel_k | 1 thread | 0.14 | scipy |
| 57 | array | einsum bij,bjk->bik | 1 thread | 0.14 | numpy |
| 58 | array | einsum ij,ij->i | 1 thread | 0.14 | numpy |
| 59 | special | owens_t | 1 thread | 0.14 | scipy |
| 60 | strings | isin vocabulary | 1 thread | 0.15 | pyarrow (also polars 0.16) |
| 61 | strings | isin vocabulary | 10 threads | 0.15 | pyarrow (also polars 0.23) |
| 62 | strings | length bytes | 10 threads | 0.16 | pyarrow (also polars 0.77) |
| 63 | strings | length bytes | 1 thread | 0.16 | pyarrow (also polars 0.77) |
| 64 | special | bessel_k | 10 threads | 0.16 | scipy |
| 65 | special | owens_t | 10 threads | 0.17 | scipy |
| 66 | strings | strip | 10 threads | 0.17 | pyarrow (also polars 0.46) |
| 67 | strings | strip | 1 thread | 0.17 | pyarrow (also polars 0.33) |
| 68 | special | log_gamma | 1 thread | 0.18 | scipy |
| 69 | array | einsum ij->j | 1 thread | 0.18 | numpy |
| 70 | strings | concat arrays | 10 threads | 0.19 | pyarrow (also polars 0.90) |
| 71 | strings | slice | 10 threads | 0.20 | pyarrow (also polars 0.48) |
| 72 | strings | slice | 1 thread | 0.20 | pyarrow (also polars 0.32) |
| 73 | array | nonzero | 1 thread | 0.20 | numpy |
| 74 | array | nonzero | 10 threads | 0.20 | numpy |
| 75 | strings | upper | 10 threads | 0.22 | pyarrow (also polars 0.64) |
| 76 | strings | upper | 1 thread | 0.22 | pyarrow (also polars 0.65) |
| 77 | array | full | 1 thread | 0.22 | numpy |
| 78 | strings | unique first appearance | 10 threads | 0.23 | pyarrow (also polars 0.43) |
| 79 | strings | lower | 10 threads | 0.23 | pyarrow (also polars 0.58) |
| 80 | strings | unique first appearance | 1 thread | 0.23 | pyarrow (also polars 0.43) |
| 81 | strings | lower | 1 thread | 0.23 | pyarrow (also polars 0.59) |
| 82 | special | bessel_i scaled | 1 thread | 0.24 | scipy |
| 83 | special | zeta hurwitz | 1 thread | 0.25 | scipy |
| 84 | special | carlson_rj | 1 thread | 0.25 | scipy |
| 85 | strings | unique codes | 1 thread | 0.26 | polars (also pyarrow 0.27) |
| 86 | strings | unique codes | 10 threads | 0.26 | polars (also pyarrow 0.27) |
| 87 | special | jacobi_elliptic | 1 thread | 0.27 | scipy |
| 88 | special | bessel_i scaled | 10 threads | 0.27 | scipy |
| 89 | strings | pad | 1 thread | 0.28 | pyarrow (also polars 0.48) |
| 90 | strings | pad | 10 threads | 0.28 | pyarrow (also polars 0.65) |
| 91 | array | transpose copy 3-D | 1 thread | 0.28 | numpy |
| 92 | special | zeta hurwitz | 10 threads | 0.29 | scipy |
| 93 | special | carlson_rj | 10 threads | 0.29 | scipy |
| 94 | strings | float64 to string | 1 thread | 0.30 | polars (also pyarrow 0.86) |
| 95 | strings | float64 to string | 10 threads | 0.30 | polars (also pyarrow 0.86) |
| 96 | special | jacobi_elliptic | 10 threads | 0.31 | scipy |
| 97 | special | polygamma 1 | 1 thread | 0.31 | scipy |
| 98 | special | log_gamma | 10 threads | 0.32 | scipy |
| 99 | strings | sort | 1 thread | 0.32 | polars (also pyarrow 1.10) |
| 100 | array | isin int64 | 1 thread | 0.32 | numpy |
| 101 | array | isin int64 | 10 threads | 0.32 | numpy |
| 102 | array | copy strided | 1 thread | 0.32 | numpy |
| 103 | sparse | max | 10 threads | 0.33 | scipy |
| 104 | array | transpose copy 2-D | 1 thread | 0.35 | numpy |
| 105 | special | polygamma 1 | 10 threads | 0.36 | scipy |
| 106 | random | permutation | 1 thread | 0.37 | numpy_sfc64 (also numpy_pcg64 0.39) |
| 107 | array | astype float64 to int32 | 1 thread | 0.38 | numpy |
| 108 | array | sort int64 | 1 thread | 0.40 | polars (also numpy 0.67) |
| 109 | array | sqrt complex128 | 1 thread | 0.41 | numpy |
| 110 | array | sort int32 | 10 threads | 0.41 | numpy (also polars 1.05) |
| 111 | array | where float64 | 1 thread | 0.41 | numpy |
| 112 | array | where float64 | 10 threads | 0.41 | numpy |
| 113 | array | sort float64 | 1 thread | 0.41 | polars (also numpy 0.69) |
| 114 | array | sort float32 | 1 thread | 0.42 | polars (also numpy 0.43) |
| 115 | array | sort int32 | 1 thread | 0.43 | numpy (also polars 0.43) |
| 116 | sparse | factorize lu | 1 thread | 0.43 | scipy |
| 117 | sparse | factorize lu | 10 threads | 0.43 | scipy |
| 118 | strings | sort | 10 threads | 0.43 | polars (also pyarrow 1.09) |
| 119 | sparse | solve general | 10 threads | 0.43 | scipy |
| 120 | sparse | solve general | 1 thread | 0.44 | scipy |
| 121 | array | sort float32 | 10 threads | 0.44 | numpy (also polars 0.90) |
| 122 | array | full | 10 threads | 0.44 | numpy |
| 123 | sparse | sparse times sparse | 1 thread | 0.45 | scipy |
| 124 | array | all bool | 10 threads | 0.46 | numpy |
| 125 | array | astype float64 to int64 | 1 thread | 0.46 | numpy |
| 126 | strings | normalize NFKD | 1 thread | 0.47 | pyarrow (also polars 0.97) |
| 127 | strings | normalize NFKD | 10 threads | 0.47 | pyarrow (also polars 0.99) |
| 128 | sparse | + | 1 thread | 0.47 | scipy |
| 129 | strings | equal to scalar | 1 thread | 0.48 | polars |
| 130 | array | to_numpy | 1 thread | 0.48 | numpy |
| 131 | array | to_numpy | 10 threads | 0.49 | numpy |
| 132 | array | / complex128 | 1 thread | 0.51 | numpy |
| 133 | array | argsort float64 unstable | 1 thread | 0.51 | numpy |
| 134 | special | bessel_j | 1 thread | 0.52 | scipy |
| 135 | array | argsort float64 unstable | 10 threads | 0.52 | numpy |
| 136 | array | min float64 | 1 thread | 0.54 | numpy |
| 137 | fft | rfft float64 2-D | 10 threads | 0.54 | scipy |
| 138 | array | max float64 | 1 thread | 0.55 | numpy |
| 139 | array | unique int64 | 10 threads | 0.58 | numpy |
| 140 | array | cos float32 | 1 thread | 0.58 | numpy |
| 141 | array | unique int64 | 1 thread | 0.58 | numpy (also polars 1.10) |
| 142 | array | tanh float32 | 1 thread | 0.59 | numpy |
| 143 | special | bessel_j | 10 threads | 0.60 | scipy |
| 144 | random | permutation | 10 threads | 0.60 | numpy_sfc64 (also numpy_pcg64 0.63) |
| 145 | array | scalar atan2 | 10 threads | 0.60 | math |
| 146 | array | cummin float64 axis 0 | 1 thread | 0.61 | numpy |
| 147 | array | max float64 axis 1 | 1 thread | 0.61 | numpy |
| 148 | array | scalar atan2 | 1 thread | 0.61 | math |
| 149 | array | sin float32 | 1 thread | 0.62 | numpy |
| 150 | array | sqrt complex64 | 1 thread | 0.63 | numpy |
| 151 | array | transpose copy 3-D | 10 threads | 0.63 | numpy |
| 152 | array | unique int64 first appearance | 1 thread | 0.64 | polars |
| 153 | array | unique int64 first appearance | 10 threads | 0.64 | polars |
| 154 | strings | string to float64 | 10 threads | 0.65 | polars (also pyarrow 1.11) |
| 155 | sparse | select columns | 1 thread | 0.65 | scipy |
| 156 | array | bincount | 1 thread | 0.65 | numpy |
| 157 | array | bincount | 10 threads | 0.65 | numpy |
| 158 | strings | string to float64 | 1 thread | 0.65 | polars (also pyarrow 1.10) |
| 159 | random | halton | 1 thread | 0.65 | scipy |
| 160 | array | * complex64 | 1 thread | 0.66 | numpy |
| 161 | special | bessel_y | 1 thread | 0.66 | scipy |
| 162 | fft | fft complex128 3-D | 10 threads | 0.66 | scipy |
| 163 | array | sort int64 | 10 threads | 0.66 | numpy (also polars 1.10) |
| 164 | array | copy strided | 10 threads | 0.67 | numpy |
| 165 | array | scalar exp | 1 thread | 0.67 | math |
| 166 | array | transpose copy 2-D | 10 threads | 0.68 | numpy |
| 167 | array | all bool | 1 thread | 0.68 | numpy |
| 168 | array | scalar exp complex | 10 threads | 0.68 | cmath |
| 169 | array | scalar exp | 10 threads | 0.68 | math |
| 170 | special | erf scalar against math | 10 threads | 0.69 | math |
| 171 | array | sort float64 | 10 threads | 0.69 | numpy (also polars 0.87) |
| 172 | array | scalar exp complex | 1 thread | 0.69 | cmath |
| 173 | strings | replace | 10 threads | 0.69 | pyarrow |
| 174 | fft | fft complex128 2-D | 10 threads | 0.69 | scipy |
| 175 | fft | fft complex128 2-D odd | 10 threads | 0.69 | scipy |
| 176 | array | scalar sin | 1 thread | 0.70 | math |
| 177 | special | airy_ai | 1 thread | 0.70 | scipy |
| 178 | array | scalar sin | 10 threads | 0.70 | math |
| 179 | array | scalar sqrt | 10 threads | 0.70 | math |
| 180 | special | erf scalar against math | 1 thread | 0.70 | math |
| 181 | array | scalar sqrt | 1 thread | 0.70 | math |
| 182 | array | gather int64 indices | 1 thread | 0.73 | numpy |
| 183 | strings | replace | 1 thread | 0.73 | pyarrow |
| 184 | sparse | partial_svd | 1 thread | 0.73 | scipy |
| 185 | sparse | partial_svd | 10 threads | 0.73 | scipy |
| 186 | sparse | factor_solve cholesky | 1 thread | 0.74 | scipy |
| 187 | sparse | factor_solve cholesky | 10 threads | 0.74 | scipy |
| 188 | array | argsort float64 stable | 1 thread | 0.74 | numpy (also polars 0.83) |
| 189 | array | acosh complex64 | 1 thread | 0.75 | numpy |
| 190 | array | quantile float64 three | 10 threads | 0.75 | numpy |
| 191 | special | bessel_y | 10 threads | 0.76 | scipy |
| 192 | array | quantile float64 three | 1 thread | 0.76 | numpy |
| 193 | array | lexical_argsort two keys | 1 thread | 0.76 | numpy |
| 194 | array | argsort float64 stable | 10 threads | 0.76 | numpy (also polars 1.19) |
| 195 | array | cumsum float64 axis 0 | 1 thread | 0.76 | numpy |
| 196 | special | polygamma 0 | 1 thread | 0.77 | scipy |
| 197 | array | lexical_argsort two keys | 10 threads | 0.78 | numpy |
| 198 | strings | starts_with | 10 threads | 0.78 | pyarrow |
| 199 | random | integers int32 | 1 thread | 0.79 | numpy_sfc64 (also numpy_pcg64 0.91) |
| 200 | array | acos complex64 | 1 thread | 0.79 | numpy |
| 201 | array | sort float64 axis 0 | 1 thread | 0.79 | numpy |
| 202 | array | astype float64 to int32 | 10 threads | 0.79 | numpy |
| 203 | sparse | * element-wise | 1 thread | 0.80 | scipy |
| 204 | special | airy_ai | 10 threads | 0.80 | scipy |
| 205 | strings | starts_with | 1 thread | 0.80 | pyarrow |
| 206 | array | partition float64 | 10 threads | 0.81 | numpy |
| 207 | array | partition float64 | 1 thread | 0.82 | numpy |
| 208 | random | uniform float32 | 1 thread | 0.82 | numpy_sfc64 (also numpy_pcg64 0.94) |
| 209 | array | tanh float64 | 1 thread | 0.82 | numpy |
| 210 | special | erfc | 1 thread | 0.82 | scipy |
| 211 | array | scatter int64 indices | 10 threads | 0.83 | numpy |
| 212 | array | median float64 | 1 thread | 0.83 | numpy |
| 213 | array | astype float64 to int64 | 10 threads | 0.83 | numpy |
| 214 | array | scatter int64 indices | 1 thread | 0.84 | numpy |
| 215 | array | median float64 | 10 threads | 0.84 | numpy |
| 216 | strings | ends_with | 1 thread | 0.85 | pyarrow |
| 217 | special | logit | 1 thread | 0.85 | scipy |
| 218 | strings | ends_with | 10 threads | 0.86 | pyarrow |
| 219 | linalg | expm | 10 threads | 0.87 | scipy |
| 220 | linalg | expm | 1 thread | 0.87 | scipy |
| 221 | strings | split on blank | 1 thread | 0.88 | pyarrow |
| 222 | strings | split on blank | 10 threads | 0.89 | pyarrow |
| 223 | strings | argsort | 10 threads | 0.89 | polars (also pyarrow 0.93) |
| 224 | fft | dct type 2 axis 0 | 10 threads | 0.89 | scipy |
| 225 | strings | equal to scalar | 10 threads | 0.90 | polars |
| 226 | special | erfc_inv | 1 thread | 0.90 | scipy |
| 227 | array | sort float64 rows | 1 thread | 0.92 | numpy |
| 228 | array | astype int64 to int32 | 1 thread | 0.92 | numpy |
| 229 | linalg | eig_tridiagonal | 1 thread | 0.92 | scipy |
| 230 | array | astype float64 to float32 | 1 thread | 0.92 | numpy |
| 231 | linalg | eig_tridiagonal | 10 threads | 0.92 | scipy |
| 232 | array | tanh complex128 | 1 thread | 0.93 | numpy |
| 233 | strings | argsort | 1 thread | 0.93 | pyarrow |
| 234 | array | matmul int64 | 10 threads | 0.94 | numpy |
| 235 | array | // int64 | 1 thread | 0.94 | numpy |
| 236 | array | unique float64 | 10 threads | 0.94 | numpy |
| 237 | array | // int32 | 1 thread | 0.95 | numpy |
| 238 | special | x_log1p_y | 1 thread | 0.95 | scipy |
| 239 | array | unique float64 | 1 thread | 0.95 | numpy |
| 240 | special | x_log_y | 1 thread | 0.96 | scipy |
| 241 | special | erf | 1 thread | 0.96 | scipy |
| 242 | array | * complex128 | 1 thread | 0.97 | numpy |
| 243 | array | minimum float64 | 1 thread | 0.97 | numpy |
| 244 | special | erf float32 | 1 thread | 0.98 | scipy |
| 245 | array | asarray foreign buffer | 1 thread | 0.99 | numpy |
| 246 | linalg | eig hermitian batch 4x4 | 1 thread | 1.00 | numpy |
| 247 | array | concat two vectors | 1 thread | 1.00 | numpy |

## Between 1.0 and 1.2 (101 rows)

| # | Module | Case | Condition | Ratio | Comparator |
|---:|---|---|---|---:|---|
| 1 | array | asarray foreign buffer | 10 threads | 1.01 | numpy |
| 2 | strings | unique sorted | 10 threads | 1.01 | polars |
| 3 | array | argpartition float64 | 1 thread | 1.01 | numpy |
| 4 | special | logistic | 1 thread | 1.01 | scipy |
| 5 | strings | unique sorted | 1 thread | 1.02 | polars |
| 6 | array | max float64 axis 0 | 1 thread | 1.02 | numpy |
| 7 | array | argpartition float64 | 10 threads | 1.02 | numpy |
| 8 | sparse | matrix 16 columns | 1 thread | 1.02 | scipy |
| 9 | array | % int32 | 1 thread | 1.03 | numpy |
| 10 | linalg | eig general | 10 threads | 1.03 | numpy (also scipy 1.05) |
| 11 | linalg | eig general | 1 thread | 1.03 | numpy (also scipy 1.06) |
| 12 | array | clip float64 | 1 thread | 1.03 | numpy |
| 13 | sparse | factor_solve lu | 10 threads | 1.03 | scipy |
| 14 | sparse | factor_solve lu | 1 thread | 1.04 | scipy |
| 15 | random | uniform float64 | 1 thread | 1.04 | numpy_sfc64 |
| 16 | array | concat matrices axis 1 | 1 thread | 1.04 | numpy |
| 17 | fft | fft complex128 axis 0 | 10 threads | 1.04 | scipy |
| 18 | linalg | svd batch 4x4 | 1 thread | 1.05 | numpy |
| 19 | linalg | svd | 1 thread | 1.05 | scipy (also numpy 1.07) |
| 20 | array | unique int64 counts | 1 thread | 1.06 | numpy |
| 21 | array | maximum float64 | 1 thread | 1.06 | numpy |
| 22 | linalg | svd | 10 threads | 1.06 | scipy (also numpy 1.07) |
| 23 | special | si | 1 thread | 1.06 | scipy |
| 24 | special | log_add_exp | 1 thread | 1.06 | numpy |
| 25 | fft | fft complex128 rows | 10 threads | 1.07 | scipy |
| 26 | array | unique int64 counts | 10 threads | 1.07 | numpy |
| 27 | random | integers int32 | 10 threads | 1.07 | numpy_sfc64 |
| 28 | sparse | factorize ldlt | 10 threads | 1.07 | scipy |
| 29 | strings | find | 10 threads | 1.07 | pyarrow |
| 30 | array | atan2 float64 | 1 thread | 1.08 | numpy |
| 31 | array | ** float64 | 1 thread | 1.09 | numpy |
| 32 | array | max float64 | 10 threads | 1.09 | numpy |
| 33 | array | argmax float64 axis 1 | 1 thread | 1.09 | numpy |
| 34 | random | latin_hypercube | 1 thread | 1.09 | scipy |
| 35 | sparse | factorize ldlt | 1 thread | 1.10 | scipy |
| 36 | linalg | eig hermitian | 1 thread | 1.10 | numpy |
| 37 | random | integers int64 | 1 thread | 1.10 | numpy_sfc64 |
| 38 | array | min float64 | 10 threads | 1.10 | numpy |
| 39 | array | * complex64 | 10 threads | 1.10 | numpy |
| 40 | array | cos complex128 | 1 thread | 1.10 | numpy |
| 41 | strings | find | 1 thread | 1.10 | pyarrow |
| 42 | array | array from list | 10 threads | 1.11 | numpy |
| 43 | linalg | eig hermitian | 10 threads | 1.11 | numpy |
| 44 | array | array from list | 1 thread | 1.12 | numpy |
| 45 | fft | dct type 2 axis 0 | 1 thread | 1.12 | scipy |
| 46 | array | astype float64 to complex128 | 1 thread | 1.12 | numpy |
| 47 | array | sin complex128 | 1 thread | 1.12 | numpy |
| 48 | array | slice view | 10 threads | 1.13 | numpy |
| 49 | linalg | qr | 1 thread | 1.13 | scipy |
| 50 | linalg | sqrtm | 1 thread | 1.13 | scipy |
| 51 | array | slice view | 1 thread | 1.13 | numpy |
| 52 | linalg | sqrtm | 10 threads | 1.13 | scipy |
| 53 | array | eye | 10 threads | 1.13 | numpy |
| 54 | linalg | svd values | 10 threads | 1.13 | numpy (also scipy 1.16) |
| 55 | array | eye | 1 thread | 1.14 | numpy |
| 56 | array | sinh float64 | 1 thread | 1.14 | numpy |
| 57 | array | astype float32 to float64 | 1 thread | 1.14 | numpy |
| 58 | linalg | qr | 10 threads | 1.14 | scipy |
| 59 | array | + int64 | 1 thread | 1.14 | numpy |
| 60 | array | element write | 10 threads | 1.14 | numpy |
| 61 | linalg | svd values | 1 thread | 1.14 | numpy (also scipy 1.16) |
| 62 | array | cumsum float64 | 10 threads | 1.14 | numpy |
| 63 | fft | fft complex128 rows | 1 thread | 1.15 | scipy (also numpy 1.17) |
| 64 | array | asinh float64 | 1 thread | 1.15 | numpy |
| 65 | array | atanh float64 | 1 thread | 1.15 | numpy |
| 66 | array | log2 float64 | 1 thread | 1.15 | numpy |
| 67 | array | sqrt complex128 | 10 threads | 1.15 | numpy |
| 68 | array | log float64 | 1 thread | 1.15 | numpy |
| 69 | array | atan float32 | 1 thread | 1.15 | numpy |
| 70 | array | acosh float64 | 1 thread | 1.16 | numpy |
| 71 | linalg | eig hermitian values | 1 thread | 1.16 | numpy |
| 72 | array | atan float64 | 1 thread | 1.16 | numpy |
| 73 | array | log1p float64 | 1 thread | 1.16 | numpy |
| 74 | strings | array from list | 10 threads | 1.16 | pyarrow |
| 75 | strings | array from list | 1 thread | 1.16 | pyarrow |
| 76 | sparse | asformat csc | 1 thread | 1.16 | scipy |
| 77 | array | arange | 1 thread | 1.16 | numpy |
| 78 | array | cbrt float64 | 1 thread | 1.16 | numpy |
| 79 | array | asin float64 | 1 thread | 1.16 | numpy |
| 80 | array | expm1 float64 | 1 thread | 1.16 | numpy |
| 81 | array | log float32 | 1 thread | 1.16 | numpy |
| 82 | array | acos float64 | 1 thread | 1.17 | numpy |
| 83 | array | exp float64 | 1 thread | 1.17 | numpy |
| 84 | array | sum float64 axis 0 | 1 thread | 1.17 | numpy |
| 85 | array | element write | 1 thread | 1.17 | numpy |
| 86 | array | matmul complex128 | 10 threads | 1.17 | numpy |
| 87 | array | sin float64 | 1 thread | 1.18 | numpy |
| 88 | linalg | eig hermitian values | 10 threads | 1.18 | numpy |
| 89 | fft | ifft complex128 | 10 threads | 1.18 | scipy |
| 90 | linalg | cholesky batch 4x4 | 1 thread | 1.18 | numpy |
| 91 | array | matmul complex128 | 1 thread | 1.18 | numpy |
| 92 | array | matmul float64 | 10 threads | 1.18 | numpy |
| 93 | linalg | schur | 10 threads | 1.19 | scipy |
| 94 | array | += float64 | 1 thread | 1.19 | numpy |
| 95 | random | choice without replacement 1 percent | 10 threads | 1.19 | numpy_sfc64 |
| 96 | array | sqrt float64 | 1 thread | 1.19 | numpy |
| 97 | array | cumsum float64 | 1 thread | 1.19 | numpy |
| 98 | array | cos float64 | 1 thread | 1.19 | numpy |
| 99 | linalg | schur | 1 thread | 1.19 | scipy |
| 100 | array | astype int64 to int32 | 10 threads | 1.20 | numpy |
| 101 | array | cummin float64 axis 0 | 10 threads | 1.20 | numpy |
