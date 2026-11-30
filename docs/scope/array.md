# `pyst` top level scope

The top-level namespace holds the `ndarray` type, the dtypes, array creation, indexing and views,
broadcasting, shape and axis manipulation, element-wise mathematics, reductions, cumulative
operations and differences, sorting and searching, set operations, `einsum`, hashing, binning and
the basic descriptive statistics `mean`, `var`, `std`, `median` and `quantile`, plus process-wide
settings (threads, printing). Its boundaries: functions on `string` arrays are `pyst.strings`;
factorizations, solvers, norms and matrix-specific operations (`trace`, `kron`, `cross`) are
`pyst.linalg`; special and integer functions and the element-wise numerically stable helpers
(`gamma`, `erf`, `logistic`, `log_add_exp`, `gcd`) are `pyst.special`; random numbers are
`pyst.random`; files are `pyst.io`; interpolation, including 1-D linear, is `pyst.interp`; sampled
derivatives and integrals (`gradient`, `trapezoid`) are `pyst.calculus`; convolution is
`pyst.signal`; statistics beyond the five basic ones (correlation, ranks, moments, mode) are
`pyst.stats`. Operators (`+ - * / // % ** @`, comparisons, `& | ^ ~ << >>`, unary `-`, indexing, and
the Python built-ins `abs()` and `round()`, which dispatch to `__abs__` and `__round__`) are syntax
and have no function counterpart.

Options used across the table: reductions take `axis=None | int | tuple` and `keepdims=False`;
functions marked "nan option" take `nan="propagate" | "omit" | "raise"`
([conventions](../conventions.md) section 7), which replaces separate nan-ignoring functions.

## Functions

| Name | Decision | Reason | Cost | Depends on | Frames |
|---|---|---|---|---|---|
| `ndarray` | include | The n-dimensional array type: strided buffer, dtype, shape, views; methods limited to `shape`, `dtype`, `ndim`, `size`, `T`, `astype`, `copy`, `reshape`, `item`, `to_numpy`; the operator special methods, including `__abs__` and `__round__`; buffer protocol and DLPack export; indexing with integers, slices, `None`, `...`, integer and boolean arrays | L | foundation (buffers, dtypes, thread pool) | no |
| dtype objects `bool`, `uint8`, `int32`, `int64`, `float32`, `float64`, `complex64`, `complex128`, `string` | include | The fixed dtype set ([conventions](../conventions.md) section 2); every `dtype=` argument takes these or their names | S | — | no |
| dtype attributes `kind`, `bits`, `eps`, `tiny`, `min`, `max` | include | Machine limits and classification (`kind` is `"bool"`, `"unsigned"`, `"signed"`, `"float"`, `"complex"`, `"string"`) are needed for tolerances and dtype dispatch in every numerical module; as read-only properties of the dtype object they need no separate info function | S | dtype objects | no |
| `finfo(dtype)`, `iinfo(dtype)`, `isdtype(dtype, kind)` | exclude | Covered by the dtype attributes above | — | — | no |
| `result_dtype(values)` | include | Applies the promotion rules (including weak Python scalars) so that callers and upper layers can allocate outputs without computing a dummy operation | S | dtype objects | no |
| `can_cast(from, to)` | exclude | Casting never raises, so there is no question of whether a cast is allowed; lossiness is reported by `CastWarning` | — | — | no |
| `pi`, `e`, `inf`, `nan` | include | Constants used in nearly every numerical expression; Python floats, not arrays | S | — | no |
| `array(obj, *, dtype=None)` | include | The explicit conversion from nested lists, tuples and scalars ([conventions](../conventions.md) section 6) | M | casting | no |
| `asarray(obj, *, dtype=None)` | include | Zero-copy wrapping of buffer-protocol and DLPack objects; the only path for other libraries' arrays | M | buffer protocol, DLPack | no |
| `frombuffer`, `from_dlpack`, `fromiter`, `fromfunction` | exclude | `asarray` covers buffers and DLPack; iterators and callables are converted with `array` after building the values in Python | — | — | no |
| `zeros(shape, *, dtype=None)` | include | The basic allocation; zero-filled pages come from the operating system lazily, so it costs no more than uninitialized memory | S | — | no |
| `ones(shape, dtype=float64)` | exclude | A special case of `full(shape, 1)` with no difference in implementation; one feature, one name | — | — | — |
| `full(shape, value, *, dtype=None)` | include | Constant arrays of any value, including strings; dtype inferred from the value when not given | S | — | no |
| `empty(shape, dtype)` | exclude | Uninitialized contents break the reproducibility promise if read, and `zeros` costs about the same because zero pages are lazy | — | — | no |
| `zeros_like`, `ones_like`, `full_like`, `empty_like` | exclude | One rule for all creation functions: pass `x.shape` and `dtype=x.dtype`; a `_like` family would double every creation name | — | — | no |
| `arange(start, stop, *, step=1, dtype=None)` | include | Integer ranges for indices and grids; length is `ceil((stop - start) / step)`, stated so float steps are predictable | S | — | no |
| `linspace(start, stop, count, *, endpoint=True, dtype=None)` | include | Evenly spaced grids for evaluation, plotting and quadrature, with exact endpoints | S | — | no |
| `logspace`, `geomspace` | exclude | `10.0 ** linspace(a, b, n)` and `exp(linspace(log(a), log(b), n))` are one expression each | — | — | no |
| `eye(n, *, m=None, k=0, dtype=None)` | include | Identity and shifted-identity matrices for linear algebra and regularization | S | — | no |
| `identity(n)` | exclude | `eye(n)` covers it | — | — | no |
| `meshgrid(arrays, *, indexing="ij")` | include | Coordinate grids for evaluating functions on tensor-product grids (plotting, gridded interpolation, image transforms); returns broadcast views | S | `broadcast_to` | no |
| `indices(shape)`, `ix_(*xs)` | exclude | `meshgrid` of `arange`s and indexing with `None` cover them | — | — | no |
| `diag(x, *, k=0)` | include | Builds a square matrix with `v` on diagonal `k`; scaling and covariance construction | S | — | no |
| `diagonal(x, *, k=0, axis=(-2, -1))` | include | Writable view of a diagonal of a (batched) matrix; also replaces fill-diagonal helpers (`diagonal(a)[...] = v`); a separate name from `diag` because extracting and building are different features | S | views | no |
| `tril(x, *, k=0)`, `triu(x, *, k=0)` | include | Triangular parts of (batched) matrices, used with factorizations and for symmetric storage | S | — | no |
| `tri(n, m, k)` | exclude | `tril(ones((n, m)), k)` | — | — | no |
| `triu_indices(n, *, k=0, m=None)` | include | Row and column indices of the upper triangle; condensed pairwise-distance vectors, vectorized covariance parameters | S | — | no |
| `tril_indices`, `diag_indices` | exclude | The lower triangle is `triu_indices` with rows and columns swapped; diagonals are reached through `diagonal` | — | — | no |
| `broadcast_to(x, shape)` | include | Read-only broadcast view; used whenever an explicit full shape is needed | S | views | no |
| `broadcast_shapes(shapes)` | include | The broadcasting rule on shapes alone, for validating arguments and allocating outputs in upper layers | S | — | no |
| `broadcast_arrays(*xs)` | exclude | `broadcast_to(x, broadcast_shapes(...))` per array | — | — | no |
| `transpose(x, *, axis)` | include | Arbitrary axis permutation as a view; `axis` (every axis once) is required because the default reversal is `x.T` | S | views | no |
| `move_axis(x, *, axis, destination)` | include | Moves one or more axes to new positions while keeping the others in order; the common case of a permutation, hard to write correctly with `transpose` for batched code | S | `transpose` | no |
| `swapaxes`, `rollaxis`, `permute_dims` | exclude | Special cases of `transpose` and `move_axis` | — | — | no |
| `squeeze`, `expand_dims`, `atleast_1d`, `atleast_2d`, `atleast_3d`, `ravel`, `flatten` | exclude | `x.reshape(...)` and indexing with `None` express each explicitly; the `atleast_*` and argument-free `squeeze` forms guess shapes, which the conventions forbid | — | — | no |
| `concat(arrays, *, axis=0)` | include | Joins arrays along an existing axis; the one joining primitive for arrays (strings included) | S | — | no |
| `stack(arrays, *, axis=0)` | include | Joins equal-shaped arrays along a new axis; cannot be written with `concat` without reshaping every input | S | `concat` | no |
| `hstack`, `vstack`, `dstack`, `column_stack`, `block`, `append`, `insert` | exclude | `concat` and `stack` with an explicit axis cover them; nested block matrices are a `concat` of `concat`s | — | — | no |
| `split(x, *, sections=None, indices=None, axis=0)` | include | Splits into views at given indices or into equal sections; inverse of `concat`, and the way to take apart offset-delimited segments | S | views | no |
| `unstack`, `array_split`, `hsplit`, `vsplit`, `delete` | exclude | `split` and boolean or integer indexing cover them | — | — | no |
| `flip(x, *, axis=-1)` | include | Reversal as a negative-stride view; descending orders, time reversal, image flips | S | views | no |
| `rot90`, `fliplr`, `flipud` | exclude | `flip` with an axis, combined with `transpose` | — | — | no |
| `roll(x, shift, *, axis=-1)` | include | Circular shifts for periodic data (FFT frequency centering, lags on circular grids) | S | — | no |
| `tile(x, repetitions)` | include | Repeats a whole array block-wise; building periodic and replicated designs | S | — | no |
| `repeat(x, repeats, *, axis=-1)` | include | Repeats each element by a scalar or per-element count; expanding grouped or weighted data to rows and the inverse of run-length counts | S | — | no |
| `pad(x, width, *, mode="constant", value=None)` | include | Boundary extension for filters, convolutions and image operations; modes `constant`, `edge`, `reflect`, `symmetric`, `wrap` | M | — | no |
| `where(condition, a, b, *, out=None)` | include | Element-wise selection with broadcasting; the vectorized `if`, also replacing nan-to-number helpers | S | broadcasting | yes |
| `select(conditions, choices, default)`, `choose`, `piecewise`, `nan_to_num` | exclude | Nested `where` covers them | — | — | no |
| `clip(x, *, low=None, high=None, out=None)` | include | Bounds values to an interval; one pass instead of `maximum(minimum(...))`, needed for probabilities and robust statistics | S | — | yes |
| `nonzero(x)` | include | Tuple of index arrays of true or nonzero entries, usable directly as an index | S | — | no |
| `argwhere`, `flatnonzero` | exclude | `stack(nonzero(x), axis=1)` and `nonzero(x)[0]` | — | — | no |
| `take_along_axis(x, indices, *, axis)` | include | Gathers along one axis with an index array of matching shape; the partner of `argsort`, `argpartition`, `argmin` with `keepdims` in batched code, which plain indexing cannot express | S | — | no |
| `take`, `put`, `put_along_axis`, `place`, `compress`, `extract` | exclude | Indexing and indexed assignment (`x[i]`, `x[:, i]`, `x[mask] = v`) cover them | — | — | no |
| `unravel_index(indices, shape)`, `ravel_index(indices, shape)` | include | Convert between flat and multi-dimensional indices: locating `argmax` of a flattened array, encoding several integer keys as one for counting and contingency tables | S | — | no |
| `shares_memory(a, b)` | include | Tells whether two arrays overlap in memory; needed to make in-place operations safe and to test view semantics | S | — | no |
| `copy(x)`, `reshape(x, shape)`, `astype(x, dtype)` functions | exclude | These are methods; a function form would be a second name | — | — | no |
| `ascontiguousarray`, `asfortranarray`, `tolist` | exclude | `x.copy()` returns a contiguous array; lists come from `x.to_numpy().tolist()` or iteration | — | — | no |
| `exp(x, *, out=None)`, `expm1(x, *, out=None)` | include | Exponential and its accurate form near zero (compound rates, log-likelihoods) | S | element-wise kernel | yes |
| `exp2` | exclude | `2.0 ** x` with the same accuracy | — | — | no |
| `log(x, *, out=None)`, `log1p(x, *, out=None)`, `log2(x, *, out=None)`, `log10(x, *, out=None)` | include | Natural logarithm, its accurate form near one, and base 2 (bits, entropy) and 10 (scales) logarithms | S | element-wise kernel | yes |
| `logaddexp(a, b)` | exclude | The element-wise stable helper is `pyst.special.log_add_exp`; one feature, one name | — | — | no |
| `log_sum_exp(x, *, axis=None, weights=None, keepdims=False, nan="propagate", out=None)` | include | The stable reduction of log-probabilities; normalizing constants in mixtures, softmax, Bayesian computation; nan option | S | `max`, `exp`, `sum` | yes |
| `softmax(x, *, axis=-1)` | include | Normalizes exponentials along an axis to sum to one without overflow; class probabilities of multinomial models and classifiers, mixture responsibilities, attention-style weights | S | `log_sum_exp` | yes |
| `log_softmax(x, *, axis=-1)` | include | `x - log_sum_exp(x, axis, keepdims=True)` computed in one pass; multinomial log-likelihoods and cross-entropy, where `log(softmax(x))` loses accuracy for small probabilities | S | `log_sum_exp` | yes |
| `sqrt(x, *, out=None)`, `cbrt(x, *, out=None)` | include | Correctly rounded square root; real cube root of negative numbers, which `**` cannot give | S | element-wise kernel | yes |
| `square`, `reciprocal`, `power`, `float_power` | exclude | `x * x`, `1 / x` and `**` | — | — | no |
| `hypot(a, b, *, out=None)` | include | `sqrt(a² + b²)` without overflow or underflow; distances, Givens rotations, complex modulus | S | element-wise kernel | yes |
| `sin`, `cos`, `tan` | include | Trigonometric functions | S | element-wise kernel | yes |
| `asin`, `acos`, `atan` | include | Inverse trigonometric functions | S | element-wise kernel | yes |
| `atan2(a, b, *, out=None)` | include | Quadrant-correct angle; polar coordinates and phase | S | element-wise kernel | yes |
| `sinh`, `cosh`, `tanh` | include | Hyperbolic functions | S | element-wise kernel | yes |
| `asinh`, `acosh`, `atanh` | include | Inverse hyperbolic functions (Fisher z-transform, variance-stabilizing transforms) | S | element-wise kernel | yes |
| `sinpi`, `cospi` | exclude | Accurate `sin(πx)` serves special-function reflection formulas only; it stays an internal kernel of `pyst.special` | — | — | no |
| `degrees`, `radians`, `deg2rad`, `rad2deg` | exclude | Multiplication by `180 / pi` or `pi / 180` | — | — | no |
| `round(x, ndigits)` as `pyst.round` | exclude | Python's built-in `round(x, ndigits)` works through `__round__` on arrays (half to even at `ndigits` decimals, result of the input's dtype); a function would be a second name | — | — | no |
| `floor(x, *, out=None)`, `ceil(x, *, out=None)`, `trunc(x, *, out=None)`, `rint(x, *, out=None)` | include | Rounding toward −∞, +∞ and zero, and to the nearest integer with ties to even; binning and integer conversion with an explicit direction | S | element-wise kernel | yes |
| `fix`, `around` | exclude | `trunc` and the built-in `round` | — | — | no |
| `abs(x)` as `pyst.abs` | exclude | Python's built-in `abs(x)` already works through `__abs__` on arrays and scalars; a function would be a second name | — | — | no |
| `sign(x, *, out=None)` | include | −1, 0, 1 (and `x / abs(x)` for complex); sign tests and robust estimators | S | element-wise kernel | yes |
| `copysign(a, b, *, out=None)` | include | Magnitude of `a` with the sign of `b`, including signed zero; also tests the sign bit | S | element-wise kernel | yes |
| `signbit`, `fabs`, `absolute` | exclude | `copysign(1.0, x) < 0` and `abs()` | — | — | no |
| `nextafter(a, b, *, out=None)` | include | Next representable value; tolerance tests, accuracy contracts in units in the last place | S | element-wise kernel | yes |
| `spacing`, `frexp`, `ldexp`, `modf` | exclude | `nextafter(x, inf) - x`, `log2`, `**` and `trunc`; floating-point decomposition is a kernel-internal need | — | — | no |
| `fmod(a, b)` | exclude | Remainder with the dividend's sign is rarely wanted; `%` follows the divisor and is the operator | — | — | no |
| `isnan(x, *, out=None)`, `isinf(x, *, out=None)`, `isfinite(x, *, out=None)` | include | Value-class tests; arrays use `nan` as a value, so these are the basic data-cleaning predicates | S | element-wise kernel | yes |
| `isposinf`, `isneginf`, `isreal`, `iscomplex` | exclude | `x == inf`, `x == -inf`, `imag(x) == 0` | — | — | no |
| `maximum(a, b, *, nan="propagate", out=None)`, `minimum(a, b, *, nan="propagate", out=None)` | include | Element-wise larger and smaller of two arrays with broadcasting; `nan="omit"` returns the non-nan operand, replacing separate nan-ignoring variants | S | element-wise kernel | yes |
| `real(x, *, out=None)`, `imag(x, *, out=None)` | include | Real and imaginary parts; views for complex input | S | views | yes |
| `conj(x, *, out=None)` | include | Complex conjugate; Hermitian products and spectra | S | element-wise kernel | yes |
| `angle(x, *, out=None)` | include | Argument of a complex number; phase of Fourier coefficients | S | `atan2` | yes |
| `bit_count(x, *, out=None)` | include | Number of set bits in integers; Hamming distances between binary codes, bit-set cardinalities in hashing | S | element-wise kernel | yes |
| `bitwise_and`, `bitwise_or`, `bitwise_xor`, `invert`, `left_shift`, `right_shift`, `logical_and`, `logical_or`, `logical_not`, `logical_xor` | exclude | Operators `& \| ^ ~ << >>` on integer and bool arrays | — | — | no |
| `add`, `subtract`, `multiply`, `divide`, `floor_divide`, `remainder`, `negative`, `equal`, `less`, `matmul` and similar | exclude | Operators | — | — | no |
| `gcd`, `lcm`, `sinc`, `heaviside`, `expit`, `logit`, `i0` | exclude | Integer and special functions are `pyst.special` (`expit` is `pyst.special.logistic`, `i0` is `pyst.special.bessel_i(0, x)`); `sinc` is `pyst.signal` | — | — | no |
| `isclose(a, b, *, rtol=1e-09, atol=0.0, equal_nan=False, out=None)` | include | Element-wise tolerance comparison for floating-point results | S | element-wise kernel | yes |
| `allclose(a, b, *, rtol=1e-09, atol=0.0, equal_nan=False)` | include | Whole-array tolerance comparison that first requires equal shapes; `all(isclose(...))` would broadcast and hide shape errors, and `rtol=0, atol=0` gives exact equality | S | `isclose` | no |
| `array_equal`, `array_equiv` | exclude | `allclose(a, b, rtol=0, atol=0)` | — | — | no |
| `sum(x, *, axis=None, keepdims=False, nan="propagate", out=None)` | include | The basic reduction; blocked pairwise accumulation for accuracy and reproducibility | M | reduction engine | yes |
| `prod(x, *, axis=None, keepdims=False, nan="propagate", out=None)` | include | Product reduction (likelihood products, volumes, shape sizes) | S | reduction engine | yes |
| `min(x, *, axis=None, keepdims=False, nan="propagate", out=None)`, `max(x, *, axis=None, keepdims=False, nan="propagate", out=None)` | include | Extremes along axes; complex ordered by real then imaginary part; strings by byte order; nan option | S | reduction engine | yes |
| `argmin(x, *, axis=None, keepdims=False, nan="propagate", out=None)`, `argmax(x, *, axis=None, keepdims=False, nan="propagate", out=None)` | include | Positions of extremes, smallest index on ties (also under parallel search) | S | reduction engine | yes |
| `ptp` | exclude | `max(x) - min(x)` | — | — | no |
| `any(x, *, axis=None, keepdims=False, out=None)`, `all(x, *, axis=None, keepdims=False, out=None)` | include | Boolean reductions with early exit | S | reduction engine | yes |
| `count_nonzero(x, axis=None)` | exclude | `sum(x != 0, axis)` (bool sums are `int64`); for bool input simply `sum(x)` | — | — | no |
| `mean(x, *, axis=None, weights=None, keepdims=False, nan="propagate", out=None)` | include | Arithmetic mean with optional weights; one function covers weighted averages | S | `sum` | yes |
| `average` | exclude | `mean(x, weights=w)` | — | — | no |
| `var(x, *, axis=None, ddof=0, weights=None, keepdims=False, nan="propagate", out=None)` | include | Variance by a numerically stable algorithm (two-pass or Welford-type merging of blocks); real for complex input; frequency weights | M | `sum` | yes |
| `std(x, *, axis=None, ddof=0, weights=None, keepdims=False, nan="propagate", out=None)` | include | Square root of `var` with the same options; used constantly for standardization, so a separate name is justified by use rather than by computation | S | `var` | yes |
| `median(x, *, axis=None, weights=None, keepdims=False, nan="propagate", out=None)` | include | Robust centre; selection, not sorting; with `weights=` the weighted median | S | `partition` | yes |
| `quantile(x, q, *, axis=None, method="linear", weights=None, keepdims=False, nan="propagate", out=None)` | include | Sample quantiles at scalar or array `q`, with the nine standard sample-quantile definitions as `method=`; `weights=` gives weighted quantiles | M | `partition` | yes |
| `percentile`, `nanmean`, `nanvar`, `nanstd`, `nanmedian`, `nanquantile`, `nansum`, `nanprod`, `nanmin`, `nanmax`, `nanargmin`, `nanargmax`, `nancumsum` | exclude | `quantile` with `q / 100`; the `nan=` option on the base function | — | — | no |
| `cov`, `corrcoef`, `mode`, moments, ranks | exclude | Statistics beyond the basic five are `pyst.stats` | — | — | no |
| `cumsum(x, *, axis=-1, nan="propagate", out=None)`, `cumprod(x, *, axis=-1, nan="propagate", out=None)` | include | Running sums and products: empirical distribution functions, prefix sums for offsets and windows, survival products; `nan="omit"` treats nan as the identity | M | parallel scan | yes |
| `cummax(x, *, axis=-1, nan="propagate", out=None)`, `cummin(x, *, axis=-1, nan="propagate", out=None)` | include | Running extremes: step-down and step-up multiple-comparison adjustments, drawdowns, isotonic and monotone envelopes | S | parallel scan | yes |
| `diff(x, *, n=1, axis=-1, prepend=None, append=None)` | include | Finite differences of order `n`; increments of time series, run boundaries in sorted data, inverse of `cumsum` | S | — | yes |
| `ediff1d`, `gradient`, `trapezoid`, `cumulative_trapezoid` | exclude | `diff` with `prepend`/`append`; sampled derivatives and integrals are `pyst.calculus` | — | — | no |
| `einsum(subscripts, operands)` | include | One notation for contractions, batched products, traces and outer products; the contraction order is always optimized (an exhaustive search for few operands, greedy for many), so it replaces a family of product functions | L | `@` kernel, contraction-path search | no |
| `dot`, `vdot`, `vecdot`, `inner`, `outer`, `tensordot`, `matvec`, `vecmat` | exclude | `@` for matrix products, broadcasting for outer products, `einsum` for the rest | — | — | no |
| `trace`, `kron`, `cross`, `vander` | exclude | `trace`, `kron` and `cross` are `pyst.linalg`; `vander` is `pyst.poly` | — | — | no |
| `sort(x, *, axis=-1, descending=False)` | include | Sorting along an axis; nan placed last, complex and string orders per the conventions; `descending` replaces a separate function. There is no `stable=` option: equal values are indistinguishable, so stability is unobservable when sorting values | M | radix and merge sorts | no |
| `argsort(x, *, axis=-1, descending=False, stable=True)` | include | Sorting permutation; stable by default because frames and rank statistics depend on it | M | `sort` | no |
| `lexical_argsort(keys, *, axis=-1, descending=False, stable=True)` | include | Sorting permutation of several equal-shaped keys (a list or tuple, first key primary); a data argument holds one kind of value (conventions section 7), so the keys are not a variant of `argsort`'s `x` | M | `argsort` | no |
| `lexsort` | exclude | `lexical_argsort(keys)` | — | — | no |
| `partition(x, k, *, axis=-1)`, `argpartition(x, k, *, axis=-1)` | include | Selection in linear time: the `k` smallest values or their positions; medians, trimmed statistics, top-k neighbours | M | introselect | no |
| `searchsorted(x, values, *, side="left")` | include | Binary search for insertion points; binning into given edges, empirical distribution functions, inverse lookups | S | — | no |
| `digitize(x, edges, right=False)` | exclude | `searchsorted(edges, x, side=...)` | — | — | no |
| `unique(x, *, axis=None, order="sorted", return_indices=False, return_inverse=False, return_counts=False)` | include | Distinct values or rows with first-occurrence positions, inverse codes and counts; `order="first"` keeps first-appearance order, which gives factorization (categorical codes) without a second function | M | `argsort`, hash table | no |
| `factorize`, `unique_values`, `unique_counts`, `unique_inverse`, `unique_all` | exclude | Options of `unique` | — | — | no |
| `isin(x, values)` | include | Membership test against a set of values; filtering by category lists | S | hash table | yes |
| `set_union(a, b)`, `set_intersection(a, b, *, return_indices=False)`, `set_difference(a, b)` | include | Sorted set operations on 1-D arrays; aligning identifiers between data sets (the indices of the intersection locate matching rows) | S | `unique` | no |
| `setxor1d`, `in1d` | exclude | `set_difference(set_union(a, b), set_intersection(a, b))`; `isin` | — | — | no |
| `hash_values(arrays, *, seed=0)` | include | Element-wise or row-wise (several equal-length arrays combined) 64-bit hash as `int64`; fixed algorithm, so values are stable across runs and machines; group-by and join keys, feature hashing, sketches | M | in-house hash function | no |
| `bincount(x, *, weights=None, length=None)` | include | Counts of non-negative integer codes, or sums of 1-D or `(n, k)` weights per code; the general scatter-add for group sums, centroid updates and contingency tables | S | scatter-add with per-thread buffers | no |
| `histogram(x, *, bins=10, range=None, weights=None, density=False)` | include | Counts in bins with returned edges; a 1-D sample gives a 1-D histogram, `x` of shape `(n, d)` a joint histogram of `n` points; `bins` takes a count, an edge array or a rule name (`"sturges"`, `"fd"`, `"scott"`), per coordinate for an `(n, d)` sample; a rule gives ceil(span / h) equal-width bins over `range` or the data, with h from the n non-nan values inside the range: Sturges (1926) h = (max − min) / (log₂ n + 1), Freedman and Diaconis (1981) h = 2 IQR n^(−1/3) with quartiles by linear interpolation, Scott (1979) h = (24√π / n)^(1/3) s with divisor n; h = 0 gives one bin; rules take no weights; used by plotting, goodness-of-fit, mutual information and binned learning | M | `searchsorted`, `bincount` | no |
| `histogram2d`, `histogramdd`, `histogram_bin_edges` | exclude | An `(n, d)` sample to `histogram`; edges are returned by `histogram` | — | — | no |
| `interp(x, xp, fp)` | exclude | 1-D linear interpolation is `pyst.interp`; the kernel is shared internally with frames (see below) | — | — | no |
| `convolve`, `correlate`, `polyfit`, `polyval`, `apply_along_axis`, `vectorize` | exclude | Signal and polynomial functions live in `pyst.signal` and `pyst.poly`; Python-level loops over axes are not computation the library adds | — | — | no |
| `set_num_threads(n)`, `get_num_threads()` | include | Process-wide size of the shared thread pool used by every module; top level because the pool is foundation, not a module's feature | S | thread pool | no |
| `num_threads(n)` context manager | exclude | `set_num_threads` around the block; the pool is process-wide, so a scoped setting would mislead multithreaded callers | — | — | no |
| `set_print_options(*, threshold=None, edge_items=None, width=None)` | include | Controls array repr for large and high-precision output; its options are decided in the L0 design step together with repr | S | array repr | no |

## Needed by upper layers

- **Ragged data as values plus offsets.** One documented layout for segmented data: a 1-D values
  array and an `int64` offsets array of length `n + 1`, starting at 0. `pyst.strings.split`,
  `pyst.text` corpora (documents of tokens), `pyst.sparse` (CSR index pointers), `pyst.graph`
  adjacency and frame group results use it. The C++ core provides segmented kernels on it
  (segment sum, min, max, count, first, last, concatenation of string segments); publicly they are
  reached through `bincount`, `split` and `pyst.strings.join`.
- **Hashing and factorization.** `hash_values` (row-wise over several key arrays, stable across
  runs) and `unique(order="first", return_inverse=True)` are the basis of frame group-by, joins,
  categorical creation and `drop_duplicates`, of `pyst.text` vocabularies and feature hashing, and
  of contingency tables in `pyst.test`. The C++ open-addressing hash table behind them is shared.
- **Stable multi-key argsort.** Frame sorting by several columns (with per-column direction and
  NA placement handled by frames through an extra key), ranks with ties in `pyst.stats`, and
  survival risk sets need `lexical_argsort(keys, stable=True)`; reproducible across thread counts.
- **Selection.** `partition`/`argpartition` for `median`, `quantile`, trimmed means, k-nearest
  neighbours in `pyst.spatial` and `pyst.learn`, and robust estimators in `pyst.regress`.
- **Scatter-add and weighted counting.** `bincount` with 2-D weights for centroid updates
  (`pyst.cluster`), sufficient statistics of naive Bayes and decision-tree histograms
  (`pyst.learn`), and sparse matrix assembly (`pyst.sparse`); deterministic per-thread buffers.
- **Masked and nan-aware reductions.** The `nan=` option on reductions and cumulative operations;
  frames additionally need the same kernels to take a validity bitmap so that NA is skipped
  without first being turned into `nan` (conventions section 10). This is an internal kernel
  argument, not a public option.
- **Streaming and mergeable moments.** `var` built on mergeable block summaries (count, mean, sum
  of squared deviations) so that frame group aggregation, rolling windows and `pyst.stats` higher
  moments reuse the same accurate combination step.
- **1-D linear interpolation kernel.** Frame missing-value interpolation (L1) cannot depend on
  `pyst.interp` (L2); the piecewise-linear kernel on sorted abscissae lives in the L0 C++ core and
  is exposed publicly only by `pyst.interp`.
- **Binning.** `searchsorted` and `histogram` for frame `cut`-style binning, plotting histograms,
  chi-square goodness of fit and binned gradient boosting.
- **Element-wise kernels callable from C++.** Upper layers (special functions, distributions,
  learning losses) call the vectorized `exp`, `log1p`, `log_sum_exp`, `softmax` kernels directly
  from C++ without going through Python.
- **dtype dispatch and promotion helpers.** `result_dtype` and the dtype attributes, plus the C++
  dispatch tables, so every module applies one promotion rule.
- **Index conversions.** `ravel_index`/`unravel_index` for multi-key counting (contingency tables,
  `pyst.image` labelling) and `triu_indices` for condensed distance matrices (`pyst.spatial`,
  hierarchical clustering).

## Rows to review

**Owner rules (decided)**

- **Rule A (decided)**: "top-level element-wise functions, reductions and cumulative operations
  accept `Series` and `DataFrame` and keep column names". The rows marked `yes` in
  the Frames column become `yes` if the rule is accepted and `no` otherwise.
- **Rule B (decided)**: "a function that exists for dense arrays accepts a `SparseMatrix` under the
  same name when its operation is defined for sparse input". If accepted, the reductions,
  zero-preserving element-wise functions, `concat`, `tril`, `triu` and `diagonal` of this file
  accept `pyst.sparse.SparseMatrix` as listed in the [sparse scope](sparse.md).

**Decided**

- `logaddexp`: excluded; the element-wise form is `pyst.special.log_add_exp`.
- `log_sum_exp`, `softmax`, `log_softmax`: axis-wise reductions at the top level, words separated
  by underscores.
- Inverse trigonometric and hyperbolic names: `asin`, `acos`, `atan`, `asinh`, `acosh`, `atanh`,
  `atan2`, the standard mathematical abbreviations.
- `abs` and `round`: operators through `__abs__` and `__round__`; no `pyst.abs`, no `pyst.round`;
  `floor`, `ceil`, `trunc` and `rint` are functions.
- Set operations: `set_union`, `set_intersection`, `set_difference`.
- `hash_values`: the stable hash, named so that it does not shadow the built-in `hash`.
- `sort` has no `stable=` option; `argsort` keeps `stable=True`.
- `weights=`: accepted by `mean`, `var`, `std`, `median` and `quantile`, weighted quantiles
  included.
- `set_print_options`: included; its options are decided in the L0 design step together with repr.
- `trace`, `kron`, `cross`: `pyst.linalg`; `vander`: `pyst.poly`.

**Decided with the owner**
- `ones` is excluded: a special case of `full(shape, 1)`; `zeros` stays because it uses memory the
  operating system has already cleared.
- Rules A and B are accepted and recorded in the conventions.
