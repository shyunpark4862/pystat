# API conventions

These rules apply to every public function and class. Changing a rule needs the owner's approval
and an entry in [decisions.md](decisions.md). Most rules are enforced by the consistency checks in
`tests/`.

**API decisions follow from these rules, never from precedent.** "Another library does it this
way" is not a reason for a name, a signature, a default or a behaviour. When a question is not
answered here, the answer is a new general rule that fits the existing ones, added to this file,
not a one-off choice for a single function.

`import pystat as pyst` is the import used in all examples.

## 1. One feature, one name

- Every feature has exactly one public path. There are no aliases, no re-exports from a second
  module, and no alternative parameter names. If `pyst.mean` exists, `pyst.stats.mean` does not.
  `pyst.DataFrame` and `pyst.Series` live at the top level only. Frame-specific functions live in
  `pyst.frame` only. File readers and writers live in `pyst.io` only.
- Operators (`x + y`, `x @ y`, `x[i]`, `x == y`) are syntax, not names. There is no function that
  duplicates an operator (`pyst.add`, `pyst.matmul`). Python built-ins that dispatch to special
  methods count as operators: `abs(x)` and `round(x, ndigits)` work, and there is no `pyst.abs` or
  `pyst.round`.
- A special case of a general function is not a second name: `full(shape, 1)`, not `ones`;
  `polygamma(0, x)`, not `digamma`. A separate function exists only when its implementation
  differs in substance (`zeros` uses memory the operating system already cleared).
- Names are formed as in section 7.1: standard mathematical abbreviations, everything else
  spelled out, words separated by underscores.
- Data arguments are positional; options are keyword-only: `pyst.sum(x, axis=0)`, never
  `pyst.sum(x, 0)`. A reader can then tell data from settings at every call site.
  - Data arguments are the inputs operated on and the required values without a default that fix
    the size or content of the result (`k` of a partial decomposition, `shape`, `density`).
  - An argument with a default, one that chooses a method, or one that describes how the data is
    laid out (an axis, band widths), even when required, is an option.
  - What a data argument accepts is in section 7.4.
- One function serves every container on which its operation is defined. A function that exists
  for dense arrays accepts a sparse matrix under the same name when the operation is defined for
  sparse input; there is no sparse-only copy of it. Functions that need only matrix products also
  accept a `pyst.sparse.LinearOperator`.
- **Computation is done by functions, never by methods.**
  - Array methods cover the array's own properties and layout only: `shape`, `dtype`, `ndim`,
    `size`, `T`, `astype`, `copy`, `reshape`, `item`, `to_numpy`. There is no `x.sum()`; use
    `pyst.sum(x)`.
  - Frame methods cover table handling only: selecting and filtering columns and rows, sorting,
    joining, grouping, reshaping, windows, `astype`, `to_array`. Numerical and statistical work is
    done by functions: `pyst.mean(df)` returns one value per column, labelled by column name.
    Group aggregation takes function objects: `df.groupby("g").agg({"x": pyst.mean})`.

## 2. Data types

| Container | dtypes |
|---|---|
| Array | `bool`, `uint8`, `int32`, `int64`, `float32`, `float64`, `complex64`, `complex128`, `string` |
| Frame column | every array dtype, plus categorical and datetime |

- dtype arguments take the dtype object or its name: `dtype=pyst.float64` and `dtype="float64"`
  are the same.
- `float32` results meet an accuracy contract stated in `float32` units in the last place (ULP).
  How a kernel meets it (evaluation in `float64` and rounding, or a dedicated `float32` kernel where
  benchmarks call for one) is an implementation choice.
- The result dtype depends only on the input dtypes and options, never on the values. Results that
  are complex in general are complex (`fft`; `eig` of a non-Hermitian matrix). Otherwise real input
  gives real output and an element without a real result is `nan` (matrix functions such as
  `sqrtm` follow element-wise `sqrt`). Complex input gives complex output.
- Integer input to a function that computes real values is widened to `float64`.
- Complex input is accepted by top-level element-wise mathematics, linear algebra, Fourier
  transforms, signal processing and polynomial roots; in `pyst.special` only where the scope file
  says so. Statistics, distributions, tests, regression and learning reject it with `TypeError`.
  Sorting, `min` and `max` order complex values by real part, then imaginary part. `var` of
  complex input is real.
- `string` never enters numerical functions (section 9).
- External dtypes without a pystat counterpart are converted on input (section 4.3).

## 3. Arithmetic

- **Promotion**: `uint8 < int32 < int64`, `float32 < float64`, `complex64 < complex128`.
  `uint8` with `float32` gives `float32`; `int32` or `int64` with `float32` gives `float64`;
  `float32` with `complex64` gives `complex64`; `float64` with `complex64` gives `complex128`.
  Promotion never warns. Numbers and strings do not promote to each other (`TypeError`).
- **Python scalars promote weakly** within their kind: `float32_array * 2.0` stays `float32`.
  An integer array with a Python float gives `float64`.
- A Python integer that does not fit the array's dtype (`uint8_array + 300`) wraps and emits a
  `CastWarning`.
- **Integer overflow wraps** (two's complement) and is not checked: `uint8(3) - uint8(5) == 254`.
  Widen with `astype` first when negative values are needed.
- **Integer sums and products** of `uint8` and `int32` input accumulate in and return `int64`.
  Products of integers (`@`, `einsum`) accumulate in int64 like sums and return int64.
- `bool` arrays compute `+`, `-`, `*` and sums in `int64`; `&`, `|`, `^`, `~` stay `bool`. Every
  other unary function reads `bool` as the integers 0 and 1: `abs`, `-`, `floor`, `sign` and the
  other integer-valued ones give `int64`, real-valued ones (`exp`) give `float64`.
- Integer functions that are not operators (`gcd`, `lcm`) promote and cast their arguments like
  the arithmetic operators, including Python ints and `bool`.
- **Division**: `//` rounds toward negative infinity; the sign of `%` follows the divisor.
  `INT64_MIN // -1` is `INT64_MIN` and `INT64_MIN % -1` is `0`. Integer `/` integer gives
  `float64`. Integer division by zero raises `ZeroDivisionError`. Floating-point division by zero
  follows IEEE 754 (`±inf`, `nan`) without a warning.
- Element-wise mathematics outside the domain (for example `log` of a negative number) returns
  `nan` without a warning.
- **Empty input**: reductions with an identity return it (`sum` 0, `prod` 1, `any` False,
  `all` True). Reductions without one (`min`, `max`, `argmin`, `mean`, `var`, `median`,
  `quantile`) raise `ValueError`. Statistical procedures given too few observations raise
  `ValueError` naming the minimum.

## 4. Casting

### 4.1 Rule
Casting never raises. A cast that loses information still produces a defined result and emits
`CastWarning`. Casts happen in `astype`, assignment (`x[...] = y`), `asarray(..., dtype=)`, when
external arrays are taken in, and in promotion.

### 4.2 Between numbers
| Cast | Result | Warning when |
|---|---|---|
| Widening, promotion | exact | never |
| `float64` to `float32` | nearest value | a finite value becomes `±inf`, or a nonzero value becomes 0 |
| `int64` to `float64` | nearest value | a value above 2⁵³ in magnitude changes (`astype` and assignment only) |
| Real to integer | truncate toward zero; saturate out of range; `nan` becomes 0 | a fraction was dropped, a value saturated, or `nan`/`inf` was present |
| Integer to narrower integer | wraps | a value was out of range |
| Complex to real | imaginary part dropped | an imaginary part was nonzero |

### 4.3 External dtypes
`float16` becomes `float32`; `int8`, `int16`, `uint16` become `int32`; `uint32` and `uint64` become
`int64` (warning if a `uint64` value is out of range).

### 4.4 Strings
| Cast | Result | Warning when |
|---|---|---|
| Number to `string` | shortest text that reads back to the same value | never |
| `string` to real | parsed; unreadable text becomes `nan` | some text was unreadable |
| `string` to integer | parsed; unreadable or out-of-range text becomes 0 | same |
| `string` to complex | parsed (`"1+2j"`, `"(1.5-0.5j)"`, `"3"`, `"2j"`); unreadable text becomes `nan+nanj` | same |
| `string` to `bool` | `"true"` and `"false"`, case-insensitive; anything else becomes `False` | same |

## 5. Warnings

- pystat uses the standard `warnings` module, so the usual filters, `warnings.catch_warnings()` and
  pytest work unchanged.
- All warnings derive from `pyst.warnings.PystWarning` and live in `pyst.warnings`:

| Class | Emitted when |
|---|---|
| `CastWarning` | a cast loses information (section 4) |
| `ConvergenceWarning` | an iterative method stops before converging; the result is returned with `converged=False` |
| `ConditioningWarning` | a matrix is too ill-conditioned for the result to be trusted (a singular matrix is an error) |
| `AccuracyWarning` | an input lies outside the function's guaranteed accuracy domain |
| `DataWarning` | the data has a problem: `nan` present under `nan="propagate"`, ties in a rank test, a sample too small for an approximate p-value, and similar |

- A call emits each warning class at most once.
- Message format: `<function>: <count> of <total> <what> <how it was handled>`, for example
  `astype: 3 of 1000 values had a fractional part and were truncated toward zero`.
- `AccuracyWarning` is on by default. A function whose domain check costs more than 1% of its
  run time leaves it off by default and says so in its documentation.
- Kernels only set flags; warnings are emitted after control returns to Python.
- Warnings are independent of `verbose`.
- `pyst.warnings.ignore(*classes)` suppresses the given classes inside a `with` block.

## 6. No implicit conversion of objects or shapes

> Functions never convert non-pystat objects into arrays and never guess shapes. Conversion is
> always an explicit call.

**Accepted**
- `pyst.ndarray` for every data argument.
- `pyst.Series` and `pyst.DataFrame`, only by functions whose results carry the input's labels
  (column names). This includes every element-wise function (top level, `pyst.special`,
  `pyst.strings`) and every top-level reduction and cumulative operation; their results keep the
  column names. Each such function is marked in its module's scope file, and the consistency
  checks verify that no other function accepts frames.
- Python scalars as operands of arithmetic and as input to element-wise functions. A scalar in
  gives a scalar out.
- Broadcasting, because it is a documented rule of the operation.
- Python values for settings: `axis=(0, 1)`, `shape=(3, 4)`, lists of column names.

**Rejected with `TypeError`** (the message says how to convert)
- Lists, tuples, ranges, generators and objects of other libraries as data arguments, for example
  `TypeError: mean: expected a pystat.ndarray for 'x', got list; convert with pyst.array(x)`.
- Lists for numeric options: write `q=pyst.array([0.25, 0.75])`, not `q=[0.25, 0.75]`. A scalar
  `q=0.5` is fine.
- Shape guessing: a one-dimensional design matrix is an error, not a single column. Inputs are
  never flattened or transposed implicitly.
- Implicit array-to-scalar conversion: `float(x)`, `int(x)`, `bool(x)`, `if x:`. Use `x.item()`.
- Mixing with operators of other array libraries: `ndarray.__array_ufunc__ = None`.

**Explicit conversion**
| Call | Effect |
|---|---|
| `pyst.array(obj)` | new array from lists, tuples or scalars (copies) |
| `pyst.asarray(obj)` | wraps buffer-protocol or DLPack objects without copying; copies only when the dtype must change (section 4.3) or the buffer is not aligned to its item size, since every array is item-aligned |
| `x.to_numpy()` | exports to NumPy; `numpy.asarray(x)` also works through the buffer protocol |
| `Series.to_array()`, `DataFrame.to_array()` | frame to array (section 10) |
| `pyst.io.*` | files to arrays or frames |

**Results**: there are no zero-dimensional arrays. A result of shape `()` is a Python scalar. The
result type never depends on input shape: scalars give scalars, arrays give arrays (also shape
`(1,)`).

## 7. Other common rules

### 7.1 Names
- Standard mathematical abbreviations stay:
  - function names `mean`, `var`, `std`, `det`, `inv`, `svd`, `qr`, `lu`, `fft`, `ifft`, `rfft`,
    `irfft`, `dct`, `dst`, `logdet`, `expm`, `sqrtm`, `logm`, `kron`, `cond`, `eig`, `pinv`, `ldl`,
    `qz`, `erf`, `erfc`, `exp`, `log`, `sqrt` and the other names of the mathematical functions;
  - option names `keepdims`, `ddof`, `ord`, `max_iter`;
  - standard mathematical symbols as names of matrices and vectors (`vh`, `v0`, `lu`, `ab`).
- Everything else is spelled out, and compound names separate words with underscores
  (`log_sum_exp`, `set_union`, `t_test(a, b, paired=True)`, `erf_inv`, `fft_frequencies`,
  `separator`, `count`).

### 7.2 Results
- Numerical functions return arrays or tuples; factorizations and every other function with
  several results return named tuples with documented fields.
- A computation state that later calls reuse (a sparse factorization with its symbolic analysis)
  is a result object with read-only attributes and no methods; the functions that use it take it
  as their first argument.
- Statistical procedures (tests, models, clusterings) return result objects with read-only
  attributes, `summary()`, `to_dict()`, and the state protocol (section 12).
- Result classes live in `pyst.<module>.results`.
- A result of shape `()` is a Python scalar (section 6).
- **Distributions** are objects with fixed parameters and vectorized methods:
  `pyst.dist.Normal(0, 1).cdf(x)`.
- **ANOVA**: one-way and two-way tests are in `pyst.test`; model-based ANOVA tables are methods of
  regression results.
- **Views**: array indexing returns views where possible. Frames are copy-on-write (section 10).

### 7.3 Errors
- Standard exceptions (`TypeError`, `ValueError`, `ZeroDivisionError`, `MemoryError`).
  Linear-algebra failures raise `pyst.LinAlgError`, a subclass of `ValueError`.
- Message format: `<function>: <what is wrong and why>; <how to fix it>`. Warnings follow
  section 5.

### 7.4 Data arguments, axes and `out=`
- **Data arguments**: a data argument accepts one kind of value: an int is never read as
  `range(n)` (write `pyst.arange(0, n)`), and a parameter's meaning never depends on how many
  arguments are given. Section 1 says which arguments are data arguments.
- **Several arrays**: a data argument holding several arrays is one list or tuple
  (`concat(arrays)`, `block_diag(arrays)`); there are no variadic array arguments.
- **Axes**: `axis` is an int or a tuple of ints everywhere (`axes=` does not exist).
  - Functions that keep the axis they work along (cumulative operations, `roll`, `repeat`, `flip`,
    `sort`, transforms) default to `axis=-1`.
  - Functions that join, stack or split whole arrays (`concat`, `stack`, `split`) default to
    `axis=0`.
  - Only reductions read `axis=None` as all axes, and functions of the set of all values
    (`unique`) read it as the flattened array.
- **`out=`**: element-wise functions, reductions and cumulative operations take `out=`; other
  functions do not, nor do functions with string results, whose lengths are not known in advance.
  An `out` that overlaps an input gives the same result as a separate array. A call with `out`
  returns that `out` object.

### 7.5 Defaults and options
- **Defaults and dtypes**: every default is valid for every accepted dtype (`output=None` follows
  the input). An option value that conflicts with the input's dtype is a `TypeError`; a value
  outside the option's set is a `ValueError`.
- **Options of one mode**: an option that applies only to some values of another option (a
  method, a shift) defaults to `None`; giving it where it does not apply is a `ValueError`.
- **Counts**: an option that limits a count (`max_splits`, `max_replacements`) is `None` for no
  limit or an int of at least 0; a negative count is a `ValueError`.
- **Bounds**: a Python scalar that bounds values (`clip(low=, high=)`) saturates to the dtype's
  range instead of wrapping, without a warning.
- **Discrete choices from float arguments**: where a float argument chooses among discrete
  outcomes through a computed position (discontinuous quantile methods choose an order statistic
  by n·p), the position is the float64-rounded value of the formula, so that a decimal argument
  behaves as the decimal it is written as (`quantile(x, 0.1)` with n = 10 picks the first value).
  Continuous results (interpolation) are computed accurately from the exact argument.
- **Probabilities**: an argument that holds probabilities (`p=`) must be finite and non-negative
  and sum to 1 within `sqrt(eps)` (about 1.5e-8); it is then divided by its sum. Unnormalized
  weights are an error: divide them by their sum first.
- **Random numbers**: every function with randomness takes `rng=`. Without it, fresh entropy is
  used. `pyst.random.seed(value)` fixes the process-wide default (`None` returns to fresh
  entropy); pass `rng=` when calling from several threads.
- **`verbose`**: `0` (default) prints nothing, `1` shows a progress bar, `2` prints a line per
  step. Long-running functions use this name and these meanings. Output goes to stderr.

### 7.6 Tolerances
- `rtol` is always a tolerance relative to a stated reference and `atol` always an absolute one;
  a second relative tolerance names its reference (`normal_rtol`). One name per concept across
  modules.

### 7.7 Linear algebra and sparse input
- **Matrix structure**: the assumed structure of a matrix argument is
  `structure="general" | "symmetric" | "hermitian" | "positive_definite" | "lower" | "upper"`
  (each function accepts the subset it uses); there are no booleans per structure (`hermitian=`).
- **Singular problems**: an exactly singular matrix or equation (solve, inverses, Sylvester,
  Lyapunov, Riccati) raises `pyst.LinAlgError`; a nearly singular one gives a
  `ConditioningWarning`.
- **nan and inf in linear algebra**: functions that factor or decompose a matrix (solve, inv,
  cholesky, eig, sqrtm, ...) raise `pyst.LinAlgError` when it holds nan or inf; solves with a
  given factorization, products, builders and norms propagate nan like element-wise functions.
- **Sparse input**: an option value that is valid for dense input but not supported for sparse
  input is a `TypeError` naming `pyst.sparse.to_dense`.

### 7.8 Missing values, threads and the GIL
- **Missing values in arrays**: arrays have no missing values; `nan` is a value. Statistical
  functions take `nan="propagate" | "omit" | "raise"` under that name everywhere.
- **Missing values in frames**: a validity bitmap marks NA, separate from `nan` (section 10).
- **Threads**: the default is the number of performance cores (10). Efficiency cores are not used
  by default.
- **GIL**: kernels above a size threshold release the GIL. Calls from several Python threads at
  once are safe.

## 8. Reproducibility

| Level | Meaning | Status |
|---|---|---|
| 1 | Same binary, same input, same thread count: same bits | required |
| 2 | Same as level 1 for any thread count | default; a documented exception is allowed only where it costs at least 5% |
| 3 | Same bits across machines or compilers | not promised |

- "Same input" means the same values in the same memory layout. The same values in another
  layout (an F-order matrix, a transposed or strided view, against its C-order copy) may be
  computed by another path where that is faster, for example factored as they lie, and then
  round differently; every accuracy contract holds for each layout, and each layout is
  bit-identical across thread counts on its own.
- Reductions split the data into blocks whose size depends on the data, not on the thread count.
  Blocks are handed out dynamically and combined in a fixed order. Work whose blocks are
  independent (each block writes its own results and nothing is combined) may size its blocks by
  the thread count.
- Random numbers come from a counter-based generator (Philox), so a value depends only on its
  position in the stream.
- Floating-point scatter-add uses per-thread buffers combined in a fixed order. Parallel search
  returns the result with the smallest index.
- Fused multiply-add is allowed; it is deterministic within one binary.
- Accelerate is called outside pystat's parallel regions only; inside them a single-threaded path
  is used. The same applies to the Korean analyzer's own threads.

## 9. Strings

- Storage: 16-byte string views. Strings up to 12 bytes are stored inline. Longer strings keep a
  4-byte prefix plus a buffer index and offset into shared data buffers. The layout matches the
  Arrow string-view layout and is used for frame string columns too.
- UTF-8 only; invalid UTF-8 is an error.
- Data buffers are immutable. Assignment appends the new bytes to the array's own append buffer;
  copying, `astype` and saving keep only the bytes still referenced.
- A string result may share its input's data buffers instead of copying bytes it reuses unchanged
  (slices, stripped or unchanged strings, `concat`). It does so only when the input's buffers hold
  at most four times the bytes of the result's own elements, so a small result never keeps a large
  heap alive. Values stay independent: the shared buffers are immutable.
- Supported: creation, indexing and views, reshaping, concatenation, comparison (UTF-8 byte order,
  which equals code-point order), sorting, `unique`, `searchsorted`, set operations, `isin`,
  hashing, `min`, `max`, `astype`, and the functions of `pyst.strings` (length, case, stripping,
  contains, starts and ends with, find, replace, slicing, `concat`, split).
- Not supported: arithmetic (including `+`), numerical functions and modules, locale collation.
- Arrays have no missing values, so `pyst.array(["a", None])` is an error.

## 10. Frames

- A frame owns its columns; it shares only the foundation (buffers, dtypes, thread pool, error and
  warning rules) with arrays. A column is a value buffer plus a validity bitmap.
- **No row index.** Rows are positions; joins use key columns. Time-series functions take the time
  column with `time=`.
- `to_array()` of a column without NA is a view. A column with NA raises unless the fill value is
  given: `to_array(na_value=...)`. NA is never turned into `nan` implicitly.
- Copy-on-write. Group aggregation returns a new frame of key columns and value columns.
- **Categorical**: `int32` codes, a `string` array of categories, and an ordered flag. The category
  order is the order given at creation (first appearance or user-given); it is never sorted
  implicitly. A value outside the categories is an error. Arrays have no categorical dtype;
  `pyst.unique(x, return_inverse=True)` gives codes and categories.
- **Datetime**: `int64` nanoseconds since 1970-01-01 UTC. One time zone per column: none, or an
  IANA name resolved with the operating system's time-zone data. NA uses the bitmap. Export to an
  array needs an explicit unit: `to_array(unit="s" | "ms" | "us" | "ns")`.

## 11. Files (`pyst.io`)

| Format | Read | Write | Notes |
|---|---|---|---|
| CSV, TSV (also gzip) | yes | yes | |
| JSON, NDJSON | yes | yes | |
| Arrow IPC (Feather v2) | yes | yes | the binary frame format (below) |
| xlsx | yes | no | values only: no formulas, no styles |
| `.npy`, `.npz` | yes | yes | n-dimensional arrays |
| Matrix Market `.mtx` | yes | yes | sparse matrices |
| `.pyst` | yes | yes | pystat objects (section 12) |
| Images | yes | yes | through ImageIO (below) |
| Audio | yes | yes | through AudioToolbox (below) |

- **Arrow IPC**: `read_arrow` and `write_arrow`, files `.arrow` and `.feather`.
  - Reads of uncompressed files are memory-mapped and zero-copy.
  - Codecs: none and LZ4_FRAME. ZSTD-compressed files are rejected with an explanation.
  - Strings are written as string views, with an option for plain UTF-8 strings.
  - The Arrow C data interface exchanges frames with other libraries in memory without copying.
- **Images**: PNG, JPEG, GIF, TIFF, BMP, HEIC/HEIF, AVIF, JPEG 2000, TGA, OpenEXR, PSD, PBM, ICO;
  reading also WebP, JPEG XL, DICOM and camera raw.
  - Images are `(height, width, channels)` with 1, 3 or 4 channels: 8-bit images as `uint8`,
    16-bit and floating-point images as `float32` scaled to [0, 1].
  - Files are read as stored: EXIF orientation and colour profiles are not applied; they are
    returned as metadata, and `pyst.image` applies orientation explicitly.
  - Multi-frame images take `frame=`.
- **Audio**: WAV (RF64, W64), AIFF, CAF, MP3, AAC/M4A, ALAC, FLAC, Ogg Opus, AC-3; the writable
  codecs are listed in the function documentation. Audio is `(frames, channels)` `float32` in
  [-1, 1] plus the sample rate.

## 12. Saving objects

- Every public class implements one **state protocol**: it can be taken apart into a type name, a
  version, scalars and strings, and array buffers, and rebuilt from them.
- **pickle**: every public type supports `pickle`, `copy` and `deepcopy`. Pickle protocol 5
  out-of-band buffers move large arrays without copying.
- **`pyst.io.save` / `pyst.io.load`** write and read `.pyst` files. They hold registered pystat
  types and plain Python values (`dict`, `list`, `tuple`, `str`, `int`, `float`, `bool`, `None`)
  only, so loading never runs code. Anything else raises `TypeError` and suggests pickle. Layout:
  magic bytes, format version, a JSON header describing the object tree and its buffers, then
  64-byte-aligned raw buffers. `load(path, mmap=True)` maps buffers read-only without copying.
  Buffers can be LZ4-compressed. Saving the same object twice gives the same bytes.

## 13. Text analysis

`pyst.text.Analyzer("ko")` and `pyst.text.Analyzer("en")` share one interface. The language is
always given; there is no default and no detection.

| Field | Korean | English | Shared form |
|---|---|---|---|
| Token | morpheme | word | the smallest unit of analysis (documented per language) |
| Part of speech | Sejong-based tag set | Penn Treebank tags | `tag` is language-specific; `pos` is one of the 17 Universal Dependencies tags |
| Lemma | stem plus "다" for predicates | chosen with the part of speech | `lemma` |
| Position, sentence, user dictionary | yes | yes | `start`, `end`, `sentence`, `user_dict=` |

The analyzer returns a `Corpus` whose layout does not depend on the language: integer ids with
`string` vocabularies, document offsets, and the fields above. Counting, TF-IDF, topic models and
co-occurrence work on any `Corpus`.
