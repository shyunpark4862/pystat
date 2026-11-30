# `pyst.strings` scope

`pyst.strings` holds element-wise functions on `string` arrays: length, case and normalization,
stripping and padding, literal searching, replacing, slicing, element-wise concatenation, and
splitting into and joining from segments. Everything that treats a string array as an array
(creation, indexing, `concat` of arrays, comparison, sorting, `unique`, `searchsorted`, set
operations, `isin`, `hash_values`, `min`, `max`, `astype` to and from numbers) is the top-level
`pyst` namespace. Linguistic processing (tokenizing, n-grams, string distances, vocabularies) is
`pyst.text`; decoding files in other encodings is `pyst.io`. All functions take a scalar `str` or a
`string` array where a pattern or argument is accepted, broadcast against the input, and count
positions in Unicode code points unless stated otherwise. Patterns are literal text; there are no
regular expressions. Unicode data (case mappings, normalization, white space) comes from utf8proc.
The functions with numeric or bool results take `out=`; those with string results do not
(conventions section 7).

## Functions

| Name | Decision | Reason | Cost | Depends on | Frames |
|---|---|---|---|---|---|
| `length(x, *, unit="code_points", out=None)` | include | String length as `int64`; `unit="bytes"` gives storage size for buffers and validation | S | string views | yes |
| `length(..., unit="graphemes")` | exclude | User-perceived characters matter for display, not for data work; costly segmentation rules | — | — | no |
| `lower(x, *, fold=False)`, `upper(x)` | include | Unicode case conversion for normalizing keys and text; `fold=True` applies full case folding for caseless matching, so no separate function is needed | S | utf8proc | yes |
| `title`, `capitalize`, `swapcase`, `casefold` | exclude | Display formatting with little analytic use; `casefold` is `lower(fold=True)` | — | — | no |
| `normalize(x, *, form="NFC")` | include | Unicode normalization (`NFC`, `NFD`, `NFKC`, `NFKD`); Korean text arrives both composed and decomposed (macOS file names are decomposed), so equal-looking keys compare unequal without it | S | utf8proc | yes |
| `strip(x, *, chars=None, side="both")` | include | Removes Unicode white space or given characters from both ends, the left or the right; the first step of cleaning text fields | S | utf8proc | yes |
| `lstrip`, `rstrip` | exclude | `strip(side="left" \| "right")` | — | — | no |
| `pad(x, length, *, side="left", value=" ")` | include | Pads to a width in code points on the left, right or both sides; fixed-width codes and identifiers | S | — | yes |
| `ljust`, `rjust`, `center`, `zfill` | exclude | `pad` with `side` and `fill` | — | — | no |
| `contains(x, pattern, *, out=None)` | include | Literal substring test; filtering rows by text | S | substring search | yes |
| `starts_with(x, prefix, *, out=None)`, `ends_with(x, suffix, *, out=None)` | include | Prefix and suffix tests; codes, file names, identifiers; cheaper than `contains` because they compare in place | S | — | yes |
| `count(x, pattern, *, out=None)` | include | Number of non-overlapping occurrences as `int64`; simple text features and delimiter checks | S | substring search | yes |
| `find(x, pattern, *, from_end=False, out=None)` | include | Position of the first (or last) occurrence in code points, −1 when absent; locating fields for `slice` | S | substring search | yes |
| `rfind`, `index`, `rindex` | exclude | `find(from_end=True)`; absence is reported by −1 rather than an exception | — | — | no |
| `replace(x, old, new, *, max_replacements=None)` | include | Literal replacement of all or the first `max_replacements` occurrences; cleaning separators, units and markers | S | substring search, append buffer | yes |
| `translate`, `expandtabs` | exclude | Repeated `replace` | — | — | no |
| `slice(x, *, start=None, stop=None)` | include | Substrings by code-point positions with negative indices from the end; element-wise start and stop arrays allowed; inside the inline 12-byte form or the shared buffer it is a view when possible | S | string views | yes |
| `concat(arrays, *, separator="")` | include | Element-wise concatenation of string arrays and scalars with broadcasting (arrays have no `+` for strings); building composite keys and labels | S | append buffer | yes |
| `split(x, *, separator=None, max_splits=None)` | include | Splits each string of a 1-D array at a literal separator, or at runs of white space when `separator` is `None`; returns the named tuple `Split(values, offsets)` (pyst.strings.results): a 1-D `string` array of pieces as views into the input and `int64` offsets of length `n + 1` | M | ragged layout, substring search | no |
| `rsplit`, `partition`, `rpartition`, `splitlines` | exclude | `split` with `max_splits`, followed by `pyst.strings.join` or indexing; line splitting is `split(x, "\n")` plus `strip` | — | — | no |
| `join(values, offsets, *, separator="")` | include | Concatenates each segment of a ragged string array with a separator; the inverse of `split`, detokenization and string aggregation of groups | S | ragged layout, append buffer | no |
| `repeat`, `reverse` | exclude | Rare in data work; `concat` covers small repeats | — | — | no |
| `encode(x, encoding)`, `decode(x, encoding)` | exclude | Arrays are UTF-8 only and there is no bytes dtype; decoding legacy encodings (for example CP949) happens when files are read, in `pyst.io`; `length(unit="bytes")` covers byte sizes | — | — | no |
| `is_digit`, `is_alpha`, `is_space`, `is_upper` and similar predicates | exclude | Numeric detection is `isnan(x.astype(float64))`, since unreadable text becomes `nan`; character classes for tokenizing belong to `pyst.text` | — | — | no |
| `match`, `search`, `extract`, `findall`, `replace(regex=True)` | exclude | Regular expressions need a Unicode-aware engine written in house (no external code): a linear-time automaton with character classes, captures and Unicode properties is several weeks of work plus a security-sensitive parser; literal functions cover most cleaning, and per-element Python `re` remains available for the rest | L | in-house regex engine | no |
| `like(x, pattern)` (wildcard match) | exclude | A second, smaller pattern language next to literal functions; `starts_with`, `ends_with` and `contains` cover the common wildcard cases | — | — | no |
| `format`, `mod` | exclude | Numbers become text through `astype(string)`; formatted output is Python's job | — | — | no |
| `code_points(x)`, `from_code_points(values, offsets)` | exclude | Character-level work (character n-grams, normalization tables) is done inside `pyst.text` in C++ | — | — | no |
| `width(x)` (display width) | exclude | East Asian display width matters only for aligned output; frame and array repr compute it internally | — | — | no |
| `edit_distance`, `ngrams`, `tokenize` | exclude | String distances and tokenization are `pyst.text` | — | — | no |

## Needed by upper layers

- **The ragged `(values, offsets)` layout** from `split` and its inverse `join`, identical to the
  layout of the top-level namespace, for `pyst.text` corpora, frame explode-style reshaping and
  string aggregation in group-by.
- **Zero-copy pieces.** `split` and `slice` return views into the input's data buffers whenever the
  piece is longer than the inline 12 bytes, so tokenizing large text columns does not copy text.
- **Validity bitmaps.** Frame string columns call the same kernels with a validity bitmap so that
  NA entries are skipped and stay NA (an internal kernel argument).
- **Normalization and case folding for keys.** `normalize` and `lower(fold=True)` before
  `hash_values` and `unique` give caseless, normalization-insensitive grouping and joining in
  frames, and consistent vocabularies in `pyst.text`.
- **Substring search kernel.** One SIMD literal-search kernel (used by `contains`, `count`, `find`,
  `replace`, `split`) callable from C++ by `pyst.io` (delimiter scanning) and `pyst.text`.
- **Display width.** An internal East Asian width function for frame and array repr alignment of
  Korean text.

## Rows to review

**Decided**

- `concat`: element-wise concatenation of strings, a different feature from the array
  concatenation `pyst.concat`.
- Case folding is `lower(fold=True)`; there is no `casefold`.
- Code points are the default unit of `length`, `find`, `slice` and `pad`.
- `count`: included.
- Regular expressions: excluded.
- `split`: 1-D input only.

**Decided with the owner**
- Element-wise string functions accept frames and keep column names (rule A, which covers every
  element-wise function).
