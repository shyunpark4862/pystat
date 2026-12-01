# Design of `pyst.random`

The scope is [docs/scope/random.md](../scope/random.md). This file fixes how the generator lays out
its counter, so that every sampler, now and in later layers, draws numbers the same way.

## 1. Generator

- Philox4x64-10: a 128-bit key, a 256-bit counter, ten rounds; each block of output is four 64-bit
  words. The block function is checked against the published known-answer vectors.
- A `Generator` holds its key and a 64-bit **position**. Every call that draws numbers reserves one
  position with an atomic increment, whatever the size of its output, so two calls never share
  counters and calls from several Python threads are safe.
- The counter of a block is `(c0, c1, c2, c3) = (draw, element, position, stream)`:
  - `position`: the call's reserved position.
  - `stream`: separates independent families of numbers within one call (for example the
    permutation keys and the jitter of `latin_hypercube`).
  - `element`, `draw`: see section 2.

## 2. Words of an element

Element `i` of a stream gets an unbounded sequence of 64-bit words:

- word 0 is word `i mod 4` of the block `(0, i div 4, position, stream)`: elements that need one
  word share blocks, four to a block;
- word `k ≥ 1` is word `(k - 1) mod 4` of the block `(1 + (k - 1) div 4, i, position, stream)`.

Outputs of 32 bits (`int32` integers, `float32` uniforms) take half a word per element: element
`i`'s 32-bit word 0 is the low half (even `i`) or the high half (odd `i`) of word 0 of 64-bit
element `i div 2` as above, so two elements share a word and eight a block; its 32-bit word
`k ≥ 1` is half `(k - 1) mod 2` (low first) of its own 64-bit word `1 + (k - 1) div 2`. Other
outputs (64-bit and `uint8` integers, `float64`, the samplers of section 5) take whole words.

Rejection samplers take further words from their own element only, so a rejection never shifts
another element. Element `i`'s value therefore depends on the key, the position, the stream and
`i` alone, and parallel filling in blocks of any size gives the same bits at every thread count.

## 3. Seeds and spawning

- A seed is a non-negative int of any size or a sequence of them. It is absorbed 64 bits at a
  time into the key by the block function (each word, its index, a kind tag and the word count
  form the counter; the current key is the key), so nearby seeds give unrelated keys.
- `Generator()` takes 128 bits from the operating system (`getentropy`).
- `spawn(n, rng=g)` reserves one position `p` of `g`; child `j` has the key formed by the first two
  words of block `(j, 0, p, 0)` under `g`'s key, and position 0.
- State protocol: the key and the position. `copy.copy` gives a generator that continues
  identically; `pickle` stores `("pystat.random.Generator", 1, key0, key1, position)`.

## 4. Conversions

- `float64` in `[0, 1)`: `(w >> 11) · 2⁻⁵³`. `float32`: `(h >> 8) · 2⁻²⁴` from the element's
  32-bit word h. Every value is an exact multiple of the grid step and every grid point has the
  same probability.
- Bounded integers in `[low, high)`: Lemire's multiply-and-reject with the 64-bit range
  `r = high − low`: `m = w · r` (128 bits); reject while `low64(m) < 2⁶⁴ mod r`; the value is
  `low + high64(m)`. `int32` output does the same on 32-bit words (`r ≤ 2³²`, `m = h · r` in 64
  bits, reject while `low32(m) < 2³² mod r`, value `low + high32(m)`). Unbiased for every range;
  a scalar draw is element 0 of an array of its dtype.
- Random order (`permutation`, `latin_hypercube`, the digit permutations
  of `halton`): element `j` gets the key word 0, and elements are ordered by `(key, j)`. The order
  is total, so any sorting algorithm and any thread count give the same result. The keys are
  uniform, so a stable counting sort on the bits after those the items share leaves about one
  item per bucket, and an insertion pass finishes in expected O(n); from 2¹⁵ items the leading 8
  key bits first split the items into parts, each ordered on its own, and from 2¹⁷ items the
  leading 10 bits do so by the parallel stable partition of base. The items of a single order are
  moved as their places are found. `permutation(x, *, axis=-1, independent=False)` applies one order
  to the slices along `axis`, or with `independent=True` an order of its own to each line along
  `axis` (line i takes the keys of elements i·n onward, n the length of `axis`).
- Unweighted choice without replacement of `k` from `n` with `16 k <= n`: Floyd's algorithm. Step
  `j` (`n − k ≤ j < n`) draws `t` in `[0, j]` from element `j`'s words and takes `t`, or `j` when
  `t` is taken; the items are then shuffled by Fisher–Yates, the swap at position `i` drawing from
  element `i` of stream 1. Both passes are serial with fixed words, so they are thread-count
  independent, and they cost O(k). Otherwise a partial Fisher–Yates over the identity: the swap at
  position `i < k` takes a position in `[i, n)` from element `i`'s words. Which method runs
  depends on `n` and `k` only.
- Weighted choice with replacement: Walker's alias table built serially from `p`; one word per
  draw, its high part (`high64(w · n)`) picks the column and its low part decides between the
  column and its alias.
- Weighted choice without replacement: Efraimidis–Spirakis keys `E_j / p_j` with `E_j` a standard
  exponential from word 0; the `k` smallest keys win, in key order. From 2048 items with
  `8 k <= n`, only the items that can beat a threshold get a logarithm: with `a = 1 − u`,
  `a <= −log u <= a / u` bounds every key, a threshold from the bounds of a sample of items is
  accepted once at least `k` items are certainly below it, and the items whose lower bound is
  below it are ordered. The result is that of ordering all keys.

## 5. Internal samplers

Standard normal and standard exponential by the 256-layer ziggurat, gamma by Marsaglia and Tsang
(with the `u^(1/a)` boost for shape below one). The ziggurat tables (edges, densities and layer
heights) are constants computed by tools/ziggurat_table.py in 60-digit arithmetic, with the base
edge r solved from the closure condition, and rounded once: every layer has its common area to
within 2 ε, so the sampled density is exact to that level (a table built in double precision
drifts by 1e-13, and heights formed as differences of rounded densities lose 90 ε near the top). Each takes the words of its element in order
(section 2), so all three are thread-count independent. They are C++ functions for `pyst.dist` and
L2 modules, exposed to Python only as underscore names in `pystat._core.random` for testing.

## 6. Quasi-random points

- `halton`: dimension `d` uses the `d`-th prime `b`. Point `k = start + i` is
  `Σ_j π_{d,j}(a_j) b^{-j-1}` over digit positions `j < J`, with `a_j` the base-`b` digits of `k`
  and `J` the smallest number of positions with `b^J ≥ 2⁵³`. The sum is formed exactly in 128-bit
  integers and divided once. Without scrambling `π` is the identity; with scrambling each
  `(d, j)` has its own random permutation of the digits (section 4), drawn from one reserved
  position of `rng`, so a generator in the same state and `start=` continue a sequence.
- `sobol`: Joe–Kuo direction numbers (`new-joe-kuo-6.21201`, converted to C++ at build time) as
  64-bit fractions; dimension 1 is the van der Corput sequence. Point `k = start + i` is in
  Gray-code order (`k ^ (k >> 1)` selects the direction numbers), which is the order the authors
  publish; within a parallel block the first point is computed directly and each next point
  differs by one direction number. The value is `(x >> 11) · 2⁻⁵³`.
- Sobol scrambling is nested (Owen type) and hash-based: in bit-reversed order, four rounds of
  `x += s_r` and `x ^= x · m_r` (`m_r` even) change each bit by a function of the less significant
  bits only, which in the original order is a flip of each digit decided by the more significant
  digits. The eight constants of a dimension are words 0 to 7 of element `d` of one reserved
  position, so `start=` with a generator in the same state continues a sequence. Scrambled points
  keep the net properties of the unscrambled ones.
- `latin_hypercube`: `x[i, d] = (π_d(i) + u_{i,d}) / n`, `u = 1/2` when `centered=True`. Stream 0
  holds the permutation keys, stream 1 the offsets.
- `discrepancy` returns the discrepancy itself (the square root of the closed-form squared
  discrepancy), with compensated row sums combined in row order.

## 7. Measured speed

Against numpy's Generator with PCG64 and SFC64, and scipy.stats.qmc for the point sets
(bench/cases/random.py; ratios of comparator time over pystat time against the faster
comparator, baselines in bench/baselines/random.json): uniform, integers and scalar draws 1.2 to
2.9 at one thread and 2.4 to 4.4 at ten; `permutation` 1.35 and 2.1; `choice` 3 to 6.7 and 3 to
7.7 (weighted with replacement the most); `sobol`, `halton` and `latin_hypercube` 3.1 to 4.7 and
4.4 to 12.5; `discrepancy` 1.8 and 6.

## 8. Accuracy

contracts/random.toml, measured by tests/random/test_random_accuracy.py against exact rationals:
uniform values lie on their grid; Halton points (unscrambled, and scrambled with the digit
permutations rebuilt from the generator's words) are correctly rounded; unscrambled Sobol points are
exact truncations to 53 bits; Latin hypercube points are within 2 ULP of `(π_d(i) + u) / n` (two
roundings); `discrepancy` is within ε times the condition number of the closed form,
`(|c| + |s| + |t|) / (2 D²)` for its constant, single-sum and double-sum terms. Integers,
permutations and unweighted choices are exact by construction; the probabilities realized by the
alias table of a weighted choice are not measured.
