// SPDX-License-Identifier: MIT
/**
 * @file
 * Sampling kernels.
 */

#include "random/sample.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>

namespace pyst::random {

namespace {

/** choice without replacement uses Floyd's algorithm when n is at least this many times k. */
constexpr std::int64_t kFloydRatio = 16;

/** Elements whose word 0 is generated together before the per-element work. */
constexpr std::int64_t kWordChunk = 1024;

/** Run `body(i, word0)` for every element of [0, n), in parallel blocks. */
template <class Body>
void each_element(const Draws& d, std::int64_t n, Body body) {
    for_blocks(n, [&](std::int64_t begin, std::int64_t end) {
        std::array<std::uint64_t, kWordChunk> words{};
        for (std::int64_t s = begin; s < end; s += kWordChunk) {
            std::int64_t m = std::min(kWordChunk, end - s);
            d.fill_first(static_cast<std::uint64_t>(s), m, words.data());
            for (std::int64_t k = 0; k < m; ++k) {
                body(s + k, words[static_cast<std::size_t>(k)]);
            }
        }
    });
}

/** A set of non-negative integers with room for `capacity` of them (open addressing). */
class TakenSet {
public:
    explicit TakenSet(std::int64_t capacity) {
        std::size_t size = 16;
        while (size < static_cast<std::size_t>(2 * capacity)) {
            size *= 2;
        }
        slots_.assign(size, -1);
        mask_ = size - 1;
    }

    /** Insert `v`; false when it was already present. */
    bool insert(std::int64_t v) {
        std::size_t h =
            static_cast<std::size_t>(static_cast<std::uint64_t>(v) * 0x9E3779B97F4A7C15ULL >> 20U) &
            mask_;
        while (slots_[h] != -1) {
            if (slots_[h] == v) {
                return false;
            }
            h = (h + 1) & mask_;
        }
        slots_[h] = v;
        return true;
    }

private:
    std::vector<std::int64_t> slots_;
    std::size_t mask_ = 0;
};

/** The number of bits b with 2^b >= n (0 for n <= 1). */
int ceil_log2(std::uint64_t n) {
    int b = 0;
    while (b < 63 && (std::uint64_t{1} << static_cast<unsigned>(b)) < n) {
        ++b;
    }
    return b;
}

/** A key and the index of its element. */
struct Keyed {
    std::uint64_t key;
    std::int64_t index;
};

/**
 * Order m keyed items by (key, index) with one counting pass and an insertion pass.
 *
 * The keys are uniform, so after their `skip` leading bits (equal within the items) the next
 * ceil(log2 m) bits spread them over about one item per bucket: a stable counting sort by those
 * bits leaves only items of the same bucket out of order, which an insertion pass over the whole
 * range puts right in expected O(m). Both passes are stable and the input comes in increasing
 * index order, so comparing keys alone gives the order by (key, index). `item(t)` gives input
 * item t; the indices in order go to `out`. `sorted` and `count` are scratch space.
 */
template <class Item>
void bucket_order(std::int64_t m, unsigned skip, Item item, Keyed* sorted, std::int64_t* out,
                  std::vector<std::uint32_t>& count) {
    int bits = ceil_log2(static_cast<std::uint64_t>(m));
    if (static_cast<unsigned>(bits) + skip > 64U) {
        bits = static_cast<int>(64U - skip);
    }
    std::size_t buckets = std::size_t{1} << static_cast<unsigned>(bits);
    // Bucket of a key: its `bits` bits after the leading `skip` (shifts below 64 only).
    auto bucket = [&](std::uint64_t k) -> std::size_t {
        return bits == 0
                   ? 0
                   : static_cast<std::size_t>((k << skip) >> (64U - static_cast<unsigned>(bits)));
    };
    count.assign(buckets + 1, 0);
    for (std::int64_t t = 0; t < m; ++t) {
        ++count[bucket(item(t).key) + 1];
    }
    for (std::size_t q = 0; q < buckets; ++q) {
        count[q + 1] += count[q];
    }
    for (std::int64_t t = 0; t < m; ++t) {
        Keyed e = item(t);
        sorted[count[bucket(e.key)]++] = e;
    }
    for (std::int64_t t = 1; t < m; ++t) {
        if (sorted[t].key < sorted[t - 1].key) {
            Keyed e = sorted[t];
            std::int64_t u = t;
            while (u > 0 && e.key < sorted[u - 1].key) {
                sorted[u] = sorted[u - 1];
                --u;
            }
            sorted[u] = e;
        }
    }
    for (std::int64_t t = 0; t < m; ++t) {
        out[t] = sorted[t].index;
    }
}

/** Leading key bits of the parallel first pass of random_order. */
constexpr unsigned kTopBits = 10;

// The 256-layer ziggurat tables of the normal and exponential densities (unnormalized,
// decreasing on x >= 0): edges x, densities y = f(x) and layer heights y[i + 1] - y[i]. They are
// computed in 60-digit arithmetic with the closure condition solved for the base edge r, and
// rounded once, so every layer x[i] h[i] has the common area v to a few units of rounding, which
// makes the sampled density exact to that level. Heights taken as differences of the rounded y
// would be off by up to 90 ε near the top layer, and an edge recurrence in double precision drifts
// by 1e-13; the closure condition itself is satisfied only if r and v are known to full precision.
#include "random/ziggurat_table.inc"

/** The tables of a 256-layer ziggurat. */
struct Ziggurat {
    const std::array<double, 257>& x;
    const std::array<double, 257>& y;
    const std::array<double, 256>& height;
};

constexpr Ziggurat kNormalZiggurat{kZigguratNormalX, kZigguratNormalY, kZigguratNormalHeight};
constexpr Ziggurat kExponentialZiggurat{kZigguratExponentialX, kZigguratExponentialY,
                                        kZigguratExponentialHeight};

} // namespace

void fill_uniform(const Draws& d, std::int64_t n, double* out) {
    for_blocks(n, [&](std::int64_t begin, std::int64_t end) {
        std::array<std::uint64_t, kWordChunk> words{};
        for (std::int64_t s = begin; s < end; s += kWordChunk) {
            std::int64_t m = std::min(kWordChunk, end - s);
            d.fill_first(static_cast<std::uint64_t>(s), m, words.data());
            for (std::int64_t k = 0; k < m; ++k) {
                out[s + k] = unit_double(words[static_cast<std::size_t>(k)]);
            }
        }
    });
}

void fill_uniform(const Draws& d, std::int64_t n, float* out) {
    for_blocks(n, [&](std::int64_t begin, std::int64_t end) {
        std::array<std::uint64_t, kWordChunk> words{};
        for (std::int64_t s = begin; s < end; s += kWordChunk) {
            std::int64_t m = std::min(kWordChunk, end - s);
            d.fill_first(static_cast<std::uint64_t>(s), m, words.data());
            for (std::int64_t k = 0; k < m; ++k) {
                out[s + k] = unit_float(words[static_cast<std::size_t>(k)]);
            }
        }
    });
}

std::uint64_t bounded(const Draws& d, std::uint64_t i, std::uint64_t word0, std::uint64_t range) {
    unsigned __int128 m = static_cast<unsigned __int128>(word0) * range;
    auto low = static_cast<std::uint64_t>(m);
    if (low < range) {
        std::uint64_t threshold = (0 - range) % range;
        std::uint64_t k = 1;
        while (low < threshold) {
            m = static_cast<unsigned __int128>(d.extra(i, k++)) * range;
            low = static_cast<std::uint64_t>(m);
        }
    }
    return static_cast<std::uint64_t>(m >> 64U);
}

template <class T>
void fill_integers(const Draws& d, std::int64_t n, const std::int64_t* low, std::int64_t low_step,
                   const std::int64_t* high, std::int64_t high_step, T* out) {
    if (low_step == 0 && high_step == 0) {
        // One range for every element: the bounds stay in registers.
        auto lo = static_cast<std::uint64_t>(*low);
        std::uint64_t range = static_cast<std::uint64_t>(*high) - lo;
        each_element(d, n, [&](std::int64_t i, std::uint64_t w) {
            out[i] = static_cast<T>(static_cast<std::int64_t>(
                lo + bounded(d, static_cast<std::uint64_t>(i), w, range)));
        });
        return;
    }
    each_element(d, n, [&](std::int64_t i, std::uint64_t w) {
        auto lo = static_cast<std::uint64_t>(low[i * low_step]);
        std::uint64_t range = static_cast<std::uint64_t>(high[i * high_step]) - lo;
        out[i] = static_cast<T>(
            static_cast<std::int64_t>(lo + bounded(d, static_cast<std::uint64_t>(i), w, range)));
    });
}

template void fill_integers(const Draws&, std::int64_t, const std::int64_t*, std::int64_t,
                            const std::int64_t*, std::int64_t, std::int64_t*);
template void fill_integers(const Draws&, std::int64_t, const std::int64_t*, std::int64_t,
                            const std::int64_t*, std::int64_t, std::int32_t*);
template void fill_integers(const Draws&, std::int64_t, const std::int64_t*, std::int64_t,
                            const std::int64_t*, std::int64_t, std::uint8_t*);

void random_order(const Draws& d, std::uint64_t start, std::int64_t n, std::int64_t* out) {
    if (n <= 0) {
        return;
    }
    auto un = static_cast<std::size_t>(n);
    auto keys = std::make_unique_for_overwrite<std::uint64_t[]>(un);
    for_blocks(n, [&](std::int64_t begin, std::int64_t end) {
        d.fill_first(start + static_cast<std::uint64_t>(begin), end - begin, keys.get() + begin);
    });
    auto sorted = std::make_unique_for_overwrite<Keyed[]>(un);
    if (n < 2 * kBlockElements) {
        std::vector<std::uint32_t> count;
        bucket_order(
            n, 0, [&](std::int64_t t) { return Keyed{keys[static_cast<std::size_t>(t)], t}; },
            sorted.get(), out, count);
        return;
    }
    // Large orders: the leading kTopBits bits split the items into independent parts (per-block
    // histograms, so the stable scatter runs in parallel), and each part is ordered on its own.
    std::int64_t blocks = (n + kBlockElements - 1) / kBlockElements;
    std::size_t parts = std::size_t{1} << kTopBits;
    std::vector<std::int64_t> offset(static_cast<std::size_t>(blocks) * parts, 0);
    parallel_for(blocks, [&](std::int64_t blk) {
        std::int64_t* h = offset.data() + static_cast<std::size_t>(blk) * parts;
        for (std::int64_t t = blk * kBlockElements; t < std::min(n, (blk + 1) * kBlockElements);
             ++t) {
            ++h[keys[static_cast<std::size_t>(t)] >> (64U - kTopBits)];
        }
    });
    std::vector<std::int64_t> part_start(parts + 1, 0);
    std::int64_t total = 0;
    for (std::size_t q = 0; q < parts; ++q) {
        part_start[q] = total;
        for (std::int64_t blk = 0; blk < blocks; ++blk) {
            std::int64_t& c = offset[static_cast<std::size_t>(blk) * parts + q];
            std::int64_t here = c;
            c = total;
            total += here;
        }
    }
    part_start[parts] = total;
    auto split = std::make_unique_for_overwrite<Keyed[]>(un);
    parallel_for(blocks, [&](std::int64_t blk) {
        std::int64_t* at = offset.data() + static_cast<std::size_t>(blk) * parts;
        for (std::int64_t t = blk * kBlockElements; t < std::min(n, (blk + 1) * kBlockElements);
             ++t) {
            std::uint64_t k = keys[static_cast<std::size_t>(t)];
            split[static_cast<std::size_t>(at[k >> (64U - kTopBits)]++)] = {k, t};
        }
    });
    parallel_for(static_cast<std::int64_t>(parts), [&](std::int64_t q) {
        std::int64_t lo = part_start[static_cast<std::size_t>(q)];
        std::int64_t m = part_start[static_cast<std::size_t>(q) + 1] - lo;
        std::vector<std::uint32_t> count;
        bucket_order(
            m, kTopBits, [&](std::int64_t t) { return split[static_cast<std::size_t>(lo + t)]; },
            sorted.get() + lo, out + lo, count);
    });
}

void random_order_prefix(const Draws& d, std::int64_t n, std::int64_t k, std::int64_t* out) {
    if (k * kFloydRatio <= n) {
        // Floyd's algorithm: step j (n - k <= j < n) draws t in [0, j] from element j's words
        // and takes t, or j when t is already taken. The k items are then shuffled by
        // Fisher-Yates with the words of stream 1 (element i for the swap at position i). Both
        // passes are serial and use fixed words, so the result is a uniform ordered sample that
        // does not depend on the thread count, in O(k).
        std::vector<std::uint64_t> words(static_cast<std::size_t>(k));
        auto first = static_cast<std::uint64_t>(n - k);
        d.fill_first(first, k, words.data());
        TakenSet taken(k);
        for (std::int64_t s = 0; s < k; ++s) {
            std::uint64_t j = first + static_cast<std::uint64_t>(s);
            auto t =
                static_cast<std::int64_t>(bounded(d, j, words[static_cast<std::size_t>(s)], j + 1));
            auto sj = static_cast<std::int64_t>(j);
            out[s] = taken.insert(t) ? t : (taken.insert(sj), sj);
        }
        Draws order = d;
        order.stream = 1;
        order.fill_first(0, k, words.data());
        for (std::int64_t i = k - 1; i > 0; --i) {
            auto ui = static_cast<std::uint64_t>(i);
            auto j = static_cast<std::int64_t>(
                bounded(order, ui, words[static_cast<std::size_t>(i)], ui + 1));
            std::swap(out[i], out[j]);
        }
        return;
    }
    // Partial Fisher-Yates over the identity: the swap at position i < k takes a position in
    // [i, n) from element i's words. Serial with fixed words, O(n + k).
    std::vector<std::int64_t> items(static_cast<std::size_t>(n));
    std::iota(items.begin(), items.end(), std::int64_t{0});
    std::vector<std::uint64_t> words(static_cast<std::size_t>(k));
    d.fill_first(0, k, words.data());
    for (std::int64_t i = 0; i < k; ++i) {
        auto ui = static_cast<std::uint64_t>(i);
        auto j = i + static_cast<std::int64_t>(bounded(d, ui, words[static_cast<std::size_t>(i)],
                                                       static_cast<std::uint64_t>(n - i)));
        std::swap(items[static_cast<std::size_t>(i)], items[static_cast<std::size_t>(j)]);
        out[i] = items[static_cast<std::size_t>(i)];
    }
}

void weighted_order_prefix(const Draws& d, const double* p, std::int64_t n, std::int64_t k,
                           std::int64_t* out) {
    std::vector<std::pair<double, std::int64_t>> v(static_cast<std::size_t>(n));
    each_element(d, n, [&](std::int64_t j, std::uint64_t w) {
        double e = -std::log(unit_double_open_low(w));
        v[static_cast<std::size_t>(j)] = {
            p[j] > 0 ? e / p[j] : std::numeric_limits<double>::infinity(), j};
    });
    std::nth_element(v.begin(), v.begin() + k, v.end());
    std::sort(v.begin(), v.begin() + k);
    for (std::int64_t j = 0; j < k; ++j) {
        out[j] = v[static_cast<std::size_t>(j)].second;
    }
}

AliasTable alias_table(const double* p, std::int64_t n) {
    // Vose's construction with work lists processed in index order.
    AliasTable t;
    auto un = static_cast<std::size_t>(n);
    t.threshold.assign(un, ~std::uint64_t{0});
    t.alias.resize(un);
    std::vector<double> q(un);
    std::vector<std::int64_t> small;
    std::vector<std::int64_t> large;
    for (std::int64_t j = 0; j < n; ++j) {
        q[static_cast<std::size_t>(j)] = p[j] * static_cast<double>(n);
        t.alias[static_cast<std::size_t>(j)] = j;
        (q[static_cast<std::size_t>(j)] < 1.0 ? small : large).push_back(j);
    }
    std::size_t s = 0;
    std::size_t l = 0;
    while (s < small.size() && l < large.size()) {
        std::int64_t a = small[s++];
        std::int64_t b = large[l];
        auto ua = static_cast<std::size_t>(a);
        auto ub = static_cast<std::size_t>(b);
        t.threshold[ua] = static_cast<std::uint64_t>(std::ldexp(q[ua], 64));
        t.alias[ua] = b;
        q[ub] = (q[ub] + q[ua]) - 1.0;
        if (q[ub] < 1.0) {
            ++l;
            small.push_back(b);
        }
    }
    // Columns left in either list are full (their probability is 1 up to rounding).
    return t;
}

void fill_alias(const Draws& d, const AliasTable& table, std::int64_t count, std::int64_t* out) {
    auto n = static_cast<std::uint64_t>(table.alias.size());
    each_element(d, count, [&](std::int64_t i, std::uint64_t w) {
        unsigned __int128 m = static_cast<unsigned __int128>(w) * n;
        auto column = static_cast<std::size_t>(m >> 64U);
        auto low = static_cast<std::uint64_t>(m);
        out[i] =
            low < table.threshold[column] ? static_cast<std::int64_t>(column) : table.alias[column];
    });
}

double standard_normal(ElementWords& words) {
    const Ziggurat& z = kNormalZiggurat;
    for (;;) {
        std::uint64_t w = words.next();
        std::size_t layer = w & 255U;
        bool negative = ((w >> 8U) & 1U) != 0;
        double x = unit_double(w) * z.x[layer];
        if (x < z.x[layer + 1]) {
            return negative ? -x : x;
        }
        if (layer == 0) {
            // Tail beyond r (Marsaglia's method).
            double r = z.x[1];
            double a = 0;
            double b = 0;
            do {
                a = -std::log(unit_double_open_low(words.next())) / r;
                b = -std::log(unit_double_open_low(words.next()));
            } while (b + b < a * a);
            return negative ? -(r + a) : r + a;
        }
        double y = z.y[layer] + unit_double(words.next()) * z.height[layer];
        if (y < std::exp(-0.5 * x * x)) {
            return negative ? -x : x;
        }
    }
}

double standard_exponential(ElementWords& words) {
    const Ziggurat& z = kExponentialZiggurat;
    for (;;) {
        std::uint64_t w = words.next();
        std::size_t layer = w & 255U;
        double x = unit_double(w) * z.x[layer];
        if (x < z.x[layer + 1]) {
            return x;
        }
        if (layer == 0) {
            return z.x[1] - std::log(unit_double_open_low(words.next()));
        }
        double y = z.y[layer] + unit_double(words.next()) * z.height[layer];
        if (y < std::exp(-x)) {
            return x;
        }
    }
}

double standard_gamma(ElementWords& words, double shape) {
    if (shape < 1.0) {
        // Gamma(a) = Gamma(a + 1) * U^(1/a).
        double g = standard_gamma(words, shape + 1.0);
        return g * std::pow(unit_double_open_low(words.next()), 1.0 / shape);
    }
    // Marsaglia and Tsang.
    double d = shape - 1.0 / 3.0;
    double c = 1.0 / std::sqrt(9.0 * d);
    for (;;) {
        double x = standard_normal(words);
        double v = 1.0 + c * x;
        if (v <= 0.0) {
            continue;
        }
        v = v * v * v;
        double u = unit_double_open_low(words.next());
        double x2 = x * x;
        if (u < 1.0 - 0.0331 * x2 * x2 || std::log(u) < 0.5 * x2 + d * (1.0 - v + std::log(v))) {
            return d * v;
        }
    }
}

void fill_normal(const Draws& d, std::int64_t n, double* out) {
    each_element(d, n, [&](std::int64_t i, std::uint64_t w) {
        ElementWords words(d, static_cast<std::uint64_t>(i), w);
        out[i] = standard_normal(words);
    });
}

void fill_exponential(const Draws& d, std::int64_t n, double* out) {
    each_element(d, n, [&](std::int64_t i, std::uint64_t w) {
        ElementWords words(d, static_cast<std::uint64_t>(i), w);
        out[i] = standard_exponential(words);
    });
}

void fill_gamma(const Draws& d, double shape, std::int64_t n, double* out) {
    each_element(d, n, [&](std::int64_t i, std::uint64_t w) {
        ElementWords words(d, static_cast<std::uint64_t>(i), w);
        out[i] = standard_gamma(words, shape);
    });
}

} // namespace pyst::random
