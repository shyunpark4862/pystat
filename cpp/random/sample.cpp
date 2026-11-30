// SPDX-License-Identifier: MIT
/**
 * @file
 * Sampling kernels.
 */

#include "random/sample.hpp"

#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <type_traits>
#include <utility>

namespace pyst::random {

namespace {

/** choice without replacement uses Floyd's algorithm when n is at least this many times k. */
constexpr std::int64_t kFloydRatio = 16;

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
 * item t; `emit(t, index)` receives the index at place t of the order. `sorted` and `count` are
 * scratch space.
 */
template <class Item, class Emit>
void bucket_order(std::int64_t m, unsigned skip, Item item, Keyed* sorted, Emit emit,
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
        emit(t, sorted[t].index);
    }
}

/** Leading key bits of the first pass of key_order. */
constexpr unsigned kOrderTopBits = 8;

/**
 * Orders from this many items on are split by their leading kOrderTopBits key bits first, so that
 * the counting sort of every part works in the level 1 cache. Measured on the target machine: 7%
 * faster at 125 000 items, 10% slower at 12 500, where the counts fit without the split.
 */
constexpr std::int64_t kOrderSplitItems = std::int64_t{1} << 15;

/**
 * Scratch space of key_order for orders of up to `n` items, kept across the orders of a block.
 * The arrays are left uninitialized: clearing them would cost as much as a short order.
 */
struct OrderScratch {
    explicit OrderScratch(std::int64_t n)
        : keys(std::make_unique_for_overwrite<std::uint64_t[]>(static_cast<std::size_t>(n))),
          split(n >= kOrderSplitItems
                    ? std::make_unique_for_overwrite<Keyed[]>(static_cast<std::size_t>(n))
                    : nullptr),
          sorted(std::make_unique_for_overwrite<Keyed[]>(static_cast<std::size_t>(n))) {}

    std::unique_ptr<std::uint64_t[]> keys;
    std::unique_ptr<Keyed[]> split, sorted;
    std::vector<std::uint32_t> count, part;
};

/**
 * `emit(t, index)` for the order of keys[0 .. n) by (key, index), on this thread. Splitting by the
 * leading bits is a stable partition and every part is ordered by bucket_order, so the order is
 * the same either way.
 */
template <class Emit>
void key_order(const std::uint64_t* keys, std::int64_t n, OrderScratch& s, Emit emit) {
    if (n < kOrderSplitItems) {
        bucket_order(
            n, 0, [&](std::int64_t t) { return Keyed{keys[static_cast<std::size_t>(t)], t}; },
            s.sorted.get(), emit, s.count);
        return;
    }
    constexpr std::size_t parts = std::size_t{1} << kOrderTopBits;
    auto top = [](std::uint64_t k) {
        return static_cast<std::size_t>(k >> (64U - kOrderTopBits));
    };
    s.part.assign(parts + 1, 0);
    for (std::int64_t t = 0; t < n; ++t) {
        ++s.part[top(keys[static_cast<std::size_t>(t)]) + 1];
    }
    for (std::size_t q = 0; q < parts; ++q) {
        s.part[q + 1] += s.part[q];
    }
    // part[q] advances to the end of part q, which is where part q + 1 starts.
    for (std::int64_t t = 0; t < n; ++t) {
        std::uint64_t k = keys[static_cast<std::size_t>(t)];
        s.split[s.part[top(k)]++] = {k, t};
    }
    std::int64_t lo = 0;
    for (std::size_t q = 0; q < parts; ++q) {
        auto hi = static_cast<std::int64_t>(s.part[q]);
        bucket_order(
            hi - lo, kOrderTopBits,
            [&](std::int64_t t) { return s.split[static_cast<std::size_t>(lo + t)]; },
            s.sorted.get() + lo, [&](std::int64_t t, std::int64_t i) { emit(lo + t, i); }, s.count);
        lo = hi;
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

template <class T>
void fill_uniform(const Draws& d, std::int64_t n, T* out) {
    if constexpr (std::is_same_v<T, float>) {
        each_half(d, n, [&](std::int64_t i, std::uint32_t h) { out[i] = unit_float(h); });
    } else {
        each_element(d, 0, n, [&](std::int64_t i, std::uint64_t w) { out[i] = unit_double(w); });
    }
}

template void fill_uniform(const Draws&, std::int64_t, double*);
template void fill_uniform(const Draws&, std::int64_t, float*);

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

std::uint32_t bounded32(const Draws& d, std::uint64_t i, std::uint32_t half0, std::uint64_t range) {
    std::uint64_t m = static_cast<std::uint64_t>(half0) * range;
    auto low = static_cast<std::uint32_t>(m);
    if (low < range) {
        std::uint64_t threshold = ((std::uint64_t{1} << 32U) - range) % range;
        std::uint64_t k = 1;
        while (low < threshold) {
            m = static_cast<std::uint64_t>(d.half_extra(i, k++)) * range;
            low = static_cast<std::uint32_t>(m);
        }
    }
    return static_cast<std::uint32_t>(m >> 32U);
}

template <class T>
void fill_integers(const Draws& d, std::int64_t n, const std::int64_t* low, std::int64_t low_step,
                   const std::int64_t* high, std::int64_t high_step, T* out) {
    // 32-bit outputs take half a word per element (docs/design/random.md section 2).
    constexpr bool half = sizeof(T) == 4;
    auto each = [&](auto body) {
        if constexpr (half) {
            each_half(d, n, body);
        } else {
            each_element(d, 0, n, body);
        }
    };
    auto draw = [&](std::int64_t i, auto w, std::uint64_t range) -> std::uint64_t {
        if constexpr (half) {
            return bounded32(d, static_cast<std::uint64_t>(i), w, range);
        } else {
            return bounded(d, static_cast<std::uint64_t>(i), w, range);
        }
    };
    if (low_step == 0 && high_step == 0) {
        // One range for every element: the bounds stay in registers.
        auto lo = static_cast<std::uint64_t>(*low);
        std::uint64_t range = static_cast<std::uint64_t>(*high) - lo;
        each([&](std::int64_t i, auto w) {
            out[i] = static_cast<T>(static_cast<std::int64_t>(lo + draw(i, w, range)));
        });
        return;
    }
    each([&](std::int64_t i, auto w) {
        auto lo = static_cast<std::uint64_t>(low[i * low_step]);
        std::uint64_t range = static_cast<std::uint64_t>(high[i * high_step]) - lo;
        out[i] = static_cast<T>(static_cast<std::int64_t>(lo + draw(i, w, range)));
    });
}

template void fill_integers(const Draws&, std::int64_t, const std::int64_t*, std::int64_t,
                            const std::int64_t*, std::int64_t, std::int64_t*);
template void fill_integers(const Draws&, std::int64_t, const std::int64_t*, std::int64_t,
                            const std::int64_t*, std::int64_t, std::int32_t*);
template void fill_integers(const Draws&, std::int64_t, const std::int64_t*, std::int64_t,
                            const std::int64_t*, std::int64_t, std::uint8_t*);

namespace {

/**
 * `emit(t, i)` for every place t of the order of elements start .. start + n by their keys,
 * with i in [0, n): calls for different places may run on different threads.
 */
template <class Emit>
void ordered(const Draws& d, std::uint64_t start, std::int64_t n, Emit emit) {
    if (n <= 0) {
        return;
    }
    auto un = static_cast<std::size_t>(n);
    auto keys = std::make_unique_for_overwrite<std::uint64_t[]>(un);
    parallel_blocks(n, kBlockElements, [&](std::int64_t, std::int64_t begin, std::int64_t end) {
        d.fill_first(start + static_cast<std::uint64_t>(begin), end - begin, keys.get() + begin);
    });
    auto sorted = std::make_unique_for_overwrite<Keyed[]>(un);
    if (n < 2 * kBlockElements) {
        std::vector<std::uint32_t> count;
        bucket_order(
            n, 0, [&](std::int64_t t) { return Keyed{keys[static_cast<std::size_t>(t)], t}; },
            sorted.get(), emit, count);
        return;
    }
    // Large orders: the leading kTopBits bits split the items into independent parts (per-block
    // histograms, so the stable scatter runs in parallel), and each part is ordered on its own.
    std::size_t parts = std::size_t{1} << kTopBits;
    auto split = std::make_unique_for_overwrite<Keyed[]>(un);
    auto top = [&](std::int64_t t) {
        return keys[static_cast<std::size_t>(t)] >> (64U - kTopBits);
    };
    std::vector<std::size_t> part_start = parallel_stable_partition<std::int64_t>(
        n, kBlockElements, parts, top, top, [&](std::int64_t t, std::int64_t at) {
            split[static_cast<std::size_t>(at)] = {keys[static_cast<std::size_t>(t)], t};
        });
    parallel_for(static_cast<std::int64_t>(parts), [&](std::int64_t q) {
        auto lo = static_cast<std::int64_t>(part_start[static_cast<std::size_t>(q)]);
        auto m = static_cast<std::int64_t>(part_start[static_cast<std::size_t>(q) + 1]) - lo;
        std::vector<std::uint32_t> count;
        bucket_order(
            m, kTopBits, [&](std::int64_t t) { return split[static_cast<std::size_t>(lo + t)]; },
            sorted.get() + lo, [&](std::int64_t t, std::int64_t i) { emit(lo + t, i); }, count);
    });
}

} // namespace

void random_order(const Draws& d, std::uint64_t start, std::int64_t n, std::int64_t* out) {
    ordered(d, start, n, [out](std::int64_t t, std::int64_t i) { out[t] = i; });
}

void shuffle_lanes(const Draws& d, std::int64_t lanes, std::int64_t n, std::int64_t size,
                   const char* src, char* dst) {
    if (lanes <= 0 || n <= 0) {
        return;
    }
    if (n == 1) {
        // A lane of one item has one order, whatever its key.
        std::memcpy(dst, src, static_cast<std::size_t>(lanes * size));
        return;
    }
    // Item i of a lane moves to place t: copied as one word W, or as `size` bytes (W void, as
    // with_unit_word gives for sizes other than an element's).
    auto run = [&]<class W>() {
        // The mover of a lane holds its pointers by value, so that they stay in registers while
        // the items are stored.
        auto mover = [&](std::int64_t lane) {
            const std::int64_t bytes = size;
            const char* from = src + lane * n * bytes;
            char* to = dst + lane * n * bytes;
            return [=](std::int64_t t, std::int64_t i) {
                if constexpr (std::is_void_v<W>) {
                    std::memcpy(to + t * bytes, from + i * bytes, static_cast<std::size_t>(bytes));
                } else {
                    std::memcpy(reinterpret_cast<W*>(to) + t, reinterpret_cast<const W*>(from) + i,
                                sizeof(W));
                }
            };
        };
        if (n >= 2 * kBlockElements) {
            // Lanes this long are ordered one after the other, each in parallel, the items moved
            // as their places are found.
            for (std::int64_t lane = 0; lane < lanes; ++lane) {
                ordered(d, static_cast<std::uint64_t>(lane * n), n, mover(lane));
            }
            return;
        }
        if (lanes == 1) {
            // One shorter lane: ordered on this thread, the items moved in parallel blocks that
            // count bytes, in units of 8-byte elements.
            std::vector<std::int64_t> idx(static_cast<std::size_t>(n));
            random_order(d, 0, n, idx.data());
            auto move = mover(0);
            parallel_blocks(
                n, std::max<std::int64_t>(1, kBlockElements * 8 / size),
                [&](std::int64_t, std::int64_t begin, std::int64_t end) {
                    for (std::int64_t t = begin; t < end; ++t) {
                        move(t, idx[static_cast<std::size_t>(t)]);
                    }
                },
                (kSerialElements * 8 + size - 1) / size);
            return;
        }
        // Every lane draws from its own place in the stream, so the blocks only split the work;
        // the lanes of a block share their scratch space.
        const std::int64_t per = std::max<std::int64_t>(1, kBlockElements / n);
        parallel_blocks(
            lanes, per,
            [&](std::int64_t, std::int64_t begin, std::int64_t end) {
                OrderScratch s(n);
                for (std::int64_t lane = begin; lane < end; ++lane) {
                    d.fill_first(static_cast<std::uint64_t>(lane * n), n, s.keys.get());
                    key_order(s.keys.get(), n, s, mover(lane));
                }
            },
            1);
    };
    with_unit_word(size, run);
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

namespace {

/** The key E / p of an item with weight p whose word 0 is w (E = -log u, u in (0, 1]). */
inline double weighted_key(double p, std::uint64_t w) {
    double e = -std::log(unit_double_open_low(w));
    return p > 0 ? e / p : std::numeric_limits<double>::infinity();
}

/** The first k of the keyed items v in the order of (key, index), into out. */
void key_prefix(std::vector<std::pair<double, std::int64_t>>& v, std::int64_t k,
                std::int64_t* out) {
    std::nth_element(v.begin(), v.begin() + k, v.end());
    std::sort(v.begin(), v.begin() + k);
    for (std::int64_t j = 0; j < k; ++j) {
        out[j] = v[static_cast<std::size_t>(j)].second;
    }
}

/** Weighted orders of at least this many items, of at most 1/kFilterRatio of them, filter. */
constexpr std::int64_t kFilterItems = 2048;
constexpr std::int64_t kFilterRatio = 8;

/** Most items of the sample that sets the filter's threshold (at least 512, or n / 32). */
constexpr std::int64_t kSampleKeys = std::int64_t{1} << 16;

} // namespace

void weighted_order_prefix(const Draws& d, const double* p, std::int64_t n, std::int64_t k,
                           std::int64_t* out) {
    if (n < kFilterItems || k * kFilterRatio > n) {
        std::vector<std::pair<double, std::int64_t>> v(static_cast<std::size_t>(n));
        each_element(d, 0, n, [&](std::int64_t j, std::uint64_t w) {
            v[static_cast<std::size_t>(j)] = {weighted_key(p[j], w), j};
        });
        key_prefix(v, k, out);
        return;
    }
    // Only the items whose key can be at most a threshold T get a logarithm. With a = 1 - u
    // (exact), a <= -log u <= a / u bounds every key: an item whose key K is at most T has
    // a <= T p, and an item with a <= T p u has K <= T. Both tests take margins of 2^-45 against
    // the rounding of the products and of the key, so that the first never misses an item and
    // the second never counts one wrongly. When at least k items pass the second test, the k
    // smallest keys are at most T and all of them, with every key tied with the k-th, pass the
    // first: ordering the items that pass it gives the same prefix as ordering all of them.
    constexpr double kUp = 1 + 0x1.0p-45;
    constexpr double kDown = 1 - 0x1.0p-45;
    // T from the upper bounds a / (u p) of the keys of a sample of whole Philox blocks spread
    // over the items: a rank above the expected one by three standard deviations, doubled until
    // enough items pass. Any T gives the same result; this one makes few items pass the first
    // test.
    std::int64_t target = std::min(kSampleKeys, std::max<std::int64_t>(512, n / 32));
    std::int64_t step = std::max<std::int64_t>(4, 4 * n / target / 4 * 4);
    std::vector<double> sample;
    for (std::int64_t j0 = 0; j0 + 4 <= n; j0 += step) {
        Block b = d.block(0, static_cast<std::uint64_t>(j0) >> 2U);
        for (std::int64_t l = 0; l < 4; ++l) {
            if (p[j0 + l] > 0) {
                double u = unit_double_open_low(b[static_cast<std::size_t>(l)]);
                sample.push_back((1 - u) / (u * p[j0 + l]));
            }
        }
    }
    auto m = static_cast<std::int64_t>(sample.size());
    double expected = static_cast<double>(k) * static_cast<double>(m) / static_cast<double>(n);
    auto rank = static_cast<std::int64_t>(std::ceil(expected + 3 * std::sqrt(expected) + 3));
    std::int64_t blocks = (n + kBlockElements - 1) / kBlockElements;
    std::vector<std::vector<std::pair<std::int64_t, std::uint64_t>>> found(
        static_cast<std::size_t>(blocks));
    std::vector<std::int64_t> sure(static_cast<std::size_t>(blocks));
    for (;; rank *= 2) {
        double t = std::numeric_limits<double>::infinity();
        if (rank <= m) {
            std::nth_element(sample.begin(), sample.begin() + (rank - 1), sample.end());
            t = sample[static_cast<std::size_t>(rank - 1)];
        }
        parallel_blocks(n, kBlockElements,
                        [&](std::int64_t b, std::int64_t begin, std::int64_t end) {
                            auto& list = found[static_cast<std::size_t>(b)];
                            list.clear();
                            std::int64_t count = 0;
                            std::array<std::uint64_t, kWordChunk> words{};
                            for (std::int64_t s = begin; s < end; s += kWordChunk) {
                                std::int64_t len = std::min(kWordChunk, end - s);
                                d.fill_first(static_cast<std::uint64_t>(s), len, words.data());
                                for (std::int64_t i = 0; i < len; ++i) {
                                    std::uint64_t w = words[static_cast<std::size_t>(i)];
                                    double u = unit_double_open_low(w);
                                    double a = 1 - u;
                                    double tp = t * p[s + i];
                                    bool positive = p[s + i] > 0;
                                    count += positive && a <= tp * u * kDown ? 1 : 0;
                                    if (positive && a <= tp * kUp) {
                                        list.emplace_back(s + i, w);
                                    }
                                }
                            }
                            sure[static_cast<std::size_t>(b)] = count;
                        });
        std::int64_t passed = 0;
        for (std::int64_t c : sure) {
            passed += c;
        }
        if (passed >= k) {
            break;
        }
    }
    std::vector<std::pair<double, std::int64_t>> v;
    for (const auto& list : found) {
        for (auto [j, w] : list) {
            v.emplace_back(weighted_key(p[j], w), j);
        }
    }
    key_prefix(v, k, out);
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
    each_element(d, 0, count, [&](std::int64_t i, std::uint64_t w) {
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
    each_element(d, 0, n, [&](std::int64_t i, std::uint64_t w) {
        ElementWords words(d, static_cast<std::uint64_t>(i), w);
        out[i] = standard_normal(words);
    });
}

void fill_exponential(const Draws& d, std::int64_t n, double* out) {
    each_element(d, 0, n, [&](std::int64_t i, std::uint64_t w) {
        ElementWords words(d, static_cast<std::uint64_t>(i), w);
        out[i] = standard_exponential(words);
    });
}

void fill_gamma(const Draws& d, double shape, std::int64_t n, double* out) {
    each_element(d, 0, n, [&](std::int64_t i, std::uint64_t w) {
        ElementWords words(d, static_cast<std::uint64_t>(i), w);
        out[i] = standard_gamma(words, shape);
    });
}

} // namespace pyst::random
