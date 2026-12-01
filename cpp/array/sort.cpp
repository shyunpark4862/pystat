// SPDX-License-Identifier: MIT
/**
 * @file
 * Radix sorting of real values through order-preserving unsigned keys.
 *
 * A key is the value's bit pattern mapped so that unsigned order is the order of the values:
 * integers flip their sign bit; floats flip their sign bit when positive and every bit when
 * negative (Knuth, The Art of Computer Programming, vol. 3, 2nd ed. 1998, section 5.2.5, and the
 * usual IEEE 754 trick of Herf, Radix Tricks, 2001). Keys are sorted by bytes, least significant
 * first, each pass a stable counting scatter; a pass whose byte is the same in every key is
 * skipped. Large inputs count and scatter fixed blocks in parallel, with each block's offsets per
 * bucket taken in block order, which yields the same sorted sequence as the serial pass.
 *
 * Three cheaper paths come first. Values already in order, either way, are kept or reversed after
 * one check that stops at the first chunk out of order. Keys that take few values (at most a
 * sixteenth of their number, and 2048) are counted in a hash table and written as runs; the table
 * gives up at the first key beyond that number. Up to some 10^4 keys of evenly spread values are
 * distributed over buckets of equal width and sorted by insertion within them.
 */

#include "array/sort.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include "base/error.hpp"
#include "base/thread_pool.hpp"

namespace pyst {

namespace {

/** Below this many keys a comparison sort is cheaper than the passes of a radix sort. */
constexpr std::int64_t kSmallSort = 256;

/** From this many keys on, the radix passes run in parallel blocks. */
constexpr std::int64_t kParallelSort = std::int64_t{1} << 17;

/** From this many keys on, with more than one thread, the keys are sorted by sample_sort. */
constexpr std::int64_t kSampleSort = std::int64_t{1} << 15;

/** Keys per block of a parallel pass. */
constexpr std::int64_t kSortBlock = std::int64_t{1} << 16;

/**
 * Keys per block of the element passes around a parallel sort: at least 64 blocks, so that every
 * thread takes part, and at least 4096 keys each. The blocks depend on n alone.
 */
constexpr std::int64_t pass_block(std::int64_t n) {
    return std::max<std::int64_t>(4096, (n + 63) / 64);
}

template <class T>
using Key = std::conditional_t<sizeof(T) == 1, std::uint8_t,
                               std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>>;

/** The order-preserving bijection of values onto keys. */
template <class T>
constexpr Key<T> encode(T v) {
    using K = Key<T>;
    if constexpr (std::is_same_v<T, bool> || std::is_same_v<T, std::uint8_t>) {
        return static_cast<K>(v);
    } else if constexpr (std::is_integral_v<T>) {
        return static_cast<K>(std::bit_cast<K>(v) ^ (K{1} << (8 * sizeof(K) - 1)));
    } else {
        const K b = std::bit_cast<K>(v);
        const K sign = K{1} << (8 * sizeof(K) - 1);
        // Negative values flip every bit, others only the sign bit.
        const K mask = static_cast<K>(K{0} - (b >> (8 * sizeof(K) - 1))) | sign;
        return b ^ mask;
    }
}

template <class T>
T decode(Key<T> k) {
    using K = Key<T>;
    if constexpr (std::is_same_v<T, bool>) {
        return k != 0;
    } else if constexpr (std::is_same_v<T, std::uint8_t>) {
        return k;
    } else if constexpr (std::is_integral_v<T>) {
        return std::bit_cast<T>(static_cast<K>(k ^ (K{1} << (8 * sizeof(K) - 1))));
    } else {
        const K sign = K{1} << (8 * sizeof(K) - 1);
        const K mask = static_cast<K>((k >> (8 * sizeof(K) - 1)) - 1) | sign;
        return std::bit_cast<T>(static_cast<K>(k ^ mask));
    }
}

/**
 * The key by which argsort orders a value: zeros of either sign alike, every nan the largest key
 * (last in both directions), and the other keys complemented for a descending order.
 */
template <class T>
Key<T> rank_key(T v, bool descending) {
    using K = Key<T>;
    if constexpr (std::is_floating_point_v<T>) {
        if (std::isnan(v)) {
            return std::numeric_limits<K>::max();
        }
        if (v == T{0}) {
            v = T{0};
        }
    }
    K k = encode(v);
    return descending ? static_cast<K>(~k) : k;
}

template <class K>
constexpr std::uint32_t digit(K k, int pass) {
    return static_cast<std::uint32_t>((k >> (8 * pass)) & 0xFF);
}

/**
 * Radix sort of n keys `k` (and the indices `v` with them when Pairs) on the calling thread,
 * with `kt` and `vt` as scratch space. One read counts the bytes of every pass.
 */
template <class K, bool Pairs>
void radix_serial(K* k, K* kt, std::int64_t* v, std::int64_t* vt, std::int64_t n) {
    constexpr int kPasses = sizeof(K);
    std::array<std::array<std::int64_t, 256>, kPasses> count{};
    for (std::int64_t i = 0; i < n; ++i) {
        const K x = k[i];
        for (int d = 0; d < kPasses; ++d) {
            ++count[static_cast<std::size_t>(d)][digit(x, d)];
        }
    }
    K* src = k;
    K* dst = kt;
    std::int64_t* vs = v;
    std::int64_t* vd = vt;
    for (int d = 0; d < kPasses; ++d) {
        auto& c = count[static_cast<std::size_t>(d)];
        if (c[digit(src[0], d)] == n) {
            continue;
        }
        std::array<std::int64_t, 256> offset;
        std::int64_t running = 0;
        for (std::size_t b = 0; b < 256; ++b) {
            offset[b] = running;
            running += c[b];
        }
        for (std::int64_t i = 0; i < n; ++i) {
            const K x = src[i];
            const std::int64_t p = offset[digit(x, d)]++;
            dst[p] = x;
            if constexpr (Pairs) {
                vd[p] = vs[i];
            }
        }
        std::swap(src, dst);
        std::swap(vs, vd);
    }
    if (src != k) {
        std::memcpy(k, src, static_cast<std::size_t>(n) * sizeof(K));
        if constexpr (Pairs) {
            std::memcpy(v, vs, static_cast<std::size_t>(n) * sizeof(std::int64_t));
        }
    }
}

/** The same in parallel: every pass counts and scatters fixed blocks of keys. */
template <class K, bool Pairs>
void radix_parallel(K* k, K* kt, std::int64_t* v, std::int64_t* vt, std::int64_t n) {
    constexpr int kPasses = sizeof(K);
    constexpr std::int64_t block = kSortBlock;
    const std::int64_t blocks = (n + block - 1) / block;
    std::vector<std::array<std::int64_t, 256>> count(static_cast<std::size_t>(blocks));
    K* src = k;
    K* dst = kt;
    std::int64_t* vs = v;
    std::int64_t* vd = vt;
    for (int d = 0; d < kPasses; ++d) {
        parallel_for(blocks, [&](std::int64_t b) {
            auto& c = count[static_cast<std::size_t>(b)];
            c.fill(0);
            const std::int64_t last = std::min(n, (b + 1) * block);
            for (std::int64_t i = b * block; i < last; ++i) {
                ++c[digit(src[i], d)];
            }
        });
        const std::uint32_t first = digit(src[0], d);
        std::int64_t same = 0;
        for (const auto& c : count) {
            same += c[first];
        }
        if (same == n) {
            continue;
        }
        std::int64_t running = 0;
        for (std::size_t bucket = 0; bucket < 256; ++bucket) {
            for (auto& c : count) {
                const std::int64_t here = c[bucket];
                c[bucket] = running;
                running += here;
            }
        }
        parallel_for(blocks, [&](std::int64_t b) {
            auto& offset = count[static_cast<std::size_t>(b)];
            const std::int64_t last = std::min(n, (b + 1) * block);
            for (std::int64_t i = b * block; i < last; ++i) {
                const K x = src[i];
                const std::int64_t p = offset[digit(x, d)]++;
                dst[p] = x;
                if constexpr (Pairs) {
                    vd[p] = vs[i];
                }
            }
        });
        std::swap(src, dst);
        std::swap(vs, vd);
    }
    if (src != k) {
        parallel_for(blocks, [&](std::int64_t b) {
            const std::int64_t first_key = b * block;
            const std::int64_t count_here = std::min(n, first_key + block) - first_key;
            std::memcpy(k + first_key, src + first_key,
                        static_cast<std::size_t>(count_here) * sizeof(K));
            if constexpr (Pairs) {
                std::memcpy(v + first_key, vs + first_key,
                            static_cast<std::size_t>(count_here) * sizeof(std::int64_t));
            }
        });
    }
}

/**
 * Most distinct keys the counting sort takes, for n keys: a sixteenth of them, at most 2048.
 * With more, the radix sort runs; the table gives up at the first key beyond the limit, so other
 * data pays for a few thousand keys at most, well below what their sort costs.
 */
constexpr std::int64_t few_distinct(std::int64_t n) {
    return std::min<std::int64_t>(2048, n / 16);
}

/** An open-addressing table of up to `limit` distinct keys and their counts. */
template <class K>
struct KeyCounts {
    int bits;
    std::int64_t limit;
    std::vector<K> key;
    std::vector<std::int64_t> count;
    std::int64_t distinct = 0;

    explicit KeyCounts(std::int64_t most) : limit(most) {
        // At least four slots per key, so that probes stay short.
        bits = 4;
        while ((std::int64_t{1} << bits) < 4 * most) {
            ++bits;
        }
        key.assign(std::size_t{1} << bits, K{});
        count.assign(std::size_t{1} << bits, 0);
    }

    /** Count the keys [begin, end); false when they hold more than `limit`. */
    bool add(const K* k, std::int64_t begin, std::int64_t end) {
        const std::size_t mask = (std::size_t{1} << bits) - 1;
        K* keys = key.data();
        std::int64_t* counts = count.data();
        for (std::int64_t i = begin; i < end; ++i) {
            const K x = k[i];
            // Fibonacci hashing: the high bits of the product mix every bit of the key.
            std::size_t h = static_cast<std::size_t>(
                (static_cast<std::uint64_t>(x) * 0x9E3779B97F4A7C15ULL) >> (64 - bits));
            while (counts[h] != 0 && keys[h] != x) {
                h = (h + 1) & mask;
            }
            if (counts[h] == 0) {
                if (++distinct > limit) {
                    return false;
                }
                keys[h] = x;
            }
            ++counts[h];
        }
        return true;
    }
};

/**
 * Sort n keys that take at most few_distinct(n) values by counting them; false, with the keys
 * unchanged, when they take more. Blocks count in parallel for large n, and the runs of equal
 * keys are written in parallel blocks of the output.
 */
template <class K>
bool sort_few_distinct(K* k, std::int64_t n) {
    const std::int64_t most = few_distinct(n);
    if (most < 1) {
        return false;
    }
    const bool parallel = n >= kParallelSort && num_threads() > 1;
    const std::int64_t per = parallel ? 4 * kSortBlock : n;
    const std::int64_t blocks = (n + per - 1) / per;
    std::vector<KeyCounts<K>> tables;
    tables.reserve(static_cast<std::size_t>(blocks));
    for (std::int64_t b = 0; b < blocks; ++b) {
        tables.emplace_back(most);
    }
    std::vector<char> fits(static_cast<std::size_t>(blocks), 0);
    parallel_blocks(
        n, per,
        [&](std::int64_t b, std::int64_t begin, std::int64_t end) {
            fits[static_cast<std::size_t>(b)] =
                tables[static_cast<std::size_t>(b)].add(k, begin, end);
        },
        parallel ? 0 : n + 1);
    std::vector<std::pair<K, std::int64_t>> runs;
    for (std::size_t b = 0; b < tables.size(); ++b) {
        if (fits[b] == 0) {
            return false;
        }
        for (std::size_t s = 0; s < tables[b].count.size(); ++s) {
            if (tables[b].count[s] != 0) {
                runs.emplace_back(tables[b].key[s], tables[b].count[s]);
            }
        }
    }
    std::sort(runs.begin(), runs.end());
    // Equal keys of different blocks join into one run.
    std::size_t m = 0;
    for (std::size_t r = 0; r < runs.size(); ++r) {
        if (m > 0 && runs[m - 1].first == runs[r].first) {
            runs[m - 1].second += runs[r].second;
        } else {
            runs[m++] = runs[r];
        }
    }
    if (static_cast<std::int64_t>(m) > most) {
        return false;
    }
    runs.resize(m);
    std::vector<std::int64_t> start(m + 1, 0);
    for (std::size_t r = 0; r < m; ++r) {
        start[r + 1] = start[r] + runs[r].second;
    }
    parallel_blocks(
        n, per,
        [&](std::int64_t, std::int64_t begin, std::int64_t end) {
            auto r = static_cast<std::size_t>(std::upper_bound(start.begin(), start.end(), begin) -
                                              start.begin() - 1);
            for (std::int64_t i = begin; i < end; ++r) {
                const std::int64_t stop = std::min(end, start[r + 1]);
                std::fill(k + i, k + stop, runs[r].first);
                i = stop;
            }
        },
        parallel ? 0 : n + 1);
    return true;
}

/** Most keys sort_by_buckets takes: beyond, the radix passes cost less per key. */
constexpr std::int64_t kBucketSort = std::int64_t{1} << 14;

/** Keys per bucket of sort_by_buckets on average, and the most it accepts in one bucket. */
constexpr std::int64_t kBucketDensity = 2;
constexpr std::uint32_t kBucketMost = 32;

/**
 * Sort the n keys k of values of type T (no nan) by distributing them over n / kBucketDensity
 * buckets of equal width in value and sorting by insertion within each (a bucket sort; Knuth,
 * vol. 3, section 5.2.5, exercise 30): a few passes over the keys where a radix sort makes one per
 * byte. A float's bucket is floor((x - lo) scale), which rounding keeps non-decreasing in x, and
 * an integer's is (x - lo) shifted right; so the buckets are in the order of the keys, and equal
 * keys share one. False, with the keys unchanged, when a bucket would hold more than kBucketMost
 * keys (values far from evenly spread) or the width is not finite (infinities).
 */
template <class T>
bool sort_by_buckets(Key<T>* k, std::int64_t n) {
    using K = Key<T>;
    K lo = k[0], hi = k[0];
    for (std::int64_t i = 1; i < n; ++i) {
        lo = std::min(lo, k[i]);
        hi = std::max(hi, k[i]);
    }
    const std::int64_t buckets = n / kBucketDensity;
    // Bucket of every key, then the counts (shifted by one) of the buckets.
    std::vector<std::uint32_t> work(static_cast<std::size_t>(n + buckets + 1), 0);
    std::uint32_t* bucket = work.data();
    std::uint32_t* count = bucket + n;
    if constexpr (std::is_floating_point_v<T>) {
        const double low = static_cast<double>(decode<T>(lo));
        const double scale =
            static_cast<double>(buckets) / (static_cast<double>(decode<T>(hi)) - low);
        if (!std::isfinite(scale) || !std::isfinite(low)) {
            return false;
        }
        const auto last = static_cast<double>(buckets - 1);
        for (std::int64_t i = 0; i < n; ++i) {
            const double t = std::min(last, (static_cast<double>(decode<T>(k[i])) - low) * scale);
            bucket[i] = static_cast<std::uint32_t>(t);
        }
    } else {
        // (hi - lo) >> shift stays below the largest power of two not above `buckets`.
        const int shift = std::max(
            0, static_cast<int>(std::bit_width(static_cast<K>(hi - lo))) -
                   static_cast<int>(std::bit_width(static_cast<std::uint64_t>(buckets))) + 1);
        for (std::int64_t i = 0; i < n; ++i) {
            bucket[i] = static_cast<std::uint32_t>(static_cast<K>(k[i] - lo) >> shift);
        }
    }
    for (std::int64_t i = 0; i < n; ++i) {
        ++count[bucket[i] + 1];
    }
    std::uint32_t most = 0;
    for (std::int64_t b = 1; b <= buckets; ++b) {
        most = std::max(most, count[b]);
    }
    if (most > kBucketMost) {
        return false;
    }
    for (std::int64_t b = 0; b < buckets; ++b) {
        count[b + 1] += count[b];
    }
    const auto storage = std::make_unique_for_overwrite<K[]>(static_cast<std::size_t>(n));
    K* sorted = storage.get();
    for (std::int64_t i = 0; i < n; ++i) {
        sorted[count[bucket[i]]++] = k[i];
    }
    // Keys move only within their bucket.
    for (std::int64_t i = 1; i < n; ++i) {
        const K x = sorted[i];
        std::int64_t j = i;
        for (; j > 0 && sorted[j - 1] > x; --j) {
            sorted[j] = sorted[j - 1];
        }
        sorted[j] = x;
    }
    std::memcpy(k, sorted, static_cast<std::size_t>(n) * sizeof(K));
    return true;
}

/** Sort a short run of keys, with their indices when Pairs, stably; for sample_sort's buckets. */
template <class K, bool Pairs>
void sort_short(K* k, std::int64_t* v, std::int64_t n) {
    if constexpr (Pairs) {
        for (std::int64_t i = 1; i < n; ++i) {
            const K x = k[i];
            const std::int64_t y = v[i];
            std::int64_t j = i;
            for (; j > 0 && k[j - 1] > x; --j) {
                k[j] = k[j - 1];
                v[j] = v[j - 1];
            }
            k[j] = x;
            v[j] = y;
        }
    } else {
        std::sort(k, k + n);
    }
}

/** Keys per bucket that sample_sort aims at: a bucket's radix sort stays in the core's cache. */
constexpr std::int64_t kBucketKeys = 4096;

/**
 * Sort n keys, with their indices when Pairs, by splitting them into buckets in parallel and then
 * sorting the buckets in parallel: the splitters are every 16th key of a sorted sample at fixed
 * positions, a key goes to the bucket of the splitters at or below it (so equal keys share one),
 * and fixed blocks count and then place their keys stably, in bucket order. The result is the
 * stable order, whatever the split.
 */
template <class K, bool Pairs>
void sample_sort(K* k, std::int64_t* v, std::int64_t n) {
    const std::int64_t buckets = std::clamp<std::int64_t>(n / kBucketKeys, 2, 4096);
    const std::int64_t picks = 16 * buckets;
    std::vector<K> sample(static_cast<std::size_t>(picks));
    for (std::int64_t i = 0; i < picks; ++i) {
        sample[static_cast<std::size_t>(i)] = k[i * n / picks + n / (2 * picks)];
    }
    std::sort(sample.begin(), sample.end());
    // Splitters padded with the largest key to a power of two, for a search without branches.
    const auto width =
        static_cast<std::int64_t>(std::bit_ceil(static_cast<std::uint64_t>(buckets)));
    std::vector<K> splitter(static_cast<std::size_t>(width), std::numeric_limits<K>::max());
    for (std::int64_t j = 0; j + 1 < buckets; ++j) {
        splitter[static_cast<std::size_t>(j)] = sample[static_cast<std::size_t>(16 * (j + 1))];
    }
    const K* sp = splitter.data();
    // The bucket of x: the number of splitters at or below it, among the first buckets - 1.
    auto bucket_of = [sp, width, buckets](K x) {
        std::int64_t pos = 0;
        for (std::int64_t step = width / 2; step > 0; step /= 2) {
            pos += sp[pos + step - 1] <= x ? step : 0;
        }
        pos += sp[pos] <= x ? 1 : 0;
        return std::min(pos, buckets - 1);
    };
    const std::int64_t per = pass_block(n);
    const std::int64_t blocks = (n + per - 1) / per;
    auto id = std::make_unique_for_overwrite<std::uint16_t[]>(static_cast<std::size_t>(n));
    std::vector<std::int64_t> count(static_cast<std::size_t>(blocks * buckets), 0);
    parallel_blocks(
        n, per,
        [&](std::int64_t b, std::int64_t begin, std::int64_t end) {
            std::int64_t* c = count.data() + b * buckets;
            std::int64_t i = begin;
            // Eight searches side by side, whose loads do not wait on each other.
            for (; i + 8 <= end; i += 8) {
                std::array<std::int64_t, 8> pos{};
                std::array<K, 8> x;
                for (int u = 0; u < 8; ++u) {
                    x[static_cast<std::size_t>(u)] = k[i + u];
                }
                for (std::int64_t step = width / 2; step > 0; step /= 2) {
                    for (int u = 0; u < 8; ++u) {
                        auto& p = pos[static_cast<std::size_t>(u)];
                        p += sp[p + step - 1] <= x[static_cast<std::size_t>(u)] ? step : 0;
                    }
                }
                for (int u = 0; u < 8; ++u) {
                    auto& p = pos[static_cast<std::size_t>(u)];
                    p += sp[p] <= x[static_cast<std::size_t>(u)] ? 1 : 0;
                    const std::int64_t j = std::min(p, buckets - 1);
                    id[static_cast<std::size_t>(i + u)] = static_cast<std::uint16_t>(j);
                    ++c[j];
                }
            }
            for (; i < end; ++i) {
                const std::int64_t j = bucket_of(k[i]);
                id[static_cast<std::size_t>(i)] = static_cast<std::uint16_t>(j);
                ++c[j];
            }
        },
        0);
    // Bucket-major offsets: bucket j of block b follows bucket j of the blocks before it.
    std::vector<std::int64_t> start(static_cast<std::size_t>(buckets) + 1, 0);
    std::int64_t running = 0;
    for (std::int64_t j = 0; j < buckets; ++j) {
        start[static_cast<std::size_t>(j)] = running;
        for (std::int64_t b = 0; b < blocks; ++b) {
            std::int64_t& c = count[static_cast<std::size_t>(b * buckets + j)];
            const std::int64_t here = c;
            c = running;
            running += here;
        }
    }
    start[static_cast<std::size_t>(buckets)] = n;
    auto kt = std::make_unique_for_overwrite<K[]>(static_cast<std::size_t>(n));
    auto vt =
        std::make_unique_for_overwrite<std::int64_t[]>(Pairs ? static_cast<std::size_t>(n) : 0);
    parallel_blocks(
        n, per,
        [&](std::int64_t b, std::int64_t begin, std::int64_t end) {
            std::int64_t* offset = count.data() + b * buckets;
            for (std::int64_t i = begin; i < end; ++i) {
                const std::int64_t p = offset[id[static_cast<std::size_t>(i)]]++;
                kt[static_cast<std::size_t>(p)] = k[i];
                if constexpr (Pairs) {
                    vt[static_cast<std::size_t>(p)] = v[i];
                }
            }
        },
        0);
    // Each bucket is sorted in the scratch arrays, with its range of k and v as scratch space,
    // and copied back.
    parallel_for(buckets, [&](std::int64_t j) {
        const std::int64_t first = start[static_cast<std::size_t>(j)];
        const std::int64_t m = start[static_cast<std::size_t>(j) + 1] - first;
        K* bk = kt.get() + first;
        std::int64_t* bv = Pairs ? vt.get() + first : nullptr;
        if (m < kSmallSort) {
            sort_short<K, Pairs>(bk, bv, m);
        } else {
            radix_serial<K, Pairs>(bk, k + first, bv, Pairs ? v + first : nullptr, m);
        }
        std::memcpy(k + first, bk, static_cast<std::size_t>(m) * sizeof(K));
        if constexpr (Pairs) {
            std::memcpy(v + first, bv, static_cast<std::size_t>(m) * sizeof(std::int64_t));
        }
    });
}

/**
 * Sort n keys, with their indices when Pairs; the order of equal keys is kept. Keys alone are
 * first offered to sort_few_distinct and sort_by_buckets by sort_typed.
 */
template <class K, bool Pairs>
void sort_keys(K* k, std::int64_t* v, std::int64_t n) {
    if (n < 2) {
        return;
    }
    if (n < kSmallSort) {
        if constexpr (Pairs) {
            // Insertion sort: stable, and fast for so few keys.
            for (std::int64_t i = 1; i < n; ++i) {
                const K x = k[i];
                const std::int64_t y = v[i];
                std::int64_t j = i;
                for (; j > 0 && k[j - 1] > x; --j) {
                    k[j] = k[j - 1];
                    v[j] = v[j - 1];
                }
                k[j] = x;
                v[j] = y;
            }
        } else {
            std::sort(k, k + n);
        }
        return;
    }
    if (n >= kSampleSort && num_threads() > 1) {
        sample_sort<K, Pairs>(k, v, n);
        return;
    }
    std::vector<K> kt(static_cast<std::size_t>(n));
    std::vector<std::int64_t> vt(Pairs ? static_cast<std::size_t>(n) : 0);
    if (n >= kParallelSort && num_threads() > 1) {
        radix_parallel<K, Pairs>(k, kt.data(), v, vt.data(), n);
    } else {
        radix_serial<K, Pairs>(k, kt.data(), v, vt.data(), n);
    }
}

/** Elements per chunk of the order check, which stops after the first chunk out of order. */
constexpr std::int64_t kOrderChunk = 1024;

/**
 * Whether the n values at p are non-decreasing (1), non-increasing (-1) or neither (0); a nan
 * makes them neither. Chunks are checked in parallel for large n; the answer does not depend on
 * the split.
 */
template <class T>
int monotone(const T* p, std::int64_t n) {
    // Bit 0: a decrease seen, bit 1: an increase seen, over pairs (i - 1, i) of [begin, end).
    auto check = [p](std::int64_t begin, std::int64_t end) {
        unsigned seen = 0;
        for (std::int64_t c = std::max<std::int64_t>(begin, 1); c < end; c += kOrderChunk) {
            const std::int64_t last = std::min(end, c + kOrderChunk);
            bool up = true, down = true;
            for (std::int64_t i = c; i < last; ++i) {
                up &= p[i - 1] <= p[i];
                down &= p[i - 1] >= p[i];
            }
            seen |= (up ? 0u : 1u) | (down ? 0u : 2u);
            if (seen == 3) {
                break;
            }
        }
        return seen;
    };
    unsigned seen = check(0, std::min(n, kOrderChunk));
    if (seen != 3 && n > kOrderChunk) {
        const std::int64_t blocks = (n - kOrderChunk + kSortBlock - 1) / kSortBlock;
        std::vector<unsigned> part(static_cast<std::size_t>(blocks), 0);
        parallel_blocks(
            n - kOrderChunk, kSortBlock, [&](std::int64_t b, std::int64_t begin, std::int64_t end) {
                part[static_cast<std::size_t>(b)] = check(kOrderChunk + begin, kOrderChunk + end);
            });
        for (unsigned s : part) {
            seen |= s;
        }
    }
    return seen == 0 || seen == 2 ? 1 : seen == 1 ? -1 : 0;
}

template <class T>
void sort_typed(T* data, std::int64_t n, bool descending) {
    using K = Key<T>;
    if (const int order = monotone(data, n); order != 0) {
        // Already in order: a stable sort keeps it, or reverses it except within runs of equal
        // values. Equal values have the same bits apart from zeros of either sign, which form
        // one run and are put back in their input order.
        if ((order < 0) != descending) {
            parallel_blocks(n / 2, kSortBlock,
                            [&](std::int64_t, std::int64_t begin, std::int64_t end) {
                                for (std::int64_t i = begin; i < end; ++i) {
                                    std::swap(data[i], data[n - 1 - i]);
                                }
                            });
            if constexpr (std::is_floating_point_v<T>) {
                auto [zeros, end] = std::equal_range(data, data + n, T{0}, [descending](T a, T b) {
                    return descending ? a > b : a < b;
                });
                std::reverse(zeros, end);
            }
        }
        return;
    }
    std::int64_t m = n;
    // Zeros of either sign compare equal; they keep their input order, as a stable sort would.
    std::vector<bool> zero_signs;
    std::int64_t negative_zeros = 0;
    if constexpr (std::is_floating_point_v<T>) {
        // nan values go last in their input order; the rest is sorted.
        // Counted in fixed blocks, in parallel for long inputs.
        const std::int64_t per = pass_block(n);
        const std::int64_t blocks = (n + per - 1) / per;
        // pass_block makes at most 64 blocks, so the tally stays on the stack.
        std::array<std::array<std::int64_t, 3>, 64> tally;
        parallel_blocks(
            n, per,
            [&](std::int64_t b, std::int64_t begin, std::int64_t end) {
                std::int64_t nan = 0, zero = 0, negative = 0;
                for (std::int64_t i = begin; i < end; ++i) {
                    const T x = data[i];
                    nan += x != x ? 1 : 0;
                    zero += x == T{0} ? 1 : 0;
                    negative += x == T{0} && std::signbit(x) ? 1 : 0;
                }
                tally[static_cast<std::size_t>(b)] = {nan, zero, negative};
            },
            kSampleSort);
        std::int64_t nans = 0, zeros = 0;
        for (std::int64_t b = 0; b < blocks; ++b) {
            const auto& t = tally[static_cast<std::size_t>(b)];
            nans += t[0];
            zeros += t[1];
            negative_zeros += t[2];
        }
        if (negative_zeros > 0 && negative_zeros < zeros) {
            for (std::int64_t i = 0; i < n; ++i) {
                if (data[i] == T{0}) {
                    zero_signs.push_back(std::signbit(data[i]));
                }
            }
        }
        if (nans > 0) {
            // The other values move forward in place; the nans wait in a buffer of their own.
            std::vector<T> nan_values;
            nan_values.reserve(static_cast<std::size_t>(nans));
            std::int64_t w = 0;
            for (std::int64_t i = 0; i < n; ++i) {
                const T x = data[i];
                if (x != x) {
                    nan_values.push_back(x);
                } else {
                    data[w++] = x;
                }
            }
            std::copy(nan_values.begin(), nan_values.end(), data + w);
            m = n - nans;
        }
    }
    // The keys take the place of the values in the same memory and turn back afterwards.
    auto* keys = reinterpret_cast<K*>(data);
    parallel_blocks(
        m, pass_block(m),
        [&](std::int64_t, std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) {
                T x;
                std::memcpy(&x, keys + i, sizeof(T));
                keys[i] = encode(x);
            }
        },
        kSampleSort);
    // Buckets pay for floats of four and eight bytes and for 64-bit integers; the four radix
    // passes of 32-bit integers cost less.
    constexpr bool kBuckets = std::is_floating_point_v<T> ? sizeof(T) >= 4 : sizeof(T) == 8;
    const bool done =
        m >= kSmallSort && (sort_few_distinct(keys, m) ||
                            (kBuckets && m <= kBucketSort && sort_by_buckets<T>(keys, m)));
    if (!done) {
        sort_keys<K, false>(keys, nullptr, m);
    }
    parallel_blocks(
        m, pass_block(m),
        [&](std::int64_t, std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) {
                T x = decode<T>(keys[i]);
                std::memcpy(keys + i, &x, sizeof(T));
            }
        },
        kSampleSort);
    if (descending) {
        std::reverse(data, data + m);
    }
    if constexpr (std::is_floating_point_v<T>) {
        if (!zero_signs.empty()) {
            T* zero = std::find_if(data, data + m, [](T x) { return x == T{0}; });
            for (bool negative : zero_signs) {
                *zero++ = negative ? -T{0} : T{0};
            }
        }
    }
}

template <class T>
void argsort_typed(const T* data, std::int64_t n, bool descending, std::int64_t* index) {
    using K = Key<T>;
    if (n < kSmallSort) {
        // Few keys: on the stack, since an allocation costs more than sorting them.
        std::array<K, kSmallSort> keys;
        for (std::int64_t i = 0; i < n; ++i) {
            keys[static_cast<std::size_t>(i)] = rank_key(data[index[i]], descending);
        }
        sort_keys<K, true>(keys.data(), index, n);
        return;
    }
    std::vector<K> keys(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) {
        keys[static_cast<std::size_t>(i)] = rank_key(data[index[i]], descending);
    }
    sort_keys<K, true>(keys.data(), index, n);
}

/** The finalizer of SplitMix64 (Steele, Lea and Flood, Fast Splittable Pseudorandom Number
 * Generators, 2014): every bit of the key affects the low bits that pick a slot. */
std::uint64_t mix(std::uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/**
 * Keys with numbers 0, 1, ... in order of insertion: open addressing with linear probing, at most
 * half full.
 */
template <class K>
class KeyTable {
public:
    explicit KeyTable(std::int64_t expected) {
        std::int64_t size = 16;
        while (size < 2 * expected) {
            size *= 2;
        }
        reset(size);
    }

    /** The number of `k`; a new key gets number `size()`, and `inserted` says so. */
    std::int64_t find_or_insert(K k, bool& inserted) {
        if (2 * (count_ + 1) > static_cast<std::int64_t>(slots_.size())) {
            grow();
        }
        std::uint64_t h = mix(k) & mask_;
        while (true) {
            Slot& s = slots_[h];
            if (s.id < 0) {
                s.key = k;
                s.id = count_;
                inserted = true;
                return count_++;
            }
            if (s.key == k) {
                inserted = false;
                return s.id;
            }
            h = (h + 1) & mask_;
        }
    }

    bool contains(K k) const {
        std::uint64_t h = mix(k) & mask_;
        while (true) {
            const Slot& s = slots_[h];
            if (s.id < 0) {
                return false;
            }
            if (s.key == k) {
                return true;
            }
            h = (h + 1) & mask_;
        }
    }

    std::int64_t size() const { return count_; }

private:
    /** A key and its number side by side: one probe touches one cache line. */
    struct Slot {
        K key;
        std::int64_t id;
    };

    void reset(std::int64_t size) {
        slots_.assign(static_cast<std::size_t>(size), Slot{K{}, -1});
        mask_ = static_cast<std::uint64_t>(size - 1);
    }

    void grow() {
        std::vector<Slot> old = std::move(slots_);
        reset(2 * static_cast<std::int64_t>(old.size()));
        for (const Slot& s : old) {
            if (s.id >= 0) {
                std::uint64_t h = mix(s.key) & mask_;
                while (slots_[h].id >= 0) {
                    h = (h + 1) & mask_;
                }
                slots_[h] = s;
            }
        }
    }

    std::vector<Slot> slots_;
    std::uint64_t mask_ = 0;
    std::int64_t count_ = 0;
};

/** Whether integer keys in [low, high] are few enough for a slot per key of the range. */
template <class K>
bool narrow_range(K low, K high, std::int64_t n) {
    return n > 0 &&
           static_cast<std::uint64_t>(high - low) <= static_cast<std::uint64_t>(2 * n) + 4096;
}

template <class T>
bool count_typed(const T* p, std::int64_t n, std::vector<std::int64_t>& values,
                 std::vector<std::int64_t>& counts) {
    using K = Key<T>;
    K low = std::numeric_limits<K>::max(), high = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        const K k = encode(p[i]);
        low = std::min(low, k);
        high = std::max(high, k);
    }
    if (!narrow_range(low, high, n)) {
        return false;
    }
    std::vector<std::int64_t> slot(static_cast<std::size_t>(high - low) + 1, 0);
    for (std::int64_t i = 0; i < n; ++i) {
        ++slot[static_cast<std::size_t>(static_cast<K>(encode(p[i]) - low))];
    }
    for (std::size_t r = 0; r < slot.size(); ++r) {
        if (slot[r] != 0) {
            values.push_back(static_cast<std::int64_t>(decode<T>(static_cast<K>(low + r))));
            counts.push_back(slot[r]);
        }
    }
    return true;
}

template <class T>
Distinct distinct_typed(const T* p, std::int64_t n, bool codes) {
    using K = Key<T>;
    Distinct d;
    if (codes) {
        d.codes.resize(static_cast<std::size_t>(n));
    }
    if constexpr (std::is_integral_v<T>) {
        // Integers whose range is not much wider than their count take a slot per value of the
        // range instead of a hash table: no probing, and no branch on the data but the rare new
        // value.
        K low = std::numeric_limits<K>::max(), high = 0;
        for (std::int64_t i = 0; i < n; ++i) {
            const K k = encode(p[i]);
            low = std::min(low, k);
            high = std::max(high, k);
        }
        if (narrow_range(low, high, n)) {
            std::vector<std::int64_t> slot(static_cast<std::size_t>(high - low) + 1, -1);
            for (std::int64_t i = 0; i < n; ++i) {
                const auto r = static_cast<std::size_t>(static_cast<K>(encode(p[i]) - low));
                std::int64_t id = slot[r];
                if (id < 0) {
                    id = static_cast<std::int64_t>(d.first_index.size());
                    slot[r] = id;
                    d.first_index.push_back(i);
                    d.counts.push_back(0);
                }
                ++d.counts[static_cast<std::size_t>(id)];
                if (codes) {
                    d.codes[static_cast<std::size_t>(i)] = id;
                }
            }
            return d;
        }
    }
    KeyTable<K> table(std::min<std::int64_t>(n, 1024));
    for (std::int64_t i = 0; i < n; ++i) {
        bool inserted = false;
        const std::int64_t id = table.find_or_insert(rank_key(p[i], false), inserted);
        if (inserted) {
            d.first_index.push_back(i);
            d.counts.push_back(0);
        }
        ++d.counts[static_cast<std::size_t>(id)];
        if (codes) {
            d.codes[static_cast<std::size_t>(i)] = id;
        }
    }
    return d;
}

/** Run `body(first, last)` over [0, n) in fixed blocks, in parallel for large n. */
template <class Body>
void over_blocks(std::int64_t n, const Body& body) {
    const std::int64_t blocks = (n + kSortBlock - 1) / kSortBlock;
    if (n < kParallelSort) {
        body(std::int64_t{0}, n);
        return;
    }
    parallel_for(blocks,
                 [&](std::int64_t b) { body(b * kSortBlock, std::min(n, (b + 1) * kSortBlock)); });
}

template <class T>
void isin_typed(const T* x, std::int64_t n, const T* values, std::int64_t m, bool* out) {
    using K = Key<T>;
    if (m == 0) {
        std::fill(out, out + n, false);
        return;
    }
    K low = std::numeric_limits<K>::max(), high = 0;
    for (std::int64_t i = 0; i < m; ++i) {
        const K k = rank_key(values[i], false);
        low = std::min(low, k);
        high = std::max(high, k);
    }
    // A bit per key of the range of `values` when that range is not much larger than the data: a
    // lookup is one bit test.
    const std::uint64_t range = static_cast<std::uint64_t>(high - low);
    if (range < static_cast<std::uint64_t>(8 * (n + m)) + 4096) {
        std::vector<std::uint64_t> bits(static_cast<std::size_t>(range / 64 + 1), 0);
        for (std::int64_t i = 0; i < m; ++i) {
            const std::uint64_t r = static_cast<std::uint64_t>(rank_key(values[i], false) - low);
            bits[r / 64] |= std::uint64_t{1} << (r % 64);
        }
        over_blocks(n, [&](std::int64_t first, std::int64_t last) {
            for (std::int64_t i = first; i < last; ++i) {
                const std::uint64_t r =
                    static_cast<std::uint64_t>(static_cast<K>(rank_key(x[i], false) - low));
                out[i] = r <= range && ((bits[r / 64] >> (r % 64)) & 1) != 0;
            }
        });
        return;
    }
    KeyTable<K> table(std::min<std::int64_t>(m, 1024));
    for (std::int64_t i = 0; i < m; ++i) {
        bool inserted = false;
        table.find_or_insert(rank_key(values[i], false), inserted);
    }
    over_blocks(n, [&](std::int64_t first, std::int64_t last) {
        for (std::int64_t i = first; i < last; ++i) {
            out[i] = table.contains(rank_key(x[i], false));
        }
    });
}

/** The key of rank r among the n keys of `work`, which it reorders; see select_key. */
template <class K>
K select_all(K* work, std::int64_t n, std::int64_t r, std::int64_t& equal_before) {
    std::nth_element(work, work + r, work + n);
    const K key = work[r];
    equal_before = 0;
    for (std::int64_t i = 0; i < r; ++i) {
        equal_before += work[i] == key;
    }
    return key;
}

/**
 * The key of rank r (0-based) among n keys, and in `equal_before` how many keys equal to it rank
 * below r. A sorted sample of about n^(2/3) keys at fixed positions brackets rank r between two
 * of its keys (Floyd and Rivest, "Expected time bounds for selection", CACM 18, 1975); one pass
 * counts the keys below the bracket and gathers those inside it, and the selection finishes
 * among the few gathered keys. Keys equal to the result all lie inside the bracket, so they are
 * counted there. When rank r falls outside the bracket, every key takes part instead. The result
 * depends on the keys alone.
 */
/** Ranks this close to an end are selected by keeping the keys beyond them (select_near_end). */
constexpr std::int64_t kNearEnd = 16;

/**
 * select_key for a rank r within kNearEnd of the first (Low) or last rank: one pass keeps the
 * r + 1 smallest (or n - r largest) keys in a short sorted list, into which a key enters only
 * when it lies beyond the list's last, rarely on most data. Near the last rank a second pass
 * counts the keys equal to the result.
 */
template <class K, bool Low, class KeyAt>
K select_near_end(KeyAt key_at, std::int64_t n, std::int64_t r, std::int64_t& equal_before) {
    const std::int64_t m = Low ? r + 1 : n - r;
    // Ordered so that best[m - 1] is the key of rank r: ascending for Low, descending otherwise.
    auto before = [](K a, K b) {
        return Low ? a < b : a > b;
    };
    std::array<K, kNearEnd + 1> best;
    for (std::int64_t i = 0; i < m; ++i) {
        best[static_cast<std::size_t>(i)] = key_at(i);
    }
    std::sort(best.begin(), best.begin() + m, before);
    for (std::int64_t i = m; i < n; ++i) {
        const K x = key_at(i);
        if (before(x, best[static_cast<std::size_t>(m - 1)])) [[unlikely]] {
            std::int64_t j = m - 1;
            while (j > 0 && before(x, best[static_cast<std::size_t>(j - 1)])) {
                best[static_cast<std::size_t>(j)] = best[static_cast<std::size_t>(j - 1)];
                --j;
            }
            best[static_cast<std::size_t>(j)] = x;
        }
    }
    const K key = best[static_cast<std::size_t>(m - 1)];
    if constexpr (Low) {
        // The keys equal to the result among the r smallest rank below it.
        std::int64_t listed = 0;
        for (std::int64_t i = 0; i + 1 < m; ++i) {
            listed += best[static_cast<std::size_t>(i)] == key;
        }
        equal_before = listed;
    } else {
        // The list holds ranks r to n - 1; equal keys outside it rank below r.
        std::int64_t equal = 0;
        for (std::int64_t i = 0; i < n; ++i) {
            equal += key_at(i) == key;
        }
        std::int64_t listed = 0;
        for (std::int64_t i = 0; i < m; ++i) {
            listed += best[static_cast<std::size_t>(i)] == key;
        }
        equal_before = equal - listed;
    }
    return key;
}

template <class K, class KeyAt>
K select_key(KeyAt key_at, std::int64_t n, std::int64_t r, std::int64_t& equal_before) {
    if (r < kNearEnd) {
        return select_near_end<K, true>(key_at, n, r, equal_before);
    }
    if (n - 1 - r < kNearEnd) {
        return select_near_end<K, false>(key_at, n, r, equal_before);
    }
    constexpr std::int64_t kSampled = 2048;
    auto all = [&] {
        auto work = std::make_unique_for_overwrite<K[]>(static_cast<std::size_t>(n));
        for (std::int64_t i = 0; i < n; ++i) {
            work[static_cast<std::size_t>(i)] = key_at(i);
        }
        return select_all(work.get(), n, r, equal_before);
    };
    if (n < kSampled) {
        return all();
    }
    const auto s = static_cast<std::int64_t>(std::cbrt(static_cast<double>(n)) *
                                             std::cbrt(static_cast<double>(n)));
    std::vector<K> sample(static_cast<std::size_t>(s));
    for (std::int64_t i = 0; i < s; ++i) {
        sample[static_cast<std::size_t>(i)] = key_at(i * n / s + n / (2 * s));
    }
    std::sort(sample.begin(), sample.end());
    // A margin of a few standard deviations of the sample rank of the key of rank r.
    const auto rs = static_cast<std::int64_t>(static_cast<double>(r) * static_cast<double>(s) /
                                              static_cast<double>(n));
    const auto margin = static_cast<std::int64_t>(3.0 * std::sqrt(static_cast<double>(s))) + 1;
    // A bracket that reaches past an end of the sample is open there: keys beyond the sample's
    // extreme would otherwise fall outside it, often enough near the ends to force a second pass.
    const K low = rs - margin < 0 ? std::numeric_limits<K>::min()
                                  : sample[static_cast<std::size_t>(rs - margin)];
    const K high = rs + margin >= s ? std::numeric_limits<K>::max()
                                    : sample[static_cast<std::size_t>(rs + margin)];
    auto inside = std::make_unique_for_overwrite<K[]>(static_cast<std::size_t>(n));
    std::int64_t below = 0, m = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        const K x = key_at(i);
        inside[static_cast<std::size_t>(m)] = x;
        below += x < low;
        m += static_cast<std::int64_t>(x >= low) & static_cast<std::int64_t>(x <= high);
    }
    if (r < below || r >= below + m) {
        return all();
    }
    return select_all(inside.get(), m, r - below, equal_before);
}

/**
 * The arrangement of partition_order, given to `store(at, i)`: position `at` holds element i.
 * Storing indices gives partition_order; storing values gives the partitioned values without an
 * index pass.
 */
template <class T, class Store>
void partition_typed(const T* data, std::int64_t n, std::int64_t k, Store&& store) {
    using K = Key<T>;
    if (n < kSmallSort) {
        struct Ranked {
            K key;
            std::int64_t index;
        };
        std::array<Ranked, kSmallSort> r;
        for (std::int64_t i = 0; i < n; ++i) {
            r[static_cast<std::size_t>(i)] = {rank_key(data[i], false), i};
        }
        // Ties broken by position make the order total, so the arrangement depends on the
        // input alone.
        std::nth_element(r.begin(), r.begin() + k, r.begin() + n,
                         [](const Ranked& a, const Ranked& b) {
                             return a.key < b.key || (a.key == b.key && a.index < b.index);
                         });
        for (std::int64_t i = 0; i < n; ++i) {
            store(i, r[static_cast<std::size_t>(i)].index);
        }
        return;
    }
    // Keys are computed where they are read, which costs less than storing them.
    auto key_at = [data](std::int64_t i) {
        return rank_key(data[i], false);
    };
    std::int64_t occurrence = 0;
    const K pivot = select_key<K>(key_at, n, k, occurrence);
    // A stable three-way split around the element of rank k in the order (key, position): the
    // elements before it, in input order, then it, then the rest. Keys equal to the pivot are
    // rare and take a branch; the others go to one of two places chosen without branching, as
    // the comparison is as unpredictable as the data.
    std::int64_t low = 0, high = k + 1, equal = 0;
    for (std::int64_t i = 0; i < n; ++i) {
        const K x = key_at(i);
        if (x == pivot) [[unlikely]] {
            if (equal < occurrence) {
                store(low++, i);
            } else if (equal == occurrence) {
                store(k, i);
            } else {
                store(high++, i);
            }
            ++equal;
            continue;
        }
        const bool before = x < pivot;
        store(before ? low : high, i);
        low += before;
        high += !before;
    }
}

/** Below this many keys, ranks are selected among a copy of all of them. */
constexpr std::int64_t kSelectDirect = 65536;

/**
 * Keys of the sample that brackets the ranks of a large selection: few, as the sample is sorted
 * on one thread, but more for the longest inputs, whose gathered keys a smaller sample leaves
 * too many.
 */
constexpr std::int64_t kSelectSample = 1024;
constexpr std::int64_t kSelectSampleLong = 4096;
constexpr std::int64_t kSelectLong = std::int64_t{1} << 22;

/** Keys read from an array, the one reader type of the nested selections. */
template <class K>
struct KeysAt {
    const K* keys;
    K operator()(std::int64_t i) const { return keys[i]; }
};

/**
 * The keys of the sorted ranks `ranks[0..count)` among the keys of positions [lo, hi) of `cur`,
 * by quickselect between `cur` and `next`, which have the same positions. Each round splits the
 * range around the median of a few of its keys into `next`: every key is written both to the end
 * of the lower part and to the front of the upper part, and only one of the two advances, so the
 * loop does not branch on the comparison, which the data make unpredictable. The search goes on
 * in the parts that hold ranks, in the other buffer. A split with an empty lower part separates
 * the keys equal to the pivot, which then finish their ranks. A range left after `depth` rounds,
 * or a short one, is sorted, which bounds the time on unlucky data.
 */
template <class K>
void select_split(K* cur, K* next, std::int64_t lo, std::int64_t hi, const std::int64_t* ranks,
                  std::int64_t count, K* out, int depth) {
    constexpr std::int64_t kShort = 32;
    while (count > 0) {
        if (hi - lo <= kShort || depth-- <= 0) {
            std::sort(cur + lo, cur + hi);
            for (std::int64_t q = 0; q < count; ++q) {
                out[q] = cur[ranks[q]];
            }
            return;
        }
        // The median of 3, 9 or 15 keys at fixed positions, more for longer ranges.
        const std::int64_t span = hi - lo;
        const std::int64_t picks = span >= 4096 ? 15 : span >= 512 ? 9 : 3;
        std::array<K, 15> sample;
        for (std::int64_t j = 0; j < picks; ++j) {
            sample[static_cast<std::size_t>(j)] = cur[lo + (2 * j + 1) * span / (2 * picks)];
        }
        std::sort(sample.begin(), sample.begin() + picks);
        const K pivot = sample[static_cast<std::size_t>(picks / 2)];
        auto split = [&](auto lower) {
            std::int64_t low = lo, high = hi;
            for (std::int64_t i = lo; i < hi; ++i) {
                const K x = cur[i];
                const bool in = lower(x);
                next[low] = x;
                next[high - 1] = x;
                low += in;
                high -= !in;
            }
            return low;
        };
        std::int64_t mid = split([pivot](K x) { return x < pivot; });
        // Ranks below mid lie in the lower part.
        std::int64_t below = 0;
        while (below < count && ranks[below] < mid) {
            ++below;
        }
        if (mid == lo) {
            // The pivot is the smallest key: the keys equal to it come first.
            mid = split([pivot](K x) { return x == pivot; });
            while (below < count && ranks[below] < mid) {
                out[below++] = pivot;
            }
            ranks += below;
            out += below;
            count -= below;
            lo = mid;
            std::swap(cur, next);
            continue;
        }
        select_split(next, cur, lo, mid, ranks, below, out, depth);
        ranks += below;
        out += below;
        count -= below;
        lo = mid;
        std::swap(cur, next);
    }
}

/** The keys of the sorted, distinct ranks `ranks[0..count)` among the n keys `k`, reordered. */
template <class K>
void select_direct(K* k, std::int64_t n, const std::int64_t* ranks, std::int64_t count, K* out) {
    auto scratch = std::make_unique_for_overwrite<K[]>(static_cast<std::size_t>(n));
    select_split(k, scratch.get(), 0, n, ranks, count, out,
                 2 * std::bit_width(static_cast<std::uint64_t>(n)));
}

/**
 * The keys of the sorted, distinct ranks `ranks[0..count)` among n keys key_at(i) (Floyd and
 * Rivest, "Expected time bounds for selection", CACM 18, 1975). A sorted sample of keys at fixed
 * positions brackets each rank between two of its keys, a few standard deviations of the sample
 * rank apart; overlapping brackets merge. One pass over parallel fixed blocks counts the keys
 * below each bracket and gathers those inside it, and the selection continues among the gathered
 * keys. When a rank falls outside its bracket, or a block gathers far more than expected, every
 * key takes part instead. The gathered keys are the same for any thread count, and so is the
 * result, which depends on the keys alone.
 *
 * With Nan, a key of a nan (beyond the keys of the infinities) stops the selection: the return
 * value is false and `out` is unspecified.
 */
template <class K, bool Nan, class KeyAt>
bool select_ranks(KeyAt key_at, std::int64_t n, const std::int64_t* ranks, std::int64_t count,
                  K* out) {
    constexpr K kAboveInf = encode(std::numeric_limits<double>::infinity());
    constexpr K kBelowInf = encode(-std::numeric_limits<double>::infinity());
    auto all = [&] {
        auto work = std::make_unique_for_overwrite<K[]>(static_cast<std::size_t>(n));
        bool nan = false;
        for (std::int64_t i = 0; i < n; ++i) {
            const K x = key_at(i);
            if constexpr (Nan) {
                nan |= x > kAboveInf || x < kBelowInf;
            }
            work[static_cast<std::size_t>(i)] = x;
        }
        if (nan) {
            return false;
        }
        select_direct(work.get(), n, ranks, count, out);
        return true;
    };
    if (n <= kSelectDirect) {
        return all();
    }
    const std::int64_t s =
        std::min<std::int64_t>(n >= kSelectLong ? kSelectSampleLong : kSelectSample,
                               static_cast<std::int64_t>(std::cbrt(static_cast<double>(n)) *
                                                         std::cbrt(static_cast<double>(n))));
    std::vector<K> sample(static_cast<std::size_t>(s));
    for (std::int64_t i = 0; i < s; ++i) {
        sample[static_cast<std::size_t>(i)] = key_at(i * n / s + n / (2 * s));
    }
    std::sort(sample.begin(), sample.end());
    if constexpr (Nan) {
        if (sample.back() > kAboveInf || sample.front() < kBelowInf) {
            return false;
        }
    }
    // Brackets as ranges of sample positions, merged where they overlap.
    struct Bracket {
        std::int64_t lo, hi;     // sample positions
        std::int64_t first, end; // its ranks: [first, end) of `ranks`
    };
    const auto margin = static_cast<std::int64_t>(2.0 * std::sqrt(static_cast<double>(s))) + 1;
    std::vector<Bracket> brackets;
    for (std::int64_t q = 0; q < count; ++q) {
        const auto rs = static_cast<std::int64_t>(static_cast<double>(ranks[q]) *
                                                  static_cast<double>(s) / static_cast<double>(n));
        const std::int64_t lo = std::max<std::int64_t>(0, rs - margin);
        const std::int64_t hi = std::min<std::int64_t>(s - 1, rs + margin);
        if (!brackets.empty() && lo <= brackets.back().hi) {
            brackets.back().hi = hi;
            brackets.back().end = q + 1;
        } else {
            brackets.push_back({lo, hi, q, q + 1});
        }
    }
    const auto nb = brackets.size();
    if (nb > 4) {
        return all();
    }
    std::array<K, 4> low{}, high{};
    std::array<std::int64_t, 4> cap{};
    const std::int64_t per = kBlockElements / 4;
    const std::int64_t blocks = (n + per - 1) / per;
    std::array<std::int64_t, 5> offset{};
    for (std::size_t b = 0; b < nb; ++b) {
        low[b] = sample[static_cast<std::size_t>(brackets[b].lo)];
        high[b] = sample[static_cast<std::size_t>(brackets[b].hi)];
        // Twice the expected share of a block, and room for one store beyond it.
        const std::int64_t width = brackets[b].hi - brackets[b].lo + 1;
        cap[b] = 2 * per * width / s + 256;
        offset[b + 1] = offset[b] + blocks * (cap[b] + 1);
    }
    auto gathered = std::make_unique_for_overwrite<K[]>(static_cast<std::size_t>(offset[nb]));
    // Per block and bracket: keys below, keys gathered.
    std::vector<std::array<std::int64_t, 8>> tally(static_cast<std::size_t>(blocks));
    std::vector<char> nan_in(static_cast<std::size_t>(blocks), 0);
    parallel_blocks(n, per, [&](std::int64_t blk, std::int64_t begin, std::int64_t end) {
        std::array<std::int64_t, 4> below{}, m{};
        std::array<K*, 4> buf{};
        for (std::size_t b = 0; b < nb; ++b) {
            buf[b] = gathered.get() + offset[b] + blk * (cap[b] + 1);
        }
        bool nan = false;
        auto pass = [&]<std::size_t B>() {
            for (std::int64_t i = begin; i < end; ++i) {
                const K x = key_at(i);
                if constexpr (Nan) {
                    nan |= (x > kAboveInf) | (x < kBelowInf);
                }
                for (std::size_t b = 0; b < B; ++b) {
                    below[b] += x < low[b];
                    buf[b][std::min(m[b], cap[b])] = x;
                    m[b] += static_cast<std::int64_t>(x >= low[b]) &
                            static_cast<std::int64_t>(x <= high[b]);
                }
            }
        };
        switch (nb) {
        case 1:
            pass.template operator()<1>();
            break;
        case 2:
            pass.template operator()<2>();
            break;
        case 3:
            pass.template operator()<3>();
            break;
        default:
            pass.template operator()<4>();
            break;
        }
        auto& t = tally[static_cast<std::size_t>(blk)];
        for (std::size_t b = 0; b < nb; ++b) {
            t[2 * b] = below[b];
            t[2 * b + 1] = m[b];
        }
        nan_in[static_cast<std::size_t>(blk)] = nan ? 1 : 0;
    });
    if constexpr (Nan) {
        if (std::find(nan_in.begin(), nan_in.end(), 1) != nan_in.end()) {
            return false;
        }
    }
    for (std::size_t b = 0; b < nb; ++b) {
        std::int64_t below = 0, m = 0;
        for (const auto& t : tally) {
            if (t[2 * b + 1] > cap[b]) {
                return all();
            }
            below += t[2 * b];
            m += t[2 * b + 1];
        }
        const Bracket& br = brackets[b];
        if (ranks[br.first] < below || ranks[br.end - 1] >= below + m) {
            return all();
        }
        // The gathered keys in block order, then the selection among them.
        std::vector<std::int64_t> at(static_cast<std::size_t>(blocks) + 1, 0);
        for (std::int64_t blk = 0; blk < blocks; ++blk) {
            at[static_cast<std::size_t>(blk) + 1] =
                at[static_cast<std::size_t>(blk)] + tally[static_cast<std::size_t>(blk)][2 * b + 1];
        }
        auto inside = std::make_unique_for_overwrite<K[]>(static_cast<std::size_t>(m));
        parallel_blocks(
            blocks, 1,
            [&](std::int64_t blk, std::int64_t, std::int64_t) {
                const auto i = static_cast<std::size_t>(blk);
                std::copy_n(gathered.get() + offset[b] + blk * (cap[b] + 1), at[i + 1] - at[i],
                            inside.get() + at[i]);
            },
            m < kSerialElements ? blocks + 1 : 0);
        std::vector<std::int64_t> local;
        for (std::int64_t q = br.first; q < br.end; ++q) {
            local.push_back(ranks[q] - below);
        }
        if (2 * m > n) {
            // Many equal keys: the bracket did not narrow the search, so another would not.
            select_direct(inside.get(), m, local.data(), static_cast<std::int64_t>(local.size()),
                          out + br.first);
        } else {
            select_ranks<K, false>(KeysAt<K>{inside.get()}, m, local.data(),
                                   static_cast<std::int64_t>(local.size()), out + br.first);
        }
    }
    return true;
}

/** Order statistics of n real values: the value of each requested rank; false on a nan. */
template <class T>
bool order_statistics_typed(const T* data, std::int64_t n, const std::int64_t* ranks,
                            std::int64_t count, T* out) {
    using K = Key<T>;
    std::vector<K> found(static_cast<std::size_t>(count));
    if (!select_ranks<K, true>([data](std::int64_t i) { return encode(data[i]); }, n, ranks, count,
                               found.data())) {
        return false;
    }
    for (std::int64_t q = 0; q < count; ++q) {
        out[q] = decode<T>(found[static_cast<std::size_t>(q)]);
    }
    return true;
}

/**
 * An open-addressing table of up to `limit` groups of values (by rank key), each with its first
 * value in insertion order and its count. It starts small and doubles, so that values that turn
 * out to be many distinct cost little before the table gives up.
 */
template <class T>
struct FirstCounts {
    using K = Key<T>;
    struct Slot {
        K key;
        T first;
        std::int64_t count;
    };
    int bits = 8;
    std::int64_t limit;
    std::vector<Slot> slots;
    std::int64_t distinct = 0;

    explicit FirstCounts(std::int64_t most) : limit(most) {
        slots.assign(std::size_t{1} << bits, Slot{K{}, T{}, 0});
    }

    std::size_t home(K x) const {
        // Fibonacci hashing: the high bits of the product mix every bit of the key.
        return static_cast<std::size_t>((static_cast<std::uint64_t>(x) * 0x9E3779B97F4A7C15ULL) >>
                                        (64 - bits));
    }

    /** Double the slots: at least eight per group keep probes short. */
    void grow() {
        std::vector<Slot> old(std::size_t{1} << ++bits, Slot{K{}, T{}, 0});
        old.swap(slots);
        const std::size_t mask = slots.size() - 1;
        for (const Slot& s : old) {
            if (s.count != 0) {
                std::size_t h = home(s.key);
                while (slots[h].count != 0) {
                    h = (h + 1) & mask;
                }
                slots[h] = s;
            }
        }
    }

    /** Count the values [begin, end) of p; false when they hold more than `limit` groups. */
    bool add(const T* p, std::int64_t begin, std::int64_t end) {
        std::size_t mask = slots.size() - 1;
        for (std::int64_t i = begin; i < end; ++i) {
            const T v = p[i];
            const K x = rank_key(v, false);
            std::size_t h = home(x);
            while (slots[h].count != 0 && slots[h].key != x) {
                h = (h + 1) & mask;
            }
            if (slots[h].count == 0) {
                if (++distinct > limit) {
                    return false;
                }
                if (8 * distinct > static_cast<std::int64_t>(slots.size())) {
                    grow();
                    mask = slots.size() - 1;
                    h = home(x);
                    while (slots[h].count != 0) {
                        h = (h + 1) & mask;
                    }
                }
                slots[h] = Slot{x, v, 0};
            }
            ++slots[h].count;
        }
        return true;
    }
};

template <class T>
bool few_distinct_typed(const T* p, std::int64_t n, std::int64_t most, std::vector<char>& values,
                        std::vector<std::int64_t>& counts) {
    using K = Key<T>;
    // Blocks count in parallel for long inputs. Groups are merged in block order, so the first
    // value of a group is its first occurrence whatever the split, and counts add exactly.
    const bool parallel = n >= kParallelSort && num_threads() > 1;
    const std::int64_t per = parallel ? 4 * kSortBlock : std::max<std::int64_t>(n, 1);
    const std::int64_t blocks = (n + per - 1) / per;
    std::vector<FirstCounts<T>> tables;
    tables.reserve(static_cast<std::size_t>(blocks));
    for (std::int64_t b = 0; b < blocks; ++b) {
        tables.emplace_back(most);
    }
    std::vector<char> fits(static_cast<std::size_t>(blocks), 0);
    parallel_blocks(
        n, per,
        [&](std::int64_t b, std::int64_t begin, std::int64_t end) {
            fits[static_cast<std::size_t>(b)] =
                tables[static_cast<std::size_t>(b)].add(p, begin, end);
        },
        parallel ? 0 : n + 1);
    struct Group {
        K key;
        T first;
        std::int64_t count;
    };
    std::vector<Group> groups;
    for (std::size_t b = 0; b < tables.size(); ++b) {
        if (fits[b] == 0) {
            return false;
        }
        for (const auto& slot : tables[b].slots) {
            if (slot.count != 0) {
                groups.push_back({slot.key, slot.first, slot.count});
            }
        }
    }
    // Stable: equal keys of different blocks stay in block order, the first value first.
    std::stable_sort(groups.begin(), groups.end(),
                     [](const Group& a, const Group& b) { return a.key < b.key; });
    std::size_t m = 0;
    for (std::size_t r = 0; r < groups.size(); ++r) {
        if (m > 0 && groups[m - 1].key == groups[r].key) {
            groups[m - 1].count += groups[r].count;
        } else {
            groups[m++] = groups[r];
        }
    }
    if (static_cast<std::int64_t>(m) > most) {
        return false;
    }
    values.resize(m * sizeof(T));
    counts.resize(m);
    for (std::size_t r = 0; r < m; ++r) {
        std::memcpy(values.data() + r * sizeof(T), &groups[r].first, sizeof(T));
        counts[r] = groups[r].count;
    }
    return true;
}

} // namespace

bool radix_sortable(DType dtype) {
    return dtype == DType::Bool || dtype == DType::UInt8 || dtype == DType::Int32 ||
           dtype == DType::Int64 || dtype == DType::Float32 || dtype == DType::Float64;
}

void sort_values(DType dtype, void* data, std::int64_t n, bool descending) {
    visit_real(dtype, [&]<class T>() { sort_typed(static_cast<T*>(data), n, descending); });
}

void argsort_values(DType dtype, const void* data, std::int64_t n, bool descending,
                    std::int64_t* index) {
    visit_real(dtype, [&]<class T>() {
        argsort_typed(static_cast<const T*>(data), n, descending, index);
    });
}

Distinct distinct_first(DType dtype, const void* data, std::int64_t n, bool codes) {
    Distinct d;
    visit_real(dtype,
               [&]<class T>() { d = distinct_typed(static_cast<const T*>(data), n, codes); });
    return d;
}

void isin_values(DType dtype, const void* x, std::int64_t n, const void* values, std::int64_t m,
                 bool* out) {
    visit_real(dtype, [&]<class T>() {
        isin_typed(static_cast<const T*>(x), n, static_cast<const T*>(values), m, out);
    });
}

bool few_distinct_values(DType dtype, const void* data, std::int64_t n, std::int64_t most,
                         std::vector<char>& values, std::vector<std::int64_t>& counts) {
    bool done = false;
    visit_real(dtype, [&]<class T>() {
        done = few_distinct_typed(static_cast<const T*>(data), n, most, values, counts);
    });
    return done;
}

bool count_distinct(DType dtype, const void* data, std::int64_t n,
                    std::vector<std::int64_t>& values, std::vector<std::int64_t>& counts) {
    bool done = false;
    visit_real(dtype, [&]<class T>() {
        if constexpr (std::is_integral_v<T>) {
            done = count_typed(static_cast<const T*>(data), n, values, counts);
        }
    });
    return done;
}

void partition_order(DType dtype, const void* data, std::int64_t n, std::int64_t k,
                     std::int64_t* index) {
    visit_real(dtype, [&]<class T>() {
        partition_typed(static_cast<const T*>(data), n, k,
                        [index](std::int64_t at, std::int64_t i) { index[at] = i; });
    });
}

void partition_values(DType dtype, const void* data, std::int64_t n, std::int64_t k, void* out) {
    visit_real(dtype, [&]<class T>() {
        const T* x = static_cast<const T*>(data);
        T* y = static_cast<T*>(out);
        partition_typed(x, n, k, [x, y](std::int64_t at, std::int64_t i) { y[at] = x[i]; });
    });
}

bool order_statistics(const double* data, std::int64_t n, const std::int64_t* ranks,
                      std::int64_t count, double* out) {
    return order_statistics_typed(data, n, ranks, count, out);
}

} // namespace pyst
