// SPDX-License-Identifier: MIT
/**
 * @file
 * Sorting string arrays: the order, ranks, sorted copies and sorted unique values.
 *
 * Strings sort by their bytes, which for UTF-8 is code point order. Each string gets a key of
 * its first 8 bytes (big-endian, zero after the end); a parallel counting pass distributes the
 * keys by their top 16 bits into buckets, and each bucket is sorted by (key, index). Strings with
 * equal keys are split into those that end within the key, which sort by length and are equal
 * when their lengths are, and the others, which are sorted again by their next 8 bytes. Indices
 * break ties, so the order is stable and unique: it does not depend on how buckets were assigned
 * to threads.
 */

#include <algorithm>
#include <cstring>
#include <numeric>
#include <vector>

#include "base/error.hpp"
#include "base/thread_pool.hpp"
#include "strings/arrays.hpp"
#include "strings/column.hpp"
#include "strings/hash.hpp"

namespace pyst::strings {

namespace {

struct Entry {
    std::uint64_t key;
    std::uint32_t index;
    std::uint32_t length; ///< Of the string.
};

/**
 * Sort a[0, n), which is in increasing index order, by key; stable, so equal keys keep their
 * index order. Small ranges use insertion sort, larger ones a least-significant-digit radix sort
 * over the bytes of the key that are not the same in every entry.
 */
void sort_entries(Entry* a, std::size_t n, std::vector<Entry>& tmp) {
    if (n <= 48) {
        for (std::size_t i = 1; i < n; ++i) {
            Entry v = a[i];
            std::size_t j = i;
            for (; j > 0 && v.key < a[j - 1].key; --j) {
                a[j] = a[j - 1];
            }
            a[j] = v;
        }
        return;
    }
    std::uint32_t counts[8][256] = {};
    for (std::size_t i = 0; i < n; ++i) {
        std::uint64_t k = a[i].key;
        for (int d = 0; d < 8; ++d) {
            ++counts[d][(k >> (8 * d)) & 0xFF];
        }
    }
    if (tmp.size() < n) {
        tmp.resize(n);
    }
    Entry* from = a;
    Entry* to = tmp.data();
    for (int d = 0; d < 8; ++d) {
        std::uint32_t* c = counts[d];
        if (c[(a[0].key >> (8 * d)) & 0xFF] == n) {
            continue; // Every entry has the same byte here.
        }
        std::uint32_t at = 0;
        for (int v = 0; v < 256; ++v) {
            std::uint32_t k = c[v];
            c[v] = at;
            at += k;
        }
        for (std::size_t i = 0; i < n; ++i) {
            Entry v = from[i];
            to[c[(v.key >> (8 * d)) & 0xFF]++] = v;
        }
        std::swap(from, to);
    }
    if (from != a) {
        std::memcpy(a, from, n * sizeof(Entry));
    }
}

struct Task {
    std::size_t begin, count, depth;
};

/**
 * Sort a[0, n) whose keys are those at depth 0, completing the order of every group of equal
 * keys. Uses an explicit stack: equal long strings would otherwise nest one level per 8 bytes.
 */
void sort_bucket(Entry* a, std::uint8_t* same, std::size_t n, const StringElement* e,
                 const StringHeap* heap, std::vector<Task>& stack, std::vector<Entry>& scratch,
                 std::vector<Entry>& tmp) {
    stack.clear();
    stack.push_back({0, n, 0});
    while (!stack.empty()) {
        Task t = stack.back();
        stack.pop_back();
        Entry* r = a + t.begin;
        sort_entries(r, t.count, tmp);
        std::size_t limit = 8 * (t.depth + 1);
        for (std::size_t i = 0; i < t.count;) {
            std::size_t j = i + 1;
            while (j < t.count && r[j].key == r[i].key) {
                ++j;
            }
            if (j - i > 1) {
                // Strings that end within this key are prefixes of the others and come first,
                // by length; the rest continue with their next 8 bytes.
                scratch.clear();
                std::size_t ended = i;
                for (std::size_t k = i; k < j; ++k) {
                    std::uint32_t len = r[k].length;
                    if (len <= limit) {
                        r[ended] = r[k];
                        r[ended].key = len;
                        ++ended;
                    } else {
                        scratch.push_back(r[k]);
                    }
                }
                sort_entries(r + i, ended - i, tmp);
                for (std::size_t k = i + 1; k < ended; ++k) {
                    same[t.begin + k] = r[k].key == r[k - 1].key ? 1 : 0;
                }
                std::size_t m = scratch.size();
                for (std::size_t k = 0; k < m; ++k) {
                    Entry v = scratch[k];
                    v.key = sort_key(e[v.index], heap, t.depth + 1);
                    r[ended + k] = v;
                }
                if (m > 1) {
                    stack.push_back({t.begin + ended, m, t.depth + 1});
                }
            }
            i = j;
        }
    }
}

/** Entries in sorted order, and for each position whether its string equals the one before. */
struct Sorted {
    std::vector<Entry> a;
    std::vector<std::uint8_t> same;
};

/** The entries of `c` in sorted order. */
Sorted sorted_entries(const Column& c) {
    std::int64_t n = c.size();
    if (n > std::int64_t{0xffffffff}) {
        throw ValueError("sort: string arrays of more than 2^32 elements cannot be sorted; sort "
                         "smaller parts and merge them");
    }
    const StringElement* e = c.elements();
    const StringHeap* heap = c.heap();
    Sorted out;
    out.a.resize(static_cast<std::size_t>(n));
    out.same.assign(static_cast<std::size_t>(n), 0);
    Entry* a = out.a.data();
    std::uint8_t* same = out.same.data();
    constexpr int kBits = 16;
    constexpr std::size_t kBuckets = std::size_t{1} << kBits;
    if (n < (std::int64_t{1} << 14)) {
        for (std::int64_t i = 0; i < n; ++i) {
            a[i] = {sort_key(e[i], heap, 0), static_cast<std::uint32_t>(i), e[i].length};
        }
        std::vector<Task> stack;
        std::vector<Entry> scratch, tmp;
        sort_bucket(a, same, static_cast<std::size_t>(n), e, heap, stack, scratch, tmp);
        return out;
    }
    // Counting pass by the top 16 bits of the key, in at most 16 blocks of the input.
    std::int64_t per = std::max<std::int64_t>(kValueBlock, (n + 15) / 16);
    std::int64_t blocks = block_count(n, per);
    std::vector<std::uint64_t> keys(static_cast<std::size_t>(n));
    std::vector<std::uint32_t> counts(static_cast<std::size_t>(blocks) * kBuckets, 0);
    for_blocks(n, per, [&](std::int64_t b, std::int64_t begin, std::int64_t end) {
        std::uint32_t* h = counts.data() + static_cast<std::size_t>(b) * kBuckets;
        for (std::int64_t i = begin; i < end; ++i) {
            std::uint64_t k = sort_key(e[i], heap, 0);
            keys[static_cast<std::size_t>(i)] = k;
            ++h[k >> (64 - kBits)];
        }
    });
    // Offsets: bucket-major, then block order, so each bucket keeps increasing indices.
    std::vector<std::size_t> starts(kBuckets + 1, 0);
    std::size_t at = 0;
    for (std::size_t k = 0; k < kBuckets; ++k) {
        starts[k] = at;
        for (std::int64_t b = 0; b < blocks; ++b) {
            std::uint32_t& slot = counts[static_cast<std::size_t>(b) * kBuckets + k];
            std::uint32_t count = slot;
            slot = static_cast<std::uint32_t>(at);
            at += count;
        }
    }
    starts[kBuckets] = at;
    for_blocks(n, per, [&](std::int64_t b, std::int64_t begin, std::int64_t end) {
        std::uint32_t* h = counts.data() + static_cast<std::size_t>(b) * kBuckets;
        for (std::int64_t i = begin; i < end; ++i) {
            std::uint64_t k = keys[static_cast<std::size_t>(i)];
            a[h[k >> (64 - kBits)]++] = {k, static_cast<std::uint32_t>(i), e[i].length};
        }
    });
    // Buckets in groups of about n / 256 entries, sorted in parallel.
    std::vector<std::size_t> group_start{0};
    std::size_t target = std::max<std::size_t>(static_cast<std::size_t>(n) / 256, 4096);
    for (std::size_t k = 0; k < kBuckets; ++k) {
        if (starts[k + 1] - starts[group_start.back()] >= target) {
            group_start.push_back(k + 1);
        }
    }
    if (group_start.back() != kBuckets) {
        group_start.push_back(kBuckets);
    }
    auto groups = static_cast<std::int64_t>(group_start.size() - 1);
    parallel_for(groups, [&](std::int64_t g) {
        std::vector<Task> stack;
        std::vector<Entry> scratch, tmp;
        for (std::size_t k = group_start[static_cast<std::size_t>(g)];
             k < group_start[static_cast<std::size_t>(g) + 1]; ++k) {
            std::size_t lo = starts[k], hi = starts[k + 1];
            if (hi - lo > 1) {
                sort_bucket(a + lo, same + lo, hi - lo, e, heap, stack, scratch, tmp);
            }
        }
    });
    return out;
}

} // namespace

NDArray sort_order(const NDArray& x) {
    Column c(x.reshaped({x.size()}));
    std::vector<Entry> a = sorted_entries(c).a;
    NDArray out = NDArray::allocate(DType::Int64, {c.size()});
    auto* o = reinterpret_cast<std::int64_t*>(out.data());
    for_blocks(c.size(), kValueBlock, [&](std::int64_t, std::int64_t begin, std::int64_t end) {
        for (std::int64_t k = begin; k < end; ++k) {
            o[k] = a[static_cast<std::size_t>(k)].index;
        }
    });
    return out;
}

NDArray sorted(const NDArray& x) {
    Column c(x.reshaped({x.size()}));
    std::vector<Entry> a = sorted_entries(c).a;
    NDArray out = NDArray::allocate(DType::String, {c.size()});
    out.share_strings(x);
    auto* o = reinterpret_cast<StringElement*>(out.data());
    const StringElement* e = c.elements();
    for_blocks(c.size(), kValueBlock, [&](std::int64_t, std::int64_t begin, std::int64_t end) {
        for (std::int64_t k = begin; k < end; ++k) {
            o[k] = e[a[static_cast<std::size_t>(k)].index];
        }
    });
    return out;
}

NDArray ranks(const NDArray& x) {
    Column c(x.reshaped({x.size()}));
    Sorted sorted_c = sorted_entries(c);
    const std::vector<Entry>& a = sorted_c.a;
    const std::vector<std::uint8_t>& same = sorted_c.same;
    std::int64_t n = c.size();
    NDArray out = NDArray::allocate(DType::Int64, x.shape());
    auto* o = reinterpret_cast<std::int64_t*>(out.data());
    // Distinct strings per block of the sorted order, then their running sum.
    std::int64_t blocks = block_count(n, kValueBlock);
    std::vector<std::int64_t> first(static_cast<std::size_t>(blocks) + 1, 0);
    for_blocks(n, kValueBlock, [&](std::int64_t b, std::int64_t begin, std::int64_t end) {
        std::int64_t d = 0;
        for (std::int64_t k = begin; k < end; ++k) {
            d += same[static_cast<std::size_t>(k)] == 0 ? 1 : 0;
        }
        first[static_cast<std::size_t>(b) + 1] = d;
    });
    std::partial_sum(first.begin(), first.end(), first.begin());
    for_blocks(n, kValueBlock, [&](std::int64_t b, std::int64_t begin, std::int64_t end) {
        std::int64_t r = first[static_cast<std::size_t>(b)] - 1;
        for (std::int64_t k = begin; k < end; ++k) {
            const Entry& v = a[static_cast<std::size_t>(k)];
            r += same[static_cast<std::size_t>(k)] == 0 ? 1 : 0;
            o[v.index] = r;
        }
    });
    return out;
}

Distinct sorted_unique(const NDArray& x) {
    Column c(x.reshaped({x.size()}));
    Sorted sorted_c = sorted_entries(c);
    const std::vector<Entry>& a = sorted_c.a;
    Distinct u;
    std::int64_t n = c.size();
    u.inverse.resize(static_cast<std::size_t>(n));
    for (std::int64_t k = 0; k < n; ++k) {
        const Entry& v = a[static_cast<std::size_t>(k)];
        if (sorted_c.same[static_cast<std::size_t>(k)] == 0) {
            u.first_index.push_back(v.index);
            u.counts.push_back(0);
        }
        ++u.counts.back();
        u.inverse[v.index] = static_cast<std::int64_t>(u.first_index.size()) - 1;
    }
    return u;
}

} // namespace pyst::strings
