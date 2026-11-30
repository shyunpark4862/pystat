// SPDX-License-Identifier: MIT
/**
 * @file
 * Membership and distinct values of string arrays by hashing.
 *
 * Tables use open addressing with linear probing on a 64-bit hash of the bytes; a probe compares
 * the hash first and the strings only when the hashes agree. Distinct values in order of first
 * appearance are found per partition of the hash (a fixed number of partitions that depends on
 * the element count only), each partition scanning its elements in index order; a running count
 * over the first appearances then numbers the distinct values globally. Results do not depend on
 * the thread count.
 */

#include <algorithm>
#include <bit>
#include <cstring>
#include <vector>

#include "base/thread_pool.hpp"
#include "strings/arrays.hpp"
#include "strings/column.hpp"
#include "strings/hash.hpp"

namespace pyst::strings {

namespace {

struct Slot {
    std::uint64_t hash;
    std::uint32_t id; ///< Distinct value, or kEmpty.
    std::uint32_t pad;
};

constexpr std::uint32_t kEmpty = 0xffffffffu;

/** A table of at least twice `n` slots, a power of two. */
std::vector<Slot> make_table(std::size_t n) {
    std::size_t cap = std::bit_ceil(std::max<std::size_t>(16, 2 * n));
    return std::vector<Slot>(cap, Slot{0, kEmpty, 0});
}

/**
 * Find the string of `e` among the distinct values `firsts` (positions in `col`) through `table`,
 * or add it as a new distinct value with first position `at`. Returns its id.
 */
template <class Positions>
std::uint32_t find_or_add(std::vector<Slot>& table, std::uint64_t h, const StringElement& e,
                          const StringElement* elements, const StringHeap* heap, Positions& firsts,
                          std::uint32_t at) {
    std::size_t mask = table.size() - 1;
    for (std::size_t s = h & mask;; s = (s + 1) & mask) {
        Slot& slot = table[s];
        if (slot.id == kEmpty) {
            slot.hash = h;
            slot.id = static_cast<std::uint32_t>(firsts.size());
            firsts.push_back(at);
            return slot.id;
        }
        if (slot.hash == h && same_string(e, heap, elements[firsts[slot.id]], heap)) {
            return slot.id;
        }
    }
}

} // namespace

NDArray isin(const NDArray& x, const NDArray& values) {
    check_indexed(values.size(), "isin");
    Column c(x.reshaped({x.size()}));
    Column v(values.reshaped({values.size()}));
    const StringElement* ve = v.elements();
    const StringHeap* vh = v.heap();
    // The distinct values in a table, and the set of their lengths below 64 as a quick test.
    std::vector<Slot> table = make_table(static_cast<std::size_t>(v.size()));
    std::vector<std::uint32_t> firsts;
    std::uint64_t short_lengths = 0;
    bool any_long = false;
    for (std::int64_t i = 0; i < v.size(); ++i) {
        const StringElement& e = ve[i];
        find_or_add(table, hash_element(e, vh), e, ve, vh, firsts, static_cast<std::uint32_t>(i));
        if (e.length < 64) {
            short_lengths |= std::uint64_t{1} << e.length;
        } else {
            any_long = true;
        }
    }
    const StringElement* xe = c.elements();
    const StringHeap* xh = c.heap();
    NDArray out = NDArray::allocate(DType::Bool, x.shape());
    bool* o = reinterpret_cast<bool*>(out.data());
    std::size_t mask = table.size() - 1;
    if (!any_long && (short_lengths >> (kInlineBytes + 1)) == 0) {
        // Only short values: a table of their elements (equal short strings have equal
        // elements), at most a quarter full. Every element is looked up without a test of its
        // length, as a long one has a head no short value has. Two slots are compared without a
        // branch; a third is rarely needed.
        std::size_t size = 16;
        while (size < 4 * firsts.size()) {
            size *= 2;
        }
        constexpr std::uint64_t kNone = ~std::uint64_t{0}; // No element has this head.
        std::vector<std::uint64_t> heads(size, kNone), tails(size, 0);
        std::size_t short_mask = size - 1;
        for (std::uint32_t f : firsts) {
            const StringElement& e = ve[f];
            std::size_t s = hash_element(e, vh) & short_mask;
            while (heads[s] != kNone) {
                s = (s + 1) & short_mask;
            }
            heads[s] = head_of(e);
            tails[s] = tail_of(e);
        }
        parallel_blocks(
            c.size(), kValueBlock,
            [&](std::int64_t, std::int64_t begin, std::int64_t end) {
                for (std::int64_t i = begin; i < end; ++i) {
                    std::uint64_t hd = head_of(xe[i]), tl = tail_of(xe[i]);
                    std::size_t s = mix(hd ^ kSeed0, tl ^ kSeed1) & short_mask;
                    std::size_t s1 = (s + 1) & short_mask;
                    auto at_first =
                        static_cast<int>(heads[s] == hd) & static_cast<int>(tails[s] == tl);
                    auto at_second = static_cast<int>(heads[s] != kNone) &
                                     static_cast<int>(heads[s1] == hd) &
                                     static_cast<int>(tails[s1] == tl);
                    bool found = (at_first | at_second) != 0;
                    if (!found && heads[s] != kNone && heads[s1] != kNone) [[unlikely]] {
                        for (std::size_t t = (s1 + 1) & short_mask; heads[t] != kNone;
                             t = (t + 1) & short_mask) {
                            if (heads[t] == hd && tails[t] == tl) {
                                found = true;
                                break;
                            }
                        }
                    }
                    o[i] = found;
                }
            },
            kSerialCheap);
        return out;
    }
    parallel_blocks(
        c.size(), kValueBlock,
        [&](std::int64_t, std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) {
                const StringElement& e = xe[i];
                bool possible = e.length < 64 ? ((short_lengths >> e.length) & 1) != 0 : any_long;
                bool found = false;
                if (possible) {
                    std::uint64_t h = hash_element(e, xh);
                    for (std::size_t s = h & mask;; s = (s + 1) & mask) {
                        const Slot& slot = table[s];
                        if (slot.id == kEmpty) {
                            break;
                        }
                        if (slot.hash == h && same_string(e, xh, ve[firsts[slot.id]], vh)) {
                            found = true;
                            break;
                        }
                    }
                }
                o[i] = found;
            }
        },
        kSerialCheap);
    return out;
}

Distinct first_unique(const NDArray& x) {
    Column c(x.reshaped({x.size()}));
    std::int64_t n = c.size();
    const StringElement* e = c.elements();
    const StringHeap* heap = c.heap();
    check_indexed(n, "unique");
    Distinct u;
    u.codes.resize(static_cast<std::size_t>(n));
    if (n < kSerialElements) {
        std::vector<Slot> table = make_table(static_cast<std::size_t>(n));
        std::vector<std::int64_t>& firsts = u.first_index;
        for (std::int64_t i = 0; i < n; ++i) {
            std::uint32_t id = find_or_add(table, hash_element(e[i], heap), e[i], e, heap, firsts,
                                           static_cast<std::uint32_t>(i));
            if (id == u.counts.size()) {
                u.counts.push_back(0);
            }
            ++u.counts[id];
            u.codes[static_cast<std::size_t>(i)] = id;
        }
        return u;
    }
    // Hashes, and the elements of each of the 256 partitions (top hash bits) in index order,
    // copied together so that each partition reads its members sequentially.
    constexpr int kPartBits = 8;
    constexpr std::size_t kParts = std::size_t{1} << kPartBits;
    struct Member {
        StringElement element;
        std::uint64_t hash;
        std::uint32_t index;
        std::uint32_t id; ///< Distinct value within the partition.
    };
    std::vector<std::uint64_t> hashes(static_cast<std::size_t>(n));
    std::vector<Member> members(static_cast<std::size_t>(n));
    std::int64_t per = std::max<std::int64_t>(kValueBlock, (n + 63) / 64);
    std::vector<std::size_t> starts = parallel_stable_partition<std::uint32_t>(
        n, per, kParts,
        [&](std::int64_t i) {
            std::uint64_t v = hash_element(e[i], heap);
            hashes[static_cast<std::size_t>(i)] = v;
            return v >> (64 - kPartBits);
        },
        [&](std::int64_t i) { return hashes[static_cast<std::size_t>(i)] >> (64 - kPartBits); },
        [&](std::int64_t i, std::uint32_t at) {
            members[at] = {e[i], hashes[static_cast<std::size_t>(i)], static_cast<std::uint32_t>(i),
                           0};
        });
    // Distinct values of each partition: the id of every member, and the first position and
    // count of each id.
    std::vector<std::vector<std::uint32_t>> part_firsts(kParts), part_counts(kParts);
    std::vector<std::uint8_t> is_first(static_cast<std::size_t>(n), 0);
    parallel_for(static_cast<std::int64_t>(kParts), [&](std::int64_t p) {
        std::size_t lo = starts[static_cast<std::size_t>(p)];
        std::size_t hi = starts[static_cast<std::size_t>(p) + 1];
        std::vector<Slot> table = make_table(hi - lo);
        std::size_t mask = table.size() - 1;
        std::vector<std::uint32_t>& firsts = part_firsts[static_cast<std::size_t>(p)];
        std::vector<std::uint32_t>& cnt = part_counts[static_cast<std::size_t>(p)];
        std::vector<StringElement> reps;
        reps.reserve(hi - lo);
        firsts.reserve(hi - lo);
        cnt.reserve(hi - lo);
        for (std::size_t k = lo; k < hi; ++k) {
            Member& m = members[k];
            std::uint32_t id = kEmpty;
            for (std::size_t s = m.hash & mask;; s = (s + 1) & mask) {
                Slot& slot = table[s];
                if (slot.id == kEmpty) {
                    id = static_cast<std::uint32_t>(reps.size());
                    slot.hash = m.hash;
                    slot.id = id;
                    reps.push_back(m.element);
                    firsts.push_back(m.index);
                    cnt.push_back(0);
                    is_first[m.index] = 1;
                    break;
                }
                if (slot.hash == m.hash && same_string(m.element, heap, reps[slot.id], heap)) {
                    id = slot.id;
                    break;
                }
            }
            ++cnt[id];
            m.id = id;
        }
    });
    // Global ids in order of first appearance: a running count of the first positions.
    std::vector<std::uint32_t> id_at(static_cast<std::size_t>(n));
    running_count(
        n, per, [&](std::int64_t i) { return is_first[static_cast<std::size_t>(i)] != 0; },
        [&](std::int64_t distinct) {
            u.first_index.resize(static_cast<std::size_t>(distinct));
            u.counts.resize(static_cast<std::size_t>(distinct));
        },
        [&](std::int64_t i, std::int64_t k) {
            if (is_first[static_cast<std::size_t>(i)] != 0) {
                u.first_index[static_cast<std::size_t>(k - 1)] = i;
                id_at[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>(k - 1);
            }
        });
    // Each partition's ids as global ids, then the code of every member.
    parallel_for(static_cast<std::int64_t>(kParts), [&](std::int64_t p) {
        const std::vector<std::uint32_t>& firsts = part_firsts[static_cast<std::size_t>(p)];
        std::vector<std::uint32_t> global(firsts.size());
        for (std::size_t k = 0; k < firsts.size(); ++k) {
            global[k] = id_at[firsts[k]];
            u.counts[global[k]] = part_counts[static_cast<std::size_t>(p)][k];
        }
        for (std::size_t k = starts[static_cast<std::size_t>(p)];
             k < starts[static_cast<std::size_t>(p) + 1]; ++k) {
            u.codes[members[k].index] = global[members[k].id];
        }
    });
    return u;
}

} // namespace pyst::strings
