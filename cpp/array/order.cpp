// SPDX-License-Identifier: MIT
/**
 * @file
 * Sorting, searching, distinct values, set operations, membership and hashing of arrays. Real
 * dtypes go to the radix kernels of sort.cpp; complex values sort by comparison; strings sort
 * through their ranks among the distinct strings (array/string_kernels.hpp), which keep order and
 * equality, so the numeric paths serve them too.
 */

#include "array/order.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <utility>

#include "array/cast.hpp"
#include "array/element.hpp"
#include "array/indexing.hpp"
#include "array/iterate.hpp"
#include "array/sort.hpp"
#include "array/string_heap.hpp"
#include "array/string_kernels.hpp"
#include "base/error.hpp"
#include "base/thread_pool.hpp"

namespace pyst {

namespace {

using detail::is_nan;

/** Strict ordering with nan last; `descending` reverses the order of non-nan values. */
template <class T>
bool before(T a, T b, bool descending) {
    if (is_nan(a)) {
        return false;
    }
    if (is_nan(b)) {
        return true;
    }
    if constexpr (is_complex_v<T>) {
        bool lt = a.real() < b.real() || (a.real() == b.real() && a.imag() < b.imag());
        bool gt = a.real() > b.real() || (a.real() == b.real() && a.imag() > b.imag());
        return descending ? gt : lt;
    } else {
        return descending ? b < a : a < b;
    }
}

/** Storage for T in a vector: bool is kept as char, so that vectors have contiguous data. */
template <class T>
using slot_t = std::conditional_t<std::is_same_v<T, bool>, char, T>;

template <class T>
bool same(T a, T b) {
    if (is_nan(a) && is_nan(b)) {
        return true;
    }
    return a == b;
}

/**
 * `x` with `axis` moved last, as a contiguous array, and the permutation used. `data` is a copy
 * the caller may write into, or with `read_only` a view of `x` itself when that is contiguous.
 */
struct Rows {
    NDArray data;
    std::int64_t rows = 0, cols = 0;
    std::vector<int> order;
};

Rows rows_of(const NDArray& x, int axis, bool read_only = false) {
    Rows r;
    for (int d = 0; d < x.ndim(); ++d) {
        if (d != axis) {
            r.order.push_back(d);
        }
    }
    r.order.push_back(axis);
    NDArray view = x.transposed(r.order);
    r.data = read_only && view.c_contiguous() ? view : view.copy();
    r.cols = x.shape()[static_cast<std::size_t>(axis)];
    r.rows = r.cols == 0 ? 0 : x.size() / r.cols;
    return r;
}

/** Undo rows_of for an array laid out like `r.data` (same shape after the move). */
NDArray restore(const NDArray& moved, const std::vector<int>& order) {
    bool identity = true;
    for (std::size_t k = 0; k < order.size(); ++k) {
        identity = identity && order[k] == static_cast<int>(k);
    }
    if (identity) {
        return moved;
    }
    std::vector<int> inverse(order.size());
    for (std::size_t k = 0; k < order.size(); ++k) {
        inverse[static_cast<std::size_t>(order[k])] = static_cast<int>(k);
    }
    return moved.transposed(inverse).copy();
}

NDArray flat(const NDArray& x) {
    return x.reshaped({x.size()}).copy();
}

/** Elements of `a` at the valid int64 `indices` along `axis` (of a's shape). */
NDArray take_along(const NDArray& a, const NDArray& indices, int axis) {
    NDArray out = NDArray::allocate(a.dtype(), indices.shape());
    out.share_strings(a);
    take_along_axis(a, indices, axis, out);
    return out;
}

/** Elements of the flattened `a` at `positions`; string results share a's heap. */
NDArray pick(const NDArray& a, const std::vector<std::int64_t>& positions) {
    NDArray f = flat(a);
    NDArray out = NDArray::allocate(a.dtype(), {static_cast<std::int64_t>(positions.size())});
    out.share_strings(f);
    std::int64_t item = a.itemsize();
    for (std::size_t k = 0; k < positions.size(); ++k) {
        std::memcpy(out.data() + static_cast<std::int64_t>(k) * item,
                    f.data() + positions[k] * item, static_cast<std::size_t>(item));
    }
    return out;
}

/** Codes of the concatenation of two string arrays, split back into the two parts. */
std::pair<NDArray, NDArray> joint_codes(const NDArray& a, const NDArray& b, NDArray& joint) {
    joint = concat({flat(a), flat(b)}, 0, "strings");
    NDArray codes = string_kernels().ranks(joint);
    NDArray ca = codes.with_geometry(codes.offset(), {a.size()}, {8}).copy();
    NDArray cb = codes.with_geometry(codes.offset() + a.size() * 8, {b.size()}, {8}).copy();
    return {ca.reshaped(a.shape()), cb.reshaped(b.shape())};
}

/** The flattened `a` and `b` in their promoted dtype. */
std::pair<NDArray, NDArray> promoted_pair(const NDArray& a, const NDArray& b,
                                          const char* function) {
    auto joint = promote(a.dtype(), b.dtype());
    if (!joint) {
        throw TypeError(std::string(function) +
                        ": strings and numbers cannot be combined; convert "
                        "one with astype so that both hold strings or both numbers");
    }
    WarningFlags ignored;
    return {cast(flat(a), *joint, ignored), cast(flat(b), *joint, ignored)};
}

/** Sorted distinct values of `b`, for membership tests. */
template <class T>
std::vector<slot_t<T>> sorted_distinct(const NDArray& b) {
    const T* p = reinterpret_cast<const T*>(b.data());
    std::vector<slot_t<T>> v;
    for (std::int64_t i = 0; i < b.size(); ++i) {
        v.push_back(static_cast<slot_t<T>>(p[i]));
    }
    auto lt = [](slot_t<T> x, slot_t<T> y) {
        return before(static_cast<T>(x), static_cast<T>(y), false);
    };
    std::sort(v.begin(), v.end(), lt);
    v.erase(std::unique(v.begin(), v.end(),
                        [](slot_t<T> x, slot_t<T> y) {
                            return same(static_cast<T>(x), static_cast<T>(y));
                        }),
            v.end());
    return v;
}

template <class T>
bool contains(const std::vector<slot_t<T>>& v, T x) {
    auto it = std::lower_bound(v.begin(), v.end(), static_cast<slot_t<T>>(x),
                               [](slot_t<T> a, slot_t<T> b) {
                                   return before(static_cast<T>(a), static_cast<T>(b), false);
                               });
    return it != v.end() && same(static_cast<T>(*it), x);
}

// ---------------------------------------------------------------------------------------------
// Numeric kernels; string inputs reach them as ranks.

NDArray sort_numeric(const NDArray& x, int axis, bool descending) {
    Rows r = rows_of(x, axis);
    if (radix_sortable(x.dtype())) {
        const std::int64_t item = x.itemsize();
        for_rows(r.rows, r.cols, [&](std::int64_t row) {
            sort_values(x.dtype(), r.data.data() + row * r.cols * item, r.cols, descending);
        });
        return restore(r.data, r.order);
    }
    visit_numeric(x.dtype(), [&]<class T>() {
        T* p = reinterpret_cast<T*>(r.data.data());
        for_rows(r.rows, r.cols, [&](std::int64_t row) {
            T* q = p + row * r.cols;
            std::sort(q, q + r.cols, [descending](T a, T b) { return before(a, b, descending); });
        });
    });
    return restore(r.data, r.order);
}

NDArray argsort_numeric(std::span<const NDArray> keys, int axis, bool descending, bool stable) {
    const bool vectors = std::ranges::all_of(keys, [](const NDArray& k) {
        return k.ndim() == 1 && k.c_contiguous() && radix_sortable(k.dtype());
    });
    if (vectors) {
        // Contiguous vectors are their own single row: sorted where they lie, as below.
        const std::int64_t n = keys.front().size();
        NDArray out = NDArray::allocate(DType::Int64, keys.front().shape());
        auto* idx = reinterpret_cast<std::int64_t*>(out.data());
        std::iota(idx, idx + n, std::int64_t{0});
        for (std::size_t q = keys.size(); q-- > 0;) {
            argsort_values(keys[q].dtype(), keys[q].data(), n, descending, idx);
        }
        return out;
    }
    std::vector<Rows> rows;
    for (const NDArray& k : keys) {
        rows.push_back(rows_of(k, axis, true));
    }
    const Rows& first = rows.front();
    NDArray out = NDArray::allocate(DType::Int64, first.data.shape());
    auto* o = reinterpret_cast<std::int64_t*>(out.data());
    bool radix = true;
    for (const Rows& k : rows) {
        radix = radix && radix_sortable(k.data.dtype());
    }
    if (radix) {
        // A stable radix argsort by the last key, then by each earlier key: equal keys keep the
        // order of the later keys, so the order is lexical, and it is stable whether or not
        // stability was asked for.
        for_rows(first.rows, first.cols, [&](std::int64_t row) {
            std::int64_t* idx = o + row * first.cols;
            std::iota(idx, idx + first.cols, std::int64_t{0});
            for (std::size_t q = rows.size(); q-- > 0;) {
                const Rows& k = rows[q];
                argsort_values(k.data.dtype(), k.data.data() + row * k.cols * k.data.itemsize(),
                               first.cols, descending, idx);
            }
        });
        return restore(out, first.order);
    }
    for_rows(first.rows, first.cols, [&](std::int64_t row) {
        std::int64_t* idx = o + row * first.cols;
        std::iota(idx, idx + first.cols, std::int64_t{0});
        auto less = [&](std::int64_t i, std::int64_t j) {
            for (const Rows& k : rows) {
                int decided = visit_numeric(k.data.dtype(), [&]<class T>() -> int {
                    const T* p = reinterpret_cast<const T*>(k.data.data()) + row * k.cols;
                    if (before(p[i], p[j], descending)) {
                        return 1;
                    }
                    if (before(p[j], p[i], descending)) {
                        return -1;
                    }
                    return 0;
                });
                if (decided != 0) {
                    return decided > 0;
                }
            }
            return false;
        };
        if (stable) {
            std::stable_sort(idx, idx + first.cols, less);
        } else {
            std::sort(idx, idx + first.cols, less);
        }
    });
    return restore(out, first.order);
}

NDArray partition_numeric(const NDArray& x, std::int64_t k, int axis, bool indices,
                          const char* function) {
    Rows r = rows_of(x, axis);
    if (k < -r.cols || k >= r.cols) {
        throw ValueError(std::string(function) + ": k=" + std::to_string(k) +
                         " is out of range for an axis of " + std::to_string(r.cols) +
                         "; pass k from " + std::to_string(-r.cols) + " to " +
                         std::to_string(r.cols - 1));
    }
    if (k < 0) {
        k += r.cols;
    }
    NDArray out = NDArray::allocate(indices ? DType::Int64 : x.dtype(), r.data.shape());
    visit_numeric(x.dtype(), [&]<class T>() {
        const T* p = reinterpret_cast<const T*>(r.data.data());
        for_rows(r.rows, r.cols, [&](std::int64_t row) {
            const T* q = p + row * r.cols;
            if (!indices && radix_sortable(x.dtype())) {
                partition_values(x.dtype(), q, r.cols, k,
                                 reinterpret_cast<T*>(out.data()) + row * r.cols);
                return;
            }
            std::vector<std::int64_t> idx(static_cast<std::size_t>(r.cols));
            if (radix_sortable(x.dtype())) {
                partition_order(x.dtype(), q, r.cols, k, idx.data());
            } else {
                std::iota(idx.begin(), idx.end(), std::int64_t{0});
                // Ties are broken by position, so the result is a function of the input alone.
                std::nth_element(idx.begin(), idx.begin() + k, idx.end(),
                                 [q](std::int64_t i, std::int64_t j) {
                                     if (before(q[i], q[j], false)) {
                                         return true;
                                     }
                                     if (before(q[j], q[i], false)) {
                                         return false;
                                     }
                                     return i < j;
                                 });
            }
            if (indices) {
                std::memcpy(out.data() + row * r.cols * 8, idx.data(),
                            static_cast<std::size_t>(r.cols) * 8);
            } else {
                T* w = reinterpret_cast<T*>(out.data()) + row * r.cols;
                for (std::int64_t c = 0; c < r.cols; ++c) {
                    w[c] = q[idx[static_cast<std::size_t>(c)]];
                }
            }
        });
    });
    return restore(out, r.order);
}

NDArray searchsorted_numeric(const NDArray& sorted, const NDArray& values, bool right) {
    auto joint = promote(sorted.dtype(), values.dtype());
    if (!joint) {
        throw TypeError("searchsorted: strings and numbers cannot be compared; convert "
                        "one with astype so that both hold strings or both numbers");
    }
    WarningFlags ignored;
    NDArray s = cast(sorted, *joint, ignored);
    NDArray v = cast(values, *joint, ignored);
    NDArray out = NDArray::allocate(DType::Int64, values.shape());
    auto* o = reinterpret_cast<std::int64_t*>(out.data());
    visit_numeric(*joint, [&]<class T>() {
        const T* a = reinterpret_cast<const T*>(s.data());
        const T* q = reinterpret_cast<const T*>(v.data());
        const std::int64_t n = s.size(), count = v.size();
        // Whether a sorted element x lies before the position of value y: x < y on the left
        // side, x <= y on the right.
        auto below = [right](T x, T y) {
            if constexpr (std::is_floating_point_v<T>) {
                // nan sorts last: before a nan value comes every number, and on the right side
                // every nan as well.
                return right ? (x <= y) | (y != y) : (x < y) | ((y != y) & (x == x));
            } else if constexpr (std::is_integral_v<T>) {
                return right ? x <= y : x < y;
            } else {
                return right ? !before(y, x, false) : before(x, y, false);
            }
        };
        // Branch-free binary searches, eight values side by side so that their loads overlap;
        // each search halves the same lengths, whatever the value. Values are independent, so
        // blocks of them run in parallel.
        auto search = [&](std::int64_t begin, std::int64_t end) {
            std::int64_t i = begin;
            for (; i + 8 <= end && n > 0; i += 8) {
                std::array<std::int64_t, 8> base{};
                std::int64_t len = n;
                while (len > 1) {
                    const std::int64_t half = len / 2;
                    for (std::size_t u = 0; u < 8; ++u) {
                        base[u] += below(a[base[u] + half - 1], q[i + static_cast<std::int64_t>(u)])
                                       ? half
                                       : 0;
                    }
                    len -= half;
                }
                for (std::size_t u = 0; u < 8; ++u) {
                    const auto k = i + static_cast<std::int64_t>(u);
                    o[k] = base[u] + (below(a[base[u]], q[k]) ? 1 : 0);
                }
            }
            for (; i < end; ++i) {
                const T* pos = right
                                   ? std::upper_bound(a, a + n, q[i],
                                                      [](T x, T y) { return before(x, y, false); })
                                   : std::lower_bound(a, a + n, q[i],
                                                      [](T x, T y) { return before(x, y, false); });
                o[i] = pos - a;
            }
        };
        const std::int64_t steps = std::bit_width(static_cast<std::uint64_t>(n)) + 1;
        const std::int64_t per = std::max<std::int64_t>(64, kBlockElements / steps);
        parallel_blocks(
            count, per,
            [&](std::int64_t, std::int64_t begin, std::int64_t end) { search(begin, end); },
            std::max<std::int64_t>(per, kSerialElements / steps));
    });
    return out;
}

/**
 * The groups of unique from `order`, the positions 0, ..., n - 1 sorted stably so that equal
 * ones (`equal(i, j)`) are adjacent: the first position and the count of each group, in sorted
 * order or in order of first appearance, and with `inverse` the group of every position.
 */
template <class Equal>
void group_runs(const std::vector<std::int64_t>& order, Equal&& equal, bool first_order,
                bool inverse, Unique& u) {
    const auto n = static_cast<std::int64_t>(order.size());
    // Runs of equal values in sorted order; the stable order puts each run's first input
    // position first.
    std::vector<std::int64_t> group_of(inverse ? static_cast<std::size_t>(n) : 0);
    std::int64_t groups = 0;
    for (std::int64_t k = 0; k < n; ++k) {
        std::int64_t i = order[static_cast<std::size_t>(k)];
        if (k == 0 || !equal(i, order[static_cast<std::size_t>(k - 1)])) {
            u.first_index.push_back(i);
            u.counts.push_back(0);
            ++groups;
        }
        u.counts.back() += 1;
        if (inverse) {
            group_of[static_cast<std::size_t>(i)] = groups - 1;
        }
    }
    std::vector<std::int64_t> rank;
    if (first_order) {
        std::vector<std::int64_t> by_first(static_cast<std::size_t>(groups));
        std::iota(by_first.begin(), by_first.end(), std::int64_t{0});
        argsort_values(DType::Int64, u.first_index.data(), groups, false, by_first.data());
        rank.assign(static_cast<std::size_t>(groups), 0);
        std::vector<std::int64_t> first(static_cast<std::size_t>(groups));
        std::vector<std::int64_t> count(static_cast<std::size_t>(groups));
        for (std::int64_t g = 0; g < groups; ++g) {
            std::int64_t old = by_first[static_cast<std::size_t>(g)];
            rank[static_cast<std::size_t>(old)] = g;
            first[static_cast<std::size_t>(g)] = u.first_index[static_cast<std::size_t>(old)];
            count[static_cast<std::size_t>(g)] = u.counts[static_cast<std::size_t>(old)];
        }
        u.first_index = std::move(first);
        u.counts = std::move(count);
    }
    if (inverse) {
        u.inverse.resize(static_cast<std::size_t>(n));
        for (std::int64_t i = 0; i < n; ++i) {
            std::int64_t g = group_of[static_cast<std::size_t>(i)];
            u.inverse[static_cast<std::size_t>(i)] =
                first_order ? rank[static_cast<std::size_t>(g)] : g;
        }
    }
}

Unique unique_numeric(const NDArray& x, bool first_order, bool positions, bool inverse,
                      bool counts) {
    // Only the sorting path below writes into f; it copies a contiguous vector first.
    const bool lies_flat = x.ndim() == 1 && x.c_contiguous();
    NDArray f = lies_flat ? x : flat(x);
    std::int64_t n = f.size();
    Unique u;
    std::vector<std::int64_t> counted;
    if (!first_order && !positions && !inverse && radix_sortable(f.dtype()) &&
        info(f.dtype()).kind != 'f' && count_distinct(f.dtype(), f.data(), n, counted, u.counts)) {
        // Integers of a narrow range: counted per value of the range, already in order.
        NDArray values =
            NDArray::allocate(DType::Int64, {static_cast<std::int64_t>(counted.size())});
        std::memcpy(values.data(), counted.data(), counted.size() * sizeof(std::int64_t));
        WarningFlags ignored;
        u.values = cast(values, f.dtype(), ignored);
        if (!counts) {
            u.counts.clear();
        }
        return u;
    }
    // Up to an eighth of the values distinct, at most kFewDistinct of them: counted in a hash
    // table and only the distinct values sorted. A table that fills up stops at most `most`
    // values after its start, a small part of the sort that then runs. Short inputs sort at once.
    constexpr std::int64_t kFewDistinct = 4096;
    constexpr std::int64_t kFewFrom = 1024;
    const std::int64_t most = std::min(kFewDistinct, n / 8);
    std::vector<char> few;
    if (!first_order && !positions && !inverse && radix_sortable(f.dtype()) && n >= kFewFrom &&
        few_distinct_values(f.dtype(), f.data(), n, most, few, u.counts)) {
        const auto groups = static_cast<std::int64_t>(u.counts.size());
        u.values = NDArray::allocate(f.dtype(), {groups});
        std::memcpy(u.values.data(), few.data(), few.size());
        if (!counts) {
            u.counts.clear();
        }
        return u;
    }
    if (!first_order && !positions && !inverse && radix_sortable(f.dtype())) {
        // Values (and counts) alone: sort the copy and keep the first of each run of equal
        // values, which is the first in input order since the sort keeps equal values in order.
        if (lies_flat) {
            f = f.copy();
        }
        sort_values(f.dtype(), f.data(), n, false);
        visit_numeric(f.dtype(), [&]<class T>() {
            const T* p = reinterpret_cast<const T*>(f.data());
            std::int64_t groups = 0;
            for (std::int64_t k = 0; k < n; ++k) {
                groups += k == 0 || !same(p[k], p[k - 1]) ? 1 : 0;
            }
            u.values = NDArray::allocate(f.dtype(), {groups});
            T* w = reinterpret_cast<T*>(u.values.data());
            if (counts) {
                u.counts.assign(static_cast<std::size_t>(groups), 0);
            }
            std::int64_t g = -1;
            for (std::int64_t k = 0; k < n; ++k) {
                if (k == 0 || !same(p[k], p[k - 1])) {
                    w[++g] = p[k];
                }
                if (counts) {
                    ++u.counts[static_cast<std::size_t>(g)];
                }
            }
        });
        return u;
    }
    if (first_order && radix_sortable(f.dtype())) {
        // In order of first appearance: one pass through a hash table.
        Distinct d = distinct_first(f.dtype(), f.data(), n, inverse);
        u.first_index = std::move(d.first_index);
        u.counts = std::move(d.counts);
        u.inverse = std::move(d.codes);
        const auto groups = static_cast<std::int64_t>(u.first_index.size());
        u.values = NDArray::allocate(f.dtype(), {groups});
        const std::int64_t item = f.itemsize();
        for (std::int64_t g = 0; g < groups; ++g) {
            std::memcpy(u.values.data() + g * item,
                        f.data() + u.first_index[static_cast<std::size_t>(g)] * item,
                        static_cast<std::size_t>(item));
        }
        return u;
    }
    std::vector<std::int64_t> order(static_cast<std::size_t>(n));
    std::iota(order.begin(), order.end(), std::int64_t{0});
    visit_numeric(f.dtype(), [&]<class T>() {
        const T* p = reinterpret_cast<const T*>(f.data());
        if (radix_sortable(f.dtype())) {
            argsort_values(f.dtype(), p, n, false, order.data());
        } else {
            std::stable_sort(order.begin(), order.end(), [p](std::int64_t i, std::int64_t j) {
                return before(p[i], p[j], false);
            });
        }
        group_runs(
            order, [p](std::int64_t i, std::int64_t j) { return same(p[i], p[j]); }, first_order,
            inverse, u);
        const auto groups = static_cast<std::int64_t>(u.first_index.size());
        u.values = NDArray::allocate(f.dtype(), {groups});
        T* w = reinterpret_cast<T*>(u.values.data());
        for (std::int64_t g = 0; g < groups; ++g) {
            w[g] = p[u.first_index[static_cast<std::size_t>(g)]];
        }
    });
    return u;
}

/**
 * Sub-arrays sort by one stable radix pass for each of their first kRadixElements elements, the
 * last first; runs that tie on all of these are then sorted by comparison of the rest. Eight
 * passes over a million int64 sub-arrays with few distinct values take a third of the time a
 * comparison sort does.
 */
constexpr std::int64_t kRadixElements = 8;

/**
 * The first index, count and code of the distinct sub-arrays of `keys` (numeric) along `axis`,
 * in lexical order of their elements in C order, or in order of first appearance.
 */
Unique unique_keys_along(const NDArray& keys, int axis, bool first_order, bool inverse) {
    // Row c of `r` holds element c of every sub-array: element c of sub-array i is p[c * n + i].
    Rows r = rows_of(keys, axis, true);
    const std::int64_t n = r.cols, m = r.rows;
    std::vector<std::int64_t> order(static_cast<std::size_t>(n));
    std::iota(order.begin(), order.end(), std::int64_t{0});
    Unique u;
    const DType dtype = keys.dtype();
    visit_numeric(dtype, [&]<class T>() {
        const T* p = reinterpret_cast<const T*>(r.data.data());
        // Lexical comparison and equality of sub-arrays i and j over elements [from, m).
        auto less = [p, n, m](std::int64_t from) {
            return [p, n, m, from](std::int64_t i, std::int64_t j) {
                for (std::int64_t c = from; c < m; ++c) {
                    if (before(p[c * n + i], p[c * n + j], false)) {
                        return true;
                    }
                    if (before(p[c * n + j], p[c * n + i], false)) {
                        return false;
                    }
                }
                return false;
            };
        };
        auto equal = [p, n](std::int64_t to) {
            return [p, n, to](std::int64_t i, std::int64_t j) {
                for (std::int64_t c = 0; c < to; ++c) {
                    if (!same(p[c * n + i], p[c * n + j])) {
                        return false;
                    }
                }
                return true;
            };
        };
        const std::int64_t radix = radix_sortable(dtype) ? std::min(m, kRadixElements) : 0;
        for (std::int64_t c = radix; c-- > 0;) {
            argsort_values(dtype, p + c * n, n, false, order.data());
        }
        if (radix < m) {
            // Ties on the first `radix` elements keep the input order, so sorting each run of
            // them stably by the rest gives the stable lexical order.
            const auto tied = equal(radix);
            const auto rest = less(radix);
            for (std::int64_t k = 0; k < n;) {
                std::int64_t end = k + 1;
                while (end < n && tied(order[static_cast<std::size_t>(k)],
                                       order[static_cast<std::size_t>(end)])) {
                    ++end;
                }
                std::stable_sort(order.begin() + k, order.begin() + end, rest);
                k = end;
            }
        }
        group_runs(order, equal(m), first_order, inverse, u);
    });
    return u;
}

// ---------------------------------------------------------------------------------------------
// Hashing

std::uint64_t mix(std::uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/** The 128-bit product of a and b folded to 64 bits (the mixing step of wyhash, Wang Yi). */
inline std::uint64_t fold_product(std::uint64_t a, std::uint64_t b) {
    unsigned __int128 r = static_cast<unsigned __int128>(a) * b;
    return static_cast<std::uint64_t>(r) ^ static_cast<std::uint64_t>(r >> 64);
}

inline std::uint64_t word_at(const char* p) {
    std::uint64_t w;
    std::memcpy(&w, p, 8);
    return w;
}

/**
 * The hash of the UTF-8 bytes of a string, a function of the bytes alone: the string as words
 * of 8 bytes (little-endian, zero past the end), taken in pairs by fold_product with the
 * length. Up to 16 bytes are one pair; longer strings fold 16 bytes at a time, the last pair
 * ending at the last byte. Inline elements hold zeros after their string, so their two words
 * are read from the element.
 */
inline std::uint64_t text_hash(const StringElement& e, const StringHeap* heap) {
    constexpr std::uint64_t kKey0 = 0xa0761d6478bd642fULL;
    constexpr std::uint64_t kKey1 = 0xe7037ed1a0b428dbULL;
    constexpr std::uint64_t kKey2 = 0x8ebc6af09c88c6e3ULL;
    std::size_t n = e.length;
    if (n <= kInlineBytes) {
        const char* p = reinterpret_cast<const char*>(&e) + 4;
        std::uint32_t high;
        std::memcpy(&high, p + 8, 4);
        return fold_product(word_at(p) ^ kKey0 ^ n, std::uint64_t{high} ^ kKey1);
    }
    const char* p = heap->view(e).data();
    if (n <= 16) {
        return fold_product(word_at(p) ^ kKey0 ^ n, (word_at(p + n - 8) >> (8 * (16 - n))) ^ kKey1);
    }
    std::uint64_t h = kKey2 ^ n;
    for (std::size_t i = 0; i + 16 < n; i += 16) {
        h = fold_product(word_at(p + i) ^ kKey0 ^ h, word_at(p + i + 8) ^ kKey1);
    }
    return fold_product(word_at(p + n - 16) ^ kKey0 ^ h, word_at(p + n - 8) ^ kKey1 ^ n);
}

/** Bits of a value with -0.0 equal to 0.0 and every nan equal to one nan. */
template <class T>
std::uint64_t bits_of(T v) {
    if constexpr (is_complex_v<T>) {
        return mix(bits_of(v.real())) ^ (bits_of(v.imag()) * 0x2545f4914f6cdd1dULL);
    } else if constexpr (std::is_floating_point_v<T>) {
        double d = static_cast<double>(v);
        if (std::isnan(d)) {
            d = std::numeric_limits<double>::quiet_NaN();
        }
        if (d == 0.0) {
            d = 0.0;
        }
        return std::bit_cast<std::uint64_t>(d);
    } else if constexpr (std::is_same_v<T, bool>) {
        return v ? 1 : 0;
    } else {
        return static_cast<std::uint64_t>(static_cast<std::int64_t>(v));
    }
}

} // namespace

NDArray sort(const NDArray& x, int axis, bool descending) {
    if (x.dtype() != DType::String) {
        return sort_numeric(x, axis, descending);
    }
    if (x.ndim() == 1 && !descending) {
        return string_kernels().sorted(x);
    }
    const NDArray codes = string_kernels().ranks(x);
    return take_along(x, argsort_numeric(std::span(&codes, 1), axis, descending, true), axis);
}

NDArray argsort(std::span<const NDArray> keys, int axis, bool descending, bool stable) {
    if (keys.size() == 1 && keys[0].dtype() == DType::String && keys[0].ndim() == 1 &&
        !descending) {
        return string_kernels().sort_order(keys[0]);
    }
    if (std::ranges::none_of(keys, [](const NDArray& k) { return k.dtype() == DType::String; })) {
        return argsort_numeric(keys, axis, descending, stable);
    }
    std::vector<NDArray> numeric(keys.begin(), keys.end());
    for (NDArray& k : numeric) {
        k = k.dtype() == DType::String ? string_kernels().ranks(k) : k;
    }
    return argsort_numeric(numeric, axis, descending, stable);
}

NDArray partition(const NDArray& x, std::int64_t k, int axis, bool indices, const char* function) {
    if (x.dtype() != DType::String) {
        return partition_numeric(x, k, axis, indices, function);
    }
    NDArray idx = partition_numeric(string_kernels().ranks(x), k, axis, true, function);
    return indices ? idx : take_along(x, idx, axis);
}

NDArray searchsorted(const NDArray& sorted, const NDArray& values, bool right) {
    if (sorted.ndim() != 1) {
        throw ValueError("searchsorted: x must be one-dimensional; search each row "
                         "separately, or flatten with x.reshape(-1) first");
    }
    if (sorted.dtype() == DType::String && values.dtype() == DType::String) {
        NDArray joint;
        auto [cs, cv] = joint_codes(sorted, values, joint);
        return searchsorted_numeric(cs, cv, right);
    }
    return searchsorted_numeric(sorted, values, right);
}

Unique unique(const NDArray& x, bool first_order, bool positions, bool inverse, bool counts) {
    if (x.dtype() != DType::String) {
        return unique_numeric(x, first_order, positions, inverse, counts);
    }
    Distinct s = first_order ? string_kernels().first_unique(x) : string_kernels().sorted_unique(x);
    Unique u;
    u.first_index = std::move(s.first_index);
    u.inverse = std::move(s.codes);
    u.counts = std::move(s.counts);
    u.values = pick(x, u.first_index);
    return u;
}

Unique unique_along(const NDArray& x, int axis, bool first_order, bool inverse) {
    // Ranks keep the order and equality of strings, so the numeric kernel serves them.
    Unique u = unique_keys_along(x.dtype() == DType::String ? string_kernels().ranks(x) : x, axis,
                                 first_order, inverse);
    // The chosen sub-arrays, gathered with the axis first and moved back.
    std::vector<int> order{axis};
    for (int d = 0; d < x.ndim(); ++d) {
        if (d != axis) {
            order.push_back(d);
        }
    }
    const NDArray moved = x.transposed(order).copy();
    Shape shape = moved.shape();
    shape[0] = static_cast<std::int64_t>(u.first_index.size());
    NDArray values = NDArray::allocate(x.dtype(), shape);
    values.share_strings(moved);
    const std::int64_t n = moved.shape()[0];
    const std::int64_t bytes = n == 0 ? 0 : moved.size() / n * moved.itemsize();
    for (std::size_t g = 0; g < u.first_index.size(); ++g) {
        std::memcpy(values.data() + static_cast<std::int64_t>(g) * bytes,
                    moved.data() + u.first_index[g] * bytes, static_cast<std::size_t>(bytes));
    }
    u.values = restore(values, order);
    return u;
}

NDArray set_union(const NDArray& a, const NDArray& b) {
    if (a.dtype() == DType::String && b.dtype() == DType::String) {
        // The strings of both, ranked once: equal strings get equal ranks.
        NDArray joint = concat({flat(a), flat(b)}, 0, "strings");
        Unique u = unique_numeric(string_kernels().ranks(joint), false, true, false, false);
        return pick(joint, u.first_index);
    }
    auto [fa, fb] = promoted_pair(a, b, "set_union");
    return unique_numeric(concat({fa, fb}, 0, "set_union"), false, false, false, false).values;
}

/**
 * The positions of the first occurrences of the distinct strings of the flat string array `x`,
 * in sorted order of the strings: distinct by hashing, then only the distinct ones are sorted.
 */
std::vector<std::int64_t> sorted_firsts(const NDArray& x) {
    Distinct d = string_kernels().first_unique(x);
    NDArray order = string_kernels().sort_order(pick(x, d.first_index));
    const auto* o = reinterpret_cast<const std::int64_t*>(order.data());
    std::vector<std::int64_t> out(d.first_index.size());
    for (std::size_t k = 0; k < out.size(); ++k) {
        out[k] = d.first_index[static_cast<std::size_t>(o[k])];
    }
    return out;
}

/** Positions i in [0, n) where the bool array `mask` is `want`. */
std::vector<std::int64_t> positions_where(const NDArray& mask, bool want) {
    const bool* m = reinterpret_cast<const bool*>(mask.data());
    std::vector<std::int64_t> out;
    for (std::int64_t i = 0; i < mask.size(); ++i) {
        if (m[i] == want) {
            out.push_back(i);
        }
    }
    return out;
}

Intersection set_intersection(const NDArray& a, const NDArray& b, bool indices) {
    if (a.dtype() == DType::String && b.dtype() == DType::String) {
        // The elements of `a` that occur in `b` (by hashing), and the sorted distinct strings
        // among them with their first places: only common strings are sorted.
        NDArray sa = flat(a), sb = flat(b);
        std::vector<std::int64_t> held_a = positions_where(string_kernels().isin(sa, sb), true);
        Intersection r;
        for (std::int64_t k : sorted_firsts(pick(sa, held_a))) {
            r.a_index.push_back(held_a[static_cast<std::size_t>(k)]);
        }
        r.values = pick(sa, r.a_index);
        if (!indices) {
            return r;
        }
        // First places in `b`: the common strings followed by the elements of `b` that hold one,
        // numbered by first appearance (by hashing), give the common strings the numbers 0 to
        // c - 1 and every such element the number of its string.
        std::vector<std::int64_t> held_b =
            positions_where(string_kernels().isin(sb, r.values), true);
        auto c = static_cast<std::size_t>(r.values.size());
        Distinct joint = string_kernels().first_unique(
            concat({r.values, pick(sb, held_b)}, 0, "set_intersection"));
        r.b_index.assign(c, -1);
        for (std::size_t j = 0; j < held_b.size(); ++j) {
            auto code = static_cast<std::size_t>(joint.codes[c + j]);
            if (r.b_index[code] < 0) {
                r.b_index[code] = held_b[j];
            }
        }
        return r;
    }
    auto [fa, fb] = promoted_pair(a, b, "set_intersection");
    Unique ua = unique_numeric(fa, false, true, false, false),
           ub = unique_numeric(fb, false, true, false, false);
    Intersection r;
    visit_numeric(fa.dtype(), [&]<class T>() {
        const T* p = reinterpret_cast<const T*>(ua.values.data());
        const T* q = reinterpret_cast<const T*>(ub.values.data());
        std::vector<slot_t<T>> common;
        std::int64_t i = 0, j = 0;
        while (i < ua.values.size() && j < ub.values.size()) {
            if (before(p[i], q[j], false)) {
                ++i;
            } else if (before(q[j], p[i], false)) {
                ++j;
            } else {
                common.push_back(static_cast<slot_t<T>>(p[i]));
                r.a_index.push_back(ua.first_index[static_cast<std::size_t>(i)]);
                r.b_index.push_back(ub.first_index[static_cast<std::size_t>(j)]);
                ++i;
                ++j;
            }
        }
        r.values = NDArray::allocate(fa.dtype(), {static_cast<std::int64_t>(common.size())});
        std::memcpy(r.values.data(), common.data(), common.size() * sizeof(T));
    });
    return r;
}

NDArray set_difference(const NDArray& a, const NDArray& b) {
    if (a.dtype() == DType::String && b.dtype() == DType::String) {
        // The elements of `a` that do not occur in `b` (by hashing), and their sorted distinct
        // strings.
        NDArray sa = flat(a);
        std::vector<std::int64_t> kept = positions_where(string_kernels().isin(sa, flat(b)), false);
        NDArray rest = pick(sa, kept);
        return pick(rest, string_kernels().sorted_unique(rest).first_index);
    }
    auto [fa, fb] = promoted_pair(a, b, "set_difference");
    Unique u = unique_numeric(fa, false, false, false, false);
    NDArray out;
    visit_numeric(fa.dtype(), [&]<class T>() {
        std::vector<slot_t<T>> set = sorted_distinct<T>(fb);
        const T* p = reinterpret_cast<const T*>(u.values.data());
        std::vector<slot_t<T>> keep;
        for (std::int64_t i = 0; i < u.values.size(); ++i) {
            if (!contains<T>(set, p[i])) {
                keep.push_back(static_cast<slot_t<T>>(p[i]));
            }
        }
        out = NDArray::allocate(fa.dtype(), {static_cast<std::int64_t>(keep.size())});
        std::memcpy(out.data(), keep.data(), keep.size() * sizeof(T));
    });
    return out;
}

NDArray isin(const NDArray& x, const NDArray& values) {
    if (x.dtype() == DType::String && values.dtype() == DType::String) {
        return string_kernels().isin(x, values);
    }
    auto [fa, fb] = promoted_pair(x, values, "isin");
    NDArray out = NDArray::allocate(DType::Bool, {fa.size()});
    if (radix_sortable(fa.dtype())) {
        isin_values(fa.dtype(), fa.data(), fa.size(), fb.data(), fb.size(),
                    reinterpret_cast<bool*>(out.data()));
        return out.reshaped(x.shape());
    }
    visit_numeric(fa.dtype(), [&]<class T>() {
        std::vector<slot_t<T>> set = sorted_distinct<T>(fb);
        const T* p = reinterpret_cast<const T*>(fa.data());
        bool* o = reinterpret_cast<bool*>(out.data());
        for (std::int64_t i = 0; i < fa.size(); ++i) {
            o[i] = contains<T>(set, p[i]);
        }
    });
    return out.reshaped(x.shape());
}

NDArray hash_values(std::span<const NDArray> columns, std::int64_t seed) {
    const std::int64_t n = columns.front().size();
    NDArray out = NDArray::allocate(DType::Int64, {n});
    auto* o = reinterpret_cast<std::uint64_t*>(out.data());
    for (std::int64_t i = 0; i < n; ++i) {
        o[i] = mix(static_cast<std::uint64_t>(seed));
    }
    for (const NDArray& column : columns) {
        const NDArray c = column.c_contiguous() ? column : column.copy();
        if (c.dtype() == DType::String) {
            const auto* e = reinterpret_cast<const StringElement*>(c.data());
            const StringHeap* heap = c.strings().get();
            // Blocks of 2^13 strings, as in the value kernels of pyst.strings.
            parallel_blocks(n, std::int64_t{1} << 13,
                            [&](std::int64_t, std::int64_t begin, std::int64_t end) {
                                for (std::int64_t i = begin; i < end; ++i) {
                                    o[i] = mix(o[i] ^ text_hash(e[i], heap));
                                }
                            });
            continue;
        }
        visit_numeric(c.dtype(), [&]<class T>() {
            const T* p = reinterpret_cast<const T*>(c.data());
            parallel_blocks(n, kBlockElements,
                            [&](std::int64_t, std::int64_t begin, std::int64_t end) {
                                for (std::int64_t i = begin; i < end; ++i) {
                                    o[i] = mix(o[i] ^ bits_of(p[i]));
                                }
                            });
        });
    }
    return out;
}

} // namespace pyst
