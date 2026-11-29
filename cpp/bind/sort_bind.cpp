// SPDX-License-Identifier: MIT
/**
 * @file
 * Sorting, searching, unique values, set operations, hashing, counting, histograms, quantiles
 * and closeness tests of the top level.
 *
 * Ordering rule shared by every function here: values sort ascending (or descending), complex
 * values by real part then imaginary part, and nan sorts last in both directions.
 */

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstring>
#include <functional>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "array/cast.hpp"
#include "array/elementwise.hpp"
#include "array/reduce.hpp"
#include "array/sort.hpp"
#include "array/spacing.hpp"
#include "array/string_heap.hpp"
#include "base/error.hpp"
#include "base/thread_pool.hpp"
#include "bind/bindings.hpp"
#include "bind/convert.hpp"
#include "strings/arrays.hpp"
#include "strings/column.hpp"

namespace pyst::bind {

namespace {

template <class T>
inline constexpr bool is_complex_v = false;
template <class T>
inline constexpr bool is_complex_v<std::complex<T>> = true;

template <class F>
decltype(auto) visit(DType d, F&& f) {
    switch (d) {
    case DType::Bool:
        return f.template operator()<bool>();
    case DType::UInt8:
        return f.template operator()<std::uint8_t>();
    case DType::Int32:
        return f.template operator()<std::int32_t>();
    case DType::Int64:
        return f.template operator()<std::int64_t>();
    case DType::Float32:
        return f.template operator()<float>();
    case DType::Float64:
        return f.template operator()<double>();
    case DType::Complex64:
        return f.template operator()<std::complex<float>>();
    case DType::Complex128:
        return f.template operator()<std::complex<double>>();
    case DType::String:
        break;
    }
    // TODO: string sorting arrives with the string dtype implementation.
    throw TypeError("sorting string arrays is not available yet");
}

template <class T>
bool is_nan(T v) {
    if constexpr (is_complex_v<T>) {
        return std::isnan(v.real()) || std::isnan(v.imag());
    } else if constexpr (std::is_floating_point_v<T>) {
        return std::isnan(v);
    } else {
        return false;
    }
}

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

NDArray array_arg(nb::handle x, const char* name, const char* parameter = "x") {
    if (!nb::isinstance<NDArray>(x)) {
        throw TypeError(std::string(name) + ": expected a pystat.ndarray for '" + parameter +
                        "', got " + nb::type_name(x.type()).c_str() + array_hint(x, parameter));
    }
    return nb::cast<NDArray>(x);
}

int axis_of(nb::handle axis, int ndim, const char* name) {
    std::int64_t a = index_arg(axis, name, "axis");
    std::int64_t b = a < 0 ? a + ndim : a;
    if (b < 0 || b >= ndim) {
        throw ValueError(std::string(name) + ": axis " + std::to_string(a) +
                         " is out of range for " + std::to_string(ndim) +
                         " dimensions; pass an axis from " + std::to_string(-ndim) + " to " +
                         std::to_string(ndim - 1));
    }
    return static_cast<int>(b);
}

bool bool_arg(nb::handle value, const char* name, const char* parameter) {
    if (!PyBool_Check(value.ptr())) {
        throw TypeError(std::string(name) + ": '" + parameter + "' must be True or False; pass " +
                        parameter + "=True or " + parameter + "=False");
    }
    return value.ptr() == Py_True;
}

/** `x` with `axis` moved last, as a contiguous array, and the permutation used. */
struct Rows {
    NDArray data;
    std::int64_t rows = 0, cols = 0;
    std::vector<int> order;
};

Rows rows_of(const NDArray& x, int axis) {
    Rows r;
    for (int d = 0; d < x.ndim(); ++d) {
        if (d != axis) {
            r.order.push_back(d);
        }
    }
    r.order.push_back(axis);
    NDArray view = x.transposed(r.order);
    r.data = view.copy();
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

/** Run `body(row)` for every row in parallel, in blocks that depend on the sizes only. */
template <class Body>
void for_rows(std::int64_t rows, std::int64_t cols, Body body) {
    std::int64_t per =
        std::max<std::int64_t>(1, (std::int64_t{1} << 15) / std::max<std::int64_t>(1, cols));
    parallel_for((rows + per - 1) / per, [&](std::int64_t b) {
        std::int64_t last = std::min(rows, (b + 1) * per);
        for (std::int64_t row = b * per; row < last; ++row) {
            body(row);
        }
    });
}

NDArray int64_vector(const std::vector<std::int64_t>& v) {
    NDArray a = NDArray::allocate(DType::Int64, {static_cast<std::int64_t>(v.size())});
    std::memcpy(a.data(), v.data(), v.size() * sizeof(std::int64_t));
    return a;
}

NDArray flat(const NDArray& x) {
    return x.reshaped({x.size()}).copy();
}

/**
 * The rank of every string among the distinct strings of `s` (equal strings share a rank), as an
 * int64 array of the same shape. Ranks preserve order and equality, so the numeric code paths can
 * sort, search and compare strings through them.
 */
NDArray string_codes(const NDArray& s) {
    return strings::ranks(s);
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

/** Elements of `a` reordered along `axis` by `indices` of the same shape. */
NDArray take_along(const NDArray& a, const NDArray& indices, int axis) {
    Rows r = rows_of(a, axis);
    Rows ri = rows_of(indices, axis);
    NDArray out = NDArray::allocate(a.dtype(), r.data.shape());
    out.share_strings(r.data);
    std::int64_t item = a.itemsize();
    const auto* idx = reinterpret_cast<const std::int64_t*>(ri.data.data());
    for (std::int64_t row = 0; row < r.rows; ++row) {
        for (std::int64_t c = 0; c < r.cols; ++c) {
            std::memcpy(out.data() + (row * r.cols + c) * item,
                        r.data.data() + (row * r.cols + idx[row * r.cols + c]) * item,
                        static_cast<std::size_t>(item));
        }
    }
    return restore(out, r.order);
}

/** Codes of the concatenation of two string arrays, split back into the two parts. */
std::pair<NDArray, NDArray> joint_codes(const NDArray& a, const NDArray& b, NDArray& joint) {
    joint = concat({flat(a), flat(b)}, 0, "strings");
    NDArray codes = string_codes(joint);
    NDArray ca = codes.with_geometry(codes.offset(), {a.size()}, {8}).copy();
    NDArray cb = codes.with_geometry(codes.offset() + a.size() * 8, {b.size()}, {8}).copy();
    return {ca.reshaped(a.shape()), cb.reshaped(b.shape())};
}

// ---------------------------------------------------------------------------------------------
// sort, argsort, partition

NDArray sort(const NDArray& x, int axis, bool descending) {
    Rows r = rows_of(x, axis);
    if (radix_sortable(x.dtype())) {
        const std::int64_t item = x.itemsize();
        for_rows(r.rows, r.cols, [&](std::int64_t row) {
            sort_values(x.dtype(), r.data.data() + row * r.cols * item, r.cols, descending);
        });
        return restore(r.data, r.order);
    }
    visit(x.dtype(), [&]<class T>() {
        T* p = reinterpret_cast<T*>(r.data.data());
        for_rows(r.rows, r.cols, [&](std::int64_t row) {
            T* q = p + row * r.cols;
            std::sort(q, q + r.cols, [descending](T a, T b) { return before(a, b, descending); });
        });
    });
    return restore(r.data, r.order);
}

NDArray argsort(const std::vector<NDArray>& keys, int axis, bool descending, bool stable) {
    std::vector<Rows> rows;
    for (const NDArray& k : keys) {
        rows.push_back(rows_of(k, axis));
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
                int decided = visit(k.data.dtype(), [&]<class T>() -> int {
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

NDArray partition(const NDArray& x, std::int64_t k, int axis, bool indices) {
    Rows r = rows_of(x, axis);
    if (k < -r.cols || k >= r.cols) {
        const char* name = indices ? "argpartition" : "partition";
        throw ValueError(std::string(name) + ": k=" + std::to_string(k) +
                         " is out of range for an axis of " + std::to_string(r.cols) +
                         "; pass k from " + std::to_string(-r.cols) + " to " +
                         std::to_string(r.cols - 1));
    }
    if (k < 0) {
        k += r.cols;
    }
    NDArray out = NDArray::allocate(indices ? DType::Int64 : x.dtype(), r.data.shape());
    if (!indices) {
        out.share_strings(r.data);
    }
    visit(x.dtype(), [&]<class T>() {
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

NDArray searchsorted(const NDArray& sorted, const NDArray& values, bool right) {
    if (sorted.ndim() != 1) {
        throw ValueError("searchsorted: x must be one-dimensional; search each row "
                         "separately, or flatten with x.reshape(-1) first");
    }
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
    visit(*joint, [&]<class T>() {
        const T* a = reinterpret_cast<const T*>(s.data());
        const T* q = reinterpret_cast<const T*>(v.data());
        std::int64_t n = s.size();
        for (std::int64_t i = 0; i < v.size(); ++i) {
            T value = q[i];
            const T* pos = right ? std::upper_bound(a, a + n, value,
                                                    [](T x, T y) { return before(x, y, false); })
                                 : std::lower_bound(a, a + n, value,
                                                    [](T x, T y) { return before(x, y, false); });
            o[i] = pos - a;
        }
    });
    return out;
}

// ---------------------------------------------------------------------------------------------
// unique and set operations on flattened arrays

struct Unique {
    NDArray values;
    std::vector<std::int64_t> first_index, inverse, counts;
};

/**
 * Distinct values of the flattened `x`, sorted or in order of first appearance, with the first
 * index of each (`positions`), the code of every element (`inverse`) and the counts as asked.
 */
Unique unique_flat(const NDArray& x, bool first_order, bool positions, bool inverse, bool counts) {
    NDArray f = flat(x);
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
    if (!first_order && !positions && !inverse && radix_sortable(f.dtype())) {
        // Values (and counts) alone: sort the copy and keep the first of each run of equal
        // values, which is the first in input order since the sort keeps equal values in order.
        sort_values(f.dtype(), f.data(), n, false);
        visit(f.dtype(), [&]<class T>() {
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
    visit(f.dtype(), [&]<class T>() {
        const T* p = reinterpret_cast<const T*>(f.data());
        if (radix_sortable(f.dtype())) {
            argsort_values(f.dtype(), p, n, false, order.data());
        } else {
            std::stable_sort(order.begin(), order.end(), [p](std::int64_t i, std::int64_t j) {
                return before(p[i], p[j], false);
            });
        }
        // Runs of equal values in sorted order; the stable order puts each run's first input
        // position first.
        std::vector<std::int64_t> group_of(inverse ? static_cast<std::size_t>(n) : 0);
        std::int64_t groups = 0;
        for (std::int64_t k = 0; k < n; ++k) {
            std::int64_t i = order[static_cast<std::size_t>(k)];
            if (k == 0 || !same(p[i], p[order[static_cast<std::size_t>(k - 1)]])) {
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
        u.values = NDArray::allocate(f.dtype(), {groups});
        T* w = reinterpret_cast<T*>(u.values.data());
        for (std::int64_t g = 0; g < groups; ++g) {
            w[g] = p[u.first_index[static_cast<std::size_t>(g)]];
        }
    });
    return u;
}

/** unique of a string array. */
Unique string_unique(const NDArray& a, bool first_order) {
    strings::Distinct s = first_order ? strings::first_unique(a) : strings::sorted_unique(a);
    Unique u;
    u.first_index = std::move(s.first_index);
    u.inverse = std::move(s.inverse);
    u.counts = std::move(s.counts);
    u.values = pick(a, u.first_index);
    return u;
}

std::pair<NDArray, NDArray> promoted_pair(const NDArray& a, const NDArray& b, const char* name) {
    auto joint = promote(a.dtype(), b.dtype());
    if (!joint) {
        throw TypeError(std::string(name) +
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
// hashing

std::uint64_t mix(std::uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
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

// ---------------------------------------------------------------------------------------------
// quantiles (Hyndman and Fan, Sample Quantiles in Statistical Packages, 1996)

struct QuantileMethod {
    const char* name;
    int type;
};

constexpr QuantileMethod kMethods[] = {
    {"inverted_cdf", 1},
    {"averaged_inverted_cdf", 2},
    {"closest_observation", 3},
    {"interpolated_inverted_cdf", 4},
    {"hazen", 5},
    {"weibull", 6},
    {"linear", 7},
    {"median_unbiased", 8},
    {"normal_unbiased", 9},
};

int method_type(const std::string& method) {
    for (const QuantileMethod& m : kMethods) {
        if (method == m.name) {
            return m.type;
        }
    }
    std::string names;
    for (const QuantileMethod& m : kMethods) {
        names += std::string(names.empty() ? "" : ", ") + "\"" + m.name + "\"";
    }
    throw ValueError("quantile: unknown method \"" + method + "\"; use one of " + names);
}

/** The integer part j and the fraction g = g + g_lo of a position h in the sorted sample. */
struct Position {
    std::int64_t j;
    double g;
    double g_lo;
};

/**
 * j = floor(h) and g = h - j as a double-double for h = (c_hi + c_lo) p + (a_hi + a_lo), with h
 * formed as a double-double (the product exactly by fma, the sums by error-free
 * transformations). Rounding h to float64 instead would put an error of up to n ulp(1) into g,
 * which the interpolation multiplies by the gap between neighbouring order statistics.
 */
Position position(double c_hi, double c_lo, double p, double a_hi, double a_lo) {
    double ph = c_hi * p;
    double pl = std::fma(c_hi, p, -ph) + c_lo * p;
    double s = ph + a_hi;
    double v = s - ph;
    double lo = ((ph - (s - v)) + (a_hi - v)) + (pl + a_lo);
    double hi = s + lo;
    lo -= hi - s;
    double j = std::floor(hi);
    if (hi == j && lo < 0) {
        j -= 1;
    }
    // hi - j is exact: it is a multiple of ulp(hi) below 1 (or 1 itself).
    double f = hi - j;
    double g = f + lo;
    return {static_cast<std::int64_t>(j), g, lo - (g - f)};
}

/** 1/3 = kThirdHi + kThirdLo to a relative 2^-107. */
constexpr double kThirdHi = 0x1.5555555555555p-2;
constexpr double kThirdLo = 0x1.5555555555555p-56;

/** Quantile p of the sorted sample x[0..n) by Hyndman-Fan definition `type`. */
/**
 * The quantile p of n values by definition `type`, reading the values through `order(i)`, the
 * order statistic of 0-based rank i.
 */
template <class Order>
double sample_quantile(const Order& order, std::int64_t n, double p, int type) {
    auto at = [&](std::int64_t j) {
        return order(std::clamp<std::int64_t>(j, 1, n) - 1);
    };
    double nd = static_cast<double>(n);
    if (type <= 3) {
        // The discontinuous definitions test whether n p is a whole number for the rounded
        // product, so that a decimal q such as 0.1 with n = 10 selects the order statistic its
        // decimal value names.
        double np = nd * p;
        if (type == 3) {
            np -= 0.5;
        }
        double j = std::floor(np);
        double g = np - j;
        auto jj = static_cast<std::int64_t>(j);
        if (type == 1) {
            return g > 0 ? at(jj + 1) : at(jj);
        }
        if (type == 2) {
            return g > 0 ? at(jj + 1) : 0.5 * (at(jj) + at(jj + 1));
        }
        return (g == 0 && jj % 2 == 0) ? at(jj) : at(jj + 1);
    }
    // h = (n + 1 - alpha - beta) p + alpha, with alpha = beta except for type 4.
    Position h{};
    switch (type) {
    case 4:
        h = position(nd, 0.0, p, 0.0, 0.0);
        break;
    case 5:
        h = position(nd, 0.0, p, 0.5, 0.0);
        break;
    case 6:
        h = position(nd + 1, 0.0, p, 0.0, 0.0);
        break;
    case 7:
        h = position(nd - 1, 0.0, p, 1.0, 0.0);
        break;
    case 8: {
        double c = nd + kThirdHi;
        h = position(c, (nd - c) + kThirdHi + kThirdLo, p, kThirdHi, kThirdLo);
        break;
    }
    default:
        h = position(nd + 0.25, 0.0, p, 0.375, 0.0);
        break;
    }
    if (h.j < 1) {
        return order(0);
    }
    if (h.j >= n) {
        return order(n - 1);
    }
    double lo = at(h.j), hi = at(h.j + 1);
    if (h.g == 0) {
        return lo;
    }
    // lo + g (hi - lo), rounded once from the double-double g d + lo; the difference is exact
    // for neighbours within a factor of two (Sterbenz). Where it overflows, (1 - g) lo + g hi.
    double d = hi - lo;
    if (std::isinf(d)) {
        return std::fma(h.g, hi, std::fma(-h.g, lo, lo));
    }
    double t = h.g * d;
    double e = std::fma(h.g, d, -t) + h.g_lo * d;
    double r = t + lo;
    double v = r - t;
    return r + (((t - (r - v)) + (lo - v)) + e);
}

/**
 * Check that the n values are non-negative and below `bins`, or with `grow` set `bins` to the
 * largest value plus one. The extremes come from one pass without branches on the values.
 */
template <class T>
void check_bins(const T* p, std::int64_t n, std::int64_t& bins, bool grow) {
    if (n == 0) {
        return;
    }
    constexpr std::int64_t kBlock = std::int64_t{1} << 16;
    const std::int64_t blocks = (n + kBlock - 1) / kBlock;
    std::vector<T> lows(static_cast<std::size_t>(blocks)), highs(static_cast<std::size_t>(blocks));
    auto extremes = [&](std::int64_t b) {
        T lo = std::numeric_limits<T>::max(), hi = std::numeric_limits<T>::min();
        const std::int64_t last = std::min(n, (b + 1) * kBlock);
        for (std::int64_t i = b * kBlock; i < last; ++i) {
            lo = p[i] < lo ? p[i] : lo;
            hi = p[i] > hi ? p[i] : hi;
        }
        lows[static_cast<std::size_t>(b)] = lo;
        highs[static_cast<std::size_t>(b)] = hi;
    };
    if (n >= (std::int64_t{1} << 17)) {
        parallel_for(blocks, extremes);
    } else {
        extremes(0);
    }
    const T low = *std::min_element(lows.begin(), lows.end());
    const T high = *std::max_element(highs.begin(), highs.end());
    if (low < 0) {
        throw ValueError("bincount: x must be non-negative; shift the values, "
                         "for example x - pyst.min(x)");
    }
    const auto top = static_cast<std::int64_t>(high);
    if (grow) {
        bins = std::max(bins, top + 1);
    } else if (top >= bins) {
        throw ValueError("bincount: the value " + std::to_string(top) +
                         " is not below length; pass length=" + std::to_string(top + 1) +
                         " or more, or None for max(x) + 1");
    }
}

/**
 * Occurrences of each value of the contiguous integer array `a` in `bins` bins. Large inputs
 * count into one histogram per part in parallel and add them; the counts are exact integers, so
 * the parts may follow the thread count.
 */
NDArray count_values(const NDArray& a, std::int64_t bins, bool grow) {
    NDArray out;
    auto run = [&]<class T>() {
        const T* p = reinterpret_cast<const T*>(a.data());
        const std::int64_t n = a.size();
        check_bins(p, n, bins, grow);
        out = NDArray::allocate(DType::Int64, {bins}, true);
        auto* o = reinterpret_cast<std::int64_t*>(out.data());
        const std::int64_t parts =
            std::min<std::int64_t>(num_threads(), n / (std::int64_t{1} << 16));
        // A histogram per part pays off only while the parts are much longer than the bins.
        if (parts < 2 || bins * 16 > n / std::max<std::int64_t>(parts, 1)) {
            for (std::int64_t i = 0; i < n; ++i) {
                ++o[p[i]];
            }
            return;
        }
        std::vector<std::vector<std::int64_t>> partial(static_cast<std::size_t>(parts));
        parallel_for(parts, [&](std::int64_t part) {
            auto& h = partial[static_cast<std::size_t>(part)];
            h.assign(static_cast<std::size_t>(bins), 0);
            const std::int64_t first = n * part / parts, last = n * (part + 1) / parts;
            for (std::int64_t i = first; i < last; ++i) {
                ++h[static_cast<std::size_t>(p[i])];
            }
        });
        const std::int64_t chunks = (bins + 4095) / 4096;
        parallel_for(chunks, [&](std::int64_t chunk) {
            const std::int64_t last = std::min(bins, (chunk + 1) * 4096);
            for (const auto& h : partial) {
                for (std::int64_t b = chunk * 4096; b < last; ++b) {
                    o[b] += h[static_cast<std::size_t>(b)];
                }
            }
        });
    };
    switch (a.dtype()) {
    case DType::UInt8:
        run.template operator()<std::uint8_t>();
        break;
    case DType::Int32:
        run.template operator()<std::int32_t>();
        break;
    default:
        run.template operator()<std::int64_t>();
        break;
    }
    return out;
}

} // namespace

/** quantile under the name `name` (median calls it with q = 0.5). */
nb::object quantile_impl(nb::handle x, nb::handle q, nb::handle axis, const std::string& method,
                         nb::handle weights, nb::handle keepdims, const std::string& nan,
                         const char* name) {
    NDArray a = array_arg(x, name);
    if (info(a.dtype()).kind == 'c' || a.dtype() == DType::String) {
        throw TypeError(std::string(name) + ": x must be real, got dtype " +
                        std::string(info(a.dtype()).name) +
                        "; pass pyst.real(x) for complex input or convert text with "
                        "x.astype(pyst.float64)");
    }
    int type = method_type(method);
    std::vector<double> ps;
    bool scalar_q = !nb::isinstance<NDArray>(q);
    Shape q_shape;
    if (scalar_q) {
        ps.push_back(float_arg(q, name, "q"));
    } else {
        NDArray qa = nb::cast<NDArray>(q);
        WarningFlags ignored;
        NDArray qf = cast(flat(qa), DType::Float64, ignored);
        const double* p = reinterpret_cast<const double*>(qf.data());
        ps.assign(p, p + qf.size());
        q_shape = qa.shape();
    }
    for (double p : ps) {
        if (!(p >= 0.0 && p <= 1.0)) {
            throw ValueError(std::string(name) + ": q must be in [0, 1]; give probabilities, for "
                                                 "example q=0.25 for the first quartile");
        }
    }
    bool keep = bool_arg(keepdims, name, "keepdims");
    std::vector<int> axes;
    if (!axis.is_none()) {
        std::vector<std::int64_t> raw;
        if (PyTuple_Check(axis.ptr()) || PyList_Check(axis.ptr())) {
            for (nb::handle h : nb::borrow<nb::sequence>(axis)) {
                raw.push_back(index_arg(h, name, "axis"));
            }
        } else {
            raw.push_back(index_arg(axis, name, "axis"));
        }
        axes = normalize_axes(raw, a.ndim(), name);
    } else {
        for (int d = 0; d < a.ndim(); ++d) {
            axes.push_back(d);
        }
    }
    std::vector<int> order;
    Shape kept, out_shape;
    for (int d = 0; d < a.ndim(); ++d) {
        bool reduced = std::find(axes.begin(), axes.end(), d) != axes.end();
        if (!reduced) {
            order.push_back(d);
            kept.push_back(a.shape()[static_cast<std::size_t>(d)]);
        }
        out_shape.push_back(reduced ? 1 : a.shape()[static_cast<std::size_t>(d)]);
    }
    for (int d : axes) {
        order.push_back(d);
    }
    WarningFlags ignored;
    NDArray moved = cast(a.transposed(order), DType::Float64, ignored);
    std::int64_t rows = shape_size(kept, name);
    std::int64_t cols = rows == 0 ? 0 : moved.size() / std::max<std::int64_t>(rows, 1);
    if (rows > 0 && cols == 0) {
        throw ValueError(std::string(name) + ": the input is empty along the reduced axes; "
                                             "reduce over axes of nonzero length");
    }
    const double* wp = nullptr;
    NDArray wm;
    if (!weights.is_none()) {
        if (type != 1) {
            throw ValueError(std::string(name) +
                             ": weights are supported with method=\"inverted_cdf\" "
                             "only; pass method=\"inverted_cdf\" or omit weights");
        }
        NDArray wa = array_arg(weights, name, "weights");
        if (wa.shape() != a.shape()) {
            throw ValueError(std::string(name) + ": weights need the shape of x; pass one "
                                                 "weight per element of x");
        }
        wm = cast(wa.transposed(order), DType::Float64, ignored);
        wp = reinterpret_cast<const double*>(wm.data());
    }
    const double* p = reinterpret_cast<const double*>(moved.data());
    std::size_t nq = ps.size();
    std::vector<double> results(static_cast<std::size_t>(rows) * nq);
    for_rows(rows, cols, [&](std::int64_t row) {
        std::vector<std::pair<double, double>> v;
        // Without weights the values alone, without nan, in `s`.
        std::vector<double> s;
        bool has_nan = false;
        const double* q = p + row * cols;
        if (wp == nullptr) {
            s.resize(static_cast<std::size_t>(cols));
            std::size_t kept = 0;
            for (std::int64_t c = 0; c < cols; ++c) {
                const double value = q[c];
                s[kept] = value;
                kept += std::isnan(value) ? 0 : 1;
            }
            has_nan = kept < s.size();
            s.resize(kept);
        } else {
            for (std::int64_t c = 0; c < cols; ++c) {
                double value = q[c];
                if (std::isnan(value)) {
                    has_nan = true;
                    continue;
                }
                v.push_back({value, wp[row * cols + c]});
            }
        }
        const bool empty = wp == nullptr ? s.empty() : v.empty();
        if (has_nan && nan == "raise") {
            throw ValueError(std::string(name) + ": the input contains nan and nan=\"raise\"; "
                                                 "use nan=\"omit\" to skip nan values");
        }
        std::vector<double> unweighted(nq);
        if (wp == nullptr && !empty && !(has_nan && nan == "propagate")) {
            const auto m = static_cast<std::int64_t>(s.size());
            // The order statistics every quantile reads: a first evaluation records their
            // ranks, which do not depend on the values.
            std::vector<std::int64_t> ranks;
            for (std::size_t k = 0; k < nq; ++k) {
                sample_quantile(
                    [&](std::int64_t i) {
                        ranks.push_back(i);
                        return 0.0;
                    },
                    m, ps[k], type);
            }
            std::sort(ranks.begin(), ranks.end());
            ranks.erase(std::unique(ranks.begin(), ranks.end()), ranks.end());
            std::function<double(std::int64_t)> order;
            std::vector<double> stats;
            if (m < 64 || static_cast<std::int64_t>(ranks.size()) > 32) {
                // Few values or many ranks: one sort serves them all.
                sort_values(DType::Float64, s.data(), m, false);
                order = [&](std::int64_t i) {
                    return s[static_cast<std::size_t>(i)];
                };
            } else {
                stats.resize(ranks.size());
                order_statistics(s.data(), m, ranks.data(), static_cast<std::int64_t>(ranks.size()),
                                 stats.data());
                order = [&](std::int64_t i) {
                    auto at = std::lower_bound(ranks.begin(), ranks.end(), i);
                    return stats[static_cast<std::size_t>(at - ranks.begin())];
                };
            }
            for (std::size_t k = 0; k < nq; ++k) {
                unweighted[k] = sample_quantile(order, m, ps[k], type);
            }
        }
        for (std::size_t k = 0; k < nq; ++k) {
            double r;
            if ((has_nan && nan == "propagate") || empty) {
                r = std::numeric_limits<double>::quiet_NaN();
            } else if (wp != nullptr) {
                std::sort(v.begin(), v.end());
                double total = 0;
                for (auto& e : v) {
                    total += e.second;
                }
                double target = ps[k] * total, acc = 0;
                r = v.back().first;
                for (auto& e : v) {
                    acc += e.second;
                    if (acc >= target && e.second > 0) {
                        r = e.first;
                        break;
                    }
                }
            } else {
                r = unweighted[k];
            }
            results[static_cast<std::size_t>(row) * nq + k] = r;
        }
    });
    if (nan != "propagate" && nan != "omit" && nan != "raise") {
        throw ValueError(std::string(name) + ": unknown nan \"" + nan +
                         "\"; use nan=\"propagate\", \"omit\" or \"raise\"");
    }
    // Layout: q's shape first, then the kept (or kept-with-ones) shape.
    Shape tail = keep ? out_shape : kept;
    Shape shape = q_shape;
    shape.insert(shape.end(), tail.begin(), tail.end());
    NDArray out = NDArray::allocate(DType::Float64, shape);
    auto* o = reinterpret_cast<double*>(out.data());
    for (std::size_t k = 0; k < nq; ++k) {
        for (std::int64_t row = 0; row < rows; ++row) {
            o[static_cast<std::int64_t>(k) * rows + row] =
                results[static_cast<std::size_t>(row) * nq + k];
        }
    }
    if (out.ndim() == 0) {
        return nb::float_(o[0]);
    }
    return nb::cast(out);
}

void bind_sort(nb::module_& m) {
    m.def(
        "sort",
        [](nb::handle x, nb::handle axis, nb::handle descending) {
            NDArray a = array_arg(x, "sort");
            int ax = axis_of(axis, a.ndim(), "sort");
            bool desc = bool_arg(descending, "sort", "descending");
            if (a.dtype() == DType::String) {
                if (a.ndim() == 1 && !desc) {
                    return maybe_without_gil(a.size(), [&] { return strings::sorted(a); });
                }
                return take_along(a, argsort({string_codes(a)}, ax, desc, true), ax);
            }
            return maybe_without_gil(a.size(), [&] { return sort(a, ax, desc); });
        },
        nb::arg("x"), nb::kw_only(), nb::arg("axis") = -1, nb::arg("descending") = false,
        "A sorted copy along an axis; nan sorts last, complex values by real then imaginary part.");

    // argsort of one array, lexical_argsort of several keys (a list or tuple).
    for (bool lexical : {false, true}) {
        const char* name = lexical ? "lexical_argsort" : "argsort";
        m.def(
            name,
            [lexical, name](nb::handle data, nb::handle axis, nb::handle descending,
                            nb::handle stable) {
                std::vector<NDArray> arrays;
                if (lexical) {
                    for (nb::handle h : sequence_arg(data, name, "keys")) {
                        arrays.push_back(array_arg(h, name, "keys"));
                    }
                } else {
                    arrays.push_back(array_arg(data, name, "x"));
                }
                if (!lexical && arrays.front().dtype() == DType::String &&
                    arrays.front().ndim() == 1 && !bool_arg(descending, name, "descending")) {
                    axis_of(axis, 1, name);
                    bool_arg(stable, name, "stable");
                    const NDArray& k = arrays.front();
                    return maybe_without_gil(k.size(), [&] { return strings::sort_order(k); });
                }
                for (NDArray& k : arrays) {
                    k = k.dtype() == DType::String ? string_codes(k) : k;
                }
                if (arrays.empty()) {
                    throw ValueError(std::string(name) + ": needs at least one key; give one "
                                                         "array per sort key");
                }
                for (const NDArray& k : arrays) {
                    if (k.shape() != arrays.front().shape()) {
                        throw ValueError(std::string(name) +
                                         ": every key needs the same shape; broadcast them first");
                    }
                }
                int ax = axis_of(axis, arrays.front().ndim(), name);
                bool desc = bool_arg(descending, name, "descending");
                bool keep = bool_arg(stable, name, "stable");
                return maybe_without_gil(arrays.front().size(),
                                         [&] { return argsort(arrays, ax, desc, keep); });
            },
            nb::arg(lexical ? "keys" : "x"), nb::kw_only(), nb::arg("axis") = -1,
            nb::arg("descending") = false, nb::arg("stable") = true,
            lexical ? "Indices that sort along an axis by the first key, then the next key among "
                      "ties; stable sorting keeps equal elements in their input order."
                    : "Indices that sort an array along an axis; stable sorting keeps equal "
                      "elements in their input order.");
    }

    for (bool indices : {false, true}) {
        const char* name = indices ? "argpartition" : "partition";
        m.def(
            name,
            [indices, name](nb::handle x, nb::handle k, nb::handle axis) {
                NDArray a = array_arg(x, name);
                int ax = axis_of(axis, a.ndim(), name);
                if (a.dtype() == DType::String) {
                    NDArray idx = partition(string_codes(a), index_arg(k, name, "k"), ax, true);
                    return indices ? idx : take_along(a, idx, ax);
                }
                return partition(a, index_arg(k, name, "k"), ax, indices);
            },
            nb::arg("x"), nb::arg("k"), nb::kw_only(), nb::arg("axis") = -1,
            indices ? "Indices that place element k in its sorted position with smaller elements "
                      "before it and larger ones after."
                    : "A copy with element k in its sorted position, smaller elements before it "
                      "and larger ones after.");
    }

    m.def(
        "searchsorted",
        [](nb::handle sorted, nb::handle values, const std::string& side) {
            if (side != "left" && side != "right") {
                throw ValueError("searchsorted: unknown side \"" + side +
                                 "\"; use side=\"left\" or \"right\"");
            }
            NDArray sa = array_arg(sorted, "searchsorted", "x");
            NDArray va = array_arg(values, "searchsorted", "values");
            if (sa.dtype() == DType::String && va.dtype() == DType::String) {
                NDArray joint;
                auto [cs, cv] = joint_codes(sa, va, joint);
                return searchsorted(cs, cv, side == "right");
            }
            return searchsorted(sa, va, side == "right");
        },
        nb::arg("x"), nb::arg("values"), nb::kw_only(), nb::arg("side") = "left",
        "Insertion positions of values in a sorted one-dimensional array.");

    m.def(
        "unique",
        [](nb::handle x, nb::handle axis, const std::string& order, nb::handle return_index,
           nb::handle return_inverse, nb::handle return_counts) -> nb::object {
            NDArray a = array_arg(x, "unique");
            if (!axis.is_none()) {
                // TODO: unique subarrays along an axis follow with the row hashing kernels.
                throw ValueError("unique: axis is not available yet; use axis=None");
            }
            if (order != "sorted" && order != "first") {
                throw ValueError("unique: unknown order \"" + order +
                                 "\"; use order=\"sorted\" or \"first\"");
            }
            bool ri = bool_arg(return_index, "unique", "return_indices");
            bool rv = bool_arg(return_inverse, "unique", "return_inverse");
            bool rc = bool_arg(return_counts, "unique", "return_counts");
            bool first = order == "first";
            Unique u;
            if (a.dtype() == DType::String) {
                u = maybe_without_gil(a.size(), [&] { return string_unique(a, first); });
            } else {
                u = maybe_without_gil(a.size(), [&] { return unique_flat(a, first, ri, rv, rc); });
            }
            if (!ri && !rv && !rc) {
                return nb::cast(u.values);
            }
            nb::list out;
            out.append(nb::cast(u.values));
            if (ri) {
                out.append(nb::cast(int64_vector(u.first_index)));
            }
            if (rv) {
                out.append(nb::cast(int64_vector(u.inverse).reshaped(a.shape())));
            }
            if (rc) {
                out.append(nb::cast(int64_vector(u.counts)));
            }
            return nb::tuple(out);
        },
        nb::arg("x"), nb::kw_only(), nb::arg("axis") = nb::none(), nb::arg("order") = "sorted",
        nb::arg("return_indices") = false, nb::arg("return_inverse") = false,
        nb::arg("return_counts") = false,
        "Distinct values, sorted or in order of first appearance; optionally the first index of "
        "each, the code of every input element (factorization) and the counts.");

    m.def(
        "isin",
        [](nb::handle x, nb::handle values) {
            NDArray a = array_arg(x, "isin");
            NDArray vals = array_arg(values, "isin", "values");
            if (a.dtype() == DType::String && vals.dtype() == DType::String) {
                return maybe_without_gil(a.size(), [&] { return strings::isin(a, vals); });
            }
            auto [fa, fb] = promoted_pair(a, vals, "isin");
            NDArray out = NDArray::allocate(DType::Bool, {fa.size()});
            if (radix_sortable(fa.dtype())) {
                maybe_without_gil(fa.size(), [&] {
                    isin_values(fa.dtype(), fa.data(), fa.size(), fb.data(), fb.size(),
                                reinterpret_cast<bool*>(out.data()));
                });
                return out.reshaped(a.shape());
            }
            visit(fa.dtype(), [&]<class T>() {
                std::vector<slot_t<T>> set = sorted_distinct<T>(fb);
                const T* p = reinterpret_cast<const T*>(fa.data());
                bool* o = reinterpret_cast<bool*>(out.data());
                for (std::int64_t i = 0; i < fa.size(); ++i) {
                    o[i] = contains<T>(set, p[i]);
                }
            });
            return out.reshaped(a.shape());
        },
        nb::arg("x"), nb::arg("values"), "True where an element of x occurs in values.");

    m.def(
        "set_union",
        [](nb::handle a, nb::handle b) {
            NDArray x = array_arg(a, "set_union", "a"), y = array_arg(b, "set_union", "b");
            if (x.dtype() == DType::String && y.dtype() == DType::String) {
                NDArray joint;
                joint_codes(x, y, joint);
                Unique u = unique_flat(string_codes(joint), false, true, false, false);
                return pick(joint, u.first_index);
            }
            auto [fa, fb] = promoted_pair(x, y, "set_union");
            return unique_flat(concat({fa, fb}, 0, "set_union"), false, false, false, false).values;
        },
        nb::arg("a"), nb::arg("b"), "Sorted distinct values that occur in a or b.");

    m.def(
        "set_intersection",
        [](nb::handle a, nb::handle b, nb::handle return_indices) -> nb::object {
            NDArray x = array_arg(a, "set_intersection", "a"),
                    y = array_arg(b, "set_intersection", "b");
            NDArray joint;
            bool strings = x.dtype() == DType::String && y.dtype() == DType::String;
            if (strings) {
                auto [cx, cy] = joint_codes(x, y, joint);
                x = cx;
                y = cy;
            }
            auto [fa, fb] = promoted_pair(x, y, "set_intersection");
            Unique ua = unique_flat(fa, false, true, false, false),
                   ub = unique_flat(fb, false, true, false, false);
            std::vector<std::int64_t> ia, ib;
            NDArray values;
            visit(fa.dtype(), [&]<class T>() {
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
                        ia.push_back(ua.first_index[static_cast<std::size_t>(i)]);
                        ib.push_back(ub.first_index[static_cast<std::size_t>(j)]);
                        ++i;
                        ++j;
                    }
                }
                values = NDArray::allocate(fa.dtype(), {static_cast<std::int64_t>(common.size())});
                std::memcpy(values.data(), common.data(), common.size() * sizeof(T));
            });
            if (strings) {
                values = pick(joint, ia);
            }
            if (!bool_arg(return_indices, "set_intersection", "return_indices")) {
                return nb::cast(values);
            }
            return nb::make_tuple(values, int64_vector(ia), int64_vector(ib));
        },
        nb::arg("a"), nb::arg("b"), nb::kw_only(), nb::arg("return_indices") = false,
        "Sorted distinct values that occur in both a and b; optionally their first indices in "
        "each.");

    m.def(
        "set_difference",
        [](nb::handle a, nb::handle b) {
            NDArray x = array_arg(a, "set_difference", "a"),
                    y = array_arg(b, "set_difference", "b");
            NDArray joint;
            bool strings = x.dtype() == DType::String && y.dtype() == DType::String;
            if (strings) {
                auto [cx, cy] = joint_codes(x, y, joint);
                x = cx;
                y = cy;
            }
            auto [fa, fb] = promoted_pair(x, y, "set_difference");
            Unique uq = unique_flat(fa, false, false, false, false);
            NDArray u = uq.values;
            NDArray out;
            visit(fa.dtype(), [&]<class T>() {
                std::vector<slot_t<T>> set = sorted_distinct<T>(fb);
                const T* p = reinterpret_cast<const T*>(u.data());
                std::vector<slot_t<T>> keep;
                for (std::int64_t i = 0; i < u.size(); ++i) {
                    if (!contains<T>(set, p[i])) {
                        keep.push_back(static_cast<slot_t<T>>(p[i]));
                    }
                }
                out = NDArray::allocate(fa.dtype(), {static_cast<std::int64_t>(keep.size())});
                std::memcpy(out.data(), keep.data(), keep.size() * sizeof(T));
            });
            if (strings) {
                // Codes of the first part index the joint array directly.
                std::vector<std::int64_t> positions;
                const auto* codes = reinterpret_cast<const std::int64_t*>(out.data());
                const auto* xs = reinterpret_cast<const std::int64_t*>(fa.data());
                for (std::int64_t k = 0; k < out.size(); ++k) {
                    for (std::int64_t i = 0; i < fa.size(); ++i) {
                        if (xs[i] == codes[k]) {
                            positions.push_back(i);
                            break;
                        }
                    }
                }
                return pick(joint, positions);
            }
            return out;
        },
        nb::arg("a"), nb::arg("b"), "Sorted distinct values of a that do not occur in b.");

    m.def(
        "hash_values",
        [](nb::handle arrays_value, nb::handle seed_value) {
            nb::tuple arrays = sequence_arg(arrays_value, "hash_values", "arrays");
            std::int64_t seed = index_arg(seed_value, "hash_values", "seed");
            std::vector<NDArray> columns;
            for (nb::handle h : arrays) {
                NDArray a = array_arg(h, "hash_values", "arrays");
                if (a.ndim() != 1) {
                    throw ValueError("hash_values: every array must be one-dimensional; "
                                     "pass the columns as separate one-dimensional arrays");
                }
                if (!columns.empty() && a.size() != columns.front().size()) {
                    throw ValueError("hash_values: every array needs the same length; pass "
                                     "columns of equal length, one value per row");
                }
                columns.push_back(a.copy());
            }
            if (columns.empty()) {
                throw ValueError("hash_values: needs at least one array; pass a list "
                                 "such as [x]");
            }
            std::int64_t n = columns.front().size();
            NDArray out = NDArray::allocate(DType::Int64, {n});
            auto* o = reinterpret_cast<std::uint64_t*>(out.data());
            for (std::int64_t i = 0; i < n; ++i) {
                o[i] = mix(static_cast<std::uint64_t>(seed));
            }
            for (const NDArray& c : columns) {
                if (c.dtype() == DType::String) {
                    const auto* e = reinterpret_cast<const StringElement*>(c.data());
                    const StringHeap* heap = c.strings().get();
                    maybe_without_gil(n, [&] {
                        strings::for_blocks(
                            n, strings::kValueBlock,
                            [&](std::int64_t, std::int64_t begin, std::int64_t end) {
                                for (std::int64_t i = begin; i < end; ++i) {
                                    // FNV-1a over the UTF-8 bytes, then the common mixing step.
                                    std::uint64_t h = 0xcbf29ce484222325ULL;
                                    for (char ch : string_of(e[i], heap)) {
                                        h = (h ^ static_cast<unsigned char>(ch)) * 0x100000001b3ULL;
                                    }
                                    o[i] = mix(o[i] ^ h);
                                }
                            });
                    });
                    continue;
                }
                visit(c.dtype(), [&]<class T>() {
                    const T* p = reinterpret_cast<const T*>(c.data());
                    for (std::int64_t i = 0; i < n; ++i) {
                        o[i] = mix(o[i] ^ bits_of(p[i]));
                    }
                });
            }
            return out;
        },
        nb::arg("arrays"), nb::kw_only(), nb::arg("seed") = 0,
        "A 64-bit hash per row of the given columns (as int64); equal rows hash equally, with "
        "-0.0 equal to 0.0 and every nan equal. The hash is stable across versions.");

    m.def(
        "bincount",
        [](nb::handle x, nb::handle weights, nb::handle length) {
            NDArray a = array_arg(x, "bincount");
            if (a.ndim() != 1 || (info(a.dtype()).kind != 'i' && info(a.dtype()).kind != 'u')) {
                throw TypeError("bincount: x must be a one-dimensional integer array; "
                                "convert with x.astype(pyst.int64) or x.reshape(-1)");
            }
            std::int64_t bins = length.is_none() ? 0 : index_arg(length, "bincount", "length");
            if (weights.is_none()) {
                NDArray c = a.c_contiguous() ? a : a.copy();
                return maybe_without_gil(c.size(),
                                         [&] { return count_values(c, bins, length.is_none()); });
            }
            WarningFlags ignored;
            NDArray idx = cast(a, DType::Int64, ignored);
            const auto* p = reinterpret_cast<const std::int64_t*>(idx.data());
            check_bins(p, idx.size(), bins, length.is_none());
            NDArray w = array_arg(weights, "bincount", "weights");
            if (w.shape()[0] != idx.size() || w.ndim() > 2) {
                throw ValueError("bincount: weights need shape (n,) or (n, k) for n values of "
                                 "x; pass one weight (or row of weights) per value of x");
            }
            NDArray wf = cast(w, DType::Float64, ignored);
            std::int64_t k = w.ndim() == 2 ? w.shape()[1] : 1;
            Shape shape = w.ndim() == 2 ? Shape{bins, k} : Shape{bins};
            NDArray out = NDArray::allocate(DType::Float64, shape, true);
            auto* o = reinterpret_cast<double*>(out.data());
            const auto* q = reinterpret_cast<const double*>(wf.data());
            // A single pass in input order: the sums do not depend on any thread count.
            for (std::int64_t i = 0; i < idx.size(); ++i) {
                for (std::int64_t c = 0; c < k; ++c) {
                    o[p[i] * k + c] += q[i * k + c];
                }
            }
            return out;
        },
        nb::arg("x"), nb::kw_only(), nb::arg("weights") = nb::none(),
        nb::arg("length") = nb::none(),
        "Count occurrences of each non-negative integer, or sum weights (also rows of an (n, k) "
        "weight array) per value.");

    m.def(
        "histogram",
        [](nb::handle x, nb::handle bins, nb::handle range, nb::handle weights,
           nb::handle density_value) {
            // One sample (shape (n,)) or the coordinates of n points (shape (n, d), a joint
            // histogram over the d columns).
            NDArray a = array_arg(x, "histogram", "x");
            if (info(a.dtype()).kind == 'c' || a.dtype() == DType::String) {
                throw TypeError("histogram: x must be real, got dtype " +
                                std::string(info(a.dtype()).name) +
                                "; pass pyst.real(x) for complex input or convert text with "
                                "x.astype(pyst.float64)");
            }
            if (a.ndim() != 1 && a.ndim() != 2) {
                throw ValueError("histogram: x must have shape (n,) or (n, d) for d coordinates, "
                                 "got " +
                                 std::to_string(a.ndim()) +
                                 " dimensions; reshape it, e.g. x.reshape(-1) for all values");
            }
            std::vector<NDArray> data;
            WarningFlags unused;
            if (a.ndim() == 1) {
                data.push_back(cast(flat(a), DType::Float64, unused));
            } else {
                for (std::int64_t d = 0; d < a.shape()[1]; ++d) {
                    NDArray column = a.with_geometry(a.offset() + d * a.strides()[1],
                                                     {a.shape()[0]}, {a.strides()[0]});
                    data.push_back(cast(flat(column), DType::Float64, unused));
                }
            }
            if (data.empty()) {
                throw ValueError("histogram: x needs at least one column; pass x of "
                                 "shape (n, d) with d >= 1");
            }
            std::int64_t n = data.front().size();
            for (const NDArray& d : data) {
                if (d.size() != n) {
                    throw ValueError("histogram: every sample needs the same number of "
                                     "values; pass the coordinates as one array of shape (n, d)");
                }
            }
            bool density = bool_arg(density_value, "histogram", "density");
            std::size_t dims = data.size();
            std::vector<std::vector<double>> edges(dims);
            for (std::size_t d = 0; d < dims; ++d) {
                nb::handle b = bins;
                if ((PyTuple_Check(bins.ptr()) || PyList_Check(bins.ptr())) && dims > 1) {
                    b = nb::borrow<nb::sequence>(bins)[d];
                }
                const double* p = reinterpret_cast<const double*>(data[d].data());
                if (nb::isinstance<NDArray>(b)) {
                    WarningFlags ignored;
                    NDArray e = cast(flat(nb::cast<NDArray>(b)), DType::Float64, ignored);
                    const double* q = reinterpret_cast<const double*>(e.data());
                    edges[d].assign(q, q + e.size());
                    bool finite = std::all_of(edges[d].begin(), edges[d].end(),
                                              [](double v) { return std::isfinite(v); });
                    if (edges[d].size() < 2 || !finite ||
                        !std::is_sorted(edges[d].begin(), edges[d].end())) {
                        throw ValueError("histogram: bin edges must be finite and increasing, at "
                                         "least two; sort them and drop nan and inf");
                    }
                    if (!range.is_none()) {
                        throw ValueError("histogram: range applies to a number of bins only; with "
                                         "edges, leave range out");
                    }
                    continue;
                }
                std::int64_t count = index_arg(b, "histogram", "bins");
                if (count < 1) {
                    throw ValueError("histogram: bins must be positive; pass bins=1 or "
                                     "more");
                }
                double lo = 0, hi = 0;
                if (!range.is_none()) {
                    nb::sequence r = nb::borrow<nb::sequence>(range);
                    nb::sequence rr = dims > 1 ? nb::borrow<nb::sequence>(r[d]) : r;
                    lo = float_arg(rr[0], "histogram", "range");
                    hi = float_arg(rr[1], "histogram", "range");
                    if (!std::isfinite(lo) || !std::isfinite(hi) || !(lo < hi)) {
                        throw ValueError("histogram: range must be two finite numbers with low < "
                                         "high; pass range=(low, high), for example (0, 1)");
                    }
                } else {
                    bool first = true;
                    for (std::int64_t i = 0; i < n; ++i) {
                        if (std::isnan(p[i])) {
                            continue;
                        }
                        lo = first ? p[i] : std::min(lo, p[i]);
                        hi = first ? p[i] : std::max(hi, p[i]);
                        first = false;
                    }
                }
                if (!std::isfinite(lo) || !std::isfinite(hi) || !std::isfinite(hi - lo)) {
                    throw ValueError("histogram: the data span inf or more than the float64 range, "
                                     "so equal-width bins do not exist; give a finite range or bin "
                                     "edges");
                }
                if (lo == hi) {
                    lo -= 0.5;
                    hi += 0.5;
                }
                // The points of linspace(lo, hi, count + 1).
                edges[d].resize(static_cast<std::size_t>(count) + 1);
                linspace_fill(lo, hi, count + 1, true, edges[d].data());
            }
            Shape shape;
            for (const auto& e : edges) {
                shape.push_back(static_cast<std::int64_t>(e.size()) - 1);
            }
            bool weighted = !weights.is_none();
            std::vector<double> w;
            if (weighted) {
                WarningFlags ignored;
                NDArray wa =
                    cast(flat(array_arg(weights, "histogram", "weights")), DType::Float64, ignored);
                if (wa.size() != n) {
                    throw ValueError("histogram: weights need one value per observation; "
                                     "pass weights of length " +
                                     std::to_string(n));
                }
                const double* q = reinterpret_cast<const double*>(wa.data());
                w.assign(q, q + n);
            }
            std::int64_t cells = shape_size(shape, "histogram");
            std::vector<double> counts(static_cast<std::size_t>(cells), 0.0);
            for (std::int64_t i = 0; i < n; ++i) {
                std::int64_t cell = 0;
                bool inside = true;
                for (std::size_t d = 0; d < dims; ++d) {
                    double v = reinterpret_cast<const double*>(data[d].data())[i];
                    const auto& e = edges[d];
                    if (std::isnan(v) || v < e.front() || v > e.back()) {
                        inside = false;
                        break;
                    }
                    // Bins are half-open [a, b) except the last, which includes its right edge.
                    auto pos = std::upper_bound(e.begin(), e.end(), v) - e.begin() - 1;
                    pos = std::min<std::int64_t>(pos, static_cast<std::int64_t>(e.size()) - 2);
                    cell = cell * shape[d] + pos;
                }
                if (inside) {
                    counts[static_cast<std::size_t>(cell)] +=
                        weighted ? w[static_cast<std::size_t>(i)] : 1.0;
                }
            }
            NDArray hist;
            if (density) {
                double total = std::accumulate(counts.begin(), counts.end(), 0.0);
                hist = NDArray::allocate(DType::Float64, shape);
                auto* o = reinterpret_cast<double*>(hist.data());
                Shape index(dims, 0);
                for (std::int64_t c = 0; c < cells; ++c) {
                    double volume = 1;
                    for (std::size_t d = 0; d < dims; ++d) {
                        volume *= edges[d][static_cast<std::size_t>(index[d]) + 1] -
                                  edges[d][static_cast<std::size_t>(index[d])];
                    }
                    o[c] = counts[static_cast<std::size_t>(c)] / (total * volume);
                    for (std::size_t d = dims; d-- > 0;) {
                        if (++index[d] < shape[d]) {
                            break;
                        }
                        index[d] = 0;
                    }
                }
            } else if (weighted) {
                hist = NDArray::allocate(DType::Float64, shape);
                std::memcpy(hist.data(), counts.data(), counts.size() * sizeof(double));
            } else {
                hist = NDArray::allocate(DType::Int64, shape);
                auto* o = reinterpret_cast<std::int64_t*>(hist.data());
                for (std::int64_t c = 0; c < cells; ++c) {
                    o[c] = static_cast<std::int64_t>(counts[static_cast<std::size_t>(c)]);
                }
            }
            auto edge_array = [](const std::vector<double>& e) {
                NDArray a =
                    NDArray::allocate(DType::Float64, {static_cast<std::int64_t>(e.size())});
                std::memcpy(a.data(), e.data(), e.size() * sizeof(double));
                return a;
            };
            if (dims == 1) {
                return nb::make_tuple(hist, edge_array(edges[0]));
            }
            nb::list edge_list;
            for (const auto& e : edges) {
                edge_list.append(nb::cast(edge_array(e)));
            }
            return nb::make_tuple(hist, nb::tuple(edge_list));
        },
        nb::arg("x"), nb::kw_only(), nb::arg("bins") = 10, nb::arg("range") = nb::none(),
        nb::arg("weights") = nb::none(), nb::arg("density") = false,
        "Counts of observations per bin, and the bin edges. x of shape (n, d) gives a joint "
        "histogram of n points in d coordinates. Bins are [a, b) except the last, which includes "
        "its right edge.");

    m.def(
        "quantile",
        [](nb::handle x, nb::handle q, nb::handle axis, const std::string& method,
           nb::handle weights, nb::handle keepdims, const std::string& nan) -> nb::object {
            return quantile_impl(x, q, axis, method, weights, keepdims, nan, "quantile");
        },
        nb::arg("x"), nb::arg("q"), nb::kw_only(), nb::arg("axis") = nb::none(),
        nb::arg("method") = "linear", nb::arg("weights") = nb::none(), nb::arg("keepdims") = false,
        nb::arg("nan") = "propagate",
        "Sample quantiles at probabilities q by one of the nine standard definitions; the "
        "result's leading axes follow q.");

    m.def(
        "median",
        [](nb::handle x, nb::handle axis, nb::handle weights, nb::handle keepdims,
           const std::string& nan) {
            return quantile_impl(x, nb::float_(0.5), axis,
                                 weights.is_none() ? "linear" : "inverted_cdf", weights, keepdims,
                                 nan, "median");
        },
        nb::arg("x"), nb::kw_only(), nb::arg("axis") = nb::none(), nb::arg("weights") = nb::none(),
        nb::arg("keepdims") = false, nb::arg("nan") = "propagate",
        "The middle value: the average of the two middle values for an even count; with weights, "
        "the smallest value whose cumulative weight reaches half.");

    for (bool all : {false, true}) {
        const char* name = all ? "allclose" : "isclose";
        m.def(
            name,
            [all, name](nb::handle a, nb::handle b, nb::handle rtol_value, nb::handle atol_value,
                        nb::handle equal_nan) -> nb::object {
                double rtol = float_arg(rtol_value, name, "rtol");
                double atol = float_arg(atol_value, name, "atol");
                bool scalar_a = false, scalar_b = false;
                NDArray x = elementwise_arg(a, name, "a", scalar_a);
                NDArray y = elementwise_arg(b, name, "b", scalar_b);
                if (all && x.shape() != y.shape()) {
                    throw ValueError("allclose: a and b need the same shape; compare "
                                     "broadcast shapes element-wise with isclose");
                }
                if (!(rtol >= 0) || !(atol >= 0)) {
                    throw ValueError(std::string(name) +
                                     ": rtol and atol must be non-negative; pass "
                                     "tolerances of 0 or more");
                }
                bool nan_equal = bool_arg(equal_nan, name, "equal_nan");
                auto joint = promote(x.dtype(), y.dtype());
                if (!joint) {
                    throw TypeError(std::string(name) +
                                    ": strings and numbers cannot be "
                                    "compared; convert one with astype so that both "
                                    "hold strings or both numbers");
                }
                DType c = (info(*joint).kind == 'c') ? DType::Complex128 : DType::Float64;
                WarningFlags ignored;
                Shape shape = broadcast_shapes(x.shape(), y.shape(), name);
                NDArray xb = NDArray::allocate(c, shape), yb = NDArray::allocate(c, shape);
                cast_into(x, xb, ignored);
                cast_into(y, yb, ignored);
                NDArray out = NDArray::allocate(DType::Bool, shape);
                bool* o = reinterpret_cast<bool*>(out.data());
                bool every = true;
                visit(c, [&]<class T>() {
                    if constexpr (std::is_same_v<T, double> ||
                                  std::is_same_v<T, std::complex<double>>) {
                        const T* p = reinterpret_cast<const T*>(xb.data());
                        const T* q = reinterpret_cast<const T*>(yb.data());
                        for (std::int64_t i = 0; i < out.size(); ++i) {
                            bool close;
                            if (is_nan(p[i]) || is_nan(q[i])) {
                                close = nan_equal && is_nan(p[i]) && is_nan(q[i]);
                            } else if (p[i] == q[i]) {
                                close = true;
                            } else {
                                double diff = std::abs(p[i] - q[i]);
                                double scale = std::max(std::abs(p[i]), std::abs(q[i]));
                                close = std::isfinite(diff) && diff <= std::max(rtol * scale, atol);
                            }
                            o[i] = close;
                            every = every && close;
                        }
                    }
                });
                if (all) {
                    return nb::bool_(every);
                }
                return elementwise_result(out, scalar_a && scalar_b);
            },
            nb::arg("a"), nb::arg("b"), nb::kw_only(), nb::arg("rtol") = nb::float_(1e-9),
            nb::arg("atol") = nb::float_(0.0), nb::arg("equal_nan") = false,
            all ? "True when every pair satisfies the isclose test; the shapes must be equal."
                : "True where |a - b| <= max(rtol * max(|a|, |b|), atol), a test symmetric in a "
                  "and b; nan is close to nan only with equal_nan=True.");
    }
}

} // namespace pyst::bind
