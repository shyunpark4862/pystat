// SPDX-License-Identifier: MIT
/**
 * @file
 * Shape and selection functions of the top level: joining, stacking, splitting, flipping, rolling,
 * tiling, repeating, padding, selecting with a condition, clipping, nonzero, taking along an
 * axis, axis moves, broadcasting, diagonals, triangles, grids, index conversion, memory sharing
 * and the result dtype.
 */

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "array/cast.hpp"
#include "array/elementwise.hpp"
#include "array/indexing.hpp"
#include "array/ndarray.hpp"
#include "base/error.hpp"
#include "base/thread_pool.hpp"
#include "bind/bindings.hpp"
#include "bind/call.hpp"
#include "bind/convert.hpp"
#include "bind/indexing.hpp"
#include "sparse/structure.hpp"

namespace pyst::bind {

namespace {

std::vector<NDArray> array_list(nb::handle arrays, const char* name) {
    std::vector<NDArray> out;
    for (nb::handle h : sequence_arg(arrays, name, "arrays")) {
        out.push_back(array_arg(h, name, "arrays"));
    }
    return out;
}

/** The axes of `axis`: every axis for None. */
std::vector<int> axis_list(nb::handle axis, int ndim, const char* name) {
    if (axis.is_none()) {
        std::vector<int> axes;
        for (int d = 0; d < ndim; ++d) {
            axes.push_back(d);
        }
        return axes;
    }
    return axes_arg(axis, ndim, name);
}

/** Two distinct axes, as axis=(a, b). */
std::pair<int, int> axis_pair(nb::handle axis, int ndim, const char* name) {
    std::vector<int> axes = axes_arg(axis, ndim, name);
    if (axes.size() != 2) {
        throw ValueError(std::string(name) + ": axis must name two axes, got " +
                         std::to_string(axes.size()) + "; pass two axes, for example axis=(0, 1)");
    }
    return {axes[0], axes[1]};
}

/** A view of `x` restricted to [begin, end) along `axis`. */
NDArray slice_axis(const NDArray& x, int axis, std::int64_t begin, std::int64_t end) {
    Shape shape = x.shape();
    shape[static_cast<std::size_t>(axis)] = end - begin;
    return x.with_geometry(x.offset() + begin * x.strides()[static_cast<std::size_t>(axis)], shape,
                           x.strides());
}

/** A view of `x` reversed along `axis`. */
NDArray reverse_axis(const NDArray& x, int axis) {
    std::int64_t n = x.shape()[static_cast<std::size_t>(axis)];
    Shape strides = x.strides();
    std::int64_t offset = x.offset();
    if (n > 0) {
        offset += (n - 1) * strides[static_cast<std::size_t>(axis)];
    }
    strides[static_cast<std::size_t>(axis)] = -strides[static_cast<std::size_t>(axis)];
    return x.with_geometry(offset, x.shape(), strides);
}

NDArray with_new_axis(const NDArray& x, int axis) {
    Shape shape = x.shape(), strides = x.strides();
    shape.insert(shape.begin() + axis, 1);
    strides.insert(strides.begin() + axis, 0);
    return x.with_geometry(x.offset(), shape, strides);
}

/** An operand next to dtype `partner`: an array, or a Python scalar promoted weakly. */
NDArray as_operand(nb::handle value, DType partner, const char* name, const char* parameter) {
    NDArray out;
    WarningFlags flags;
    if (!elementwise_operand(value, partner, out, flags, name)) {
        throw TypeError(std::string(name) + ": expected a pystat.ndarray or a Python number, got " +
                        nb::type_name(value.type()).c_str() + array_hint(value, parameter));
    }
    if (flags.any()) {
        emit_cast_warning(name, flags);
    }
    return out;
}

/**
 * A bound of `clip` next to dtype `partner`: like as_operand, but a Python int outside the
 * range of an integer partner saturates to the range instead of wrapping, and a float outside
 * float32's range becomes +-inf, without a warning (conventions section 7, Bounds).
 */
NDArray bound_operand(nb::handle value, DType partner, const char* name, const char* parameter) {
    char kind = info(partner).kind;
    if (scalar_kind(value) == PyScalar::Int && (kind == 'u' || kind == 'i')) {
        nb::int_ lo, hi;
        switch (partner) {
        case DType::UInt8:
            lo = nb::int_(0);
            hi = nb::int_(255);
            break;
        case DType::Int32:
            lo = nb::int_(std::numeric_limits<std::int32_t>::min());
            hi = nb::int_(std::numeric_limits<std::int32_t>::max());
            break;
        default:
            lo = nb::int_(std::numeric_limits<std::int64_t>::min());
            hi = nb::int_(std::numeric_limits<std::int64_t>::max());
        }
        nb::handle v = value;
        if (PyObject_RichCompareBool(value.ptr(), lo.ptr(), Py_LT) == 1) {
            v = lo;
        } else if (PyObject_RichCompareBool(value.ptr(), hi.ptr(), Py_GT) == 1) {
            v = hi;
        }
        WarningFlags ignored;
        NDArray one = scalar_array(v, partner, ignored, name);
        return one.with_geometry(one.offset(), {}, {});
    }
    if (scalar_kind(value) == PyScalar::Float && kind == 'f') {
        WarningFlags ignored;
        NDArray one = scalar_array(value, partner, ignored, name);
        return one.with_geometry(one.offset(), {}, {});
    }
    return as_operand(value, partner, name, parameter);
}

nb::tuple to_tuple(std::vector<NDArray> arrays) {
    nb::list items;
    for (NDArray& a : arrays) {
        items.append(to_python(std::move(a)));
    }
    return nb::tuple(items);
}

/** The values of an integer array as C-contiguous int64: the array itself when it is one. */
NDArray int64_values(const NDArray& a, const char* name) {
    if (info(a.dtype()).kind != 'i' && info(a.dtype()).kind != 'u') {
        throw TypeError(std::string(name) + ": expected an integer array, got dtype " +
                        std::string(info(a.dtype()).name) + "; convert with .astype(pyst.int64)");
    }
    if (a.dtype() == DType::Int64 && a.c_contiguous()) {
        return a;
    }
    WarningFlags ignored;
    return cast(a, DType::Int64, ignored);
}

} // namespace

void bind_shape(nb::module_& m) {
    def(
        m, "concat",
        [](nb::handle arrays, nb::handle axis) {
            if (!PyTuple_Check(arrays.ptr()) && !PyList_Check(arrays.ptr())) {
                throw TypeError("concat: expected a list or tuple of arrays, got " +
                                std::string(nb::type_name(arrays.type()).c_str()) +
                                "; pass the arrays as one list or tuple, e.g. (a, b)");
            }
            nb::sequence items = nb::borrow<nb::sequence>(arrays);
            // Lists and tuples expose their items directly; arrays are recognized by their type
            // before the lookup of the sparse type.
            const Py_ssize_t count = PySequence_Fast_GET_SIZE(arrays.ptr());
            PyObject** item = PySequence_Fast_ITEMS(arrays.ptr());
            bool any_sparse = false;
            for (Py_ssize_t i = 0; i < count; ++i) {
                any_sparse = any_sparse || (array_ptr(item[i]) == nullptr && is_sparse(item[i]));
            }
            if (any_sparse) {
                std::vector<sparse::SparseMatrix> parts;
                for (nb::handle h : items) {
                    if (!is_sparse(h)) {
                        throw TypeError("concat: sparse and dense matrices do not mix; convert "
                                        "with pyst.sparse.from_dense or pyst.sparse.to_dense");
                    }
                    parts.push_back(nb::cast<sparse::SparseMatrix>(h));
                }
                std::int64_t ax = index_arg(axis, "concat", "axis");
                if (ax < -2 || ax > 1) {
                    throw ValueError("concat: axis " + std::to_string(ax) +
                                     " is out of range for sparse matrices; use axis=0 or axis=1");
                }
                return nb::cast(sparse::concat(parts, static_cast<int>(ax < 0 ? ax + 2 : ax)));
            }
            // A few arrays are held on the stack: the heap allocation of a vector costs more
            // than joining short arrays.
            constexpr Py_ssize_t kOnStack = 8;
            std::array<NDArray, kOnStack> few;
            std::vector<NDArray> many;
            if (count > kOnStack) {
                many.reserve(static_cast<std::size_t>(count));
            }
            // The arrays are borrowed from their objects, as the element-wise operators do.
            auto part = [](PyObject* o) -> const NDArray& {
                const NDArray* a = array_ptr(o);
                if (a == nullptr) {
                    throw TypeError("concat: expected pystat.ndarray items in 'arrays', got " +
                                    std::string(nb::type_name(nb::handle(o).type()).c_str()) +
                                    array_hint(o, "arrays"));
                }
                return *a;
            };
            for (Py_ssize_t i = 0; i < count; ++i) {
                if (count > kOnStack) {
                    many.push_back(part(item[i]));
                } else {
                    few[static_cast<std::size_t>(i)] = part(item[i]);
                }
            }
            std::span<const NDArray> parts =
                count > kOnStack
                    ? std::span<const NDArray>(many)
                    : std::span<const NDArray>(few.data(), static_cast<std::size_t>(count));
            const std::int64_t ax = index_arg(axis, "concat", "axis");
            std::int64_t size = 0;
            for (const NDArray& p : parts) {
                size += p.size();
            }
            return to_python(maybe_without_gil(size, [&] { return concat(parts, ax, "concat"); }));
        },
        nb::arg("arrays"), nb::kw_only(), nb::arg("axis") = 0,
        "Join arrays along an existing axis; the dtype is the promotion of the inputs.");

    def(
        m, "stack",
        [](nb::handle arrays, nb::handle axis) {
            std::vector<NDArray> parts = array_list(arrays, "stack");
            if (parts.empty()) {
                throw ValueError("stack: needs at least one array; pass a non-empty list of "
                                 "arrays");
            }
            int ax = axis_arg(axis, parts.front().ndim() + 1, "stack");
            for (const NDArray& p : parts) {
                if (p.shape() != parts.front().shape()) {
                    throw ValueError("stack: every array needs the same shape; reshape or "
                                     "broadcast the arrays to one shape first");
                }
            }
            std::vector<NDArray> expanded;
            for (const NDArray& p : parts) {
                expanded.push_back(with_new_axis(p, ax));
            }
            return concat(expanded, ax, "stack");
        },
        nb::arg("arrays"), nb::kw_only(), nb::arg("axis") = 0,
        "Join arrays of equal shape along a new axis.");

    def(
        m, "split",
        [](nb::handle x, nb::handle sections, nb::handle indices, nb::handle axis) {
            const NDArray& a = array_arg(x, "split", "x");
            int ax = axis_arg(axis, a.ndim(), "split");
            std::int64_t n = a.shape()[static_cast<std::size_t>(ax)];
            std::vector<std::int64_t> cuts;
            if (sections.is_none() == indices.is_none()) {
                throw ValueError("split: give exactly one of sections and indices; pass "
                                 "sections=k for k equal parts or indices=[...] for cut points");
            }
            if (!sections.is_none()) {
                std::int64_t s = index_arg(sections, "split", "sections");
                if (s <= 0 || n % s != 0) {
                    throw ValueError("split: " + std::to_string(n) +
                                     " elements do not divide into " + std::to_string(s) +
                                     " equal sections; pass a positive divisor of " +
                                     std::to_string(n) + " or use indices=");
                }
                for (std::int64_t k = 1; k < s; ++k) {
                    cuts.push_back(k * (n / s));
                }
            } else {
                for (nb::handle h : sequence_arg(indices, "split", "indices")) {
                    std::int64_t c = index_arg(h, "split", "indices");
                    if (c < 0 || c > n || (!cuts.empty() && c < cuts.back())) {
                        throw ValueError("split: indices must be increasing and within the "
                                         "axis; pass cut points from 0 to " +
                                         std::to_string(n) + " in increasing order");
                    }
                    cuts.push_back(c);
                }
            }
            std::vector<NDArray> parts;
            std::int64_t begin = 0;
            for (std::int64_t c : cuts) {
                parts.push_back(slice_axis(a, ax, begin, c));
                begin = c;
            }
            parts.push_back(slice_axis(a, ax, begin, n));
            nb::list out;
            for (NDArray& p : parts) {
                out.append(to_python(std::move(p)));
            }
            return out;
        },
        nb::arg("x"), nb::kw_only(), nb::arg("sections") = nb::none(),
        nb::arg("indices") = nb::none(), nb::arg("axis") = 0,
        "Split into equal sections or at the given indices along an axis; the parts are views.");

    def(
        m, "flip",
        [](nb::handle x, nb::handle axis) {
            NDArray a = array_arg(x, "flip", "x");
            for (int ax : axis_list(axis, a.ndim(), "flip")) {
                a = reverse_axis(a, ax);
            }
            return a;
        },
        nb::arg("x"), nb::kw_only(), nb::arg("axis") = -1,
        "Reverse the order of elements along the given axes (the last by default); returns a "
        "view.");

    def(
        m, "roll",
        [](nb::handle x, nb::handle shift, nb::handle axis) {
            const NDArray& a = array_arg(x, "roll", "x");
            NDArray base = a;
            int ax = axis_arg(axis, a.ndim(), "roll");
            std::int64_t n = base.shape()[static_cast<std::size_t>(ax)];
            if (n == 0) {
                return a.copy();
            }
            std::int64_t s = index_arg(shift, "roll", "shift") % n;
            if (s < 0) {
                s += n;
            }
            NDArray rolled = concat(
                {slice_axis(base, ax, n - s, n), slice_axis(base, ax, 0, n - s)}, ax, "roll");
            return rolled;
        },
        nb::arg("x"), nb::arg("shift"), nb::kw_only(), nb::arg("axis") = -1,
        "Shift elements cyclically along an axis (the last by default).");

    def(
        m, "tile",
        [](nb::handle x, nb::handle reps_value) {
            const NDArray& a = array_arg(x, "tile", "x");
            Shape reps = shape_arg(reps_value, "tile");
            if (reps.size() != static_cast<std::size_t>(a.ndim())) {
                throw ValueError("tile: repetitions needs one count per axis of x (" +
                                 std::to_string(a.ndim()) + "); pass a tuple of " +
                                 std::to_string(a.ndim()) + " counts");
            }
            Shape result = a.shape();
            for (int d = 0; d < a.ndim(); ++d) {
                auto q = static_cast<std::size_t>(d);
                if (reps[q] < 0) {
                    throw ValueError("tile: repetition counts must be non-negative; give counts "
                                     ">= 0");
                }
                if (result[q] != 0 &&
                    reps[q] > std::numeric_limits<std::int64_t>::max() / result[q]) {
                    throw ValueError("tile: the result has too many elements; use smaller counts");
                }
                result[q] *= reps[q];
            }
            // The result must fit before any copy is made.
            const std::int64_t size = shape_size(result, "tile");
            return maybe_without_gil(size, [&] {
                NDArray cur = a;
                for (int d = 0; d < a.ndim(); ++d) {
                    std::vector<NDArray> copies(
                        static_cast<std::size_t>(reps[static_cast<std::size_t>(d)]), cur);
                    if (copies.empty()) {
                        Shape s = cur.shape();
                        s[static_cast<std::size_t>(d)] = 0;
                        cur = NDArray::allocate(cur.dtype(), s);
                    } else {
                        cur = concat(copies, d, "tile");
                    }
                }
                return cur;
            });
        },
        nb::arg("x"), nb::arg("repetitions"),
        "Repeat the whole array the given number of times per axis.");

    def(
        m, "repeat",
        [](nb::handle x, nb::handle repeats, nb::handle axis) {
            const NDArray& a = array_arg(x, "repeat", "x");
            NDArray base = a;
            int ax = axis_arg(axis, a.ndim(), "repeat");
            std::int64_t n = base.shape()[static_cast<std::size_t>(ax)];
            // Counts as C-contiguous int64 values, or one count for every element.
            NDArray count_array;
            const std::int64_t* counts = nullptr;
            std::int64_t uniform = 0;
            if (const NDArray* r = array_ptr(repeats)) {
                count_array = int64_values(*r, "repeat");
                if (r->size() != n) {
                    throw ValueError("repeat: repeats needs one count per element along the "
                                     "axis; pass " +
                                     std::to_string(n) + " counts or a single int");
                }
                counts = reinterpret_cast<const std::int64_t*>(count_array.data());
            } else {
                uniform = index_arg(repeats, "repeat", "repeats");
            }
            // The result's extent along the axis, checked before any view is made.
            std::int64_t total = 0;
            bool negative = false, overflow = false;
            if (counts != nullptr) {
                for (std::int64_t i = 0; i < n; ++i) {
                    negative |= counts[i] < 0;
                    overflow |= __builtin_add_overflow(total, counts[i], &total);
                }
            } else if (n > 0) {
                negative = uniform < 0;
                overflow = __builtin_mul_overflow(uniform, n, &total);
            }
            if (negative) {
                throw ValueError("repeat: counts must be non-negative; give counts >= 0");
            }
            if (overflow) {
                throw ValueError("repeat: the result has too many elements; use smaller counts");
            }
            Shape result = base.shape();
            result[static_cast<std::size_t>(ax)] = total;
            const std::int64_t size = shape_size(result, "repeat");
            if (a.dtype() != DType::String) {
                return maybe_without_gil(size,
                                         [&] { return repeat(a, ax, counts, uniform, total); });
            }
            return maybe_without_gil(size, [&] {
                std::vector<NDArray> parts;
                for (std::int64_t i = 0; i < n; ++i) {
                    const std::int64_t c = counts != nullptr ? counts[i] : uniform;
                    for (std::int64_t k = 0; k < c; ++k) {
                        parts.push_back(slice_axis(base, ax, i, i + 1));
                    }
                }
                if (parts.empty()) {
                    Shape s = base.shape();
                    s[static_cast<std::size_t>(ax)] = 0;
                    return NDArray::allocate(a.dtype(), s);
                }
                return concat(parts, ax, "repeat");
            });
        },
        nb::arg("x"), nb::arg("repeats"), nb::kw_only(), nb::arg("axis") = -1,
        "Repeat each element along an axis (the last by default).");

    def(
        m, "pad",
        [](nb::handle x, nb::handle width, nb::handle mode_value, nb::handle value) {
            const NDArray& a = array_arg(x, "pad", "x");
            std::string mode = choice_arg(mode_value, "pad", "mode",
                                          {"constant", "edge", "reflect", "symmetric", "wrap"});
            std::vector<std::pair<std::int64_t, std::int64_t>> w;
            if (PyIndex_Check(width.ptr()) && !PyBool_Check(width.ptr())) {
                std::int64_t v = index_arg(width, "pad", "width");
                w.assign(static_cast<std::size_t>(a.ndim()), {v, v});
            } else {
                for (nb::handle h : sequence_arg(width, "pad", "width")) {
                    nb::tuple pair = sequence_arg(h, "pad", "width");
                    if (pair.size() != 2) {
                        throw ValueError("pad: width needs (before, after) pairs; pass a pair of "
                                         "ints for each axis, or a single int");
                    }
                    w.push_back(
                        {index_arg(pair[0], "pad", "width"), index_arg(pair[1], "pad", "width")});
                }
                if (w.size() != static_cast<std::size_t>(a.ndim())) {
                    throw ValueError("pad: width needs one (before, after) pair per axis; pass " +
                                     std::to_string(a.ndim()) + " pairs or a single int");
                }
            }
            if (!value.is_none() && mode != "constant") {
                throw ValueError("pad: value applies to mode=\"constant\" only; leave it out "
                                 "for mode=\"" +
                                 mode + "\"");
            }
            // The fill value, converted (and warned about) once for the whole call.
            NDArray fill;
            if (mode == "constant") {
                WarningFlags flags;
                fill = value.is_none() ? NDArray::allocate(a.dtype(), {1}, true)
                                       : scalar_array(value, a.dtype(), flags, "pad");
                emit_cast_warning("pad", flags);
            }
            return maybe_without_gil(a.size(), [&] {
                NDArray cur = a;
                for (int d = 0; d < a.ndim(); ++d) {
                    auto [before, after] = w[static_cast<std::size_t>(d)];
                    if (before < 0 || after < 0) {
                        throw ValueError("pad: widths must be non-negative; pass widths of 0 or "
                                         "more");
                    }
                    std::int64_t n = cur.shape()[static_cast<std::size_t>(d)];
                    if (mode != "constant" && n == 0 && before + after > 0) {
                        throw ValueError("pad: mode \"" + mode +
                                         "\" needs a non-empty axis; use mode=\"constant\" for "
                                         "empty axes");
                    }
                    // The index of the source element for each padded position along this axis.
                    auto source = [&](std::int64_t i) -> std::int64_t {
                        if (mode == "edge") {
                            return std::clamp<std::int64_t>(i, 0, n - 1);
                        }
                        if (mode == "wrap") {
                            return ((i % n) + n) % n;
                        }
                        std::int64_t period = mode == "reflect" ? 2 * (n - 1) : 2 * n;
                        if (period == 0) {
                            return 0;
                        }
                        std::int64_t j = ((i % period) + period) % period;
                        if (mode == "reflect") {
                            return j < n ? j : period - j;
                        }
                        return j < n ? j : period - 1 - j;
                    };
                    std::vector<NDArray> parts;
                    Shape edge_shape = cur.shape();
                    auto constant_block = [&](std::int64_t count) {
                        Shape s = cur.shape();
                        s[static_cast<std::size_t>(d)] = count;
                        NDArray block = NDArray::allocate(cur.dtype(), s);
                        copy_into(fill.with_geometry(fill.offset(), {}, {}), block);
                        return block;
                    };
                    if (before > 0) {
                        if (mode == "constant") {
                            parts.push_back(constant_block(before));
                        } else {
                            for (std::int64_t i = -before; i < 0; ++i) {
                                std::int64_t s = source(i);
                                parts.push_back(slice_axis(cur, d, s, s + 1));
                            }
                        }
                    }
                    parts.push_back(cur);
                    if (after > 0) {
                        if (mode == "constant") {
                            parts.push_back(constant_block(after));
                        } else {
                            for (std::int64_t i = n; i < n + after; ++i) {
                                std::int64_t s = source(i);
                                parts.push_back(slice_axis(cur, d, s, s + 1));
                            }
                        }
                    }
                    cur = parts.size() == 1 ? cur : concat(parts, d, "pad");
                }
                return cur.buffer() == a.buffer() ? cur.copy() : cur;
            });
        },
        nb::arg("x"), nb::arg("width"), nb::kw_only(), nb::arg("mode") = "constant",
        nb::arg("value") = nb::none(),
        "Pad with `width` elements before and after each axis: a constant value (0, or the empty "
        "string, by default), the edge "
        "values, a reflection without (\"reflect\") or with (\"symmetric\") the edge, or a "
        "cyclic continuation (\"wrap\").");

    def(
        m, "where",
        [](nb::handle condition, nb::handle a, nb::handle b, nb::handle out) -> nb::object {
            bool scalar_c = false;
            NDArray c = elementwise_arg(condition, "where", "condition", scalar_c);
            const NDArray* a_array = array_ptr(a);
            const NDArray* b_array = array_ptr(b);
            DType partner = a_array ? a_array->dtype() : b_array ? b_array->dtype() : DType::Bool;
            NDArray x = as_operand(a, partner, "where", "a");
            NDArray y = as_operand(b, partner, "where", "b");
            const NDArray* o = out_arg(out, "where");
            NDArray r = maybe_without_gil(std::max({c.size(), x.size(), y.size()}),
                                          [&] { return where(c, x, y, o); });
            if (o != nullptr) {
                return nb::borrow(out);
            }
            bool all_scalar = scalar_c && a_array == nullptr && b_array == nullptr;
            return elementwise_result(r, all_scalar);
        },
        nb::arg("condition"), nb::arg("a"), nb::arg("b"), nb::kw_only(),
        nb::arg("out") = nb::none(),
        "Elements of a where the condition is True, of b elsewhere, with broadcasting.");

    def(
        m, "clip",
        [](nb::handle x, nb::handle low, nb::handle high, nb::handle out) -> nb::object {
            bool scalar = false;
            NDArray a = elementwise_arg(x, "clip", "x", scalar);
            NDArray lo = low.is_none() ? NDArray() : bound_operand(low, a.dtype(), "clip", "low");
            NDArray hi =
                high.is_none() ? NDArray() : bound_operand(high, a.dtype(), "clip", "high");
            const NDArray* o = out_arg(out, "clip");
            NDArray r = maybe_without_gil(a.size(), [&] {
                if (low.is_none() && high.is_none()) {
                    // No bound: a copy of x; binary copes with an out that overlaps x, the copy
                    // does so by reading x into a separate array first.
                    NDArray source = o != nullptr && may_share_memory(*o, a) ? a.copy() : a;
                    NDArray target = prepare_out(a.shape(), a.dtype(), o, "clip");
                    copy_into(source, target);
                    return target;
                }
                if (high.is_none()) {
                    return binary(Binary::Maximum, a, lo, o, "clip");
                }
                NDArray v = low.is_none() ? a : binary(Binary::Maximum, a, lo, nullptr, "clip");
                return binary(Binary::Minimum, v, hi, o, "clip");
            });
            return o != nullptr ? nb::borrow(out) : elementwise_result(r, scalar);
        },
        nb::arg("x"), nb::kw_only(), nb::arg("low") = nb::none(), nb::arg("high") = nb::none(),
        nb::arg("out") = nb::none(), "Limit values to [low, high]; nan stays nan.");

    def(
        m, "nonzero", [](nb::handle x) { return to_tuple(nonzero(array_arg(x, "nonzero", "x"))); },
        nb::arg("x"), "Indices of the nonzero elements, one int64 array per axis.");

    def(
        m, "take_along_axis",
        [](nb::handle x, nb::handle indices, nb::handle axis) {
            const NDArray& a = array_arg(x, "take_along_axis", "x");
            const NDArray& idx = array_arg(indices, "take_along_axis", "indices");
            return take_along_axis(a, idx, axis_arg(axis, a.ndim(), "take_along_axis"),
                                   "take_along_axis");
        },
        nb::arg("x"), nb::arg("indices"), nb::kw_only(), nb::arg("axis"),
        "Pick elements along an axis with an index array of the same dimensions (for example "
        "the result of argsort).");

    def(
        m, "transpose",
        [](nb::handle x, nb::handle axis) {
            const NDArray& a = array_arg(x, "transpose", "x");
            std::vector<int> order = axes_arg(axis, a.ndim(), "transpose");
            if (static_cast<int>(order.size()) != a.ndim()) {
                throw ValueError("transpose: axis must name every axis of x once, got " +
                                 std::to_string(order.size()) + " of " + std::to_string(a.ndim()) +
                                 "; give the new order of all axes, e.g. axis=(1, 0)");
            }
            return a.transposed(order);
        },
        nb::arg("x"), nb::kw_only(), nb::arg("axis"),
        "A view with the axes in the order given by axis (every axis once).");

    def(
        m, "move_axis",
        [](nb::handle x, nb::handle axis, nb::handle destination) {
            const NDArray& a = array_arg(x, "move_axis", "x");
            if (PyLong_CheckExact(axis.ptr()) && PyLong_CheckExact(destination.ptr())) {
                // One axis, the common case, without the lists of several.
                const int s = axis_arg(axis, a.ndim(), "move_axis");
                const int d = axis_arg(destination, a.ndim(), "move_axis", "destination");
                std::vector<int> order;
                order.reserve(static_cast<std::size_t>(a.ndim()));
                for (int k = 0; k < a.ndim(); ++k) {
                    if (k != s) {
                        order.push_back(k);
                    }
                }
                order.insert(order.begin() + d, s);
                return a.transposed(order);
            }
            std::vector<int> source = axes_arg(axis, a.ndim(), "move_axis");
            std::vector<int> target = axes_arg(destination, a.ndim(), "move_axis", "destination");
            if (source.size() != target.size()) {
                throw ValueError("move_axis: axis and destination name " +
                                 std::to_string(source.size()) + " and " +
                                 std::to_string(target.size()) +
                                 " axes; give one destination per moved axis");
            }
            // The axes that stay keep their order; each moved axis is placed at its destination,
            // in increasing order of the destinations.
            std::vector<int> order;
            for (int k = 0; k < a.ndim(); ++k) {
                if (std::find(source.begin(), source.end(), k) == source.end()) {
                    order.push_back(k);
                }
            }
            std::vector<std::pair<int, int>> moves;
            for (std::size_t i = 0; i < source.size(); ++i) {
                moves.emplace_back(target[i], source[i]);
            }
            std::sort(moves.begin(), moves.end());
            for (auto [to, from] : moves) {
                order.insert(order.begin() + to, from);
            }
            return a.transposed(order);
        },
        nb::arg("x"), nb::kw_only(), nb::arg("axis"), nb::arg("destination"),
        "A view with the given axes (an int or a tuple) moved to the destination positions; the "
        "other axes keep their order.");

    def(
        m, "broadcast_to",
        [](nb::handle x, nb::handle shape_value) {
            const NDArray& a = array_arg(x, "broadcast_to", "x");
            Shape shape = shape_arg(shape_value, "broadcast_to");
            if (broadcast_shapes(a.shape(), shape, "broadcast_to") != shape) {
                throw ValueError("broadcast_to: x does not broadcast to the requested shape; "
                                 "each axis of x must have extent 1 or the requested extent");
            }
            return a.with_geometry(a.offset(), shape, broadcast_strides(a, shape)).read_only();
        },
        nb::arg("x"), nb::arg("shape"),
        "A read-only view of x with the given shape (axes of extent 1 repeat).");

    def(
        m, "broadcast_shapes",
        [](nb::handle shapes_value) {
            nb::tuple shapes = sequence_arg(shapes_value, "broadcast_shapes", "shapes");
            Shape out;
            for (nb::handle h : shapes) {
                out = broadcast_shapes(out, shape_arg(h, "broadcast_shapes"), "broadcast_shapes");
            }
            nb::list items;
            for (std::int64_t e : out) {
                items.append(nb::int_(e));
            }
            return nb::tuple(items);
        },
        nb::arg("shapes"), "The shape that the given shapes (a list or tuple) broadcast to.");

    def(
        m, "diag",
        [](nb::handle v, nb::handle k_value) {
            const NDArray& a = array_arg(v, "diag", "x");
            if (a.ndim() != 1) {
                throw ValueError("diag: x must be one-dimensional; use pyst.diagonal to read a "
                                 "diagonal");
            }
            std::int64_t k = index_arg(k_value, "diag", "k");
            std::int64_t n = a.shape()[0] + (k < 0 ? -k : k);
            NDArray out = NDArray::allocate(a.dtype(), {n, n}, true, true);
            out.share_strings(a);
            std::int64_t item = a.itemsize();
            for (std::int64_t i = 0; i < a.shape()[0]; ++i) {
                std::int64_t r = k >= 0 ? i : i - k, c = k >= 0 ? i + k : i;
                std::memcpy(out.data() + (r * n + c) * item, a.data() + i * a.strides()[0],
                            static_cast<std::size_t>(item));
            }
            return out;
        },
        nb::arg("x"), nb::kw_only(), nb::arg("k") = 0,
        "A square matrix with v on diagonal k and zeros elsewhere.");

    def(
        m, "diagonal",
        [](nb::handle x, nb::handle k_value, nb::handle axis) -> nb::object {
            if (is_sparse(x)) {
                const auto& m = nb::cast<const sparse::SparseMatrix&>(x);
                auto [a1, a2] = axis_pair(axis, 2, "diagonal");
                std::int64_t k = index_arg(k_value, "diagonal", "k");
                return nb::cast(a1 == 0 ? sparse::diagonal(m, k)
                                        : sparse::diagonal(m.transposed(), k));
            }
            const NDArray& a = array_arg(x, "diagonal", "x");
            if (a.ndim() < 2) {
                throw ValueError("diagonal: x needs at least two dimensions; pass a matrix or "
                                 "a stack of matrices");
            }
            auto [a1, a2] = axis_pair(axis, a.ndim(), "diagonal");
            std::int64_t k = index_arg(k_value, "diagonal", "k");
            std::int64_t n1 = a.shape()[static_cast<std::size_t>(a1)],
                         n2 = a.shape()[static_cast<std::size_t>(a2)];
            std::int64_t offset = a.offset();
            std::int64_t len;
            if (k >= 0) {
                len = std::max<std::int64_t>(0, std::min(n1, n2 - k));
                offset += len > 0 ? k * a.strides()[static_cast<std::size_t>(a2)] : 0;
            } else {
                len = std::max<std::int64_t>(0, std::min(n1 + k, n2));
                offset += len > 0 ? -k * a.strides()[static_cast<std::size_t>(a1)] : 0;
            }
            Shape shape, strides;
            for (int d = 0; d < a.ndim(); ++d) {
                if (d != a1 && d != a2) {
                    shape.push_back(a.shape()[static_cast<std::size_t>(d)]);
                    strides.push_back(a.strides()[static_cast<std::size_t>(d)]);
                }
            }
            shape.push_back(len);
            strides.push_back(a.strides()[static_cast<std::size_t>(a1)] +
                              a.strides()[static_cast<std::size_t>(a2)]);
            return nb::cast(a.with_geometry(offset, shape, strides).read_only());
        },
        nb::arg("x"), nb::kw_only(), nb::arg("k") = 0, nb::arg("axis") = nb::make_tuple(-2, -1),
        "A read-only view of diagonal k over the given pair of axes.");

    for (bool lower : {true, false}) {
        const char* name = lower ? "tril" : "triu";
        def(
            m, name,
            [lower, name](nb::handle x, nb::handle k_value) -> nb::object {
                if (is_sparse(x)) {
                    return nb::cast(sparse::triangle(nb::cast<const sparse::SparseMatrix&>(x),
                                                     index_arg(k_value, name, "k"), lower));
                }
                const NDArray& a = array_arg(x, name, "x");
                if (a.ndim() < 2) {
                    throw ValueError(std::string(name) + ": x needs at least two dimensions; "
                                                         "pass a matrix or a stack of matrices");
                }
                std::int64_t k = index_arg(k_value, name, "k");
                const std::int64_t rows = a.shape()[static_cast<std::size_t>(a.ndim() - 2)];
                const std::int64_t cols = a.shape()[static_cast<std::size_t>(a.ndim() - 1)];
                const NDArray src = a.c_contiguous() ? a : a.copy();
                NDArray out = maybe_without_gil(a.size(), [&] {
                    NDArray o = NDArray::allocate(a.dtype(), a.shape());
                    o.share_strings(a);
                    const auto item = static_cast<std::size_t>(o.itemsize());
                    const std::int64_t lines = rows * cols == 0 ? 0 : o.size() / cols;
                    // Each row keeps one run of columns and zeros the rest; the zero word is the
                    // zero of every dtype, the empty text included.
                    parallel_lines(lines, o.size(), [&](std::int64_t line) {
                        const std::int64_t i = line % rows;
                        const std::int64_t edge =
                            std::clamp<std::int64_t>(lower ? i + k + 1 : i + k, 0, cols);
                        const auto first = static_cast<std::size_t>(lower ? 0 : edge);
                        const auto last = static_cast<std::size_t>(lower ? edge : cols);
                        const auto row = static_cast<std::size_t>(line * cols) * item;
                        char* to = o.data() + row;
                        const char* from = src.data() + row;
                        std::memset(to, 0, first * item);
                        std::memcpy(to + first * item, from + first * item, (last - first) * item);
                        std::memset(to + last * item, 0,
                                    (static_cast<std::size_t>(cols) - last) * item);
                    });
                    return o;
                });
                return nb::cast(out);
            },
            nb::arg("x"), nb::kw_only(), nb::arg("k") = 0,
            lower ? "A copy with the elements above diagonal k set to zero."
                  : "A copy with the elements below diagonal k set to zero.");
    }

    def(
        m, "triu_indices",
        [](nb::handle n_value, nb::handle k_value, nb::handle m_value) {
            std::int64_t n = index_arg(n_value, "triu_indices", "n");
            std::int64_t k = index_arg(k_value, "triu_indices", "k");
            std::int64_t mm = m_value.is_none() ? n : index_arg(m_value, "triu_indices", "m");
            mm = std::max<std::int64_t>(mm, 0);
            // Row i holds columns max(0, i + k) .. mm - 1; each row is written in place at the
            // count of the rows before it.
            std::vector<std::int64_t> start(static_cast<std::size_t>(std::max<std::int64_t>(n, 0)) +
                                            1);
            for (std::int64_t i = 0; i < n; ++i) {
                const std::int64_t row = mm - std::clamp<std::int64_t>(i + k, 0, mm);
                start[static_cast<std::size_t>(i + 1)] = start[static_cast<std::size_t>(i)] + row;
            }
            const std::int64_t total = start.back();
            NDArray r = NDArray::allocate(DType::Int64, {total});
            NDArray c = NDArray::allocate(DType::Int64, {total});
            maybe_without_gil(total, [&] {
                auto* rp = reinterpret_cast<std::int64_t*>(r.data());
                auto* cp = reinterpret_cast<std::int64_t*>(c.data());
                parallel_lines(std::max<std::int64_t>(n, 0), total, [&](std::int64_t i) {
                    const std::int64_t at = start[static_cast<std::size_t>(i)];
                    const std::int64_t first = std::clamp<std::int64_t>(i + k, 0, mm);
                    for (std::int64_t j = first; j < mm; ++j) {
                        rp[at + j - first] = i;
                        cp[at + j - first] = j;
                    }
                });
            });
            return to_tuple({r, c});
        },
        nb::arg("n"), nb::kw_only(), nb::arg("k") = 0, nb::arg("m") = nb::none(),
        "Row and column indices of the upper triangle from diagonal k of an n x m matrix; use the "
        "pair with k and the transpose for the lower triangle.");

    def(
        m, "meshgrid",
        [](nb::handle arrays_value, nb::handle indexing_value) {
            nb::tuple xs = sequence_arg(arrays_value, "meshgrid", "arrays");
            std::string indexing = choice_arg(indexing_value, "meshgrid", "indexing", {"ij", "xy"});
            std::vector<NDArray> axes;
            for (nb::handle h : xs) {
                const NDArray& a = array_arg(h, "meshgrid", "arrays");
                if (a.ndim() != 1) {
                    throw ValueError("meshgrid: every input must be one-dimensional; flatten "
                                     "the inputs with reshape(-1)");
                }
                axes.push_back(a);
            }
            std::size_t nd = axes.size();
            Shape shape;
            for (const NDArray& a : axes) {
                shape.push_back(a.shape()[0]);
            }
            if (indexing == "xy" && nd >= 2) {
                std::swap(shape[0], shape[1]);
            }
            std::vector<NDArray> out;
            for (std::size_t i = 0; i < nd; ++i) {
                std::size_t position = i;
                if (indexing == "xy" && nd >= 2 && i < 2) {
                    position = 1 - i;
                }
                Shape strides(nd, 0);
                strides[position] = axes[i].strides()[0];
                NDArray view = axes[i].with_geometry(axes[i].offset(), shape, strides);
                out.push_back(view.copy());
            }
            return to_tuple(out);
        },
        nb::arg("arrays"), nb::kw_only(), nb::arg("indexing") = "ij",
        "Coordinate arrays of a grid; \"ij\" indexes by input order, \"xy\" swaps the first two "
        "axes.");

    def(
        m, "unravel_index",
        [](nb::handle indices, nb::handle shape_value) {
            const NDArray& idx = array_arg(indices, "unravel_index", "indices");
            Shape shape = shape_arg(shape_value, "unravel_index");
            std::int64_t total = shape_size(shape, "unravel_index");
            const NDArray flat = int64_values(idx, "unravel_index");
            const auto* p = reinterpret_cast<const std::int64_t*>(flat.data());
            std::vector<NDArray> out;
            std::vector<std::int64_t*> coords;
            for (std::size_t d = 0; d < shape.size(); ++d) {
                out.push_back(NDArray::allocate(DType::Int64, idx.shape()));
                coords.push_back(reinterpret_cast<std::int64_t*>(out.back().data()));
            }
            const std::int64_t bad = maybe_without_gil(
                flat.size(), [&] { return unravel(p, flat.size(), shape, coords.data()); });
            if (bad >= 0) {
                throw ValueError("unravel_index: index " + std::to_string(p[bad]) +
                                 " is out of range for the shape; use indices from 0 to " +
                                 std::to_string(total - 1));
            }
            return to_tuple(out);
        },
        nb::arg("indices"), nb::arg("shape"),
        "Convert flat indices into one coordinate array per axis of `shape`.");

    def(
        m, "ravel_index",
        [](nb::handle indices, nb::handle shape_value) {
            Shape shape = shape_arg(shape_value, "ravel_index");
            shape_size(shape, "ravel_index"); // flat indices must fit in int64
            std::vector<NDArray> coords;
            for (nb::handle h : sequence_arg(indices, "ravel_index", "indices")) {
                coords.push_back(array_arg(h, "ravel_index", "indices"));
            }
            if (coords.size() != shape.size()) {
                throw ValueError("ravel_index: needs one coordinate array per axis of the "
                                 "shape; pass " +
                                 std::to_string(shape.size()) + " coordinate arrays");
            }
            Shape joint;
            for (const NDArray& c : coords) {
                joint = broadcast_shapes(joint, c.shape(), "ravel_index");
            }
            NDArray out = NDArray::allocate(DType::Int64, joint, true);
            auto* o = reinterpret_cast<std::int64_t*>(out.data());
            for (std::size_t d = 0; d < shape.size(); ++d) {
                WarningFlags ignored;
                NDArray c = NDArray::allocate(DType::Int64, joint);
                cast_into(coords[d], c, ignored);
                const auto* p = reinterpret_cast<const std::int64_t*>(c.data());
                for (std::int64_t k = 0; k < out.size(); ++k) {
                    if (p[k] < 0 || p[k] >= shape[d]) {
                        throw ValueError("ravel_index: a coordinate is out of range for its "
                                         "axis; use coordinates from 0 to the axis extent - 1");
                    }
                    o[k] = o[k] * shape[d] + p[k];
                }
            }
            return out;
        },
        nb::arg("indices"), nb::arg("shape"),
        "Convert one coordinate array per axis into flat indices of `shape`.");

    def(
        m, "shares_memory",
        [](nb::handle a, nb::handle b) {
            return may_share_memory(array_arg(a, "shares_memory", "a"),
                                    array_arg(b, "shares_memory", "b"));
        },
        nb::arg("a"), nb::arg("b"),
        "True when the bytes the elements of two arrays occupy overlap, whichever objects own "
        "the memory.");

    def(
        m, "result_dtype",
        [](nb::handle values_value) {
            nb::tuple items = sequence_arg(values_value, "result_dtype", "values");
            std::optional<DType> array_type;
            std::optional<DType> scalar;
            for (nb::handle h : items) {
                std::optional<DType> d;
                if (const NDArray* given = array_ptr(h)) {
                    d = given->dtype();
                } else if (PyUnicode_Check(h.ptr())) {
                    d = dtype_arg(h, "result_dtype", "arrays_or_dtypes");
                } else if (scalar_kind(h) != PyScalar::None) {
                    // The natural dtypes of numbers (bool, int64, float64, complex128) follow
                    // the order of their kinds; the highest kind decides.
                    DType k = natural_dtype(scalar_kind(h));
                    scalar = scalar ? std::max(*scalar, k) : k;
                    continue;
                } else {
                    d = dtype_arg(h, "result_dtype", "arrays_or_dtypes");
                }
                if (!array_type) {
                    array_type = d;
                } else {
                    auto joint = promote(*array_type, *d);
                    if (!joint) {
                        throw TypeError("result_dtype: strings and numbers do not promote; pass "
                                        "only numeric or only string values");
                    }
                    array_type = joint;
                }
            }
            if (!array_type) {
                if (!scalar) {
                    throw ValueError("result_dtype: needs at least one argument; pass a "
                                     "non-empty list of arrays, dtypes or numbers");
                }
                return dtype_object(*scalar);
            }
            if (scalar) {
                array_type = promote(*array_type, weak_promote(*scalar, *array_type));
            }
            return dtype_object(*array_type);
        },
        nb::arg("values"),
        "The dtype an operation on these arrays, dtypes and Python scalars (a list or tuple) "
        "produces.");
}

} // namespace pyst::bind
