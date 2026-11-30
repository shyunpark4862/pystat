// SPDX-License-Identifier: MIT
/**
 * @file
 * Gather and scatter for integer-array and boolean-mask indices.
 */

#include "bind/indexing.hpp"

#include <array>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "array/cast.hpp"
#include "array/indexing.hpp"
#include "base/error.hpp"
#include "base/small_vector.hpp"
#include "bind/bindings.hpp"
#include "bind/convert.hpp"

namespace pyst::bind {

namespace {

/** One axis after the basic parts are applied. */
struct Axis {
    std::int64_t stride = 0;
    std::int64_t extent = 0;
    int index = -1; ///< The selection index for this axis, or -1 for a full axis.
};

/** Integer index values as C-contiguous int64. */
NDArray as_int64(const NDArray& a) {
    if (a.dtype() == DType::Int64 && a.c_contiguous()) {
        return a;
    }
    WarningFlags ignored;
    NDArray c = cast(a, DType::Int64, ignored);
    return c.c_contiguous() ? c : c.copy();
}

Selection plan(const NDArray& a, nb::handle key, const char* function) {
    // Keys are short: neither list allocates for keys of up to eight parts and axes.
    SmallVector<nb::handle, 8> parts;
    if (PyTuple_Check(key.ptr())) {
        for (nb::handle h : nb::borrow<nb::tuple>(key)) {
            parts.push_back(h);
        }
    } else {
        parts.push_back(key);
    }
    int consumed = 0;
    for (nb::handle h : parts) {
        if (const NDArray* idx = array_ptr(h)) {
            consumed += idx->dtype() == DType::Bool ? idx->ndim() : 1;
        } else if (h.ptr() != Py_Ellipsis && !h.is_none()) {
            ++consumed;
        }
    }
    if (consumed > a.ndim()) {
        throw nb::index_error((std::string(function) +
                               ": too many indices for the array; give "
                               "at most " +
                               std::to_string(a.ndim()) +
                               " indices (a bool mask counts one per axis it covers)")
                                  .c_str());
    }
    Selection s;
    s.offset = a.offset();
    SmallVector<Axis, 8> axes;
    std::size_t axis = 0;
    for (nb::handle h : parts) {
        PyObject* o = h.ptr();
        if (o == Py_Ellipsis) {
            for (int k = 0; k < a.ndim() - consumed; ++k, ++axis) {
                axes.push_back({a.strides()[axis], a.shape()[axis], -1});
            }
        } else if (h.is_none()) {
            axes.push_back({0, 1, -1});
        } else if (PySlice_Check(o)) {
            Py_ssize_t start, stop, step;
            if (PySlice_Unpack(o, &start, &stop, &step) != 0) {
                throw nb::python_error();
            }
            Py_ssize_t n = PySlice_AdjustIndices(static_cast<Py_ssize_t>(a.shape()[axis]), &start,
                                                 &stop, step);
            s.offset += start * a.strides()[axis];
            axes.push_back({step * a.strides()[axis], n, -1});
            ++axis;
        } else if (const NDArray* index = array_ptr(h)) {
            const NDArray& idx = *index;
            if (idx.dtype() == DType::Bool) {
                for (int d = 0; d < idx.ndim(); ++d) {
                    if (idx.shape()[static_cast<std::size_t>(d)] !=
                        a.shape()[axis + static_cast<std::size_t>(d)]) {
                        throw nb::index_error(
                            (std::string(function) +
                             ": boolean mask shape does not match the indexed axes; give a mask "
                             "with the extents of the axes it indexes")
                                .c_str());
                    }
                }
                if (idx.ndim() == 0) {
                    continue;
                }
                // A mask over k axes selects its True elements in C order along those axes.
                SelectionIndex ix;
                ix.mask = true;
                ix.values = idx.c_contiguous() ? idx : idx.copy();
                auto id = static_cast<int>(s.indices.size());
                for (int d = 0; d < idx.ndim(); ++d, ++axis) {
                    ix.mask_strides.push_back(a.strides()[axis]);
                    axes.push_back({a.strides()[axis], a.shape()[axis], id});
                }
                s.indices.push_back(std::move(ix));
            } else {
                char kind = info(idx.dtype()).kind;
                if (kind != 'i' && kind != 'u') {
                    throw TypeError(std::string(function) +
                                    ": index arrays must have an integer or bool dtype; convert "
                                    "with idx.astype(pyst.int64)");
                }
                SelectionIndex ix;
                ix.values = as_int64(idx);
                ix.extent = a.shape()[axis];
                ix.stride = a.strides()[axis];
                axes.push_back(
                    {a.strides()[axis], a.shape()[axis], static_cast<int>(s.indices.size())});
                s.indices.push_back(std::move(ix));
                ++axis;
            }
        } else if (PyIndex_Check(o) && !PyBool_Check(o)) {
            std::int64_t i = index_arg(h, function, "index");
            std::int64_t n = a.shape()[axis];
            if (i < -n || i >= n) {
                throw nb::index_error((std::string(function) + ": index " + std::to_string(i) +
                                       " is out of bounds for extent " + std::to_string(n) +
                                       "; use an index from " + std::to_string(-n) + " to " +
                                       std::to_string(n - 1))
                                          .c_str());
            }
            s.offset += (i < 0 ? i + n : i) * a.strides()[axis];
            ++axis;
        } else {
            throw TypeError(std::string(function) +
                            ": expected int, slice, None, ..., an integer array or a bool "
                            "mask; convert lists with pyst.array");
        }
    }
    for (; axis < static_cast<std::size_t>(a.ndim()); ++axis) {
        axes.push_back({a.strides()[axis], a.shape()[axis], -1});
    }
    // The index shape goes where the indexed axes are when they are adjacent, in front otherwise.
    int first = -1, last = -1;
    for (std::size_t d = 0; d < axes.size(); ++d) {
        if (axes[d].index >= 0) {
            first = first < 0 ? static_cast<int>(d) : first;
            last = static_cast<int>(d);
        }
    }
    bool adjacent = true;
    for (int d = first; d <= last; ++d) {
        adjacent = adjacent && axes[static_cast<std::size_t>(d)].index >= 0;
    }
    for (std::size_t d = 0; d < axes.size(); ++d) {
        if (axes[d].index >= 0) {
            continue;
        }
        bool outer = adjacent && first >= 0 && static_cast<int>(d) < first;
        (outer ? s.outer_shape : s.inner_shape).push_back(axes[d].extent);
        (outer ? s.outer_strides : s.inner_strides).push_back(axes[d].stride);
    }
    return s;
}

[[noreturn]] void raise_fault(const IndexFault& f, const char* function) {
    throw nb::index_error((std::string(function) + ": index " + std::to_string(f.value) +
                           " is out of bounds for extent " + std::to_string(f.extent) +
                           "; use indices from " + std::to_string(-f.extent) + " to " +
                           std::to_string(f.extent - 1))
                              .c_str());
}

/** At most this many positions take the direct path of a vector indexed by one int64 array. */
constexpr std::int64_t kDirectElements = 4096;

/**
 * The int64 index array that alone indexes the vector `a` with few enough positions for the
 * direct path, or null. The direct path gives what the Selection kernels give, serially.
 */
const NDArray* direct_index(const NDArray& a, nb::handle key) {
    const NDArray* idx = array_ptr(key);
    if (idx == nullptr || a.ndim() != 1 || idx->dtype() != DType::Int64 || !idx->c_contiguous() ||
        idx->size() > kDirectElements) {
        return nullptr;
    }
    return idx;
}

/** The first index of `idx` outside [-extent, extent), in order. */
IndexFault direct_fault(const std::int64_t* idx, std::int64_t n, std::int64_t extent) {
    bool bad = false;
    for (std::int64_t k = 0; k < n; ++k) {
        bad |= idx[k] < -extent || idx[k] >= extent;
    }
    if (!bad) {
        return {};
    }
    for (std::int64_t k = 0;; ++k) {
        if (idx[k] < -extent || idx[k] >= extent) {
            return {true, idx[k], extent};
        }
    }
}

/**
 * The bool mask that alone indexes the vector `a`, contiguous and short enough for the serial
 * direct path, or null. The direct path gives what the Selection kernels give.
 */
const NDArray* direct_mask(const NDArray& a, nb::handle key) {
    const NDArray* mask = array_ptr(key);
    if (mask == nullptr || a.ndim() != 1 || mask->dtype() != DType::Bool || mask->ndim() != 1 ||
        mask->shape()[0] != a.shape()[0] || !mask->c_contiguous() || mask->size() >= kMaskSerial) {
        return nullptr;
    }
    return mask;
}

/**
 * The array `a` indexed at points: a key of one C-contiguous int64 array per axis, all of the
 * same shape. Returns the result, or nothing when the key is not of that form or an index lies
 * outside its axis (the general path then reports it).
 */
std::optional<NDArray> direct_points(const NDArray& a, nb::handle key) {
    if (!PyTuple_Check(key.ptr()) || a.ndim() < 2 || a.ndim() > kPointAxes ||
        PyTuple_GET_SIZE(key.ptr()) != a.ndim()) {
        return std::nullopt;
    }
    std::array<const std::int64_t*, kPointAxes> index{};
    const NDArray* first = nullptr;
    for (int d = 0; d < a.ndim(); ++d) {
        const NDArray* x = array_ptr(PyTuple_GET_ITEM(key.ptr(), d));
        if (x == nullptr || x->dtype() != DType::Int64 || !x->c_contiguous() ||
            (first != nullptr && x->shape() != first->shape())) {
            return std::nullopt;
        }
        first = first == nullptr ? x : first;
        index[static_cast<std::size_t>(d)] = reinterpret_cast<const std::int64_t*>(x->data());
    }
    NDArray out = NDArray::allocate(a.dtype(), first->shape());
    out.share_strings(a);
    const bool inside = maybe_without_gil(out.size(), [&] {
        return gather_points(out.data(), a.data(), a.strides().data(), a.shape().data(),
                             index.data(), a.ndim(), out.size(), a.itemsize());
    });
    if (!inside) {
        return std::nullopt;
    }
    return out;
}

} // namespace

bool has_array_index(nb::handle key) {
    if (array_ptr(key) != nullptr) {
        return true;
    }
    if (PyTuple_Check(key.ptr())) {
        for (nb::handle h : nb::borrow<nb::tuple>(key)) {
            if (array_ptr(h) != nullptr) {
                return true;
            }
        }
    }
    return false;
}

NDArray gather(const NDArray& a, nb::handle key) {
    if (const NDArray* index = direct_index(a, key)) {
        const auto* idx = reinterpret_cast<const std::int64_t*>(index->data());
        const std::int64_t n = index->size(), extent = a.shape()[0], stride = a.strides()[0];
        IndexFault fault = direct_fault(idx, n, extent);
        if (fault.found) {
            raise_fault(fault, "__getitem__");
        }
        NDArray out = NDArray::allocate(a.dtype(), index->shape());
        out.share_strings(a);
        const char* origin = a.data();
        char* dst = out.data();
        with_item_word(a.itemsize(), [&]<class T>() {
            for (std::int64_t k = 0; k < n; ++k) {
                std::int64_t i = idx[k] < 0 ? idx[k] + extent : idx[k];
                std::memcpy(dst + k * static_cast<std::int64_t>(sizeof(T)), origin + i * stride,
                            sizeof(T));
            }
        });
        return out;
    }
    if (std::optional<NDArray> points = direct_points(a, key)) {
        return std::move(*points);
    }
    if (const NDArray* mask = direct_mask(a, key)) {
        const auto* m = reinterpret_cast<const unsigned char*>(mask->data());
        const std::int64_t n = mask->size();
        return maybe_without_gil(n, [&] {
            const std::int64_t count = count_true(m, n);
            NDArray out = NDArray::allocate(a.dtype(), {count});
            out.share_strings(a);
            select_masked(out.data(), a.data(), a.strides()[0], m, n, count, a.itemsize());
            return out;
        });
    }
    Selection s = plan(a, key, "__getitem__");
    NDArray out = NDArray::allocate(a.dtype(), s.result_shape());
    out.share_strings(a);
    const char* base = static_cast<const char*>(a.buffer()->data());
    IndexFault fault =
        maybe_without_gil(out.size(), [&] { return s.gather(base, out.data(), a.itemsize()); });
    if (fault.found) {
        raise_fault(fault, "__getitem__");
    }
    return out;
}

void scatter(const NDArray& a, nb::handle key, nb::handle value) {
    require_writeable(a, "assignment");
    const NDArray* direct = direct_index(a, key);
    Selection s = direct != nullptr ? Selection{} : plan(a, key, "assignment");
    WarningFlags flags;
    // The value is used where it lies when it already has the result's layout; a single element
    // is written to every selected position without a temporary of the result's size.
    NDArray source;
    ScalarElement element;
    bool on_stack = false;
    bool scalar = false;
    std::int64_t selected = 0;
    if (const NDArray* value_array = array_ptr(value)) {
        const NDArray& v = *value_array;
        Shape result = direct != nullptr ? direct->shape() : s.result_shape();
        if (broadcast_shapes(v.shape(), result, "assignment") != result) {
            throw ValueError("assignment: a value of this shape cannot fill the selection; give "
                             "a value whose shape broadcasts to the selected shape");
        }
        selected = shape_size(result, "assignment");
        bool same_heap = a.dtype() != DType::String || v.strings() == a.strings();
        if (v.dtype() == a.dtype() && same_heap && v.shape() == result && v.c_contiguous() &&
            !may_share_memory(v, a)) {
            source = v;
        } else if (v.size() == 1) {
            source = NDArray::allocate(a.dtype(), v.shape());
            source.share_strings(a);
            cast_into(v, source, flags);
            // The element stands for every selected position, as a cast of the whole would.
            for (std::int64_t& c : flags.counts) {
                c *= selected;
            }
            flags.total = selected;
            scalar = true;
        } else {
            source = NDArray::allocate(a.dtype(), result);
            source.share_strings(a);
            cast_into(v, source, flags);
        }
    } else if (a.dtype() != DType::String && scalar_kind(value) != PyScalar::None) {
        // A number is read into an element on the stack.
        scalar_element(value, a.dtype(), flags, "assignment", element);
        on_stack = true;
        scalar = true;
        // Counting a mask's selection would cost a pass; the array's size bounds the work.
        selected = a.size();
    } else if (scalar_kind(value) != PyScalar::None) {
        NDArray one = scalar_array(value, a.dtype(), flags, "assignment");
        source = NDArray::allocate(a.dtype(), {1});
        source.share_strings(a);
        copy_into(one.with_geometry(one.offset(), {}, {}), source);
        scalar = true;
        // Counting a mask's selection would cost a pass; the array's size bounds the work.
        selected = a.size();
    } else {
        throw TypeError("assignment: expected a pystat.ndarray or a Python number; convert with "
                        "pyst.array(value)");
    }
    char* base = static_cast<char*>(a.buffer()->data());
    const char* data = on_stack ? element.bytes : source.data();
    if (direct != nullptr) {
        // Bounds first, so that nothing is written when an index is outside the axis; then the
        // positions in order, so that the last of repeated positions wins.
        const auto* idx = reinterpret_cast<const std::int64_t*>(direct->data());
        const std::int64_t n = direct->size(), extent = a.shape()[0], stride = a.strides()[0];
        IndexFault fault = direct_fault(idx, n, extent);
        if (fault.found) {
            raise_fault(fault, "assignment");
        }
        char* origin = a.data();
        with_item_word(a.itemsize(), [&]<class T>() {
            const std::int64_t step = scalar ? 0 : static_cast<std::int64_t>(sizeof(T));
            for (std::int64_t k = 0; k < n; ++k) {
                std::int64_t i = idx[k] < 0 ? idx[k] + extent : idx[k];
                std::memcpy(origin + i * stride, data + k * step, sizeof(T));
            }
        });
        emit_cast_warning("assignment", flags);
        return;
    }
    IndexFault fault =
        maybe_without_gil(selected, [&] { return s.scatter(base, data, scalar, a.itemsize()); });
    if (fault.found) {
        raise_fault(fault, "assignment");
    }
    emit_cast_warning("assignment", flags);
}

NDArray take_along_axis(const NDArray& a, const NDArray& indices, int axis, const char* function) {
    const char kind = info(indices.dtype()).kind;
    if (kind != 'i' && kind != 'u') {
        throw TypeError(std::string(function) + ": indices must have an integer dtype, got " +
                        std::string(info(indices.dtype()).name) +
                        "; convert with indices.astype(pyst.int64)");
    }
    if (indices.ndim() != a.ndim()) {
        throw ValueError(std::string(function) +
                         ": indices need the same number of dimensions as x; reshape indices to " +
                         std::to_string(a.ndim()) + " dimensions");
    }
    Shape shape = indices.shape();
    for (int d = 0; d < a.ndim(); ++d) {
        if (d != axis) {
            const auto q = static_cast<std::size_t>(d);
            shape[q] = broadcast_shapes({a.shape()[q]}, {indices.shape()[q]}, function)[0];
        }
    }
    NDArray out = NDArray::allocate(a.dtype(), shape);
    out.share_strings(a);
    WarningFlags ignored;
    NDArray idx = indices.dtype() == DType::Int64 ? indices : cast(indices, DType::Int64, ignored);
    IndexFault fault =
        maybe_without_gil(out.size(), [&] { return pyst::take_along_axis(a, idx, axis, out); });
    if (fault.found) {
        raise_fault(fault, function);
    }
    return out;
}

} // namespace pyst::bind
