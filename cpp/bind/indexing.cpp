// SPDX-License-Identifier: MIT
/**
 * @file
 * Gather and scatter for integer-array and boolean-mask indices.
 */

#include "bind/indexing.hpp"

#include <cstring>
#include <string>
#include <vector>

#include "array/cast.hpp"
#include "array/indexing.hpp"
#include "base/error.hpp"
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
    std::vector<nb::handle> parts;
    if (PyTuple_Check(key.ptr())) {
        for (nb::handle h : nb::borrow<nb::tuple>(key)) {
            parts.push_back(h);
        }
    } else {
        parts.push_back(key);
    }
    int consumed = 0;
    for (nb::handle h : parts) {
        if (nb::isinstance<NDArray>(h)) {
            NDArray idx = nb::cast<NDArray>(h);
            consumed += idx.dtype() == DType::Bool ? idx.ndim() : 1;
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
    std::vector<Axis> axes;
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
        } else if (nb::isinstance<NDArray>(h)) {
            NDArray idx = nb::cast<NDArray>(h);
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

/** Above this many selected elements the kernels run without the GIL. */
constexpr std::int64_t kReleaseElements = std::int64_t{1} << 15;

} // namespace

bool has_array_index(nb::handle key) {
    if (nb::isinstance<NDArray>(key)) {
        return true;
    }
    if (PyTuple_Check(key.ptr())) {
        for (nb::handle h : nb::borrow<nb::tuple>(key)) {
            if (nb::isinstance<NDArray>(h)) {
                return true;
            }
        }
    }
    return false;
}

NDArray gather(const NDArray& a, nb::handle key) {
    Selection s = plan(a, key, "__getitem__");
    NDArray out = NDArray::allocate(a.dtype(), s.result_shape());
    out.share_strings(a);
    const char* base = static_cast<const char*>(a.buffer()->data());
    IndexFault fault;
    if (out.size() >= kReleaseElements) {
        nb::gil_scoped_release released;
        fault = s.gather(base, out.data(), a.itemsize());
    } else {
        fault = s.gather(base, out.data(), a.itemsize());
    }
    if (fault.found) {
        raise_fault(fault, "__getitem__");
    }
    return out;
}

void scatter(const NDArray& a, nb::handle key, nb::handle value) {
    if (!a.writeable()) {
        throw ValueError("assignment: the array is read-only; assign into a writeable copy made "
                         "with x.copy()");
    }
    Selection s = plan(a, key, "assignment");
    WarningFlags flags;
    // The value is used where it lies when it already has the result's layout; a single element
    // is written to every selected position without a temporary of the result's size.
    NDArray source;
    bool scalar = false;
    std::int64_t selected = 0;
    if (nb::isinstance<NDArray>(value)) {
        NDArray v = nb::cast<NDArray>(value);
        Shape result = s.result_shape();
        if (broadcast_shapes(v.shape(), result, "assignment") != result) {
            throw ValueError("assignment: a value of this shape cannot fill the selection; give "
                             "a value whose shape broadcasts to the selected shape");
        }
        selected = shape_size(result, "assignment");
        bool same_heap = a.dtype() != DType::String || v.strings() == a.strings();
        if (v.dtype() == a.dtype() && same_heap && v.shape() == result && v.c_contiguous() &&
            v.buffer() != a.buffer()) {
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
    } else if (scalar_kind(value) != PyScalar::None) {
        NDArray one = scalar_array(value, a.dtype(), flags, "assignment");
        source = NDArray::allocate(a.dtype(), {1});
        source.share_strings(a);
        copy_into(one.with_geometry(one.offset(), {}, {}), source);
        flags.total = 1;
        scalar = true;
        // Counting a mask's selection would cost a pass; the array's size bounds the work.
        selected = a.size();
    } else {
        throw TypeError("assignment: expected a pystat.ndarray or a Python number; convert with "
                        "pyst.array(value)");
    }
    char* base = static_cast<char*>(a.buffer()->data());
    IndexFault fault;
    if (selected >= kReleaseElements) {
        nb::gil_scoped_release released;
        fault = s.scatter(base, source.data(), scalar, a.itemsize());
    } else {
        fault = s.scatter(base, source.data(), scalar, a.itemsize());
    }
    if (fault.found) {
        raise_fault(fault, "assignment");
    }
    emit_cast_warning("assignment", flags);
}

} // namespace pyst::bind
