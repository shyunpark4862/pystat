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
#include "base/error.hpp"
#include "bind/convert.hpp"

namespace pyst::bind {

namespace {

/** One axis of the selection after the basic parts are applied. */
struct Axis {
    std::int64_t stride = 0;
    std::int64_t extent = 0;
    int array = -1; ///< Index of the index array for this axis, or -1 for a full axis.
};

struct Plan {
    std::int64_t offset = 0;
    std::vector<Axis> axes;
    std::vector<std::vector<std::int64_t>> arrays; ///< Broadcast index arrays, flattened.
    Shape broadcast;
    Shape result;
    bool adjacent = true;
    std::size_t first_array_axis = 0;
};

std::vector<std::int64_t> as_int64(const NDArray& a) {
    WarningFlags ignored;
    NDArray c = cast(a, DType::Int64, ignored);
    const auto* p = reinterpret_cast<const std::int64_t*>(c.data());
    return std::vector<std::int64_t>(p, p + c.size());
}

Plan plan(const NDArray& a, nb::handle key) {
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
        throw nb::index_error("too many indices for the array");
    }
    Plan p;
    p.offset = a.offset();
    std::vector<NDArray> index_arrays;
    std::vector<Shape> array_shapes;
    std::size_t axis = 0;
    for (nb::handle h : parts) {
        PyObject* o = h.ptr();
        if (o == Py_Ellipsis) {
            for (int k = 0; k < a.ndim() - consumed; ++k, ++axis) {
                p.axes.push_back({a.strides()[axis], a.shape()[axis], -1});
            }
        } else if (h.is_none()) {
            p.axes.push_back({0, 1, -1});
        } else if (PySlice_Check(o)) {
            Py_ssize_t start, stop, step;
            if (PySlice_Unpack(o, &start, &stop, &step) != 0) {
                throw nb::python_error();
            }
            Py_ssize_t n = PySlice_AdjustIndices(static_cast<Py_ssize_t>(a.shape()[axis]), &start,
                                                 &stop, step);
            p.offset += start * a.strides()[axis];
            p.axes.push_back({step * a.strides()[axis], n, -1});
            ++axis;
        } else if (nb::isinstance<NDArray>(h)) {
            NDArray idx = nb::cast<NDArray>(h);
            if (idx.dtype() == DType::Bool) {
                // A mask over k axes is the k coordinate arrays of its True elements.
                for (int d = 0; d < idx.ndim(); ++d) {
                    if (idx.shape()[static_cast<std::size_t>(d)] !=
                        a.shape()[axis + static_cast<std::size_t>(d)]) {
                        throw nb::index_error("boolean mask shape does not match the indexed axes");
                    }
                }
                NDArray m = idx.copy();
                const bool* mp = reinterpret_cast<const bool*>(m.data());
                std::vector<std::vector<std::int64_t>> coords(static_cast<std::size_t>(idx.ndim()));
                Shape c(static_cast<std::size_t>(idx.ndim()), 0);
                for (std::int64_t k = 0; k < m.size(); ++k) {
                    if (mp[k]) {
                        for (int d = 0; d < idx.ndim(); ++d) {
                            coords[static_cast<std::size_t>(d)].push_back(
                                c[static_cast<std::size_t>(d)]);
                        }
                    }
                    for (std::size_t d = c.size(); d-- > 0;) {
                        if (++c[d] < idx.shape()[d]) {
                            break;
                        }
                        c[d] = 0;
                    }
                }
                for (int d = 0; d < idx.ndim(); ++d) {
                    p.axes.push_back(
                        {a.strides()[axis], a.shape()[axis], static_cast<int>(p.arrays.size())});
                    p.arrays.push_back(coords[static_cast<std::size_t>(d)]);
                    array_shapes.push_back(
                        {static_cast<std::int64_t>(coords[static_cast<std::size_t>(d)].size())});
                    ++axis;
                }
            } else {
                char kind = info(idx.dtype()).kind;
                if (kind != 'i' && kind != 'u') {
                    throw TypeError("index: index arrays must have an integer or bool dtype");
                }
                p.axes.push_back(
                    {a.strides()[axis], a.shape()[axis], static_cast<int>(p.arrays.size())});
                p.arrays.push_back(as_int64(idx));
                array_shapes.push_back(idx.shape());
                index_arrays.push_back(idx);
                ++axis;
            }
        } else if (PyIndex_Check(o) && !PyBool_Check(o)) {
            std::int64_t i = index_arg(h, "index", "index");
            std::int64_t n = a.shape()[axis];
            if (i < -n || i >= n) {
                throw nb::index_error("index is out of bounds");
            }
            p.offset += (i < 0 ? i + n : i) * a.strides()[axis];
            ++axis;
        } else {
            throw TypeError("index: expected int, slice, None, ..., an integer array or a bool "
                            "mask; convert lists with pyst.array");
        }
    }
    for (; axis < static_cast<std::size_t>(a.ndim()); ++axis) {
        p.axes.push_back({a.strides()[axis], a.shape()[axis], -1});
    }
    for (const Shape& s : array_shapes) {
        p.broadcast = broadcast_shapes(p.broadcast, s, "index");
    }
    // Broadcast every index array to the joint shape.
    std::int64_t count = shape_size(p.broadcast, "index");
    for (std::size_t k = 0; k < p.arrays.size(); ++k) {
        const Shape& s = array_shapes[k];
        std::vector<std::int64_t> full(static_cast<std::size_t>(count));
        Shape strides(p.broadcast.size(), 0);
        std::int64_t step = 1;
        for (std::size_t d = s.size(); d-- > 0;) {
            std::size_t target = p.broadcast.size() - s.size() + d;
            strides[target] = s[d] == 1 ? 0 : step;
            step *= s[d];
        }
        Shape c(p.broadcast.size(), 0);
        for (std::int64_t i = 0; i < count; ++i) {
            std::int64_t source = 0;
            for (std::size_t d = 0; d < c.size(); ++d) {
                source += c[d] * strides[d];
            }
            full[static_cast<std::size_t>(i)] = p.arrays[k][static_cast<std::size_t>(source)];
            for (std::size_t d = c.size(); d-- > 0;) {
                if (++c[d] < p.broadcast[d]) {
                    break;
                }
                c[d] = 0;
            }
        }
        p.arrays[k] = full;
    }
    // Where the broadcast axes go: at the first index array when all index arrays are adjacent.
    int first = -1, last = -1;
    for (std::size_t d = 0; d < p.axes.size(); ++d) {
        if (p.axes[d].array >= 0) {
            first = first < 0 ? static_cast<int>(d) : first;
            last = static_cast<int>(d);
        }
    }
    for (int d = first; d <= last; ++d) {
        if (p.axes[static_cast<std::size_t>(d)].array < 0) {
            p.adjacent = false;
        }
    }
    p.first_array_axis = p.adjacent ? static_cast<std::size_t>(first) : 0;
    bool placed = false;
    for (std::size_t d = 0; d < p.axes.size(); ++d) {
        if (p.axes[d].array >= 0) {
            if (!placed && p.adjacent) {
                p.result.insert(p.result.end(), p.broadcast.begin(), p.broadcast.end());
                placed = true;
            }
            continue;
        }
        p.result.push_back(p.axes[d].extent);
    }
    if (!p.adjacent) {
        p.result.insert(p.result.begin(), p.broadcast.begin(), p.broadcast.end());
    }
    return p;
}

/** Byte offset of every selected element, in C order of the result. */
std::vector<std::int64_t> offsets(const Plan& p) {
    std::int64_t total = shape_size(p.result, "index");
    std::vector<std::int64_t> out(static_cast<std::size_t>(total));
    std::size_t nb = p.broadcast.size();
    Shape c(p.result.size(), 0);
    for (std::int64_t k = 0; k < total; ++k) {
        // Split the result coordinate into the broadcast index and the full axes.
        std::size_t bstart = p.adjacent ? 0 : 0;
        std::int64_t b = 0;
        std::size_t pos = 0;
        std::int64_t offset = p.offset;
        std::size_t broadcast_at = p.adjacent ? 0 : 0;
        (void)bstart;
        (void)broadcast_at;
        if (!p.adjacent) {
            for (std::size_t d = 0; d < nb; ++d) {
                b = b * p.broadcast[d] + c[d];
            }
            pos = nb;
        }
        bool seen = false;
        for (std::size_t d = 0; d < p.axes.size(); ++d) {
            const Axis& ax = p.axes[d];
            if (ax.array >= 0) {
                if (p.adjacent && !seen) {
                    b = 0;
                    for (std::size_t e = 0; e < nb; ++e) {
                        b = b * p.broadcast[e] + c[pos + e];
                    }
                    pos += nb;
                    seen = true;
                }
                std::int64_t i =
                    p.arrays[static_cast<std::size_t>(ax.array)][static_cast<std::size_t>(b)];
                if (i < -ax.extent || i >= ax.extent) {
                    throw nb::index_error(("index " + std::to_string(i) +
                                           " is out of bounds for extent " +
                                           std::to_string(ax.extent))
                                              .c_str());
                }
                offset += (i < 0 ? i + ax.extent : i) * ax.stride;
            } else {
                offset += c[pos] * ax.stride;
                ++pos;
            }
        }
        out[static_cast<std::size_t>(k)] = offset;
        for (std::size_t d = c.size(); d-- > 0;) {
            if (++c[d] < p.result[d]) {
                break;
            }
            c[d] = 0;
        }
    }
    return out;
}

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
    Plan p = plan(a, key);
    std::vector<std::int64_t> where = offsets(p);
    NDArray out = NDArray::allocate(a.dtype(), p.result);
    out.share_strings(a);
    std::int64_t item = a.itemsize();
    const char* base = static_cast<const char*>(a.buffer()->data());
    for (std::size_t k = 0; k < where.size(); ++k) {
        std::memcpy(out.data() + static_cast<std::int64_t>(k) * item, base + where[k],
                    static_cast<std::size_t>(item));
    }
    return out;
}

void scatter(const NDArray& a, nb::handle key, nb::handle value) {
    if (!a.writeable()) {
        throw ValueError("assignment: the array is read-only");
    }
    Plan p = plan(a, key);
    std::vector<std::int64_t> where = offsets(p);
    WarningFlags flags;
    NDArray source;
    if (nb::isinstance<NDArray>(value)) {
        NDArray v = nb::cast<NDArray>(value);
        if (broadcast_shapes(v.shape(), p.result, "assignment") != p.result) {
            throw ValueError("assignment: a value of this shape cannot fill the selection");
        }
        source = NDArray::allocate(a.dtype(), p.result);
        source.share_strings(a);
        cast_into(v, source, flags);
    } else if (scalar_kind(value) != PyScalar::None) {
        NDArray one = scalar_array(value, a.dtype(), flags, "assignment");
        source = NDArray::allocate(a.dtype(), p.result);
        source.share_strings(a);
        copy_into(one.with_geometry(one.offset(), {}, {}), source);
        flags.total = 1;
    } else {
        throw TypeError("assignment: expected a pystat.ndarray or a Python number; convert with "
                        "pyst.array(value)");
    }
    std::int64_t item = a.itemsize();
    char* base = static_cast<char*>(a.buffer()->data());
    for (std::size_t k = 0; k < where.size(); ++k) {
        std::memcpy(base + where[k], source.data() + static_cast<std::int64_t>(k) * item,
                    static_cast<std::size_t>(item));
    }
    emit_cast_warning("assignment", flags);
}

} // namespace pyst::bind
