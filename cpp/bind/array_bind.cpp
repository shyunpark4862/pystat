// SPDX-License-Identifier: MIT
/**
 * @file
 * The Python `ndarray` type: properties, the allowed methods, basic indexing, the buffer
 * protocol, and the creation functions `array`, `asarray`, `zeros`, `full`, `arange`, `linspace`
 * and `eye`.
 */

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "array/cast.hpp"
#include "array/format.hpp"
#include "array/ndarray.hpp"
#include "array/spacing.hpp"
#include "array/string_heap.hpp"
#include "base/error.hpp"
#include "bind/bindings.hpp"
#include "bind/call.hpp"
#include "bind/convert.hpp"
#include "bind/indexing.hpp"

namespace pyst::bind {

using namespace nb::literals;

PyTypeObject* g_ndarray_type = nullptr;

nb::object result_object(NDArray&& a) {
    if (a.ndim() == 0) {
        return first_to_python(a);
    }
    return to_python(std::move(a));
}

namespace {

nb::tuple shape_tuple(const Shape& shape) {
    PyObject* t = PyTuple_New(static_cast<Py_ssize_t>(shape.size()));
    if (t == nullptr) {
        throw nb::python_error();
    }
    nb::tuple items = nb::steal<nb::tuple>(t);
    for (std::size_t d = 0; d < shape.size(); ++d) {
        PyObject* e = PyLong_FromLongLong(shape[d]);
        if (e == nullptr) {
            throw nb::python_error();
        }
        PyTuple_SET_ITEM(t, static_cast<Py_ssize_t>(d), e);
    }
    return items;
}

// ---------------------------------------------------------------------------------------------
// Basic indexing

/** The position `h` selects on an axis of extent `n` (an int; negative counts from the end). */
std::int64_t axis_index(nb::handle h, std::int64_t n, std::size_t axis, const char* function) {
    std::int64_t i = index_arg(h, function, "index");
    if (i < -n || i >= n) {
        throw nb::index_error((std::string(function) + ": index " + std::to_string(i) +
                               " is out of bounds for axis " + std::to_string(axis) +
                               " with extent " + std::to_string(n) + "; use an index from " +
                               std::to_string(-n) + " to " + std::to_string(n - 1))
                                  .c_str());
    }
    return i < 0 ? i + n : i;
}

/** True for a key that is a single int (not a bool). */
bool int_key(PyObject* key) {
    return PyLong_Check(key) && !PyBool_Check(key);
}

/** A view selected by integers, slices, None and Ellipsis. Shape () means one element. */
NDArray basic_index(const NDArray& a, nb::handle key, const char* function) {
    if (PySlice_Check(key.ptr()) && a.ndim() > 0) {
        // One slice: the first axis changes, the others stay.
        Py_ssize_t start, stop, step;
        if (PySlice_Unpack(key.ptr(), &start, &stop, &step) != 0) {
            throw nb::python_error();
        }
        Py_ssize_t n =
            PySlice_AdjustIndices(static_cast<Py_ssize_t>(a.shape()[0]), &start, &stop, step);
        return a.with_first_axis(a.offset() + start * a.strides()[0], n, step * a.strides()[0]);
    }
    // The parts are borrowed from `key`, which the caller keeps alive.
    SmallVector<nb::handle, 8> parts;
    if (PyTuple_Check(key.ptr())) {
        for (nb::handle h : nb::borrow<nb::tuple>(key)) {
            parts.push_back(h);
        }
    } else {
        parts.push_back(key);
    }
    int consumed = 0;
    bool ellipsis = false;
    for (nb::handle h : parts) {
        if (h.ptr() == Py_Ellipsis) {
            if (ellipsis) {
                throw nb::index_error((std::string(function) +
                                       ": an index can only have one ellipsis ('...'); "
                                       "keep one '...'")
                                          .c_str());
            }
            ellipsis = true;
        } else if (!h.is_none()) {
            ++consumed;
        }
    }
    if (consumed > a.ndim()) {
        throw nb::index_error((std::string(function) + ": too many indices: the array has " +
                               std::to_string(a.ndim()) + " dimensions, the index has " +
                               std::to_string(consumed) + "; give at most " +
                               std::to_string(a.ndim()) + " indices")
                                  .c_str());
    }
    std::int64_t offset = a.offset();
    Shape shape, strides;
    std::size_t axis = 0;
    for (nb::handle h : parts) {
        PyObject* o = h.ptr();
        if (o == Py_Ellipsis) {
            std::size_t skip = static_cast<std::size_t>(a.ndim() - consumed);
            for (std::size_t k = 0; k < skip; ++k, ++axis) {
                shape.push_back(a.shape()[axis]);
                strides.push_back(a.strides()[axis]);
            }
        } else if (h.is_none()) {
            shape.push_back(1);
            strides.push_back(0);
        } else if (PySlice_Check(o)) {
            Py_ssize_t start, stop, step;
            if (PySlice_Unpack(o, &start, &stop, &step) != 0) {
                throw nb::python_error();
            }
            Py_ssize_t n = PySlice_AdjustIndices(static_cast<Py_ssize_t>(a.shape()[axis]), &start,
                                                 &stop, step);
            offset += start * a.strides()[axis];
            shape.push_back(n);
            strides.push_back(step * a.strides()[axis]);
            ++axis;
        } else if (PyIndex_Check(o) && !PyBool_Check(o)) {
            offset += axis_index(h, a.shape()[axis], axis, function) * a.strides()[axis];
            ++axis;
        } else {
            throw TypeError(std::string(function) +
                            ": expected int, slice, None, ..., an integer array or a bool "
                            "mask, got " +
                            type_of(h) + "; convert lists with pyst.array");
        }
    }
    for (; axis < static_cast<std::size_t>(a.ndim()); ++axis) {
        shape.push_back(a.shape()[axis]);
        strides.push_back(a.strides()[axis]);
    }
    return a.with_geometry(offset, std::move(shape), std::move(strides));
}

void assign(const NDArray& target, nb::handle value) {
    require_writeable(target, "assignment");
    WarningFlags flags;
    if (const NDArray* from = array_ptr(value)) {
        NDArray source = *from;
        Shape joint = broadcast_shapes(source.shape(), target.shape(), "assignment");
        if (joint != target.shape()) {
            throw ValueError("assignment: a value of this shape cannot fill the selection; give "
                             "a value whose shape broadcasts to the selected shape");
        }
        // A source that shares memory with the target is copied first, so overlapping views
        // (x[1:] = x[:-1]) assign the original values.
        if (may_share_memory(source, target)) {
            source = source.copy();
        }
        if (source.dtype() == target.dtype()) {
            copy_into(source, target);
        } else {
            cast_into(source, target, flags);
        }
    } else if (scalar_kind(value) != PyScalar::None) {
        if (target.dtype() == DType::String) {
            NDArray one = scalar_array(value, target.dtype(), flags, "assignment");
            copy_into(one.with_geometry(one.offset(), {}, {}), target);
        } else {
            ScalarElement e;
            scalar_element(value, target.dtype(), flags, "assignment", e);
            copy_into(NDArray::borrowed_scalar(e.bytes, e.dtype), target);
        }
    } else {
        throw TypeError("assignment: expected a pystat.ndarray or a Python number, got " +
                        type_of(value) + "; convert with pyst.array(value)");
    }
    emit_cast_warning("assignment", flags);
}

// ---------------------------------------------------------------------------------------------
// Buffer protocol export

const char* buffer_format(DType d) {
    switch (d) {
    case DType::Bool:
        return "?";
    case DType::UInt8:
        return "B";
    case DType::Int32:
        return "i";
    case DType::Int64:
        return "q";
    case DType::Float32:
        return "f";
    case DType::Float64:
        return "d";
    case DType::Complex64:
        return "Zf";
    case DType::Complex128:
        return "Zd";
    case DType::String:
        break;
    }
    return nullptr;
}

/** True when the elements of `a` are laid out in column-major order without gaps. */
bool f_contiguous(const NDArray& a) {
    std::int64_t step = a.itemsize();
    for (std::size_t d = 0; d < a.shape().size(); ++d) {
        if (a.shape()[d] != 1 && a.strides()[d] != step) {
            return false;
        }
        step *= a.shape()[d];
    }
    return true;
}

int get_buffer(PyObject* self, Py_buffer* view, int flags) {
    const NDArray& a = *nb::inst_ptr<NDArray>(self);
    const char* format = buffer_format(a.dtype());
    if (format == nullptr) {
        PyErr_SetString(PyExc_BufferError,
                        "__buffer__: string arrays do not support the buffer protocol; read the "
                        "elements with x.item() or index them one by one");
        return -1;
    }
    if ((flags & PyBUF_WRITABLE) == PyBUF_WRITABLE && !a.writeable()) {
        PyErr_SetString(PyExc_BufferError, "__buffer__: the array is read-only; request a "
                                           "read-only buffer or export a copy made with x.copy()");
        return -1;
    }
    // Without strides the consumer reads C order; with them it may still ask for one layout.
    auto wants = [flags](int request) {
        return (flags & request) == request;
    };
    const bool wants_strides = wants(PyBUF_STRIDES);
    bool layout_ok = true;
    if (!wants_strides || wants(PyBUF_C_CONTIGUOUS)) {
        layout_ok = a.c_contiguous();
    } else if (wants(PyBUF_F_CONTIGUOUS)) {
        layout_ok = f_contiguous(a);
    } else if (wants(PyBUF_ANY_CONTIGUOUS)) {
        layout_ok = a.c_contiguous() || f_contiguous(a);
    }
    if (!layout_ok) {
        PyErr_SetString(PyExc_BufferError,
                        "__buffer__: the array is not contiguous in the requested order; request "
                        "a strided buffer or export a copy made with x.copy()");
        return -1;
    }
    // Shape and strides point into the array, which view->obj keeps alive and whose geometry
    // never changes: an export allocates nothing.
    static_assert(sizeof(Py_ssize_t) == sizeof(std::int64_t));
    auto* shape = const_cast<Py_ssize_t*>(reinterpret_cast<const Py_ssize_t*>(a.shape().data()));
    auto* strides =
        const_cast<Py_ssize_t*>(reinterpret_cast<const Py_ssize_t*>(a.strides().data()));
    view->buf = a.data();
    view->obj = Py_NewRef(self);
    view->len = static_cast<Py_ssize_t>(a.size() * a.itemsize());
    view->readonly = a.writeable() ? 0 : 1;
    view->itemsize = static_cast<Py_ssize_t>(a.itemsize());
    view->format = (flags & PyBUF_FORMAT) == PyBUF_FORMAT ? const_cast<char*>(format) : nullptr;
    view->ndim = a.ndim();
    view->shape = (flags & PyBUF_ND) == PyBUF_ND ? shape : nullptr;
    view->strides = wants_strides ? strides : nullptr;
    view->suboffsets = nullptr;
    view->internal = nullptr;
    return 0;
}

/** The array of `self`, which CPython passes to the slots of the ndarray type. */
const NDArray& self_array(PyObject* self) {
    // CPython passes these slots and methods an instance of the type only.
    const NDArray* a = array_ptr(self);
    assert(a != nullptr);
    return *a;
}

PyObject* subscript_slot(PyObject* self, PyObject* key) noexcept {
    try {
        const NDArray& a = self_array(self);
        if (a.ndim() == 1 && int_key(key)) {
            // One element of a vector: the element itself, without a view.
            std::int64_t i = axis_index(key, a.shape()[0], 0, "__getitem__");
            return element_to_python(a.data() + i * a.strides()[0], a.dtype(), a.strings().get())
                .release()
                .ptr();
        }
        if (PySlice_Check(key) && a.ndim() > 0) {
            return to_python(basic_index(a, key, "__getitem__")).release().ptr();
        }
        if (has_array_index(key)) {
            return to_python(gather(a, key)).release().ptr();
        }
        return result_object(basic_index(a, key, "__getitem__")).release().ptr();
    } catch (...) {
        set_python_error();
        return nullptr;
    }
}

int assign_subscript_slot(PyObject* self, PyObject* key, PyObject* value) noexcept {
    try {
        const NDArray& a = self_array(self);
        if (value == nullptr) {
            throw nb::type_error(
                "__delitem__: array elements cannot be deleted; select the elements to keep");
        }
        if (a.ndim() == 1 && int_key(key) && a.dtype() != DType::String &&
            scalar_kind(value) != PyScalar::None) {
            // A number into one element of a vector: written directly, as assign does for the
            // zero-dimensional view.
            std::int64_t i = axis_index(key, a.shape()[0], 0, "assignment");
            require_writeable(a, "assignment");
            WarningFlags flags;
            ScalarElement e;
            scalar_element(value, a.dtype(), flags, "assignment", e);
            std::memcpy(a.data() + i * a.strides()[0], e.bytes,
                        static_cast<std::size_t>(a.itemsize()));
            if (flags.any()) {
                emit_cast_warning("assignment", flags);
            }
            return 0;
        }
        if (has_array_index(key)) {
            scatter(a, key, value);
            return 0;
        }
        assign(basic_index(a, key, "assignment"), value);
        return 0;
    } catch (...) {
        set_python_error();
        return -1;
    }
}

// The sequence slots let iteration and sequence consumers (list(x), NumPy's conversion of string
// arrays) see the array as a sequence along its first axis.

PyObject* item_slot(PyObject* self, Py_ssize_t i) noexcept {
    PyObject* key = PyLong_FromSsize_t(i);
    if (key == nullptr) {
        return nullptr;
    }
    PyObject* r = subscript_slot(self, key);
    Py_DECREF(key);
    return r;
}

int assign_item_slot(PyObject* self, Py_ssize_t i, PyObject* value) noexcept {
    PyObject* key = PyLong_FromSsize_t(i);
    if (key == nullptr) {
        return -1;
    }
    int r = assign_subscript_slot(self, key, value);
    Py_DECREF(key);
    return r;
}

Py_ssize_t length_slot(PyObject* self) noexcept {
    try {
        return static_cast<Py_ssize_t>(self_array(self).shape()[0]);
    } catch (...) {
        set_python_error();
        return -1;
    }
}

/** A getter of the ndarray type: `f(array)` as a Python object. */
template <class F>
PyObject* getter(PyObject* self, F f) noexcept {
    try {
        return f(self_array(self)).release().ptr();
    } catch (...) {
        set_python_error();
        return nullptr;
    }
}

PyObject* get_shape(PyObject* self, void*) noexcept {
    return getter(self, [](const NDArray& a) { return nb::object(shape_tuple(a.shape())); });
}

PyObject* get_dtype(PyObject* self, void*) noexcept {
    return getter(self, [](const NDArray& a) { return dtype_object(a.dtype()); });
}

PyObject* get_ndim(PyObject* self, void*) noexcept {
    return getter(self, [](const NDArray& a) { return nb::object(nb::int_(a.ndim())); });
}

PyObject* get_size(PyObject* self, void*) noexcept {
    return getter(self, [](const NDArray& a) { return nb::object(nb::int_(a.size())); });
}

PyObject* get_transpose(PyObject* self, void*) noexcept {
    return getter(self, [](const NDArray& a) { return to_python(a.reversed_axes()); });
}

// The properties as C getters, which CPython calls without a bound-function dispatch.
PyGetSetDef g_properties[] = {
    {"shape", &get_shape, nullptr, "Extents of the axes, as a tuple of ints.", nullptr},
    {"dtype", &get_dtype, nullptr, "The element type.", nullptr},
    {"ndim", &get_ndim, nullptr, "Number of axes.", nullptr},
    {"size", &get_size, nullptr, "Number of elements.", nullptr},
    {"T", &get_transpose, nullptr, "A view with the axes in reverse order.", nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr},
};

/** x.__getitem__(key) called by name: the subscript slot without the slot wrapper's tuple. */
PyObject* getitem_method(PyObject* self, PyObject* const* args, Py_ssize_t nargs) noexcept {
    if (nargs != 1) {
        PyErr_SetString(PyExc_TypeError,
                        "__getitem__: takes one argument; pass the key, as in x.__getitem__(key)");
        return nullptr;
    }
    return subscript_slot(self, args[0]);
}

/** x.__setitem__(key, value) called by name: the assignment slot without the wrapper's tuple. */
PyObject* setitem_method(PyObject* self, PyObject* const* args, Py_ssize_t nargs) noexcept {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "__setitem__: takes two arguments; pass the key and the "
                                         "value, as in x.__setitem__(key, value)");
        return nullptr;
    }
    if (assign_subscript_slot(self, args[0], args[1]) != 0) {
        return nullptr;
    }
    Py_RETURN_NONE;
}

// The indexing methods called by name (x.__setitem__(k, v)) take the fast-call convention; with
// METH_COEXIST they replace the slot wrappers CPython would otherwise put under those names,
// which pack the arguments into a tuple on every call. The slots themselves serve x[k] = v.
PyMethodDef g_methods[] = {
    {"__getitem__", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(&getitem_method)),
     METH_FASTCALL | METH_COEXIST, "Return self[key]."},
    {"__setitem__", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(&setitem_method)),
     METH_FASTCALL | METH_COEXIST, "Set self[key] to value."},
    {nullptr, nullptr, 0, nullptr},
};

/** The slots of the ndarray type: buffer protocol, indexing, length and the operators. */
std::vector<PyType_Slot> ndarray_slots() {
    std::vector<PyType_Slot> slots = {
        {Py_bf_getbuffer, reinterpret_cast<void*>(&get_buffer)},
        {Py_mp_subscript, reinterpret_cast<void*>(&subscript_slot)},
        {Py_mp_ass_subscript, reinterpret_cast<void*>(&assign_subscript_slot)},
        {Py_mp_length, reinterpret_cast<void*>(&length_slot)},
        {Py_tp_getset, reinterpret_cast<void*>(g_properties)},
        {Py_tp_methods, reinterpret_cast<void*>(g_methods)},
        {Py_sq_item, reinterpret_cast<void*>(&item_slot)},
        {Py_sq_ass_item, reinterpret_cast<void*>(&assign_item_slot)},
        {Py_sq_length, reinterpret_cast<void*>(&length_slot)},
    };
    for (const PyType_Slot& slot : elementwise_slots()) {
        slots.push_back(slot);
    }
    slots.push_back({0, nullptr});
    return slots;
}

// ---------------------------------------------------------------------------------------------
// Buffer protocol import

/** The element type of a buffer: a pystat dtype, or a foreign type that converts to one. */
struct BufferElement {
    std::optional<DType> dtype;
    std::optional<ForeignType> foreign;
};

/** Decode the format of `view` (native byte order only; no format means bytes). */
BufferElement buffer_element(const Py_buffer& view) {
    std::string_view f = view.format != nullptr ? view.format : "B";
    if (!f.empty() && (f[0] == '@' || f[0] == '=' || f[0] == '<')) {
        f.remove_prefix(1);
    }
    const std::size_t size = static_cast<std::size_t>(view.itemsize);
    const bool c_int = f == "i" || f == "l" || f == "q";
    const bool c_unsigned = f == "I" || f == "L" || f == "Q";
    BufferElement e;
    if (f == "?") {
        e.dtype = DType::Bool;
    } else if (f == "B") {
        e.dtype = DType::UInt8;
    } else if (c_int && size == 4) {
        e.dtype = DType::Int32;
    } else if (c_int && size == 8) {
        e.dtype = DType::Int64;
    } else if (f == "f") {
        e.dtype = DType::Float32;
    } else if (f == "d") {
        e.dtype = DType::Float64;
    } else if (f == "Zf") {
        e.dtype = DType::Complex64;
    } else if (f == "Zd") {
        e.dtype = DType::Complex128;
    } else if (f == "b" && size == 1) {
        e.foreign = ForeignType::Int8;
    } else if (f == "h" && size == 2) {
        e.foreign = ForeignType::Int16;
    } else if (f == "H" && size == 2) {
        e.foreign = ForeignType::UInt16;
    } else if (c_unsigned && size == 4) {
        e.foreign = ForeignType::UInt32;
    } else if (c_unsigned && size == 8) {
        e.foreign = ForeignType::UInt64;
    } else if (f == "e" && size == 2) {
        e.foreign = ForeignType::Float16;
    } else {
        throw TypeError("asarray: buffer format '" + std::string(f) +
                        "' has no pystat dtype; convert the object to bool, uint8, int32, int64, "
                        "float32, float64, complex64 or complex128 first");
    }
    return e;
}

/** A copy of imported memory: converted from a foreign element type, or item-aligned. */
[[gnu::noinline]] NDArray imported_copy(BufferRef buffer, BufferElement element, const Shape& shape,
                                        const Shape& strides) {
    const char* data = static_cast<const char*>(buffer->data());
    WarningFlags flags;
    NDArray out = maybe_without_gil(shape_size(shape, "asarray"), [&] {
        if (element.foreign) {
            return convert_foreign(*element.foreign, data, shape, strides, flags);
        }
        return copy_unaligned(data, *element.dtype, shape, strides);
    });
    buffer.reset();
    emit_cast_warning("asarray", flags);
    return out;
}

/**
 * The array of imported memory whose element 0 starts `buffer`: a view of it, or a copy when the
 * element type is foreign (section 4.3 of the conventions) or the memory is not item-aligned.
 * A copy releases the buffer at once.
 */
NDArray adopt(BufferRef buffer, BufferElement element, const Shape& shape, const Shape& strides) {
    const char* data = static_cast<const char*>(buffer->data());
    if (element.foreign || !item_aligned(data, shape, strides, info(*element.dtype).itemsize))
        [[unlikely]] {
        return imported_copy(std::move(buffer), element, shape, strides);
    }
    const bool writeable = buffer->writeable();
    return NDArray::view_of(std::move(buffer), 0, *element.dtype, shape, strides, writeable);
}

NDArray from_buffer(nb::handle obj) {
    // The Py_buffer lives in the storage of the buffer that wraps its memory: one allocation.
    Py_buffer* view = nullptr;
    BufferRef buffer = Buffer::wrap_in_place(
        sizeof(Py_buffer),
        [](void* storage) {
            nb::gil_scoped_acquire gil;
            PyBuffer_Release(static_cast<Py_buffer*>(storage));
        },
        [&](void* storage) {
            view = static_cast<Py_buffer*>(storage);
            if (PyObject_GetBuffer(obj.ptr(), view, PyBUF_RECORDS_RO) != 0) {
                throw nb::python_error();
            }
            return Buffer::Memory{view->buf, static_cast<std::size_t>(view->len),
                                  view->readonly == 0};
        });
    Shape shape, strides;
    for (int d = 0; d < view->ndim; ++d) {
        shape.push_back(view->shape ? view->shape[d] : view->len / view->itemsize);
    }
    if (view->strides) {
        for (int d = 0; d < view->ndim; ++d) {
            strides.push_back(view->strides[d]);
        }
    } else {
        strides = contiguous_strides(shape, view->itemsize);
    }
    if (view->ndim == 0) {
        throw ValueError("asarray: a zero-dimensional buffer gives no array; pystat has no "
                         "zero-dimensional arrays");
    }
    return adopt(std::move(buffer), buffer_element(*view), shape, strides);
}

// ---------------------------------------------------------------------------------------------
// DLPack import

// The structures of the DLPack ABI (dlpack.h, major version 1) that a producer hands over.
struct DLDevice {
    std::int32_t device_type;
    std::int32_t device_id;
};

struct DLDataType {
    std::uint8_t code;
    std::uint8_t bits;
    std::uint16_t lanes;
};

struct DLTensor {
    void* data;
    DLDevice device;
    std::int32_t ndim;
    DLDataType dtype;
    std::int64_t* shape;
    std::int64_t* strides; ///< In elements; null for C order.
    std::uint64_t byte_offset;
};

struct DLManagedTensor {
    DLTensor dl_tensor;
    void* manager_ctx;
    void (*deleter)(DLManagedTensor* self);
};

struct DLManagedTensorVersioned {
    std::uint32_t major, minor;
    void* manager_ctx;
    void (*deleter)(DLManagedTensorVersioned* self);
    std::uint64_t flags;
    DLTensor dl_tensor;
};

constexpr std::int32_t kDLCPU = 1;
constexpr std::uint64_t kDLReadOnly = 1;
enum DLCode : std::uint8_t { kDLInt = 0, kDLUInt = 1, kDLFloat = 2, kDLComplex = 5, kDLBool = 6 };

/** A managed tensor taken from its capsule: pystat calls its deleter exactly once. */
struct DLPackTensor {
    void* managed = nullptr;
    bool versioned = false;

    const DLTensor& tensor() const {
        return versioned ? static_cast<DLManagedTensorVersioned*>(managed)->dl_tensor
                         : static_cast<DLManagedTensor*>(managed)->dl_tensor;
    }

    bool read_only() const {
        return versioned && (static_cast<DLManagedTensorVersioned*>(managed)->flags & kDLReadOnly);
    }

    void release() const {
        if (versioned) {
            auto* m = static_cast<DLManagedTensorVersioned*>(managed);
            if (m->deleter != nullptr) {
                m->deleter(m);
            }
        } else {
            auto* m = static_cast<DLManagedTensor*>(managed);
            if (m->deleter != nullptr) {
                m->deleter(m);
            }
        }
    }
};

/** The pystat dtype, or foreign type, of a DLPack element type. */
BufferElement dlpack_element(DLDataType t) {
    BufferElement e;
    const int bits = t.lanes == 1 ? t.bits : 0;
    if (t.code == kDLBool && bits == 8) {
        e.dtype = DType::Bool;
    } else if (t.code == kDLUInt && bits == 8) {
        e.dtype = DType::UInt8;
    } else if (t.code == kDLInt && bits == 32) {
        e.dtype = DType::Int32;
    } else if (t.code == kDLInt && bits == 64) {
        e.dtype = DType::Int64;
    } else if (t.code == kDLFloat && bits == 32) {
        e.dtype = DType::Float32;
    } else if (t.code == kDLFloat && bits == 64) {
        e.dtype = DType::Float64;
    } else if (t.code == kDLComplex && bits == 64) {
        e.dtype = DType::Complex64;
    } else if (t.code == kDLComplex && bits == 128) {
        e.dtype = DType::Complex128;
    } else if (t.code == kDLInt && bits == 8) {
        e.foreign = ForeignType::Int8;
    } else if (t.code == kDLInt && bits == 16) {
        e.foreign = ForeignType::Int16;
    } else if (t.code == kDLUInt && bits == 16) {
        e.foreign = ForeignType::UInt16;
    } else if (t.code == kDLUInt && bits == 32) {
        e.foreign = ForeignType::UInt32;
    } else if (t.code == kDLUInt && bits == 64) {
        e.foreign = ForeignType::UInt64;
    } else if (t.code == kDLFloat && bits == 16) {
        e.foreign = ForeignType::Float16;
    } else {
        throw TypeError("asarray: the DLPack element type (code " + std::to_string(t.code) + ", " +
                        std::to_string(t.bits) + " bits, " + std::to_string(t.lanes) +
                        " lanes) has no pystat dtype; convert the object to bool, uint8, int32, "
                        "int64, float32, float64, complex64 or complex128 first");
    }
    return e;
}

/**
 * The names and arguments of the DLPack calls, made once: the calls of asarray take a few hundred
 * nanoseconds, of which building them anew would be a large part.
 */
struct DLPackNames {
    PyObject* dlpack = PyUnicode_InternFromString("__dlpack__");
    /** The keyword names of `__dlpack__(max_version=(1, 0))`, and its value. */
    PyObject* keywords = PyTuple_Pack(1, PyUnicode_InternFromString("max_version"));
    PyObject* version = Py_BuildValue("(ii)", 1, 0);
};

const DLPackNames& dlpack_names() {
    static const DLPackNames names;
    return names;
}

/** The message of asarray for an object it cannot import. */
[[noreturn]] void not_importable(nb::handle obj) {
    throw TypeError("asarray: expected an object with the buffer protocol or __dlpack__, got " +
                    type_of(obj) + "; use pyst.array for lists and tuples");
}

/**
 * The managed tensor of `obj.__dlpack__()`, versioned when the producer offers it. The method is
 * called by name, without a bound method; only when the call fails is it checked that `obj` has
 * one at all.
 */
DLPackTensor take_dlpack(nb::handle obj) {
    const DLPackNames& names = dlpack_names();
    // The slot before the arguments lets the call put a bound self there without copying them.
    PyObject* args[3] = {nullptr, obj.ptr(), names.version};
    nb::object capsule = nb::steal(PyObject_VectorcallMethod(
        names.dlpack, args + 1, 1 | PY_VECTORCALL_ARGUMENTS_OFFSET, names.keywords));
    if (!capsule.is_valid()) {
        if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
            nb::python_error error;
            if (PyObject_HasAttrWithError(obj.ptr(), names.dlpack) == 0) {
                not_importable(obj);
            }
            PyErr_Clear();
            throw error;
        }
        // A producer older than DLPack 1.0 takes no max_version and offers the legacy capsule.
        if (!PyErr_ExceptionMatches(PyExc_TypeError)) {
            throw nb::python_error();
        }
        PyErr_Clear();
        capsule = nb::steal(PyObject_CallMethodNoArgs(obj.ptr(), names.dlpack));
        if (!capsule.is_valid()) {
            throw nb::python_error();
        }
    }
    // A consumed capsule is renamed, so that its destructor leaves the tensor to the consumer.
    // The name is compared once here. PyCapsule_GetPointer compares names with strcmp, which took
    // a tenth of the import's time with PyCapsule_IsValid; between clearing the name and setting
    // the consumed one it compares two null names, which needs no string comparison.
    DLPackTensor t;
    PyObject* c = capsule.ptr();
    const char* name = PyCapsule_CheckExact(c) ? PyCapsule_GetName(c) : nullptr;
    const std::string_view label = name != nullptr ? name : "";
    if (label == "dltensor_versioned" || label == "dltensor") {
        t.versioned = label == "dltensor_versioned";
        PyCapsule_SetName(c, nullptr);
        t.managed = PyCapsule_GetPointer(c, nullptr);
        PyCapsule_SetName(c, t.versioned ? "used_dltensor_versioned" : "used_dltensor");
    } else {
        throw TypeError("asarray: __dlpack__ of " + type_of(obj) +
                        " returned no unused DLPack capsule; pass the array object itself");
    }
    return t;
}

// Out of line, so that the buffer path of asarray, the common one, stays as short as without it.
// The device is read from the tensor rather than asked of __dlpack_device__ first: the tensor
// states it too, and the extra call would be a sixth of the import's time.
[[gnu::noinline]] NDArray from_dlpack(nb::handle obj) {
    const DLPackTensor t = take_dlpack(obj);
    BufferRef buffer;
    try {
        // The buffer owns the tensor from here on: the deleter runs when the last view goes.
        buffer = Buffer::wrap_in_place(
            sizeof(DLPackTensor),
            [](void* storage) {
                nb::gil_scoped_acquire gil;
                static_cast<DLPackTensor*>(storage)->release();
            },
            [&](void* storage) {
                ::new (storage) DLPackTensor(t);
                const DLTensor& d = t.tensor();
                return Buffer::Memory{static_cast<char*>(d.data) + d.byte_offset, 0,
                                      !t.read_only()};
            });
    } catch (...) {
        t.release();
        throw;
    }
    if (t.versioned && static_cast<DLManagedTensorVersioned*>(t.managed)->major != 1) {
        throw TypeError("asarray: the DLPack object uses DLPack version " +
                        std::to_string(static_cast<DLManagedTensorVersioned*>(t.managed)->major) +
                        ", and pystat reads version 1; convert the object with its own library "
                        "first");
    }
    const DLTensor& d = t.tensor();
    if (d.device.device_type != kDLCPU) {
        throw ValueError("asarray: the DLPack object is on device type " +
                         std::to_string(d.device.device_type) +
                         ", and pystat reads CPU memory only; copy it to the CPU with its own "
                         "library first");
    }
    if (d.ndim <= 0) {
        throw ValueError("asarray: a zero-dimensional DLPack tensor gives no array; pystat has "
                         "no zero-dimensional arrays");
    }
    BufferElement element = dlpack_element(d.dtype);
    Shape shape(d.shape, d.shape + d.ndim);
    shape_size(shape, "asarray");
    const std::int64_t item = d.dtype.bits / 8;
    Shape strides = contiguous_strides(shape, item);
    if (d.strides != nullptr) {
        for (std::size_t k = 0; k < shape.size(); ++k) {
            strides[k] = d.strides[k] * item;
        }
    }
    return adopt(std::move(buffer), element, shape, strides);
}

// ---------------------------------------------------------------------------------------------
// DLPack export

constexpr std::uint64_t kDLIsCopied = 2;

/**
 * What a capsule of `__dlpack__` hands over: the managed tensor (versioned or legacy, the one the
 * consumer asked for), the extents and element strides it points to, and the array, whose buffer
 * stays alive until the consumer calls the deleter.
 */
struct DLPackExport {
    NDArray array;
    std::vector<std::int64_t> shape, strides;
    DLManagedTensorVersioned versioned{};
    DLManagedTensor legacy{};

    /** The deleter of both managed tensors; consumers may call it from any thread. */
    static void release(void* ctx) {
        // Releasing a buffer imported from a Python object takes the GIL itself.
        std::unique_ptr<DLPackExport>(static_cast<DLPackExport*>(ctx)).reset();
    }
};

DLDataType dlpack_type(DType d) {
    const auto bits = static_cast<std::uint8_t>(8 * info(d).itemsize);
    switch (info(d).kind) {
    case 'b':
        return {kDLBool, bits, 1};
    case 'u':
        return {kDLUInt, bits, 1};
    case 'i':
        return {kDLInt, bits, 1};
    case 'f':
        return {kDLFloat, bits, 1};
    default:
        return {kDLComplex, bits, 1};
    }
}

/** The major version of `max_version=`: -1 for None, which asks for the legacy capsule. */
std::int64_t dlpack_max_major(nb::handle value) {
    if (value.is_none()) {
        return -1;
    }
    if (!PyTuple_Check(value.ptr()) || PyTuple_GET_SIZE(value.ptr()) != 2) {
        throw TypeError("__dlpack__: expected a (major, minor) tuple for 'max_version', got " +
                        type_of(value) + "; pass max_version=(1, 0) or None");
    }
    index_arg(PyTuple_GET_ITEM(value.ptr(), 1), "__dlpack__", "max_version");
    return index_arg(PyTuple_GET_ITEM(value.ptr(), 0), "__dlpack__", "max_version");
}

/** Reject a `dl_device=` other than None or the CPU, (1, 0). */
void check_dlpack_device(nb::handle value) {
    if (value.is_none()) {
        return;
    }
    if (!PyTuple_Check(value.ptr()) || PyTuple_GET_SIZE(value.ptr()) != 2) {
        throw TypeError("__dlpack__: expected a (device_type, device_id) tuple for 'dl_device', "
                        "got " +
                        type_of(value) + "; pass dl_device=(1, 0) or None");
    }
    const std::int64_t type =
        index_arg(PyTuple_GET_ITEM(value.ptr(), 0), "__dlpack__", "dl_device");
    const std::int64_t id = index_arg(PyTuple_GET_ITEM(value.ptr(), 1), "__dlpack__", "dl_device");
    if (type != kDLCPU || id != 0) {
        throw ValueError("__dlpack__: dl_device=(" + std::to_string(type) + ", " +
                         std::to_string(id) +
                         ") is not the CPU, and pystat arrays live in CPU memory only; pass "
                         "dl_device=(1, 0) or None");
    }
}

/** The destructor of an exported capsule: a capsule no consumer took still owns its tensor. */
template <bool Versioned>
void dlpack_capsule_destructor(PyObject* capsule) {
    constexpr const char* kName = Versioned ? "dltensor_versioned" : "dltensor";
    if (PyCapsule_IsValid(capsule, kName)) {
        void* managed = PyCapsule_GetPointer(capsule, kName);
        if constexpr (Versioned) {
            static_cast<DLManagedTensorVersioned*>(managed)->deleter(
                static_cast<DLManagedTensorVersioned*>(managed));
        } else {
            static_cast<DLManagedTensor*>(managed)->deleter(static_cast<DLManagedTensor*>(managed));
        }
    }
}

/**
 * `x.__dlpack__(...)`: a capsule of a managed tensor over the memory of `a` (or of a copy, with
 * copy=True). A consumer that gives max_version with a major version of at least 1 gets a
 * versioned capsule (version 1.0), which carries the read-only flag; otherwise the legacy one,
 * which cannot carry it, so a read-only array is then exported only as a copy.
 */
nb::object to_dlpack(const NDArray& a, nb::handle stream, nb::handle max_version,
                     nb::handle dl_device, nb::handle copy_value) {
    if (a.dtype() == DType::String) {
        throw TypeError("__dlpack__: a string array has no DLPack element type, since DLPack "
                        "exchanges numbers only; convert it with astype to a numeric dtype first");
    }
    if (!stream.is_none()) {
        throw ValueError("__dlpack__: 'stream' must be None for CPU memory, got " +
                         type_of(stream) + "; pass stream=None");
    }
    const bool versioned = dlpack_max_major(max_version) >= 1;
    check_dlpack_device(dl_device);
    const bool copy = !copy_value.is_none() && bool_arg(copy_value, "__dlpack__", "copy");
    if (!versioned && !copy && !a.writeable()) {
        throw ValueError("__dlpack__: the array is read-only, which the legacy capsule cannot "
                         "signal; pass max_version=(1, 0), or copy=True for a writeable copy");
    }
    auto e = std::make_unique<DLPackExport>();
    e->array = copy ? a.copy() : a;
    const NDArray& x = e->array;
    const std::int64_t item = x.itemsize();
    for (int d = 0; d < x.ndim(); ++d) {
        e->shape.push_back(x.shape()[static_cast<std::size_t>(d)]);
        // A stride of an axis of extent 0 or 1 is never followed and need not be a whole number
        // of elements.
        e->strides.push_back(x.strides()[static_cast<std::size_t>(d)] / item);
    }
    DLTensor t{x.data(),
               {kDLCPU, 0},
               static_cast<std::int32_t>(x.ndim()),
               dlpack_type(x.dtype()),
               e->shape.data(),
               e->strides.data(),
               0};
    PyObject* capsule;
    if (versioned) {
        e->versioned = {1,
                        0,
                        e.get(),
                        [](DLManagedTensorVersioned* m) { DLPackExport::release(m->manager_ctx); },
                        (x.writeable() ? 0 : kDLReadOnly) | (copy ? kDLIsCopied : 0),
                        t};
        capsule =
            PyCapsule_New(&e->versioned, "dltensor_versioned", &dlpack_capsule_destructor<true>);
    } else {
        e->legacy = {t, e.get(), [](DLManagedTensor* m) { DLPackExport::release(m->manager_ctx); }};
        capsule = PyCapsule_New(&e->legacy, "dltensor", &dlpack_capsule_destructor<false>);
    }
    if (capsule == nullptr) {
        throw nb::python_error();
    }
    // The capsule owns the export from here on.
    (void)e.release();
    return nb::steal(capsule);
}

// ---------------------------------------------------------------------------------------------
// pyst.array from nested lists and tuples

struct Discovery {
    Shape shape;
    bool any_bool = false, any_number = false, any_float = false, any_complex = false;
    bool any_str = false;
    bool int_overflow = false;
    /** At least the UTF-8 bytes of all strings: 4 per code point, 1 for ASCII strings. */
    std::uint64_t text_bound = 0;
};

/** An upper bound of the UTF-8 bytes of the str `o`. */
std::uint64_t utf8_bound(PyObject* o) {
    auto n = static_cast<std::uint64_t>(PyUnicode_GET_LENGTH(o));
    return PyUnicode_IS_ASCII(o) ? n : 4 * n;
}

void discover(nb::handle obj, std::size_t depth, Discovery& d) {
    PyObject* o = obj.ptr();
    if (PyList_Check(o) || PyTuple_Check(o)) {
        // Lists and tuples expose their items directly; no iterator is made.
        const Py_ssize_t size = PySequence_Fast_GET_SIZE(o);
        PyObject** items = PySequence_Fast_ITEMS(o);
        auto n = static_cast<std::int64_t>(size);
        if (depth == d.shape.size()) {
            d.shape.push_back(n);
        } else if (depth > d.shape.size() || d.shape[depth] != n) {
            throw ValueError("array: the nested sequences are ragged (different lengths or "
                             "depths); give sequences of equal length at each depth");
        }
        Py_ssize_t i = 0;
        if (d.shape.size() == depth + 1) {
            // Exact strings and floats, the common leaves, take one test each.
            bool str = false, real = false;
            for (; i < size; ++i) {
                if (PyUnicode_CheckExact(items[i])) {
                    str = true;
                    d.text_bound += utf8_bound(items[i]);
                } else if (PyFloat_CheckExact(items[i])) {
                    real = true;
                } else {
                    break;
                }
            }
            d.any_str = d.any_str || str;
            d.any_number = d.any_number || real;
            d.any_float = d.any_float || real;
        }
        for (; i < size; ++i) {
            discover(nb::handle(items[i]), depth + 1, d);
        }
        return;
    }
    if (depth != d.shape.size()) {
        throw ValueError("array: the nested sequences are ragged (different lengths or depths); "
                         "give sequences of equal length at each depth");
    }
    switch (scalar_kind(obj)) {
    case PyScalar::Bool:
        d.any_bool = true;
        break;
    case PyScalar::Int: {
        d.any_number = true;
        int overflow = 0;
        PyLong_AsLongLongAndOverflow(o, &overflow);
        d.int_overflow = d.int_overflow || overflow != 0;
        break;
    }
    case PyScalar::Float:
        d.any_number = d.any_float = true;
        break;
    case PyScalar::Complex:
        d.any_number = d.any_complex = true;
        break;
    case PyScalar::Str:
        d.any_str = true;
        d.text_bound += utf8_bound(o);
        break;
    case PyScalar::None:
        throw TypeError("array: elements must be Python bool, int, float, complex or str, got " +
                        type_of(obj) + "; convert the elements to one of these first");
    }
}

/**
 * Write the leaves of `obj` from `p` on. Strings go through `appender` when there is one (one
 * block, without the heap's lock per string), otherwise to `heap`.
 */
void fill(nb::handle obj, char*& p, DType dtype, WarningFlags& flags, StringHeap* heap,
          StringAppender* appender) {
    PyObject* o = obj.ptr();
    if (PyList_Check(o) || PyTuple_Check(o)) {
        const Py_ssize_t size = PySequence_Fast_GET_SIZE(o);
        PyObject** items = PySequence_Fast_ITEMS(o);
        Py_ssize_t i = 0;
        if (dtype == DType::Float64) {
            // Exact floats into float64 need no casting rule.
            for (; i < size && PyFloat_CheckExact(items[i]); ++i) {
                const double v = PyFloat_AS_DOUBLE(items[i]);
                std::memcpy(p, &v, sizeof(v));
                p += sizeof(v);
            }
            flags.total += i; // the values store_scalar would have counted
        }
        for (; i < size; ++i) {
            fill(nb::handle(items[i]), p, dtype, flags, heap, appender);
        }
        return;
    }
    if (dtype == DType::String) {
        Py_ssize_t size = 0;
        const char* text = PyUnicode_AsUTF8AndSize(o, &size);
        if (text == nullptr) {
            throw nb::python_error();
        }
        std::string_view view(text, static_cast<std::size_t>(size));
        StringElement e = appender != nullptr ? appender->make(0, view) : heap->make(view);
        std::memcpy(p, &e, sizeof(e));
    } else {
        store_scalar(obj, dtype, p, flags, "array");
    }
    p += info(dtype).itemsize;
}

/** fill for strings: through one appender block when all of them fit one (4 GiB). */
void fill_strings(nb::handle obj, char*& p, WarningFlags& flags, StringHeap& heap,
                  std::uint64_t text_bound) {
    if (text_bound < 0xffffffffULL) {
        StringAppender appender(heap, 1);
        fill(obj, p, DType::String, flags, &heap, &appender);
        appender.publish();
    } else {
        fill(obj, p, DType::String, flags, &heap, nullptr);
    }
}

NDArray array_from_python(nb::handle obj, nb::handle dtype_value) {
    if (const NDArray* given = array_ptr(obj)) {
        const NDArray& a = *given;
        if (dtype_value.is_none()) {
            return maybe_without_gil(a.size(), [&] { return a.copy(); });
        }
        DType dtype = dtype_arg(dtype_value, "array", "dtype");
        WarningFlags flags;
        NDArray out = maybe_without_gil(a.size(), [&] { return cast(a, dtype, flags); });
        emit_cast_warning("array", flags);
        return out;
    }
    PyObject* o = obj.ptr();
    if (!PyList_Check(o) && !PyTuple_Check(o)) {
        if (scalar_kind(obj) != PyScalar::None) {
            throw ValueError("array: a scalar would give a zero-dimensional array, which pystat "
                             "does not have; use pyst.full((1,), value)");
        }
        throw TypeError("array: expected a list or tuple, got " + type_of(obj) +
                        "; use pyst.asarray for objects with the buffer protocol");
    }
    Discovery d;
    discover(obj, 0, d);
    if (d.any_bool && d.any_number) {
        throw TypeError("array: the elements mix bool and numbers; convert them explicitly");
    }
    if (d.any_str && (d.any_bool || d.any_number)) {
        throw TypeError("array: the elements mix strings and numbers; convert them explicitly");
    }
    DType natural = d.any_str       ? DType::String
                    : d.any_complex ? DType::Complex128
                    : d.any_float   ? DType::Float64
                    : d.any_number  ? DType::Int64
                                    : DType::Bool;
    if (natural == DType::Bool && !d.any_bool) {
        natural = DType::Float64; // only empty sequences: an empty float64 array
    }
    if (natural == DType::Int64 && d.int_overflow && dtype_value.is_none()) {
        throw ValueError("array: an integer does not fit int64; give dtype=pyst.float64 to "
                         "store it as a float");
    }
    DType dtype = dtype_value.is_none() ? natural : dtype_arg(dtype_value, "array", "dtype");
    NDArray out = NDArray::allocate(dtype, d.shape);
    WarningFlags flags;
    char* p = out.data();
    if (d.any_str && dtype != DType::String) {
        NDArray text = NDArray::allocate(DType::String, d.shape);
        char* q = text.data();
        fill_strings(obj, q, flags, *text.strings(), d.text_bound);
        out = maybe_without_gil(text.size(), [&] { return cast(text, dtype, flags); });
        emit_cast_warning("array", flags);
        return out;
    }
    if (!d.any_str && dtype == DType::String) {
        throw TypeError("array: numbers become strings only through astype; create the numeric "
                        "array first and convert it with .astype(pyst.string)");
    }
    if (dtype == DType::String) {
        fill_strings(obj, p, flags, *out.strings(), d.text_bound);
    } else {
        fill(obj, p, dtype, flags, nullptr, nullptr);
    }
    emit_cast_warning("array", flags);
    return out;
}

NDArray asarray(nb::handle obj, nb::handle dtype_value) {
    NDArray a;
    if (const NDArray* given = array_ptr(obj)) {
        a = *given;
    } else if (PyObject_CheckBuffer(obj.ptr())) {
        a = from_buffer(obj);
    } else {
        // from_dlpack raises the TypeError for objects without __dlpack__.
        a = from_dlpack(obj);
    }
    if (dtype_value.is_none()) {
        return a;
    }
    DType dtype = dtype_arg(dtype_value, "asarray", "dtype");
    if (dtype == a.dtype()) {
        return a;
    }
    WarningFlags flags;
    NDArray out = maybe_without_gil(a.size(), [&] { return cast(a, dtype, flags); });
    emit_cast_warning("asarray", flags);
    return out;
}

// ---------------------------------------------------------------------------------------------
// Creation functions

NDArray full(const Shape& shape, nb::handle value, DType dtype, const char* function) {
    NDArray out = NDArray::allocate(dtype, shape, false, false, function);
    WarningFlags flags;
    if (dtype == DType::String) {
        NDArray one = scalar_array(value, dtype, flags, function);
        copy_into(one.with_geometry(one.offset(), {}, {}), out);
    } else {
        ScalarElement e;
        scalar_element(value, dtype, flags, function, e);
        copy_into(NDArray::borrowed_scalar(e.bytes, dtype), out);
    }
    emit_cast_warning(function, flags);
    return out;
}

NDArray arange(nb::handle start, nb::handle stop, nb::handle step, nb::handle dtype_value) {
    auto is_int = [](nb::handle h) {
        return scalar_kind(h) == PyScalar::Int;
    };
    for (nb::handle h : {start, stop, step}) {
        PyScalar k = scalar_kind(h);
        if (k != PyScalar::Int && k != PyScalar::Float) {
            throw TypeError("arange: expected int or float for start, stop and step, got " +
                            type_of(h) + "; pass Python int or float values");
        }
    }
    NDArray out;
    if (is_int(start) && is_int(stop) && is_int(step)) {
        std::int64_t a = index_arg(start, "arange", "start");
        std::int64_t b = index_arg(stop, "arange", "stop");
        std::int64_t s = index_arg(step, "arange", "step");
        if (s == 0) {
            throw ValueError("arange: step must not be zero; pass a nonzero step, for example "
                             "step=1");
        }
        // In unsigned arithmetic: the span b - a of two int64 values always fits.
        using U = std::uint64_t;
        U span = s > 0 ? (b > a ? static_cast<U>(b) - static_cast<U>(a) : 0)
                       : (a > b ? static_cast<U>(a) - static_cast<U>(b) : 0);
        U step_size = s > 0 ? static_cast<U>(s) : U{0} - static_cast<U>(s);
        U count = span == 0 ? 0 : (span - 1) / step_size + 1;
        if (count > static_cast<U>(std::numeric_limits<std::int64_t>::max())) {
            throw ValueError("arange: too many elements; use a larger step");
        }
        auto n = static_cast<std::int64_t>(count);
        out = NDArray::allocate(DType::Int64, {n});
        auto* p = reinterpret_cast<std::int64_t*>(out.data());
        for (std::int64_t i = 0; i < n; ++i) {
            p[i] = static_cast<std::int64_t>(static_cast<U>(a) +
                                             static_cast<U>(i) * static_cast<U>(s));
        }
    } else {
        double a = float_arg(start, "arange", "start"), b = float_arg(stop, "arange", "stop"),
               s = float_arg(step, "arange", "step");
        if (s == 0.0) {
            throw ValueError("arange: step must not be zero; pass a nonzero step, for example "
                             "step=0.5");
        }
        std::int64_t n = arange_count(a, b, s);
        if (n < 0) {
            throw ValueError("arange: too many elements; use a larger step or a shorter range");
        }
        out = NDArray::allocate(DType::Float64, {n});
        auto* p = reinterpret_cast<double*>(out.data());
        // start + i step rounded once.
        for (std::int64_t i = 0; i < n; ++i) {
            p[i] = std::fma(static_cast<double>(i), s, a);
        }
    }
    if (dtype_value.is_none()) {
        return out;
    }
    DType dtype = dtype_arg(dtype_value, "arange", "dtype");
    if (dtype == out.dtype()) {
        return out;
    }
    WarningFlags flags;
    NDArray converted = cast(out, dtype, flags);
    emit_cast_warning("arange", flags);
    return converted;
}

NDArray linspace(nb::handle start_value, nb::handle stop_value, nb::handle num_value,
                 nb::handle endpoint_value, nb::handle dtype_value) {
    bool endpoint = bool_arg(endpoint_value, "linspace", "endpoint");
    double start = float_arg(start_value, "linspace", "start");
    double stop = float_arg(stop_value, "linspace", "stop");
    std::int64_t num = index_arg(num_value, "linspace", "count");
    if (num < 0) {
        throw ValueError("linspace: count must be non-negative, got " + std::to_string(num) +
                         "; give the number of values");
    }
    NDArray out = NDArray::allocate(DType::Float64, {num});
    linspace_fill(start, stop, num, endpoint, reinterpret_cast<double*>(out.data()));
    DType dtype =
        dtype_value.is_none() ? DType::Float64 : dtype_arg(dtype_value, "linspace", "dtype");
    if (dtype == DType::Float64) {
        return out;
    }
    WarningFlags flags;
    NDArray converted = cast(out, dtype, flags);
    emit_cast_warning("linspace", flags);
    return converted;
}

NDArray eye(nb::handle n_value, nb::handle m_value, nb::handle k_value, nb::handle dtype_value) {
    std::int64_t n = index_arg(n_value, "eye", "n");
    std::int64_t m = m_value.is_none() ? n : index_arg(m_value, "eye", "m");
    // Offsets beyond the matrix give no ones; clamp so that i + k cannot overflow.
    std::int64_t k = std::clamp<std::int64_t>(index_arg(k_value, "eye", "k"), -n, m);
    DType dtype = dtype_value.is_none() ? DType::Float64 : dtype_arg(dtype_value, "eye", "dtype");
    // The diagonal is written into the zeros at once.
    NDArray out = NDArray::allocate(dtype, {n, m}, true, true);
    WarningFlags flags;
    NDArray one = scalar_array(nb::int_(1), dtype, flags, "eye");
    std::int64_t item = out.itemsize();
    for (std::int64_t i = 0; i < n; ++i) {
        std::int64_t j = i + k;
        if (j >= 0 && j < m) {
            std::memcpy(out.data() + (i * m + j) * item, one.data(),
                        static_cast<std::size_t>(item));
        }
    }
    return out;
}

} // namespace

void bind_array(nb::module_& m) {
    static const std::vector<PyType_Slot> slots = ndarray_slots();
    nb::class_<NDArray> cls(m, "ndarray", nb::type_slots(slots.data()), nb::pooled(),
                            "An n-dimensional array of one dtype.");
    g_ndarray_type = reinterpret_cast<PyTypeObject*>(cls.ptr());
    def_method(
        cls, "astype",
        [](nb::handle self, nb::handle dtype_value) {
            const NDArray& a = self_array(self.ptr());
            DType dtype = dtype_arg(dtype_value, "astype", "dtype");
            WarningFlags flags;
            NDArray out = maybe_without_gil(a.size(), [&] { return cast(a, dtype, flags); });
            emit_cast_warning("astype", flags);
            return to_python(std::move(out));
        },
        nb::arg("dtype"),
        "Return a copy converted to `dtype` by the casting rules; lossy conversions emit "
        "CastWarning.");
    def_method(
        cls, "copy",
        [](nb::handle self) {
            const NDArray& a = self_array(self.ptr());
            return to_python(maybe_without_gil(a.size(), [&] { return a.copy(); }));
        },
        "Return a C-contiguous copy.");
    def_method(
        cls, "reshape",
        [](nb::handle self, nb::handle shape) {
            return to_python(self_array(self.ptr()).reshaped(shape_arg(shape, "reshape")));
        },
        nb::arg("shape"),
        "Return the elements with a new shape: a view when the layout allows it, otherwise a "
        "copy. One extent may be -1.");
    def_method(
        cls, "item",
        [](nb::handle self) {
            const NDArray& a = self_array(self.ptr());
            if (a.size() != 1) {
                throw ValueError("item: the array has " + std::to_string(a.size()) +
                                 " elements; item() needs exactly one");
            }
            return first_to_python(a);
        },
        "Return the only element as a Python scalar.");
    def_method(
        cls, "to_numpy",
        [](nb::handle self) {
            // numpy.asarray is looked up once and kept for the life of the process; a later
            // import of the module returns the same object.
            static PyObject* asarray =
                nb::object(nb::module_::import_("numpy").attr("asarray")).release().ptr();
            return nb::handle(asarray)(self);
        },
        "Return a NumPy array that shares this array's memory (NumPy must be installed).");
    cls.def("__repr__", &format_array)
        .def("__str__", &format_array_values)
        .def("__bool__",
             [](const NDArray&) -> bool {
                 throw TypeError(
                     "__bool__: an array has no truth value; use pyst.any(x) or pyst.all(x)");
             })
        .def("__float__",
             [](const NDArray&) -> double {
                 throw TypeError("__float__: an array does not convert to float; use x.item()");
             })
        .def("__int__",
             [](const NDArray&) -> std::int64_t {
                 throw TypeError("__int__: an array does not convert to int; use x.item()");
             })
        .def("__complex__", [](const NDArray&) -> nb::object {
            throw TypeError("__complex__: an array does not convert to complex; use x.item()");
        });
    cls.attr("__hash__") = nb::none();

    // State protocol: dtype name, shape and the C-order bytes; protocol 5 passes the bytes as an
    // out-of-band PickleBuffer. String arrays travel as a list of str.
    def_method(
        cls, "__reduce_ex__",
        [](nb::handle self, nb::handle protocol_value) {
            const NDArray& a = self_array(self.ptr());
            std::int64_t protocol = index_arg(protocol_value, "__reduce_ex__", "protocol");
            nb::object core = nb::module_::import_("pystat._state");
            nb::tuple shape = shape_tuple(a.shape());
            if (a.dtype() == DType::String) {
                NDArray flat = a.reshaped({a.size()});
                nb::list items;
                for (std::int64_t i = 0; i < flat.size(); ++i) {
                    items.append(first_to_python(flat.with_geometry(
                        flat.offset() + i * flat.strides()[0], {1}, {flat.strides()[0]})));
                }
                return nb::make_tuple(core.attr("array_from_strings"),
                                      nb::make_tuple(items, shape));
            }
            NDArray c = a.c_contiguous() ? a : a.copy();
            nb::object view = nb::steal(PyMemoryView_FromObject(nb::cast(c).ptr()));
            if (!view.is_valid()) {
                throw nb::python_error();
            }
            nb::object payload = protocol >= 5
                                     ? nb::module_::import_("pickle").attr("PickleBuffer")(view)
                                     : nb::steal(PyBytes_FromObject(view.ptr()));
            return nb::make_tuple(
                core.attr("array_from_bytes"),
                nb::make_tuple(payload, std::string(info(a.dtype()).name), shape));
        },
        nb::arg("protocol"), "Return the state of the array for pickle.");
    def_method(
        cls, "__copy__", [](nb::handle self) { return self_array(self.ptr()).copy(); },
        "Return a copy.");
    def_method(
        cls, "__deepcopy__",
        [](nb::handle self, nb::handle) { return self_array(self.ptr()).copy(); }, nb::arg("memo"),
        "Return a copy.");
    def_method(
        cls, "__dlpack__",
        [](nb::handle self, nb::handle stream, nb::handle max_version, nb::handle dl_device,
           nb::handle copy) {
            return to_dlpack(self_array(self.ptr()), stream, max_version, dl_device, copy);
        },
        nb::kw_only(), nb::arg("stream") = nb::none(), nb::arg("max_version") = nb::none(),
        nb::arg("dl_device") = nb::none(), nb::arg("copy") = nb::none(),
        "Return a DLPack capsule over the array's memory: versioned, with the read-only flag, "
        "when `max_version` asks for DLPack 1 or later; with copy=True, over a copy.");
    def_method(
        cls, "__dlpack_device__", [](nb::handle) { return nb::make_tuple(kDLCPU, 0); },
        "Return the DLPack device of the array's memory: (1, 0), the CPU.");
    def(
        m, "_array_from_bytes",
        [](nb::handle payload, nb::handle dtype_value, nb::handle shape_value) {
            std::string dtype_name =
                PyUnicode_Check(dtype_value.ptr()) ? nb::cast<std::string>(dtype_value) : "";
            auto d = dtype_from_name(dtype_name);
            if (!d || *d == DType::String) {
                throw ValueError("ndarray: unrecognized saved dtype \"" + dtype_name +
                                 "\"; restore only data saved by pickle from a pystat.ndarray");
            }
            Shape shape = shape_arg(shape_value, "ndarray");
            NDArray out = NDArray::allocate(*d, shape, false, false, "ndarray");
            Py_buffer view;
            if (PyObject_GetBuffer(payload.ptr(), &view, PyBUF_C_CONTIGUOUS) != 0) {
                throw nb::python_error();
            }
            auto want = static_cast<Py_ssize_t>(out.size() * out.itemsize());
            if (view.len != want) {
                PyBuffer_Release(&view);
                throw ValueError(
                    "ndarray: the saved data has the wrong size; restore only data saved by "
                    "pickle from a pystat.ndarray");
            }
            std::memcpy(out.data(), view.buf, static_cast<std::size_t>(want));
            PyBuffer_Release(&view);
            return out;
        },
        nb::arg("payload"), nb::arg("dtype"), nb::arg("shape"),
        "Rebuild an array from its saved state (internal).");
    def(
        m, "_array_from_strings",
        [](nb::handle items, nb::handle shape_value) {
            nb::object array = nb::module_::import_("pystat").attr("array");
            nb::object flat = array(items, "dtype"_a = "string");
            return array_ptr(flat)->reshaped(shape_arg(shape_value, "ndarray"));
        },
        nb::arg("items"), nb::arg("shape"),
        "Rebuild a string array from its saved state (internal).");
    cls.attr("__array_ufunc__") = nb::none();

    def(m, "array", &array_from_python, nb::arg("obj"), nb::kw_only(),
        nb::arg("dtype") = nb::none(),
        "Return a new array from nested lists or tuples of Python numbers, or a copy of an "
        "array; `dtype` converts by the casting rules.");
    def(m, "asarray", &asarray, nb::arg("obj"), nb::kw_only(), nb::arg("dtype") = nb::none(),
        "Return an array that shares the memory of an object with the buffer protocol or "
        "DLPack, copying only when a dtype conversion is needed or the memory is not aligned to "
        "the item size.");
    def(
        m, "zeros",
        [](nb::handle shape, nb::handle dtype_value) {
            DType dtype =
                dtype_value.is_none() ? DType::Float64 : dtype_arg(dtype_value, "zeros", "dtype");
            return to_python(
                NDArray::allocate(dtype, shape_arg(shape, "zeros"), true, false, "zeros"));
        },
        nb::arg("shape"), nb::kw_only(), nb::arg("dtype") = nb::none(),
        "Return an array of zeros.");
    def(
        m, "full",
        [](nb::handle shape, nb::handle value, nb::handle dtype_value) {
            DType dtype = dtype_value.is_none() ? natural_dtype(scalar_kind(value))
                                                : dtype_arg(dtype_value, "full", "dtype");
            return to_python(full(shape_arg(shape, "full"), value, dtype, "full"));
        },
        nb::arg("shape"), nb::arg("value"), nb::kw_only(), nb::arg("dtype") = nb::none(),
        "Return an array filled with `value`; without `dtype` the value's Python type decides "
        "(bool, int64, float64 or complex128).");
    def(m, "arange", &arange, nb::arg("start"), nb::arg("stop"), nb::kw_only(),
        nb::arg("step") = nb::int_(1), nb::arg("dtype") = nb::none(),
        "Return evenly spaced values in [start, stop): int64 when all bounds are ints, "
        "otherwise float64.");
    def(m, "linspace", &linspace, nb::arg("start"), nb::arg("stop"), nb::arg("count"),
        nb::kw_only(), nb::arg("endpoint") = true, nb::arg("dtype") = nb::none(),
        "Return `count` evenly spaced values from `start` to `stop`.");
    def(m, "eye", &eye, nb::arg("n"), nb::kw_only(), nb::arg("m") = nb::none(),
        nb::arg("k") = nb::int_(0), nb::arg("dtype") = nb::none(),
        "Return an n x m array with ones on diagonal k and zeros elsewhere.");
    def(
        m, "set_print_options",
        [](nb::handle threshold, nb::handle edge_items, nb::handle width) {
            // Every value is read and checked before any option changes.
            auto read = [](nb::handle value, const char* parameter, std::int64_t least,
                           std::int64_t current) {
                if (value.is_none()) {
                    return current;
                }
                std::int64_t v = index_arg(value, "set_print_options", parameter);
                if (v < least) {
                    throw ValueError(std::string("set_print_options: ") + parameter + " must be " +
                                     std::to_string(least) + " or more, got " + std::to_string(v) +
                                     "; pass a count of at least " + std::to_string(least));
                }
                return v;
            };
            PrintOptions& o = print_options();
            PrintOptions next = o;
            next.threshold = read(threshold, "threshold", 0, o.threshold);
            next.edge_items = read(edge_items, "edge_items", 1, o.edge_items);
            next.width = read(width, "width", 1, o.width);
            o = next;
        },
        nb::kw_only(), nb::arg("threshold") = nb::none(), nb::arg("edge_items") = nb::none(),
        nb::arg("width") = nb::none(),
        "Change how arrays print: the element count above which arrays are summarized, the "
        "entries kept at each end of a summarized axis, and the line width.");
}

} // namespace pyst::bind
