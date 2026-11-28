// SPDX-License-Identifier: MIT
/**
 * @file
 * Python scalars and arguments to and from array elements.
 */

#include "bind/convert.hpp"

#include <complex>
#include <cstring>
#include <string>

#include "array/cast.hpp"
#include "base/error.hpp"
#include "bind/bindings.hpp"

namespace pyst::bind {

PyScalar scalar_kind(nb::handle value) {
    PyObject* o = value.ptr();
    if (PyBool_Check(o)) {
        return PyScalar::Bool;
    }
    if (PyLong_Check(o)) {
        return PyScalar::Int;
    }
    if (PyFloat_Check(o)) {
        return PyScalar::Float;
    }
    if (PyComplex_Check(o)) {
        return PyScalar::Complex;
    }
    if (PyUnicode_Check(o)) {
        return PyScalar::Str;
    }
    return PyScalar::None;
}

DType natural_dtype(PyScalar kind) {
    switch (kind) {
    case PyScalar::Bool:
        return DType::Bool;
    case PyScalar::Int:
        return DType::Int64;
    case PyScalar::Float:
        return DType::Float64;
    case PyScalar::Complex:
        return DType::Complex128;
    case PyScalar::Str:
        return DType::String;
    case PyScalar::None:
        break;
    }
    return DType::Float64;
}

namespace {

std::string python_type_name(nb::handle value) {
    return nb::type_name(value.type()).c_str();
}

/** One element of the scalar's natural dtype (float64 for integers beyond int64 that enter a
 * real or complex target). */
void natural_element(nb::handle value, DType target, WarningFlags& flags, const char* function,
                     ScalarElement& out) {
    PyScalar kind = scalar_kind(value);
    if (kind == PyScalar::None || kind == PyScalar::Str) {
        throw TypeError(std::string(function) + ": expected a Python number, got " +
                        python_type_name(value) + "; pass a Python bool, int, float or complex");
    }
    out.dtype = natural_dtype(kind);
    char* p = out.bytes;
    PyObject* o = value.ptr();
    switch (kind) {
    case PyScalar::Bool: {
        bool v = o == Py_True;
        std::memcpy(p, &v, 1);
        break;
    }
    case PyScalar::Int: {
        int overflow = 0;
        long long v = PyLong_AsLongLongAndOverflow(o, &overflow);
        if (overflow != 0) {
            if (info(target).kind == 'f' || info(target).kind == 'c') {
                // Integers beyond int64 enter real targets through their nearest double.
                double x = PyLong_AsDouble(o);
                if (x == -1.0 && PyErr_Occurred()) {
                    PyErr_Clear();
                    x = overflow > 0 ? HUGE_VAL : -HUGE_VAL;
                    flags.add(Warning::Cast);
                }
                out.dtype = DType::Float64;
                std::memcpy(p, &x, sizeof(x));
                return;
            }
            // Integer targets wrap: keep the low 64 bits.
            unsigned long long bits = PyLong_AsUnsignedLongLongMask(o);
            std::memcpy(&v, &bits, sizeof(v));
            flags.add(Warning::Cast);
        }
        std::int64_t w = v;
        std::memcpy(p, &w, sizeof(w));
        break;
    }
    case PyScalar::Float: {
        double v = PyFloat_AS_DOUBLE(o);
        std::memcpy(p, &v, sizeof(v));
        break;
    }
    case PyScalar::Complex: {
        std::complex<double> v(PyComplex_RealAsDouble(o), PyComplex_ImagAsDouble(o));
        std::memcpy(p, &v, sizeof(v));
        break;
    }
    case PyScalar::Str:
    case PyScalar::None:
        break;
    }
}

[[noreturn]] void strings_do_not_mix(const char* function) {
    throw TypeError(std::string(function) + ": strings and numbers do not mix; convert "
                                            "explicitly with astype");
}

} // namespace

void scalar_element(nb::handle value, DType d, WarningFlags& flags, const char* function,
                    ScalarElement& out) {
    if (d == DType::String || PyUnicode_Check(value.ptr())) {
        strings_do_not_mix(function);
    }
    flags.total += 1; // one value, for the "<count> of <total>" of a CastWarning
    natural_element(value, d, flags, function, out);
    if (out.dtype == d) {
        return;
    }
    // The conversion of a one-element array (cast), applied to the element in place.
    alignas(16) char converted[16];
    std::int64_t changed = cast_loop(out.dtype, d)(converted, 0, out.bytes, 0, 1);
    flags.add(Warning::Cast, changed);
    std::memcpy(out.bytes, converted, sizeof(converted));
    out.dtype = d;
}

NDArray scalar_array(nb::handle value, DType d, WarningFlags& flags, const char* function) {
    bool is_str = scalar_kind(value) == PyScalar::Str;
    if (d == DType::String && is_str) {
        Py_ssize_t size = 0;
        const char* text = PyUnicode_AsUTF8AndSize(value.ptr(), &size);
        if (text == nullptr) {
            throw nb::python_error();
        }
        NDArray one = NDArray::allocate(DType::String, {1});
        StringElement e =
            one.strings()->make(std::string_view(text, static_cast<std::size_t>(size)));
        std::memcpy(one.data(), &e, sizeof(e));
        return one;
    }
    ScalarElement e;
    scalar_element(value, d, flags, function, e);
    NDArray one = NDArray::allocate(d, {1});
    std::memcpy(one.data(), e.bytes, static_cast<std::size_t>(info(d).itemsize));
    return one;
}

void store_scalar(nb::handle value, DType d, char* p, WarningFlags& flags, const char* function) {
    if (d == DType::String) {
        NDArray one = scalar_array(value, d, flags, function);
        std::memcpy(p, one.data(), static_cast<std::size_t>(info(d).itemsize));
        return;
    }
    ScalarElement e;
    scalar_element(value, d, flags, function, e);
    std::memcpy(p, e.bytes, static_cast<std::size_t>(info(d).itemsize));
}

nb::object first_to_python(const NDArray& a) {
    return element_to_python(a.data(), a.dtype(), a.strings().get());
}

nb::object element_to_python(const char* p, DType d, const StringHeap* heap) {
    switch (d) {
    case DType::Bool:
        return nb::bool_(*reinterpret_cast<const bool*>(p));
    case DType::UInt8:
        return nb::int_(*reinterpret_cast<const std::uint8_t*>(p));
    case DType::Int32: {
        std::int32_t v;
        std::memcpy(&v, p, sizeof(v));
        return nb::int_(v);
    }
    case DType::Int64: {
        std::int64_t v;
        std::memcpy(&v, p, sizeof(v));
        return nb::int_(v);
    }
    case DType::Float32: {
        float v;
        std::memcpy(&v, p, sizeof(v));
        return nb::float_(static_cast<double>(v));
    }
    case DType::Float64: {
        double v;
        std::memcpy(&v, p, sizeof(v));
        return nb::float_(v);
    }
    case DType::Complex64: {
        std::complex<float> v;
        std::memcpy(&v, p, sizeof(v));
        return nb::steal(
            PyComplex_FromDoubles(static_cast<double>(v.real()), static_cast<double>(v.imag())));
    }
    case DType::Complex128: {
        std::complex<double> v;
        std::memcpy(&v, p, sizeof(v));
        return nb::steal(PyComplex_FromDoubles(v.real(), v.imag()));
    }
    case DType::String: {
        StringElement e;
        std::memcpy(&e, p, sizeof(e));
        std::string_view text = string_of(e, heap);
        return nb::steal(
            PyUnicode_DecodeUTF8(text.data(), static_cast<Py_ssize_t>(text.size()), "strict"));
    }
    }
    return nb::none();
}

std::int64_t index_arg(nb::handle value, const char* function, const char* parameter) {
    if (PyBool_Check(value.ptr()) || !PyIndex_Check(value.ptr())) {
        throw TypeError(std::string(function) + ": expected an int for '" + parameter + "', got " +
                        python_type_name(value) + "; pass a Python int, for example int(" +
                        parameter + ")");
    }
    PyObject* number = PyNumber_Index(value.ptr());
    if (number == nullptr) {
        throw nb::python_error();
    }
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(number, &overflow);
    Py_DECREF(number);
    if (overflow != 0) {
        throw ValueError(std::string(function) + ": '" + parameter +
                         "' is out of range; pass a value between -2**63 and 2**63 - 1");
    }
    return v;
}

NDArray elementwise_arg(nb::handle value, const char* function, const char* parameter,
                        bool& scalar) {
    if (nb::isinstance<NDArray>(value)) {
        scalar = false;
        return nb::cast<NDArray>(value);
    }
    PyScalar kind = scalar_kind(value);
    if (kind == PyScalar::None || kind == PyScalar::Str) {
        throw TypeError(std::string(function) +
                        ": expected a pystat.ndarray or a Python number for '" + parameter +
                        "', got " + python_type_name(value) + array_hint(value, parameter));
    }
    scalar = true;
    WarningFlags ignored;
    NDArray one = scalar_array(value, natural_dtype(kind), ignored, function);
    return one.with_geometry(one.offset(), {}, {});
}

nb::object elementwise_result(const NDArray& r, bool all_scalar) {
    return all_scalar ? first_to_python(r) : nb::cast(r);
}

nb::tuple sequence_arg(nb::handle value, const char* function, const char* parameter) {
    if (!PyTuple_Check(value.ptr()) && !PyList_Check(value.ptr())) {
        throw TypeError(std::string(function) + ": expected a list or tuple for '" + parameter +
                        "', got " + python_type_name(value) +
                        "; pass several values as one list or tuple, e.g. (a, b)");
    }
    return nb::steal<nb::tuple>(PySequence_Tuple(value.ptr()));
}

double float_arg(nb::handle value, const char* function, const char* parameter) {
    PyObject* o = value.ptr();
    if (PyBool_Check(o) || !(PyFloat_Check(o) || PyLong_Check(o))) {
        throw TypeError(std::string(function) + ": expected a number for '" + parameter +
                        "', got " + python_type_name(value) +
                        "; give a Python int or float (several values go in a pystat.array)");
    }
    double v = PyFloat_AsDouble(o);
    if (v == -1.0 && PyErr_Occurred()) {
        throw nb::python_error();
    }
    return v;
}

Shape shape_arg(nb::handle value, const char* function) {
    PyObject* o = value.ptr();
    if (PyIndex_Check(o) && !PyBool_Check(o)) {
        return {index_arg(value, function, "shape")};
    }
    if (PyTuple_Check(o) || PyList_Check(o)) {
        Shape shape;
        for (nb::handle item : nb::borrow<nb::sequence>(value)) {
            shape.push_back(index_arg(item, function, "shape"));
        }
        return shape;
    }
    throw TypeError(std::string(function) +
                    ": expected an int or a tuple of ints for 'shape', got " +
                    python_type_name(value) + "; pass a tuple such as (3, 4)");
}

void emit_cast_warning(const char* function, const WarningFlags& flags) {
    std::array<WarningText, kNumWarnings> text{};
    text[static_cast<std::size_t>(Warning::Cast)] = {kCastWhat, kCastHandled};
    emit_warnings(function, flags, text);
}

} // namespace pyst::bind
