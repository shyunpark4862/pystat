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
    case PyScalar::None:
        break;
    }
    return DType::Float64;
}

namespace {

std::string python_type_name(nb::handle value) {
    return nb::type_name(value.type()).c_str();
}

/** One element of the scalar's natural dtype, as a one-element array. */
NDArray natural_element(nb::handle value, DType target, WarningFlags& flags, const char* function) {
    PyScalar kind = scalar_kind(value);
    if (kind == PyScalar::None) {
        throw TypeError(std::string(function) + ": expected a Python number, got " +
                        python_type_name(value));
    }
    DType natural = natural_dtype(kind);
    NDArray one = NDArray::allocate(natural, {1});
    char* p = one.data();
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
                NDArray d = NDArray::allocate(DType::Float64, {1});
                double x = PyLong_AsDouble(o);
                if (x == -1.0 && PyErr_Occurred()) {
                    PyErr_Clear();
                    x = overflow > 0 ? HUGE_VAL : -HUGE_VAL;
                    flags.add(Warning::Cast);
                }
                std::memcpy(d.data(), &x, sizeof(x));
                return d;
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
        double v = PyFloat_AsDouble(o);
        std::memcpy(p, &v, sizeof(v));
        break;
    }
    case PyScalar::Complex: {
        std::complex<double> v(PyComplex_RealAsDouble(o), PyComplex_ImagAsDouble(o));
        std::memcpy(p, &v, sizeof(v));
        break;
    }
    case PyScalar::None:
        break;
    }
    return one;
}

} // namespace

NDArray scalar_array(nb::handle value, DType d, WarningFlags& flags, const char* function) {
    if (d == DType::String) {
        // TODO: string elements arrive with the string dtype implementation in pyst.strings.
        throw TypeError(std::string(function) + ": string arrays are not available yet");
    }
    NDArray natural = natural_element(value, d, flags, function);
    if (natural.dtype() == d) {
        return natural;
    }
    WarningFlags local;
    NDArray out = cast(natural, d, local);
    flags.add(Warning::Cast, local.count(Warning::Cast));
    return out;
}

void store_scalar(nb::handle value, DType d, char* p, WarningFlags& flags, const char* function) {
    NDArray one = scalar_array(value, d, flags, function);
    std::memcpy(p, one.data(), static_cast<std::size_t>(info(d).itemsize));
}

nb::object element_to_python(const char* p, DType d) {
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
    case DType::String:
        break;
    }
    // TODO: string elements arrive with the string dtype implementation in pyst.strings.
    throw TypeError("string arrays are not available yet");
}

std::int64_t index_arg(nb::handle value, const char* function, const char* parameter) {
    if (PyBool_Check(value.ptr()) || !PyIndex_Check(value.ptr())) {
        throw TypeError(std::string(function) + ": expected an int for '" + parameter + "', got " +
                        python_type_name(value));
    }
    PyObject* number = PyNumber_Index(value.ptr());
    if (number == nullptr) {
        throw nb::python_error();
    }
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(number, &overflow);
    Py_DECREF(number);
    if (overflow != 0) {
        throw ValueError(std::string(function) + ": '" + parameter + "' is out of range");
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
                    python_type_name(value));
}

void emit_cast_warning(const char* function, const WarningFlags& flags) {
    std::array<WarningText, kNumWarnings> text{};
    text[static_cast<std::size_t>(Warning::Cast)] = {kCastWhat, kCastHandled};
    emit_warnings(function, flags, text);
}

} // namespace pyst::bind
