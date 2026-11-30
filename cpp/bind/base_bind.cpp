// SPDX-License-Identifier: MIT
/**
 * @file
 * Bindings of the foundation: dtype objects, thread control, exception translation and warning
 * emission.
 */

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <string>
#include <string_view>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "array/cast.hpp"
#include "base/dtype.hpp"
#include "base/error.hpp"
#include "base/thread_pool.hpp"
#include "bind/bindings.hpp"
#include "bind/call.hpp"
#include "bind/convert.hpp"

namespace pyst::bind {

namespace {

/** The Python-visible dtype object. Exactly one instance exists per dtype. */
struct DTypeObject {
    DType value;
};

// Borrowed references: the module's attributes own the dtype objects. Holding owning references in
// a static would outlive the interpreter at shutdown.
std::array<PyObject*, kNumDTypes> g_dtypes{};

// A bound function that rethrows the exception whose address it is given, so that nanobind's
// translators (pystat's own included) convert it. Borrowed: a module attribute owns it.
PyObject* g_rethrow = nullptr;

const char* const kWarningNames[kNumWarnings] = {
    "CastWarning", "ConvergenceWarning", "ConditioningWarning", "AccuracyWarning", "DataWarning"};

nb::object limit(DType d, const char* which) {
    const DTypeInfo& i = info(d);
    std::string w = which;
    auto unavailable = [&]() -> nb::object {
        std::string fix =
            w == "eps" || w == "tiny"
                ? "; eps and tiny exist for float32, float64, complex64 and complex128"
                : "; min and max exist for integer, real and complex dtypes";
        throw nb::attribute_error(
            ("DType: " + w + " is not defined for dtype " + std::string(i.name) + fix).c_str());
    };
    switch (d) {
    case DType::UInt8:
        return w == "min" ? nb::int_(0) : w == "max" ? nb::int_(255) : unavailable();
    case DType::Int32:
        return w == "min"   ? nb::int_(std::numeric_limits<std::int32_t>::min())
               : w == "max" ? nb::int_(std::numeric_limits<std::int32_t>::max())
                            : unavailable();
    case DType::Int64:
        return w == "min"   ? nb::int_(std::numeric_limits<std::int64_t>::min())
               : w == "max" ? nb::int_(std::numeric_limits<std::int64_t>::max())
                            : unavailable();
    case DType::Float32:
    case DType::Complex64: {
        using L = std::numeric_limits<float>;
        double v = w == "eps"    ? static_cast<double>(L::epsilon())
                   : w == "tiny" ? static_cast<double>(L::min())
                   : w == "max"  ? static_cast<double>(L::max())
                   : w == "min"  ? static_cast<double>(L::lowest())
                                 : std::nan("");
        return std::isnan(v) ? unavailable() : nb::float_(v);
    }
    case DType::Float64:
    case DType::Complex128: {
        using L = std::numeric_limits<double>;
        double v = w == "eps"    ? L::epsilon()
                   : w == "tiny" ? L::min()
                   : w == "max"  ? L::max()
                   : w == "min"  ? L::lowest()
                                 : std::nan("");
        return std::isnan(v) ? unavailable() : nb::float_(v);
    }
    default:
        return unavailable();
    }
}

} // namespace

void set_python_error() noexcept {
    std::exception_ptr e = std::current_exception();
    PyObject* address = PyLong_FromVoidPtr(&e);
    if (address == nullptr) {
        return;
    }
    // The call fails with the translated exception set.
    PyObject* r = PyObject_CallFunctionObjArgs(g_rethrow, address, nullptr);
    Py_DECREF(address);
    Py_XDECREF(r);
}

nb::object dtype_object(DType d) {
    return nb::borrow(g_dtypes[static_cast<std::size_t>(d)]);
}

DType dtype_arg(nb::handle value, const char* function, const char* parameter) {
    if (nb::isinstance<DTypeObject>(value)) {
        return nb::cast<DTypeObject&>(value).value;
    }
    if (nb::isinstance<nb::str>(value)) {
        std::string name = nb::cast<std::string>(value);
        if (auto d = dtype_from_name(name)) {
            return *d;
        }
        throw ValueError(std::string(function) + ": unknown dtype name '" + name + "' for '" +
                         parameter +
                         "'; use one of bool, uint8, int32, int64, float32, float64, complex64, "
                         "complex128 or string");
    }
    throw TypeError(std::string(function) + ": expected a dtype or its name for '" + parameter +
                    "', got " + nb::type_name(value.type()).c_str() +
                    "; pass a dtype such as pyst.float64 or its name \"float64\"");
}

void emit_warnings(const char* function, const WarningFlags& flags,
                   const std::array<WarningText, kNumWarnings>& text) {
    if (!flags.any()) {
        return;
    }
    // The warning classes are looked up once; the references are kept for the life of the
    // process, as the module that defines them is.
    static const std::array<PyObject*, kNumWarnings> categories = [] {
        nb::module_ warnings = nb::module_::import_("pystat.warnings");
        std::array<PyObject*, kNumWarnings> c{};
        for (int k = 0; k < kNumWarnings; ++k) {
            c[static_cast<std::size_t>(k)] =
                nb::object(warnings.attr(kWarningNames[k])).release().ptr();
        }
        return c;
    }();
    for (int i = 0; i < kNumWarnings; ++i) {
        std::int64_t count = flags.counts[static_cast<std::size_t>(i)];
        if (count == 0) {
            continue;
        }
        WarningText t = text[static_cast<std::size_t>(i)];
        if (i == static_cast<int>(Warning::Cast) && flags.cast_losses != 0) {
            // The kind of loss the casts recorded names the loss more precisely.
            auto [what, handled] = cast_warning_text(flags);
            t = {what, handled};
        }
        // The message is assembled in one stack buffer when it fits: a warning that is shown
        // only once per place is still issued on every call, so its cost is part of every call.
        const std::string_view parts[] = {function, t.what ? t.what : "values",
                                          t.handled ? t.handled : ""};
        std::size_t length = 64; // the separators and two counts of at most 20 digits
        for (std::string_view p : parts) {
            length += p.size();
        }
        std::array<char, 512> stack;
        std::string heap;
        char* w = stack.data();
        if (length > stack.size()) {
            heap.resize(length);
            w = heap.data();
        }
        const char* const message = w;
        auto put = [&](std::string_view s) {
            std::memcpy(w, s.data(), s.size());
            w += s.size();
        };
        put(parts[0]);
        put(": ");
        w = std::to_chars(w, w + 20, count).ptr;
        put(" of ");
        w = std::to_chars(w, w + 20, flags.total).ptr;
        put(" ");
        put(parts[1]);
        put(" ");
        put(parts[2]);
        *w = '\0';
        if (PyErr_WarnEx(categories[static_cast<std::size_t>(i)], message, 1) != 0) {
            throw nb::python_error();
        }
    }
}

void bind_base(nb::module_& m) {
    nb::register_exception_translator([](const std::exception_ptr& p, void*) {
        try {
            std::rethrow_exception(p);
        } catch (const LinAlgError& e) {
            PyObject* type = nb::module_::import_("pystat._core").attr("LinAlgError").ptr();
            PyErr_SetString(type, e.what());
        } catch (const TypeError& e) {
            PyErr_SetString(PyExc_TypeError, e.what());
        } catch (const ValueError& e) {
            PyErr_SetString(PyExc_ValueError, e.what());
        } catch (const ZeroDivisionError& e) {
            PyErr_SetString(PyExc_ZeroDivisionError, e.what());
        } catch (const MemoryError& e) {
            PyErr_SetString(PyExc_MemoryError, e.what());
        }
    });
    nb::object rethrow = nb::cpp_function(
        [](nb::handle address) {
            std::rethrow_exception(
                *static_cast<std::exception_ptr*>(PyLong_AsVoidPtr(address.ptr())));
        },
        nb::name("_rethrow"));
    m.attr("_rethrow") = rethrow;
    g_rethrow = rethrow.ptr();
    PyObject* linalg_error = PyErr_NewExceptionWithDoc(
        "pystat.LinAlgError",
        "A linear-algebra operation failed, for example on a singular matrix.", PyExc_ValueError,
        nullptr);
    m.attr("LinAlgError") = nb::steal(linalg_error);

    nb::class_<DTypeObject>(m, "DType", "The element type of an array.")
        .def_prop_ro(
            "name", [](const DTypeObject& d) { return std::string(info(d.value).name); },
            "Name of the dtype, for example 'float64'.")
        .def_prop_ro(
            "kind", [](const DTypeObject& d) { return std::string(1, info(d.value).kind); },
            "'b' bool, 'u' unsigned, 'i' signed, 'f' real, 'c' complex, 'T' text.")
        .def_prop_ro(
            "bits", [](const DTypeObject& d) { return info(d.value).bits; },
            "Bits of one element (of each part, for complex dtypes).")
        .def_prop_ro(
            "itemsize", [](const DTypeObject& d) { return info(d.value).itemsize; },
            "Bytes of one element.")
        .def_prop_ro(
            "eps", [](const DTypeObject& d) { return limit(d.value, "eps"); },
            "Distance from 1.0 to the next larger value (real and complex dtypes).")
        .def_prop_ro(
            "tiny", [](const DTypeObject& d) { return limit(d.value, "tiny"); },
            "Smallest positive normal value (real and complex dtypes).")
        .def_prop_ro(
            "min", [](const DTypeObject& d) { return limit(d.value, "min"); },
            "Smallest finite value (integer, real and complex dtypes).")
        .def_prop_ro(
            "max", [](const DTypeObject& d) { return limit(d.value, "max"); },
            "Largest finite value (integer, real and complex dtypes).")
        .def("__repr__",
             [](const DTypeObject& d) { return "pyst." + std::string(info(d.value).name); });

    for (int i = 0; i < kNumDTypes; ++i) {
        auto d = static_cast<DType>(i);
        nb::object object = nb::cast(DTypeObject{d});
        m.attr(std::string(info(d).name).c_str()) = object;
        g_dtypes[static_cast<std::size_t>(i)] = object.ptr();
    }

    def(
        m, "set_num_threads",
        [](nb::handle n) {
            // An int beyond the range of int is out of range like any other.
            std::int64_t v = index_arg(n, "set_num_threads", "n");
            set_num_threads(static_cast<int>(std::clamp<std::int64_t>(
                v, std::numeric_limits<int>::min(), std::numeric_limits<int>::max())));
        },
        nb::arg("n"),
        "Set how many threads parallel kernels use, between 1 and the number of performance "
        "cores.");
    def(
        m, "get_num_threads", [] { return num_threads(); },
        "Return how many threads parallel kernels use.");
    // Test-only: an exception thrown inside a worker-thread block must reach the caller, which no
    // public function can provoke on demand (tests/test_foundation.py).
    def(
        m, "_test_parallel_raise",
        [](nb::handle n_blocks, nb::handle failing) {
            std::int64_t n = index_arg(n_blocks, "_test_parallel_raise", "n_blocks");
            std::int64_t f = index_arg(failing, "_test_parallel_raise", "failing");
            parallel_for(n, [f](std::int64_t b) {
                if (b == f) {
                    throw ValueError("_test_parallel_raise: block " + std::to_string(b) +
                                     " failed; the test entry point raises on purpose");
                }
            });
        },
        nb::arg("n_blocks"), nb::arg("failing"),
        "Test only: run a parallel loop of n_blocks blocks in which block `failing` raises.");
}

} // namespace pyst::bind
