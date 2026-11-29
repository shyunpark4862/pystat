// SPDX-License-Identifier: MIT
/**
 * @file
 * The call path of every public function (docs/design/foundation.md section 6): `def` and
 * `def_method` register a C++ callable as a CPython built-in with the fast-call convention, read
 * its arguments with one reader, and give it a text signature that `inspect` and `help` show.
 */

#pragma once

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include <nanobind/nanobind.h>

#include "array/ndarray.hpp"
#include "bind/bindings.hpp"

namespace pyst::bind {

namespace nb = nanobind;

/** The most parameters a bound function has, the self of a method included. */
inline constexpr std::size_t kMaxParameters = 16;

/**
 * A path for a call with exactly the positional arguments and no keywords, tried before the
 * arguments are read. It returns true when it handled the call, with the result in `result` (null
 * with a Python error set when that failed), and false to leave the call to the function. It must
 * give the bits the function gives for the same arguments; it exists to compute Python numbers
 * without the argument reader and the function's dispatch.
 */
using FastPath = bool (*)(const void* data, PyObject* const* args, PyObject*& result);

/**
 * An annotation of `def`: the fast path `Path` of the function and the data it reads. The path is
 * a template argument, so that the function's entry calls it directly.
 */
template <FastPath Path>
struct fast_path {
    static constexpr FastPath kPath = Path;
    const void* data = nullptr;
};

struct Function;

/**
 * Calls the body of `f` with self (for a method) and one value per parameter: args[i] for the
 * first `given` parameters, the defaults for the rest.
 */
using Invoke = PyObject* (*)(const Function& f, PyObject* self, PyObject* const* args,
                             std::size_t given);

/** A function registered by `def` or `def_method`; it lives as long as the process. */
struct Function {
    // What every call reads comes first.
    Invoke invoke = nullptr;
    const void* body = nullptr;
    const void* fast_data = nullptr;
    std::size_t parameters = 0;         ///< The Python parameters (self not included).
    std::size_t positional = 0;         ///< The parameters before `*`.
    bool options_have_defaults = false; ///< True when every parameter after `*` has a default.
    bool method = false;
    const char* name = nullptr;
    std::array<PyObject*, kMaxParameters> defaults{}; ///< Null for a required parameter.
    std::array<PyObject*, kMaxParameters> interned{};
    std::array<const char*, kMaxParameters> names{};
};

namespace detail {

/** The C signature of CPython's fast-call convention with keywords. */
using Entry = PyObject* (*)(PyObject*, PyObject* const*, Py_ssize_t, PyObject*);

/**
 * Add `f` to `scope` (a module, or a class for a method) as a built-in whose C function is
 * `entry`, or a general entry when `entry` is null.
 */
void add_function(nb::handle scope, Function* f, const std::string& signature, const char* doc,
                  Entry entry);

/** A call of `f` with keywords or a missing or extra argument: the arguments are read first. */
PyObject* call_reading(const Function& f, PyObject* self, PyObject* const* args, Py_ssize_t nargs,
                       PyObject* kwnames) noexcept;

/**
 * A call of `f`: the positional arguments and the defaults of the options need no reading, and
 * reach the body where they are, without a copy.
 */
inline PyObject* call(const Function& f, PyObject* self, PyObject* const* args, Py_ssize_t nargs,
                      PyObject* kwnames) noexcept {
    const auto given = static_cast<std::size_t>(nargs);
    if (kwnames == nullptr && given == f.positional && f.options_have_defaults) [[likely]] {
        return f.invoke(f, self, args, given);
    }
    return call_reading(f, self, args, nargs, kwnames);
}

/** A call that a fast path left to `f`: call, out of line, so that the entry of the fast path
 * keeps the small frame of the fast path. */
PyObject* call_declined(const Function& f, PyObject* self, PyObject* const* args, Py_ssize_t nargs,
                        PyObject* kwnames) noexcept;

/** The most functions that share one fast path. */
inline constexpr std::size_t kMaxFastFunctions = 48;

/** The functions with the fast path Path, by the index of their entry. */
template <FastPath Path>
inline std::array<const Function*, kMaxFastFunctions> g_fast_functions{};

template <FastPath Path>
inline std::size_t g_fast_count = 0;

template <FastPath Path, std::size_t I>
PyObject* fast_entry(PyObject* self, PyObject* const* args, Py_ssize_t nargs,
                     PyObject* kwnames) noexcept {
    const Function& f = *g_fast_functions<Path>[I];
    if (kwnames == nullptr && static_cast<std::size_t>(nargs) == f.positional) [[likely]] {
        PyObject* result;
        if (Path(f.fast_data, args, result)) {
            return result;
        }
    }
    return call_declined(f, self, args, nargs, kwnames);
}

template <FastPath Path, std::size_t... I>
constexpr std::array<Entry, sizeof...(I)> fast_entries(std::index_sequence<I...>) {
    return {&fast_entry<Path, I>...};
}

/** The entry of the next function with the fast path Path, which is `f`. */
template <FastPath Path>
Entry take_fast_entry(const Function* f) {
    static constexpr auto kEntries =
        fast_entries<Path>(std::make_index_sequence<kMaxFastFunctions>{});
    std::size_t& n = g_fast_count<Path>;
    if (n == kMaxFastFunctions) {
        throw std::logic_error("def: too many functions share one fast path; raise "
                               "kMaxFastFunctions in call.hpp");
    }
    g_fast_functions<Path>[n] = f;
    return kEntries[n++];
}

/** A result as a Python object; an array of shape () is a Python scalar (result_object). */
template <class T>
nb::object to_object(T&& value) {
    using D = std::decay_t<T>;
    if constexpr (std::is_base_of_v<nb::object, D> && std::is_rvalue_reference_v<T&&>) {
        return nb::object(std::move(value));
    } else if constexpr (std::is_base_of_v<nb::handle, D>) {
        return nb::borrow(value);
    } else if constexpr (std::is_same_v<D, NDArray>) {
        if constexpr (std::is_rvalue_reference_v<T&&>) {
            return result_object(std::move(value));
        } else {
            return result_object(NDArray(value));
        }
    } else {
        return nb::cast(std::forward<T>(value));
    }
}

template <class F, bool Method, std::size_t... I>
PyObject* invoke(const Function& fn, PyObject* self, PyObject* const* args, std::size_t given,
                 std::index_sequence<I...>) {
    const F& f = *static_cast<const F*>(fn.body);
    // Parameter i: the argument given, or the default.
    auto value = [&](std::size_t i) {
        return nb::handle(i < given ? args[i] : fn.defaults[i]);
    };
    auto run = [&]() -> decltype(auto) {
        if constexpr (Method) {
            return f(nb::handle(self), value(I)...);
        } else {
            return f(value(I)...);
        }
    };
    try {
        if constexpr (std::is_void_v<decltype(run())>) {
            run();
            Py_RETURN_NONE;
        } else {
            return to_object(run()).release().ptr();
        }
    } catch (...) {
        set_python_error();
        return nullptr;
    }
}

template <class F, bool Method, std::size_t N>
PyObject* invoke_body(const Function& fn, PyObject* self, PyObject* const* args,
                      std::size_t given) {
    return invoke<F, Method>(fn, self, args, given, std::make_index_sequence<N>{});
}

template <class E>
constexpr bool kIsArgument = requires(const E& e) { e.name_; };

template <bool Method, class F, class... Extra>
void define(nb::handle scope, const char* name, F&& body, const Extra&... extra) {
    using Body = std::decay_t<F>;
    constexpr std::size_t kArguments = (std::size_t{0} + ... + (kIsArgument<Extra> ? 1 : 0));
    static_assert(kArguments < kMaxParameters, "def: too many parameters; raise kMaxParameters");
    auto* f = new Function;
    f->name = name;
    f->method = Method;
    std::string signature = Method ? "($self" : "(";
    const char* doc = "";
    Entry entry = nullptr;
    bool keyword = false;
    auto add = [&]<class E>(const E& e) {
        const char* separator = signature.size() > 1 ? ", " : "";
        if constexpr (std::is_same_v<E, nb::kw_only>) {
            keyword = true;
            signature += std::string(separator) + "*";
        } else if constexpr (kIsArgument<E>) {
            std::size_t i = f->parameters++;
            f->names[i] = e.name_;
            f->interned[i] = PyUnicode_InternFromString(e.name_);
            f->positional += keyword ? 0 : 1;
            signature += std::string(separator) + e.name_;
            if constexpr (requires { e.value; }) {
                PyObject* value = nb::object(e.value).release().ptr();
                // A str default is interned, so that option readers find it by identity.
                if (PyUnicode_CheckExact(value)) {
                    PyUnicode_InternInPlace(&value);
                }
                f->defaults[i] = value;
                signature += "=" + std::string(nb::repr(e.value).c_str());
            }
        } else if constexpr (requires { E::kPath; }) {
            f->fast_data = e.data;
            entry = take_fast_entry<E::kPath>(f);
        } else if constexpr (std::is_convertible_v<const E&, const char*>) {
            doc = e;
        } else {
            static_assert(sizeof(E) == 0, "def: unknown annotation");
        }
    };
    (add(extra), ...);
    // A method's body takes self first.
    f->invoke = &invoke_body<Body, Method, kArguments>;
    f->body = new Body(std::forward<F>(body));
    add_function(scope, f, signature + ")", doc, entry);
}

} // namespace detail

/**
 * Define the function `name` of the module `m` with the body `body`, a callable that takes one
 * nb::handle per parameter. The annotations are nb::arg (with a default for an optional
 * parameter), nb::kw_only before the options, the docstring, and an optional fast_path. Every
 * argument reaches the body as given, None included; the body checks it with the readers of
 * bind/convert.hpp. Calls that do not match the parameters raise TypeError in the format of
 * conventions section 7.
 */
template <class F, class... Extra>
void def(nb::handle m, const char* name, F&& body, const Extra&... extra) {
    detail::define<false>(m, name, std::forward<F>(body), extra...);
}

/** Define the method `name` of the class `cls`: as `def`, with self as the body's first handle. */
template <class F, class... Extra>
void def_method(nb::handle cls, const char* name, F&& body, const Extra&... extra) {
    detail::define<true>(cls, name, std::forward<F>(body), extra...);
}

} // namespace pyst::bind
