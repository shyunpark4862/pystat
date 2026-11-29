// SPDX-License-Identifier: MIT
/**
 * @file
 * The entries of the functions registered by def and def_method, and their argument reader.
 */

#include "bind/call.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "base/error.hpp"

namespace pyst::bind {

namespace {

using detail::Entry;

/**
 * The most functions def can register. CPython's fast-call convention passes a function nothing
 * that tells registrations apart but self, which stays null (or the instance, for a method) so
 * that functions print, pickle and document as ordinary built-ins; each registration therefore
 * takes its own entry, which finds its Function in a table by its index.
 */
constexpr std::size_t kMaxFunctions = 640;

std::array<const Function*, kMaxFunctions> g_functions{};
std::size_t g_registered = 0;

/** Edit distance, for suggesting the keyword that was probably meant. */
std::size_t edit_distance(std::string_view a, std::string_view b) {
    std::vector<std::size_t> row(b.size() + 1);
    for (std::size_t j = 0; j <= b.size(); ++j) {
        row[j] = j;
    }
    for (std::size_t i = 1; i <= a.size(); ++i) {
        std::size_t diagonal = row[0];
        row[0] = i;
        for (std::size_t j = 1; j <= b.size(); ++j) {
            std::size_t above = row[j];
            row[j] =
                std::min({row[j] + 1, row[j - 1] + 1, diagonal + (a[i - 1] == b[j - 1] ? 0 : 1)});
            diagonal = above;
        }
    }
    return row[b.size()];
}

std::string quoted_list(const Function& f) {
    std::string listed;
    for (std::size_t i = 0; i < f.parameters; ++i) {
        listed += std::string(i == 0                  ? ""
                              : i + 1 == f.parameters ? " and "
                                                      : ", ") +
                  "'" + f.names[i] + "'";
    }
    return listed;
}

[[noreturn]] void unknown_keyword(const Function& f, const char* key) {
    std::string_view best;
    std::size_t best_distance = std::min<std::size_t>(3, std::strlen(key));
    for (std::size_t i = 0; i < f.parameters; ++i) {
        std::size_t d = edit_distance(key, f.names[i]);
        if (d < best_distance) {
            best = f.names[i];
            best_distance = d;
        }
    }
    if (!best.empty()) {
        throw TypeError(std::string(f.name) + ": unknown keyword argument '" + key +
                        "'; did you mean '" + std::string(best) + "'?");
    }
    if (f.parameters == 0) {
        throw TypeError(std::string(f.name) + ": unknown keyword argument '" + key +
                        "'; the function takes no arguments");
    }
    throw TypeError(std::string(f.name) + ": unknown keyword argument '" + key +
                    "'; the arguments are " + quoted_list(f));
}

[[noreturn]] void too_many_positional(const Function& f, Py_ssize_t nargs) {
    std::string head = std::string(f.name) + ": takes ";
    head += f.positional == 0 ? std::string("no positional arguments")
                              : std::to_string(f.positional) + " positional argument" +
                                    (f.positional == 1 ? "" : "s");
    head += ", got " + std::to_string(nargs);
    if (f.positional == f.parameters) {
        throw TypeError(head + "; remove the extra arguments");
    }
    // Options are keyword-only (conventions section 1): name the first one as the example.
    std::size_t k = f.positional;
    std::string example = f.defaults[k] != nullptr
                              ? std::string(nb::repr(nb::handle(f.defaults[k])).c_str())
                              : std::string("...");
    throw TypeError(head + "; options are keyword-only, for example " + f.names[k] + "=" + example);
}

/**
 * Read the arguments of a call of `f` into `values`, one per parameter: the given values and the
 * defaults of the parameters left out.
 *
 * @throws TypeError for a call that does not match the parameters.
 */
void read_arguments(const Function& f, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames,
                    PyObject** values) {
    if (static_cast<std::size_t>(nargs) > f.positional) {
        too_many_positional(f, nargs);
    }
    const auto given = static_cast<std::size_t>(nargs);
    for (std::size_t i = 0; i < given; ++i) {
        values[i] = args[i];
    }
    for (std::size_t i = given; i < f.parameters; ++i) {
        values[i] = nullptr;
    }
    const Py_ssize_t n_kw = kwnames != nullptr ? PyTuple_GET_SIZE(kwnames) : 0;
    for (Py_ssize_t k = 0; k < n_kw; ++k) {
        PyObject* key = PyTuple_GET_ITEM(kwnames, k);
        // Keywords written in Python code are interned, so a pointer test finds them; others
        // (built at run time) are compared by value.
        std::size_t at = f.parameters;
        for (std::size_t i = 0; i < f.parameters && at == f.parameters; ++i) {
            at = f.interned[i] == key ? i : at;
        }
        for (std::size_t i = 0; i < f.parameters && at == f.parameters; ++i) {
            at = PyUnicode_EqualToUTF8(key, f.names[i]) ? i : at;
        }
        if (at == f.parameters) {
            const char* text = PyUnicode_AsUTF8(key);
            if (text == nullptr) {
                throw nb::python_error();
            }
            unknown_keyword(f, text);
        }
        if (values[at] != nullptr) {
            throw TypeError(std::string(f.name) + ": got two values for '" + f.names[at] +
                            "'; pass it either by position or by keyword");
        }
        values[at] = args[nargs + k];
    }
    for (std::size_t i = given; i < f.parameters; ++i) {
        if (values[i] == nullptr) {
            if (f.defaults[i] == nullptr) {
                throw TypeError(std::string(f.name) + ": missing argument '" + f.names[i] +
                                "'; pass a value for '" + f.names[i] + "'");
            }
            values[i] = f.defaults[i];
        }
    }
}

template <std::size_t I>
PyObject* entry(PyObject* self, PyObject* const* args, Py_ssize_t nargs,
                PyObject* kwnames) noexcept {
    return detail::call(*g_functions[I], self, args, nargs, kwnames);
}

template <std::size_t... I>
constexpr std::array<Entry, sizeof...(I)> entries(std::index_sequence<I...>) {
    return {&entry<I>...};
}

} // namespace

namespace detail {

PyObject* call_reading(const Function& f, PyObject* self, PyObject* const* args, Py_ssize_t nargs,
                       PyObject* kwnames) noexcept {
    std::array<PyObject*, kMaxParameters> values;
    try {
        read_arguments(f, args, nargs, kwnames, values.data());
    } catch (...) {
        set_python_error();
        return nullptr;
    }
    return f.invoke(f, self, values.data(), f.parameters);
}

PyObject* call_declined(const Function& f, PyObject* self, PyObject* const* args, Py_ssize_t nargs,
                        PyObject* kwnames) noexcept {
    return call(f, self, args, nargs, kwnames);
}

void add_function(nb::handle scope, Function* f, const std::string& signature, const char* doc,
                  Entry entry) {
    static constexpr auto kEntries = entries(std::make_index_sequence<kMaxFunctions>{});
    f->options_have_defaults = true;
    for (std::size_t i = f->positional; i < f->parameters; ++i) {
        f->options_have_defaults = f->options_have_defaults && f->defaults[i] != nullptr;
    }
    if (entry == nullptr) {
        if (g_registered == kMaxFunctions) {
            throw std::logic_error("def: every entry is taken; raise kMaxFunctions in call.cpp");
        }
        g_functions[g_registered] = f;
        entry = kEntries[g_registered++];
    }
    // The method table and the docstring, with the text signature that inspect reads, live as
    // long as the process, as the function does.
    static std::vector<std::unique_ptr<PyMethodDef>> defs;
    static std::vector<std::unique_ptr<std::string>> docs;
    docs.push_back(
        std::make_unique<std::string>(std::string(f->name) + signature + "\n--\n\n" + doc));
    auto def = std::make_unique<PyMethodDef>();
    def->ml_name = f->name;
    def->ml_meth = reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(entry));
    def->ml_flags = METH_FASTCALL | METH_KEYWORDS;
    def->ml_doc = docs.back()->c_str();
    nb::object object;
    if (f->method) {
        object =
            nb::steal(PyDescr_NewMethod(reinterpret_cast<PyTypeObject*>(scope.ptr()), def.get()));
    } else {
        nb::object module_name = scope.attr("__name__");
        object = nb::steal(PyCFunction_NewEx(def.get(), nullptr, module_name.ptr()));
    }
    if (!object.is_valid()) {
        throw nb::python_error();
    }
    defs.push_back(std::move(def));
    scope.attr(f->name) = object;
}

} // namespace detail

} // namespace pyst::bind
