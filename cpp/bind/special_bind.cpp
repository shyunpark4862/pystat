// SPDX-License-Identifier: MIT
/**
 * @file
 * The `pystat.special` submodule: argument checks, scalar calls, `out=`, warnings and the
 * registration of every function. Element-wise evaluation is done by the drivers of
 * special/driver.hpp (docs/design/special.md section 1).
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>

#include "array/cast.hpp"
#include "array/ndarray.hpp"
#include "base/error.hpp"
#include "bind/bindings.hpp"
#include "bind/convert.hpp"
#include "special/driver.hpp"
#include "special/special.hpp"

namespace pyst::bind {

namespace {

namespace sp = pyst::special;
using sp::Complex;
using sp::DomainCount;

/** Above this many elements a kernel runs without the GIL. */
constexpr std::int64_t kReleaseElements = 1 << 14;

const std::array<WarningText, kNumWarnings>& special_warning_text() {
    static const std::array<WarningText, kNumWarnings> text = [] {
        std::array<WarningText, kNumWarnings> t{};
        t[static_cast<std::size_t>(Warning::Cast)] = {kCastWhat, kCastHandled};
        t[static_cast<std::size_t>(Warning::Accuracy)] = {
            "values lay outside the guaranteed accuracy domain", "and may be less accurate"};
        return t;
    }();
    return text;
}

/** What kind of argument a function accepts, for the checks and their messages. */
enum class Accepts { Real, Integer };

bool is_complex_dtype(DType d) {
    return d == DType::Complex64 || d == DType::Complex128;
}

bool integer_dtype(DType d) {
    return d == DType::UInt8 || d == DType::Int32 || d == DType::Int64;
}

/**
 * Raise the TypeError for an argument of the wrong kind, in the format
 * `<function>: <what is wrong>; <how to fix it>`.
 */
[[noreturn]] void bad_argument(const char* function, const char* parameter, nb::handle value,
                               Accepts accepts) {
    std::string head = std::string(function) + ": ";
    std::string p = parameter;
    bool array = nb::isinstance<NDArray>(value);
    PyScalar kind = array ? PyScalar::None : scalar_kind(value);
    if (!array && (kind == PyScalar::None || kind == PyScalar::Str)) {
        throw TypeError(head + "expected a pystat.ndarray or a Python number for '" + p +
                        "', got " + nb::type_name(value.type()).c_str() + array_hint(value, p));
    }
    DType d = array ? nb::cast<NDArray>(value).dtype() : DType::Float64;
    std::string got = array ? "an array of dtype " + std::string(info(d).name)
                            : nb::type_name(value.type()).c_str();
    if (accepts == Accepts::Integer) {
        std::string fix = array ? "convert with " + p + ".astype(pyst.int64)"
                                : "pass an int, for example int(" + p + ")";
        throw TypeError(head + "'" + p + "' must be an integer or an integer array, got " + got +
                        "; " + fix);
    }
    if (array && d == DType::String) {
        throw TypeError(head + "'" + p + "' must hold numbers, got " + got +
                        "; convert numbers stored as text with " + p + ".astype(pyst.float64)");
    }
    // Complex input to a function defined for real arguments only.
    throw TypeError(head + "'" + p + "' must be real, got " + got +
                    "; the function takes real arguments only, so pass pyst.real(" + p +
                    ") to drop the imaginary part");
}

/** True when `v` is complex: a Python complex or an array of a complex dtype. */
bool is_complex_argument(nb::handle v) {
    if (const NDArray* a = array_ptr(v)) {
        return is_complex_dtype(a->dtype());
    }
    return PyComplex_Check(v.ptr());
}

std::string shape_text(const Shape& shape) {
    std::string s = "(";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        s += (i > 0 ? ", " : "") + std::to_string(shape[i]);
    }
    return s + (shape.size() == 1 ? ",)" : ")");
}

/** One output array: `out` checked against the result's shape and dtype. */
NDArray out_array(nb::handle out, DType d, const Shape& shape, const char* function) {
    std::string head = std::string(function) + ": ";
    if (!nb::isinstance<NDArray>(out)) {
        throw TypeError(head + "out must be a pystat.ndarray, got " +
                        nb::type_name(out.type()).c_str() +
                        "; pass an array of the result's shape and dtype, or None");
    }
    NDArray a = nb::cast<NDArray>(out);
    if (!a.writeable()) {
        throw ValueError(head + "out is read-only; pass a writeable array");
    }
    if (a.shape() != shape || a.dtype() != d) {
        throw ValueError(head + "out has shape " + shape_text(a.shape()) + " and dtype " +
                         std::string(info(a.dtype()).name) + ", but the result has shape " +
                         shape_text(shape) + " and dtype " + std::string(info(d).name) +
                         "; pass an array of exactly the result's shape and dtype");
    }
    return a;
}

/**
 * The K result arrays: new ones, or the arrays of `out` (one array for K = 1, a tuple of K arrays
 * otherwise), checked.
 */
template <std::size_t K>
std::array<NDArray, K> result_arrays(nb::handle out, DType d, const Shape& shape,
                                     const char* function) {
    std::array<NDArray, K> r;
    if (out.is_none()) {
        for (NDArray& a : r) {
            a = NDArray::allocate(d, shape);
        }
        return r;
    }
    if constexpr (K == 1) {
        r[0] = out_array(out, d, shape, function);
    } else {
        if (!nb::isinstance<nb::tuple>(out) || nb::len(out) != K) {
            throw TypeError(std::string(function) + ": out must be a tuple of " +
                            std::to_string(K) + " arrays, one per result, got " +
                            nb::type_name(out.type()).c_str() +
                            "; pass a tuple of arrays of the result's shape and dtype, or None");
        }
        for (std::size_t k = 0; k < K; ++k) {
            r[k] = out_array(nb::handle(PyTuple_GET_ITEM(out.ptr(), static_cast<Py_ssize_t>(k))), d,
                             shape, function);
            for (std::size_t j = 0; j < k; ++j) {
                if (r[j].buffer() == r[k].buffer()) {
                    throw ValueError(std::string(function) +
                                     ": the arrays of out share memory; pass separate arrays");
                }
            }
        }
    }
    return r;
}

/** The arrays as the function's result: one array, or a tuple. */
template <std::size_t K>
nb::object as_result(std::array<NDArray, K>& r, nb::handle out) {
    if (!out.is_none()) {
        return nb::borrow(out);
    }
    return std::apply(
        [](auto&... a) -> nb::object {
            if constexpr (K == 1) {
                return to_python(std::move(a)...);
            } else {
                return nb::make_tuple(to_python(std::move(a))...);
            }
        },
        r);
}

/** Run a driver, without the GIL for large inputs (foundation section 5). */
template <class F>
WarningFlags run(std::int64_t size, F&& body) {
    if (size >= kReleaseElements) {
        return without_gil(body);
    }
    return body();
}

/**
 * Call the batched real kernel `f` of N arguments and K results element-wise
 * (docs/design/special.md section 1): Python numbers give Python floats, arrays give arrays of the
 * promoted float dtype. `f(x, y, n, count)` evaluates n elements of contiguous float64 runs;
 * `cost` is its typical work per element in units of one addition (sp::evaluate).
 */
template <std::size_t N, std::size_t K, class F>
nb::object real_call(const char* name, const std::array<nb::handle, N>& args,
                     const std::array<const char*, N>& params, nb::handle out, std::int64_t cost,
                     F f) {
    bool any_array = false;
    DType promoted = DType::Bool;
    std::array<const NDArray*, N> arrays{};
    for (std::size_t i = 0; i < N; ++i) {
        nb::handle v = args[i];
        arrays[i] = array_ptr(v);
        if (arrays[i] != nullptr) {
            DType d = arrays[i]->dtype();
            if (is_complex_dtype(d) || d == DType::String) {
                bad_argument(name, params[i], v, Accepts::Real);
            }
            promoted = any_array ? promote(promoted, d).value() : d;
            any_array = true;
        } else {
            PyScalar k = scalar_kind(v);
            if (k != PyScalar::Bool && k != PyScalar::Int && k != PyScalar::Float) {
                bad_argument(name, params[i], v, Accepts::Real);
            }
        }
    }
    WarningFlags flags;
    if (!any_array && out.is_none()) {
        std::array<double, N> x{};
        std::array<const double*, N> xp{};
        for (std::size_t i = 0; i < N; ++i) {
            store_scalar(args[i], DType::Float64, reinterpret_cast<char*>(&x[i]), flags, name);
            xp[i] = &x[i];
        }
        std::array<double, K> y{};
        std::array<double*, K> yp{};
        for (std::size_t k = 0; k < K; ++k) {
            yp[k] = &y[k];
        }
        DomainCount count;
        f(xp.data(), yp.data(), 1, count);
        flags.add(Warning::Accuracy, count.outside);
        flags.total = 1;
        if (flags.any()) {
            emit_warnings(name, flags, special_warning_text());
        }
        return std::apply(
            [](auto... v) -> nb::object {
                if constexpr (K == 1) {
                    return nb::float_(v...);
                } else {
                    return nb::make_tuple(nb::float_(v)...);
                }
            },
            y);
    }
    DType result = promoted == DType::Float32 ? DType::Float32 : DType::Float64;
    // Arrays are borrowed from their objects and numbers enter as zero-dimensional arrays over
    // elements on the stack, so nothing is copied or allocated but the results.
    std::array<double, N> numbers{};
    std::array<NDArray, N> borrowed;
    std::array<const NDArray*, N> ops{};
    const Shape* shape = nullptr;
    Shape broadcast;
    for (std::size_t i = 0; i < N; ++i) {
        if (arrays[i] != nullptr) {
            ops[i] = arrays[i];
        } else {
            store_scalar(args[i], DType::Float64, reinterpret_cast<char*>(&numbers[i]), flags,
                         name);
            borrowed[i] = NDArray::borrowed_scalar(&numbers[i], DType::Float64);
            ops[i] = &borrowed[i];
        }
        if (shape == nullptr) {
            shape = &ops[i]->shape();
        } else if (*shape != ops[i]->shape()) {
            Shape s = broadcast_shapes(*shape, ops[i]->shape(), name);
            broadcast = std::move(s);
            shape = &broadcast;
        }
    }
    std::array<NDArray, K> r = result_arrays<K>(out, result, *shape, name);
    sp::RealBatch kernel = f;
    flags.merge(run(r[0].size(), [&] { return sp::evaluate(kernel, ops, r, cost); }));
    emit_warnings(name, flags, special_warning_text());
    return as_result<K>(r, out);
}

/**
 * Call the batched complex kernel `f` of one argument element-wise: a Python complex gives a
 * Python complex, an array of dtype complex64 or complex128 an array of the same dtype (evaluated
 * in complex128 and rounded once).
 */
template <class F>
nb::object complex_call(const char* name, nb::handle z, nb::handle out, std::int64_t cost, F f) {
    WarningFlags flags;
    const NDArray* za = array_ptr(z);
    if (za == nullptr && out.is_none()) {
        Complex a(PyComplex_RealAsDouble(z.ptr()), PyComplex_ImagAsDouble(z.ptr()));
        Complex v;
        DomainCount count;
        f(&a, &v, 1, count);
        flags.add(Warning::Accuracy, count.outside);
        flags.total = 1;
        if (flags.any()) {
            emit_warnings(name, flags, special_warning_text());
        }
        return nb::steal(PyComplex_FromDoubles(v.real(), v.imag()));
    }
    NDArray a;
    if (za != nullptr) {
        a = *za;
    } else {
        NDArray one = scalar_array(z, DType::Complex128, flags, name);
        a = one.with_geometry(one.offset(), {}, {});
    }
    std::array<NDArray, 1> r = result_arrays<1>(out, a.dtype(), a.shape(), name);
    sp::ComplexBatch kernel = f;
    flags.merge(run(r[0].size(), [&] { return sp::evaluate(kernel, a, r[0], cost); }));
    emit_warnings(name, flags, special_warning_text());
    return as_result<1>(r, out);
}

/** gcd or lcm element-wise over integer arguments; results wrap to the promoted dtype. */
nb::object integer_call(const char* name, nb::handle a, nb::handle b, nb::handle out,
                        const sp::IntegerBatch& f) {
    std::array<nb::handle, 2> args{a, b};
    std::array<const char*, 2> params{"a", "b"};
    std::array<const NDArray*, 2> arrays{};
    bool any_array = false;
    DType promoted = DType::Int64;
    for (std::size_t i = 0; i < 2; ++i) {
        nb::handle v = args[i];
        arrays[i] = array_ptr(v);
        if (arrays[i] != nullptr) {
            DType d = arrays[i]->dtype();
            if (!integer_dtype(d)) {
                bad_argument(name, params[i], v, Accepts::Integer);
            }
            promoted = any_array ? promote(promoted, d).value() : d;
            any_array = true;
        } else if (scalar_kind(v) != PyScalar::Int) {
            bad_argument(name, params[i], v, Accepts::Integer);
        }
    }
    if (!any_array && out.is_none()) {
        std::int64_t x = index_arg(a, name, "a");
        std::int64_t y = index_arg(b, name, "b");
        std::int64_t v = 0;
        f(&x, &y, &v, 1);
        return nb::int_(v);
    }
    // Arrays are borrowed; numbers enter as zero-dimensional arrays over stack elements.
    std::array<std::int64_t, 2> numbers{};
    std::array<NDArray, 2> borrowed;
    std::array<const NDArray*, 2> ops{};
    for (std::size_t i = 0; i < 2; ++i) {
        if (arrays[i] != nullptr) {
            ops[i] = arrays[i];
        } else {
            numbers[i] = index_arg(args[i], name, params[i]);
            borrowed[i] = NDArray::borrowed_scalar(&numbers[i], DType::Int64);
            ops[i] = &borrowed[i];
        }
    }
    const Shape& s0 = ops[0]->shape();
    const Shape& s1 = ops[1]->shape();
    Shape broadcast;
    if (s0 != s1) {
        broadcast = broadcast_shapes(s0, s1, name);
    }
    std::array<NDArray, 1> r = result_arrays<1>(out, promoted, s0 != s1 ? broadcast : s0, name);
    run(r[0].size(), [&] {
        sp::evaluate(f, *ops[0], *ops[1], r[0]);
        return WarningFlags{};
    });
    return as_result<1>(r, out);
}

/** True when `value` is a Python int or float equal to one of `values`. */
bool number_in(nb::handle value, std::initializer_list<double> values) {
    PyObject* o = value.ptr();
    if (!PyFloat_Check(o) && !PyLong_Check(o)) {
        return false;
    }
    double v = PyFloat_Check(o) ? PyFloat_AsDouble(o) : PyLong_AsDouble(o);
    PyErr_Clear();
    return std::find(values.begin(), values.end(), v) != values.end();
}

bool flag_arg(nb::handle value, const char* name, const char* parameter) {
    if (!PyBool_Check(value.ptr())) {
        throw TypeError(std::string(name) + ": '" + parameter + "' must be True or False, got " +
                        nb::type_name(value.type()).c_str() + "; pass a bool");
    }
    return value.ptr() == Py_True;
}

/** A named tuple of pystat.special.results. */
template <class... Args>
nb::object named(const char* cls, Args&&... args) {
    return nb::module_::import_("pystat.special.results").attr(cls)(std::forward<Args>(args)...);
}

// ---------------------------------------------------------------------------------------------
// Call entries.
//
// Every function is a CPython built-in with the fast-call convention in front of its nanobind
// function: a call with exactly the positional arguments, and keywords only among the
// keyword-only parameters, goes to the binding's C++ function directly, with the defaults of the
// parameters it leaves out, so nanobind's dispatch is skipped; every other call (other keywords,
// wrong counts) goes to the nanobind function, which parses it and raises the usual errors.

/** The value a fast entry passes for a parameter that a positional call leaves out. */
enum class Default { None, False, Zero, One };

nb::handle default_value(Default d) {
    // Created once; the objects live as long as the process.
    static PyObject* zero = PyLong_FromLong(0);
    static PyObject* one = PyFloat_FromDouble(1.0);
    switch (d) {
    case Default::False:
        return Py_False;
    case Default::Zero:
        return zero;
    case Default::One:
        return one;
    default:
        return Py_None;
    }
}

/** The nanobind function that the fast entry of Fn passes other calls to. */
template <auto Fn>
PyObject*& fallback() {
    static PyObject* function = nullptr;
    return function;
}

/** The interned names of the keyword-only parameters of Fn, in the order of its defaults. */
template <auto Fn, std::size_t K>
std::array<PyObject*, K>& keyword_names() {
    static std::array<PyObject*, K> names{};
    return names;
}

template <auto Fn, std::size_t P, std::size_t... I, std::size_t... J>
nb::object call_fast(PyObject* const* args, const std::array<PyObject*, sizeof...(J)>& options,
                     std::index_sequence<I...>, std::index_sequence<J...>) {
    return Fn(nb::handle(args[I])..., nb::handle(options[J])...);
}

template <auto Fn, std::size_t P, Default... D>
PyObject* fast_entry(PyObject*, PyObject* const* args, Py_ssize_t nargs,
                     PyObject* kwnames) noexcept {
    constexpr std::size_t K = sizeof...(D);
    if (nargs == static_cast<Py_ssize_t>(P)) [[likely]] {
        std::array<PyObject*, K> options{default_value(D).ptr()...};
        // Keywords given by their interned names (as in every call written in Python code) fill
        // their parameters; any other keyword, and None for a parameter whose default is not None
        // (which nanobind rejects), leaves the call to nanobind.
        constexpr std::array<bool, K> takes_none{(D == Default::None)...};
        bool known = true;
        if (kwnames != nullptr) {
            const auto& names = keyword_names<Fn, K>();
            Py_ssize_t count = PyTuple_GET_SIZE(kwnames);
            for (Py_ssize_t i = 0; i < count && known; ++i) {
                PyObject* name = PyTuple_GET_ITEM(kwnames, i);
                PyObject* value = args[P + static_cast<std::size_t>(i)];
                known = false;
                for (std::size_t j = 0; j < K; ++j) {
                    if (names[j] == name && (value != Py_None || takes_none[j])) {
                        options[j] = value;
                        known = true;
                    }
                }
            }
        }
        if (known) {
            try {
                return call_fast<Fn, P>(args, options, std::make_index_sequence<P>{},
                                        std::make_index_sequence<K>{})
                    .release()
                    .ptr();
            } catch (...) {
                set_python_error();
                return nullptr;
            }
        }
    }
    return PyObject_Vectorcall(fallback<Fn>(), args, static_cast<std::size_t>(nargs), kwnames);
}

/** The names of the parameters after the `*` of a signature such as "(s, *, q=1.0, out=None)". */
std::vector<std::string> keyword_parameters(std::string_view signature) {
    std::vector<std::string> names;
    std::size_t star = signature.find('*');
    if (star == std::string_view::npos) {
        return names;
    }
    std::size_t at = star + 1;
    while (at < signature.size()) {
        std::size_t start = signature.find_first_not_of(", ", at);
        if (start == std::string_view::npos || signature[start] == ')') {
            break;
        }
        std::size_t end = signature.find_first_of("=,)", start);
        names.emplace_back(signature.substr(start, end - start));
        at = signature.find_first_of(",)", end);
        if (at == std::string_view::npos || signature[at] == ')') {
            break;
        }
    }
    return names;
}

/**
 * Define `name` as the nanobind function Fn with the annotations `extra` (argument names,
 * defaults and the docstring), and put the fast entry of Fn in front of it: Fn takes P positional
 * parameters, then one parameter per default D. `signature` is the text signature, such as
 * "(x, *, out=None)".
 */
template <auto Fn, std::size_t P, Default... D, class... Extra>
void def(nb::module_& m, const char* name, const char* signature, const Extra&... extra) {
    std::vector<std::string> keywords = keyword_parameters(signature);
    if (keywords.size() != sizeof...(D)) {
        throw std::logic_error(std::string(name) + ": the signature does not list the defaults; "
                                                   "give one keyword-only parameter per default");
    }
    auto& names = keyword_names<Fn, sizeof...(D)>();
    for (std::size_t j = 0; j < keywords.size(); ++j) {
        // Interned once; the names live as long as the process.
        names[j] = PyUnicode_InternFromString(keywords[j].c_str());
    }
    m.def(name, Fn, extra...);
    nb::object original = m.attr(name);
    std::string doc = nb::cast<std::string>(original.attr("__doc__"));
    // nanobind's docstring starts with its own signature line; the text follows a blank line.
    std::size_t text = doc.find("\n\n");
    doc = std::string(name) + signature + "\n--\n\n" +
          (text == std::string::npos ? doc : doc.substr(text + 2));
    // The method table, the docstring and the original live as long as the process.
    static std::vector<std::unique_ptr<PyMethodDef>> defs;
    static std::vector<std::unique_ptr<std::string>> docs;
    docs.push_back(std::make_unique<std::string>(std::move(doc)));
    auto method = std::make_unique<PyMethodDef>();
    method->ml_name = name;
    method->ml_meth =
        reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(&fast_entry<Fn, P, D...>));
    method->ml_flags = METH_FASTCALL | METH_KEYWORDS;
    method->ml_doc = docs.back()->c_str();
    nb::object module_name = m.attr("__name__");
    nb::object f = nb::steal(PyCFunction_NewEx(method.get(), nullptr, module_name.ptr()));
    if (!f.is_valid()) {
        throw nb::python_error();
    }
    defs.push_back(std::move(method));
    fallback<Fn>() = original.release().ptr();
    m.attr(name) = f;
}

} // namespace

void bind_special(nb::module_& parent) {
    nb::module_ m = parent.def_submodule("special", "Special functions.");
    auto out = nb::arg("out").none() = nb::none();
    using enum Default;

    // The cost of each function is its measured time per element on the arguments of its
    // benchmark, in units of 0.2 ns (one addition), so that the driver goes parallel where the
    // threads pay off.

    // Real functions of one and two arguments without options.
#define PYST_UNARY(fn, p, cost, doc)                                                               \
    {                                                                                              \
        static constexpr auto f = +[](nb::handle x, nb::handle o) {                                \
            return real_call<1, 1>(#fn, {x}, {p}, o, cost,                                         \
                                   [](const double* const* a, double* const* y, std::int64_t n,    \
                                      DomainCount& c) { sp::fn(a[0], y[0], n, c); });              \
        };                                                                                         \
        def<f, 1, None>(m, #fn, "(" p ", *, out=None)", nb::arg(p), nb::kw_only(), out, doc);      \
    }
#define PYST_BINARY(fn, p, q, cost, doc)                                                           \
    {                                                                                              \
        static constexpr auto f = +[](nb::handle x, nb::handle y, nb::handle o) {                  \
            return real_call<2, 1>(#fn, {x, y}, {p, q}, o, cost,                                   \
                                   [](const double* const* a, double* const* r, std::int64_t n,    \
                                      DomainCount& c) { sp::fn(a[0], a[1], r[0], n, c); });        \
        };                                                                                         \
        def<f, 2, None>(m, #fn, "(" p ", " q ", *, out=None)", nb::arg(p), nb::arg(q),             \
                        nb::kw_only(), out, doc);                                                  \
    }
#define PYST_TERNARY(fn, p, q, s, cost, doc)                                                       \
    {                                                                                              \
        static constexpr auto f = +[](nb::handle x, nb::handle y, nb::handle z, nb::handle o) {    \
            return real_call<3, 1>(#fn, {x, y, z}, {p, q, s}, o, cost,                             \
                                   [](const double* const* a, double* const* r, std::int64_t n,    \
                                      DomainCount& c) { sp::fn(a[0], a[1], a[2], r[0], n, c); });  \
        };                                                                                         \
        def<f, 3, None>(m, #fn, "(" p ", " q ", " s ", *, out=None)", nb::arg(p), nb::arg(q),      \
                        nb::arg(s), nb::kw_only(), out, doc);                                      \
    }

    PYST_UNARY(logistic, "x", 30, "Return the logistic function 1 / (1 + exp(-x)).");
    PYST_UNARY(logit, "p", 45, "Return the log-odds log(p / (1 - p)); nan outside [0, 1].");
    PYST_UNARY(softplus, "x", 50, "Return log(1 + exp(x)) without overflow.");
    PYST_BINARY(log_add_exp, "x", "y", 40, "Return log(exp(x) + exp(y)).");
    PYST_BINARY(log_sub_exp, "x", "y", 40, "Return log(exp(x) - exp(y)); nan where x < y.");
    PYST_BINARY(x_log_y, "x", "y", 15, "Return x * log(y), with 0 where x is 0.");
    PYST_BINARY(x_log1p_y, "x", "y", 20, "Return x * log(1 + y), with 0 where x is 0.");
    static constexpr auto erf = +[](nb::handle x, nb::handle o) {
        if (is_complex_argument(x)) {
            return complex_call("erf", x, o, 150,
                                [](const Complex* z, Complex* w, std::int64_t n, DomainCount& c) {
                                    sp::erf(z, w, n, c);
                                });
        }
        return real_call<1, 1>("erf", {x}, {"x"}, o, 60,
                               [](const double* const* a, double* const* y, std::int64_t n,
                                  DomainCount& c) { sp::erf(a[0], y[0], n, c); });
    };
    def<erf, 1, None>(m, "erf", "(x, *, out=None)", nb::arg("x"), nb::kw_only(), out,
                      "Return the error function, of real or complex x.");
    PYST_UNARY(dawson, "x", 45,
               "Return Dawson's integral exp(-x**2) * integral of exp(t**2) from 0 to x.");
    PYST_UNARY(erf_inv, "y", 55, "Return the inverse of erf; nan outside [-1, 1].");
    PYST_UNARY(erfc_inv, "q", 90, "Return the inverse of erfc; nan outside [0, 2].");

    static constexpr auto gamma = +[](nb::handle x, nb::handle o) {
        if (is_complex_argument(x)) {
            return complex_call("gamma", x, o, 70,
                                [](const Complex* z, Complex* w, std::int64_t n, DomainCount& c) {
                                    sp::gamma(z, w, n, c);
                                });
        }
        return real_call<1, 1>("gamma", {x}, {"x"}, o, 80,
                               [](const double* const* a, double* const* y, std::int64_t n,
                                  DomainCount& c) { sp::gamma(a[0], y[0], n, c); });
    };
    def<gamma, 1, None>(
        m, "gamma", "(x, *, out=None)", nb::arg("x"), nb::kw_only(), out,
        "Return the gamma function of real or complex x; nan at the poles 0, -1, -2, ...");
    PYST_UNARY(reciprocal_gamma, "x", 100,
               "Return 1 / gamma(x), an entire function that is 0 at the poles of gamma.");
    static constexpr auto polygamma = +[](nb::handle k, nb::handle x, nb::handle o) {
        // Digamma has a float64 kernel some 13 times cheaper than the higher derivatives.
        bool digamma = number_in(k, {0.0});
        return real_call<2, 1>("polygamma", {k, x}, {"n", "x"}, o, digamma ? 65 : 860,
                               [](const double* const* a, double* const* r, std::int64_t n,
                                  DomainCount& c) { sp::polygamma(a[0], a[1], r[0], n, c); });
    };
    def<polygamma, 2, None>(m, "polygamma", "(n, x, *, out=None)", nb::arg("n"), nb::arg("x"),
                            nb::kw_only(), out,
                            "Return the n-th derivative of the digamma function (n = 0 is "
                            "digamma itself); n must be a non-negative integer.");
    PYST_BINARY(pochhammer, "x", "m", 100, "Return the rising factorial gamma(x + m) / gamma(x).");
    PYST_BINARY(beta, "a", "b", 130, "Return the beta function gamma(a) gamma(b) / gamma(a + b).");
    PYST_BINARY(log_beta, "a", "b", 150, "Return log |beta(a, b)|.");
    PYST_BINARY(binomial, "n", "k", 150,
                "Return the binomial coefficient for real n and k; exact for integer results "
                "below 2**53.");
    static constexpr auto log_gamma =
        +[](nb::handle x, nb::handle return_sign, nb::handle o) -> nb::object {
        bool with_sign = flag_arg(return_sign, "log_gamma", "return_sign");
        if (is_complex_argument(x)) {
            if (with_sign) {
                throw TypeError("log_gamma: return_sign=True needs real x, because "
                                "log_gamma of complex x is the continuous complex logarithm; "
                                "drop return_sign and read the phase from the imaginary part");
            }
            return complex_call("log_gamma", x, o, 250,
                                [](const Complex* z, Complex* w, std::int64_t n, DomainCount& c) {
                                    sp::log_gamma(z, w, n, c);
                                });
        }
        if (!with_sign) {
            return real_call<1, 1>("log_gamma", {x}, {"x"}, o, 60,
                                   [](const double* const* a, double* const* y, std::int64_t n,
                                      DomainCount& c) { sp::log_gamma(a[0], y[0], n, c); });
        }
        nb::object pair =
            real_call<1, 2>("log_gamma", {x}, {"x"}, o, 60,
                            [](const double* const* a, double* const* y, std::int64_t n,
                               DomainCount& c) { sp::log_gamma(a[0], y[0], y[1], n, c); });
        nb::tuple parts = nb::borrow<nb::tuple>(pair);
        return named("LogGamma", parts[0], parts[1]);
    };
    def<log_gamma, 1, False, None>(
        m, "log_gamma", "(x, *, return_sign=False, out=None)", nb::arg("x"), nb::kw_only(),
        nb::arg("return_sign") = false, out,
        "Return log |gamma(x)| for real x, the continuous principal branch of log gamma for "
        "complex x; `return_sign=True` gives LogGamma(sign, log_abs_gamma) with "
        "gamma(x) = sign * exp(log_abs_gamma).");
    static constexpr auto zeta = +[](nb::handle s, nb::handle q, nb::handle o) {
        // The Riemann function (a Python q = 1) is fitted; Hurwitz's sums are slower.
        bool riemann = PyFloat_Check(q.ptr()) && PyFloat_AsDouble(q.ptr()) == 1.0;
        return real_call<2, 1>("zeta", {s, q}, {"s", "q"}, o, riemann ? 50 : 500,
                               [](const double* const* a, double* const* y, std::int64_t n,
                                  DomainCount& c) { sp::zeta(a[0], a[1], y[0], n, c); });
    };
    def<zeta, 1, One, None>(m, "zeta", "(s, *, q=1.0, out=None)", nb::arg("s"), nb::kw_only(),
                            nb::arg("q") = 1.0, out,
                            "Return the Riemann zeta function (q = 1, s != 1) or the Hurwitz "
                            "zeta function (s > 1, q > 0).");

    // Functions with an `upper` flag.
#define PYST_UPPER(fn, arity, p, cost, signature, doc, ...)                                        \
    {                                                                                              \
        static constexpr auto f = +[](PYST_HANDLES_##arity, nb::handle upper, nb::handle o) {      \
            bool u = flag_arg(upper, #fn, "upper");                                                \
            return real_call<arity, 1>(                                                            \
                #fn, {PYST_NAMES_##arity}, p, o, cost,                                             \
                [u](const double* const* a, double* const* y, std::int64_t n, DomainCount& c) {    \
                    sp::fn(PYST_ARGS_##arity, y[0], n, u, c);                                      \
                });                                                                                \
        };                                                                                         \
        def<f, arity, False, None>(m, #fn, signature, __VA_ARGS__, nb::kw_only(),                  \
                                   nb::arg("upper") = false, out, doc);                            \
    }
#define PYST_HANDLES_2 nb::handle h0, nb::handle h1
#define PYST_HANDLES_3 nb::handle h0, nb::handle h1, nb::handle h2
#define PYST_NAMES_2 h0, h1
#define PYST_NAMES_3 h0, h1, h2
#define PYST_ARGS_2 a[0], a[1]
#define PYST_ARGS_3 a[0], a[1], a[2]
    PYST_UPPER(gamma_inc, 2, (std::array<const char*, 2>{"a", "x"}), 260,
               "(a, x, *, upper=False, out=None)",
               "Return the regularized lower incomplete gamma function P(a, x); `upper=True` "
               "gives Q(a, x) = 1 - P(a, x) without cancellation.",
               nb::arg("a"), nb::arg("x"));
    PYST_UPPER(gamma_inc_inv, 2, (std::array<const char*, 2>{"a", "p"}), 1000,
               "(a, p, *, upper=False, out=None)",
               "Return the x with gamma_inc(a, x) = p (with `upper=True`, the x with "
               "Q(a, x) = p).",
               nb::arg("a"), nb::arg("p"));
    PYST_UPPER(beta_inc, 3, (std::array<const char*, 3>{"a", "b", "x"}), 600,
               "(a, b, x, *, upper=False, out=None)",
               "Return the regularized incomplete beta function I_x(a, b); `upper=True` gives "
               "1 - I_x(a, b) without cancellation.",
               nb::arg("a"), nb::arg("b"), nb::arg("x"));
    PYST_UPPER(beta_inc_inv, 3, (std::array<const char*, 3>{"a", "b", "p"}), 2400,
               "(a, b, p, *, upper=False, out=None)",
               "Return the x with beta_inc(a, b, x) = p (with `upper=True`, the x with "
               "1 - I_x(a, b) = p).",
               nb::arg("a"), nb::arg("b"), nb::arg("p"));
#undef PYST_UPPER
#undef PYST_HANDLES_2
#undef PYST_HANDLES_3
#undef PYST_NAMES_2
#undef PYST_NAMES_3
#undef PYST_ARGS_2
#undef PYST_ARGS_3

    PYST_BINARY(owens_t, "h", "a", 220,
                "Return Owen's T function T(h, a) = 1/(2 pi) * integral_0^a exp(-h**2 (1 + x**2) "
                "/ 2) / (1 + x**2) dx.");

    // Modified Bessel functions with `scaled` and `log`.
#define PYST_BESSEL_IK(fn, doc)                                                                    \
    {                                                                                              \
        static constexpr auto f =                                                                  \
            +[](nb::handle nu, nb::handle x, nb::handle scaled, nb::handle log, nb::handle o) {    \
                bool s = flag_arg(scaled, #fn, "scaled");                                          \
                bool l = flag_arg(log, #fn, "log");                                                \
                return real_call<2, 1>(                                                            \
                    #fn, {nu, x}, {"nu", "x"}, o, 650,                                             \
                    [s, l](const double* const* a, double* const* y, std::int64_t n,               \
                           DomainCount& c) { sp::fn(a[0], a[1], y[0], n, s, l, c); });             \
            };                                                                                     \
        def<f, 2, False, False, None>(                                                             \
            m, #fn, "(nu, x, *, scaled=False, log=False, out=None)", nb::arg("nu"), nb::arg("x"),  \
            nb::kw_only(), nb::arg("scaled") = false, nb::arg("log") = false, out, doc);           \
    }
    PYST_BESSEL_IK(bessel_i,
                   "Return the modified Bessel function of the first kind I_nu(x) of real order; "
                   "`scaled=True` gives exp(-|x|) I_nu(x), `log=True` its logarithm.");
    PYST_BESSEL_IK(bessel_k,
                   "Return the modified Bessel function of the second kind K_nu(x) of real order, "
                   "x > 0; `scaled=True` gives exp(x) K_nu(x), `log=True` its logarithm.");
#undef PYST_BESSEL_IK
    static constexpr auto bessel_j = +[](nb::handle nu, nb::handle x, nb::handle o) {
        // Orders 0 and +-1 have a float64 kernel some 13 times cheaper than other orders.
        bool low_order = number_in(nu, {0.0, 1.0, -1.0});
        return real_call<2, 1>("bessel_j", {nu, x}, {"nu", "x"}, o, low_order ? 60 : 800,
                               [](const double* const* a, double* const* r, std::int64_t n,
                                  DomainCount& c) { sp::bessel_j(a[0], a[1], r[0], n, c); });
    };
    def<bessel_j, 2, None>(m, "bessel_j", "(nu, x, *, out=None)", nb::arg("nu"), nb::arg("x"),
                           nb::kw_only(), out,
                           "Return the Bessel function of the first kind J_nu(x) of real order.");
    PYST_BINARY(bessel_y, "nu", "x", 4700,
                "Return the Bessel function of the second kind Y_nu(x) of real order, x > 0.");

    // Airy functions with `derivative`.
#define PYST_AIRY(fn, doc)                                                                         \
    {                                                                                              \
        static constexpr auto f = +[](nb::handle x, nb::handle derivative, nb::handle o) {         \
            bool d = flag_arg(derivative, #fn, "derivative");                                      \
            return real_call<1, 1>(#fn, {x}, {"x"}, o, 5000,                                       \
                                   [d](const double* const* a, double* const* y, std::int64_t n,   \
                                       DomainCount& c) { sp::fn(a[0], y[0], n, d, c); });          \
        };                                                                                         \
        def<f, 1, False, None>(m, #fn, "(x, *, derivative=False, out=None)", nb::arg("x"),         \
                               nb::kw_only(), nb::arg("derivative") = false, out, doc);            \
    }
    PYST_AIRY(airy_ai, "Return the Airy function Ai(x); `derivative=True` gives Ai'(x).");
    PYST_AIRY(airy_bi, "Return the Airy function Bi(x); `derivative=True` gives Bi'(x).");
#undef PYST_AIRY

    PYST_TERNARY(hyp1f1, "a", "b", "x", 730,
                 "Return Kummer's confluent hypergeometric function 1F1(a; b; x).");
    static constexpr auto hyp2f1 =
        +[](nb::handle a, nb::handle b, nb::handle c, nb::handle x, nb::handle o) {
            return real_call<4, 1>(
                "hyp2f1", {a, b, c, x}, {"a", "b", "c", "x"}, o, 1400,
                [](const double* const* v, double* const* y, std::int64_t n, DomainCount& k) {
                    sp::hyp2f1(v[0], v[1], v[2], v[3], y[0], n, k);
                });
        };
    def<hyp2f1, 4, None>(m, "hyp2f1", "(a, b, c, x, *, out=None)", nb::arg("a"), nb::arg("b"),
                         nb::arg("c"), nb::arg("x"), nb::kw_only(), out,
                         "Return the Gauss hypergeometric function 2F1(a, b; c; x) for x < 1.");
    PYST_UNARY(ei, "x", 55, "Return the exponential integral Ei(x).");
    PYST_BINARY(en, "n", "x", 160,
                "Return the generalized exponential integral E_n(x) for integer n >= 0 and "
                "x >= 0.");
    PYST_UNARY(si, "x", 90, "Return the sine integral Si(x).");
    PYST_UNARY(ci, "x", 90, "Return the cosine integral Ci(x); nan for x < 0.");
    static constexpr auto fresnel = +[](nb::handle x, nb::handle o) {
        return real_call<1, 2>("fresnel", {x}, {"x"}, o, 100,
                               [](const double* const* a, double* const* y, std::int64_t n,
                                  DomainCount& c) { sp::fresnel(a[0], y[0], y[1], n, c); });
    };
    def<fresnel, 1, None>(m, "fresnel", "(x, *, out=None)", nb::arg("x"), nb::kw_only(), out,
                          "Return the Fresnel integrals (S(x), C(x)) of sin(pi t**2 / 2) and "
                          "cos(pi t**2 / 2); `out` is a pair of arrays.");
    static constexpr auto lambert_w = +[](nb::handle x, nb::handle branch, nb::handle o) {
        std::int64_t k = index_arg(branch, "lambert_w", "branch");
        if (k != 0 && k != -1) {
            throw ValueError("lambert_w: 'branch' must be 0 or -1, got " + std::to_string(k) +
                             "; W has the real branches 0 and -1 only");
        }
        int b = static_cast<int>(k);
        return real_call<1, 1>("lambert_w", {x}, {"x"}, o, 300,
                               [b](const double* const* a, double* const* y, std::int64_t n,
                                   DomainCount& c) { sp::lambert_w(a[0], y[0], n, b, c); });
    };
    def<lambert_w, 1, Zero, None>(m, "lambert_w", "(x, *, branch=0, out=None)", nb::arg("x"),
                                  nb::kw_only(), nb::arg("branch") = 0, out,
                                  "Return Lambert W on branch 0 (x >= -1/e) or -1 "
                                  "(-1/e <= x < 0).");
    PYST_TERNARY(carlson_rf, "x", "y", "z", 170,
                 "Return Carlson's symmetric elliptic integral of the first kind R_F(x, y, z).");
    PYST_TERNARY(carlson_rd, "x", "y", "z", 230,
                 "Return Carlson's symmetric elliptic integral of the second kind R_D(x, y, z).");
    PYST_TERNARY(carlson_rg, "x", "y", "z", 400,
                 "Return Carlson's completely symmetric elliptic integral R_G(x, y, z).");
    static constexpr auto carlson_rj =
        +[](nb::handle x, nb::handle y, nb::handle z, nb::handle p, nb::handle o) {
            return real_call<4, 1>(
                "carlson_rj", {x, y, z, p}, {"x", "y", "z", "p"}, o, 400,
                [](const double* const* a, double* const* r, std::int64_t n, DomainCount& c) {
                    sp::carlson_rj(a[0], a[1], a[2], a[3], r[0], n, c);
                });
        };
    def<carlson_rj, 4, None>(m, "carlson_rj", "(x, y, z, p, *, out=None)", nb::arg("x"),
                             nb::arg("y"), nb::arg("z"), nb::arg("p"), nb::kw_only(), out,
                             "Return Carlson's symmetric elliptic integral of the third kind "
                             "R_J(x, y, z, p); the Cauchy principal value for p < 0.");

    // Complete elliptic integrals, incomplete when the option `phi` is given.
#define PYST_ELLIPTIC(fn, doc)                                                                     \
    {                                                                                              \
        static constexpr auto f = +[](nb::handle mm, nb::handle phi, nb::handle o) {               \
            if (phi.is_none()) {                                                                   \
                return real_call<1, 1>(#fn, {mm}, {"m"}, o, 35,                                    \
                                       [](const double* const* a, double* const* y,                \
                                          std::int64_t n,                                          \
                                          DomainCount& c) { sp::fn(a[0], y[0], n, c); });          \
            }                                                                                      \
            return real_call<2, 1>(#fn, {mm, phi}, {"m", "phi"}, o, 200,                           \
                                   [](const double* const* a, double* const* y, std::int64_t n,    \
                                      DomainCount& c) { sp::fn(a[0], a[1], y[0], n, c); });        \
        };                                                                                         \
        def<f, 1, None, None>(m, #fn, "(m, *, phi=None, out=None)", nb::arg("m"), nb::kw_only(),   \
                              nb::arg("phi").none() = nb::none(), out, doc);                       \
    }
    PYST_ELLIPTIC(elliptic_k,
                  "Return the complete elliptic integral of the first kind K(m), or the "
                  "incomplete F(phi | m) when `phi` is given; m = k**2.");
    PYST_ELLIPTIC(elliptic_e,
                  "Return the complete elliptic integral of the second kind E(m), or the "
                  "incomplete E(phi | m) when `phi` is given.");
#undef PYST_ELLIPTIC
    static constexpr auto elliptic_pi = +[](nb::handle n, nb::handle mm, nb::handle phi,
                                            nb::handle o) {
        if (phi.is_none()) {
            return real_call<2, 1>("elliptic_pi", {n, mm}, {"n", "m"}, o, 2000,
                                   [](const double* const* a, double* const* y, std::int64_t k,
                                      DomainCount& c) { sp::elliptic_pi(a[0], a[1], y[0], k, c); });
        }
        return real_call<3, 1>(
            "elliptic_pi", {n, mm, phi}, {"n", "m", "phi"}, o, 2000,
            [](const double* const* a, double* const* y, std::int64_t k, DomainCount& c) {
                sp::elliptic_pi(a[0], a[1], a[2], y[0], k, c);
            });
    };
    def<elliptic_pi, 2, None, None>(
        m, "elliptic_pi", "(n, m, *, phi=None, out=None)", nb::arg("n"), nb::arg("m"),
        nb::kw_only(), nb::arg("phi").none() = nb::none(), out,
        "Return the complete elliptic integral of the third kind Pi(n | m), or the incomplete "
        "Pi(n; phi | m) when `phi` is given; the Cauchy principal value for n > 1.");
    static constexpr auto jacobi_elliptic = +[](nb::handle u, nb::handle mm, nb::handle o) {
        return real_call<2, 3>(
            "jacobi_elliptic", {u, mm}, {"u", "m"}, o, 270,
            [](const double* const* a, double* const* y, std::int64_t n, DomainCount& c) {
                sp::jacobi_elliptic(a[0], a[1], y[0], y[1], y[2], n, c);
            });
    };
    def<jacobi_elliptic, 2, None>(m, "jacobi_elliptic", "(u, m, *, out=None)", nb::arg("u"),
                                  nb::arg("m"), nb::kw_only(), out,
                                  "Return Jacobi's elliptic functions (sn, cn, dn) of u with "
                                  "parameter m; `out` is a triple of arrays.");
    static constexpr auto erfc = +[](nb::handle x, nb::handle scaled, nb::handle o) {
        bool s = flag_arg(scaled, "erfc", "scaled");
        if (is_complex_argument(x)) {
            return complex_call("erfc", x, o, 150,
                                [s](const Complex* z, Complex* w, std::int64_t n, DomainCount& c) {
                                    sp::erfc(z, w, n, s, c);
                                });
        }
        return real_call<1, 1>("erfc", {x}, {"x"}, o, 70,
                               [s](const double* const* a, double* const* y, std::int64_t n,
                                   DomainCount& c) { sp::erfc(a[0], y[0], n, s, c); });
    };
    def<erfc, 1, False, None>(m, "erfc", "(x, *, scaled=False, out=None)", nb::arg("x"),
                              nb::kw_only(), nb::arg("scaled") = false, out,
                              "Return the complementary error function 1 - erf(x); "
                              "`scaled=True` gives exp(x**2) * erfc(x).");
    static constexpr auto gcd = +[](nb::handle a, nb::handle b, nb::handle o) {
        return integer_call("gcd", a, b, o,
                            [](const std::int64_t* x, const std::int64_t* y, std::int64_t* r,
                               std::int64_t n) { sp::gcd(x, y, r, n); });
    };
    def<gcd, 2, None>(m, "gcd", "(a, b, *, out=None)", nb::arg("a"), nb::arg("b"), nb::kw_only(),
                      out, "Return the greatest common divisor of integers (non-negative).");
    static constexpr auto lcm = +[](nb::handle a, nb::handle b, nb::handle o) {
        return integer_call("lcm", a, b, o,
                            [](const std::int64_t* x, const std::int64_t* y, std::int64_t* r,
                               std::int64_t n) { sp::lcm(x, y, r, n); });
    };
    def<lcm, 2, None>(
        m, "lcm", "(a, b, *, out=None)", nb::arg("a"), nb::arg("b"), nb::kw_only(), out,
        "Return the least common multiple of integers (non-negative, 0 when either is 0).");
#undef PYST_UNARY
#undef PYST_BINARY
#undef PYST_TERNARY
}

} // namespace pyst::bind
