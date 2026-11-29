// SPDX-License-Identifier: MIT
/**
 * @file
 * Operators of `ndarray` and the element-wise functions of the top level.
 */

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "array/cast.hpp"
#include "array/elementwise.hpp"
#include "array/loops.hpp"
#include "array/matmul.hpp"
#include "base/error.hpp"
#include "bind/bindings.hpp"
#include "bind/convert.hpp"

namespace pyst::bind {

namespace {

/** Rank of the kinds for weak promotion: bool < integer < real < complex. */
int kind_rank(DType d) {
    switch (info(d).kind) {
    case 'b':
        return 0;
    case 'u':
    case 'i':
        return 1;
    case 'f':
        return 2;
    case 'c':
        return 3;
    default:
        return 4;
    }
}

int kind_rank(PyScalar k) {
    switch (k) {
    case PyScalar::Bool:
        return 0;
    case PyScalar::Int:
        return 1;
    case PyScalar::Float:
        return 2;
    case PyScalar::Complex:
        return 3;
    case PyScalar::Str:
        return 4;
    case PyScalar::None:
        break;
    }
    return 5;
}

/**
 * The dtype a Python scalar takes next to an array of dtype `array_dtype` (weak promotion): the
 * array's dtype when the scalar's kind is not higher, otherwise the narrowest dtype of the
 * scalar's kind that keeps the array's precision.
 */
DType weak_dtype(PyScalar kind, DType array_dtype) {
    if (kind_rank(kind) <= kind_rank(array_dtype)) {
        return array_dtype;
    }
    if (kind == PyScalar::Complex && array_dtype == DType::Float32) {
        return DType::Complex64;
    }
    return natural_dtype(kind);
}

/**
 * Storage for an operand that is a Python scalar: a borrowed zero-dimensional array over a
 * converted element (numbers), or a one-element array (strings, which need a heap).
 */
struct ScalarOperand {
    ScalarElement element;
    NDArray array;
};

/**
 * An operand: the array itself, or a Python scalar as a zero-dimensional array of its weak dtype
 * next to `partner`, held in `scalar`; null for anything else.
 */
const NDArray* operand(nb::handle value, DType partner, ScalarOperand& scalar, WarningFlags& flags,
                       const char* name) {
    if (const NDArray* a = array_ptr(value)) {
        return a;
    }
    PyScalar kind = scalar_kind(value);
    if (kind == PyScalar::None) {
        return nullptr;
    }
    DType d = weak_dtype(kind, partner);
    if (kind == PyScalar::Str || d == DType::String) {
        NDArray one = scalar_array(value, d, flags, name);
        scalar.array = one.with_geometry(one.offset(), {}, {});
    } else {
        scalar_element(value, d, flags, name, scalar.element);
        scalar.array = NDArray::borrowed_scalar(scalar.element.bytes, d);
    }
    return &scalar.array;
}

nb::object to_result(NDArray&& r) {
    return result_object(std::move(r));
}

const NDArray* out_arg(nb::handle out, const char* name) {
    if (out.is_none()) {
        return nullptr;
    }
    const NDArray* o = array_ptr(out);
    if (o == nullptr) {
        throw TypeError(std::string(name) + ": out must be a pystat.ndarray, got " +
                        nb::type_name(out.type()).c_str() +
                        "; pass an array of the result's shape and dtype, or None");
    }
    return o;
}

/** Emit CastWarning for `flags` when some value changed (the common case costs one test). */
void warn_cast(const char* name, const WarningFlags& flags) {
    if (flags.any()) {
        emit_cast_warning(name, flags);
    }
}

/** The element `r` of dtype `d` as a Python scalar. */
nb::object element_object(const ScalarElement& r) {
    return element_to_python(r.bytes, r.dtype);
}

/** An operator: NotImplemented for operands it does not take, so Python can raise TypeError. */
nb::object binary_operator(Binary op, const NDArray& a, nb::handle other, bool reflected,
                           const char* name) {
    ScalarOperand scalar;
    WarningFlags flags;
    const NDArray* b = operand(other, a.dtype(), scalar, flags, name);
    if (b == nullptr) {
        return nb::borrow(Py_NotImplemented);
    }
    flags.total = 1;
    warn_cast(name, flags);
    return to_result(reflected ? binary(op, *b, a, nullptr, name)
                               : binary(op, a, *b, nullptr, name));
}

/** An augmented assignment: compute, then store into self by the casting rules. */
nb::object inplace_operator(Binary op, nb::handle self, const NDArray& a, nb::handle other,
                            const char* name) {
    if (!a.writeable()) {
        throw ValueError(std::string(name) +
                         ": the array is read-only; use the operator without assignment "
                         "(x = x + y), which returns a new array");
    }
    ScalarOperand scalar;
    WarningFlags flags;
    const NDArray* b = operand(other, a.dtype(), scalar, flags, name);
    if (b == nullptr) {
        return nb::borrow(Py_NotImplemented);
    }
    // The operand's own conversion and the write into a are warned about separately, so each
    // message counts the values of its own step; at most one warning per call.
    WarningFlags written;
    maybe_without_gil(a.size(), [&] { binary_assign(op, a, *b, name, written); });
    warn_cast(name, flags.count(Warning::Cast) > 0 ? flags : written);
    return nb::borrow(self);
}

[[noreturn]] void not_a_number(nb::handle x, const char* name) {
    throw TypeError(std::string(name) + ": expected a pystat.ndarray or a Python number, got " +
                    nb::type_name(x.type()).c_str() + array_hint(x, "x"));
}

/** A unary function: arrays give arrays, Python scalars give Python scalars. */
nb::object unary_function(Unary op, nb::handle x, nb::handle out, const char* name) {
    if (const NDArray* xa = array_ptr(x)) {
        const NDArray* o = out_arg(out, name);
        NDArray r = maybe_without_gil(xa->size(), [&] { return unary(op, *xa, o, name); });
        // A call with out returns out itself.
        return o != nullptr ? nb::borrow(out) : to_python(std::move(r));
    }
    PyScalar kind = scalar_kind(x);
    if (kind == PyScalar::None) {
        if (is_sparse(x)) {
            if (!out.is_none()) {
                throw TypeError(std::string(name) +
                                ": out is not supported for a sparse matrix; convert with "
                                "pyst.sparse.to_dense(x) to write into an array");
            }
            return sparse_unary(op, x, name);
        }
        not_a_number(x, name);
    }
    if (!out.is_none()) {
        throw ValueError(std::string(name) +
                         ": out cannot be used with a scalar argument; leave out out, or pass "
                         "the argument as a pystat.ndarray");
    }
    WarningFlags flags;
    if (kind == PyScalar::Str) {
        NDArray one = scalar_array(x, natural_dtype(kind), flags, name);
        return to_result(unary(op, one.with_geometry(one.offset(), {}, {}), nullptr, name));
    }
    // A Python number is computed directly, as one element of a zero-dimensional array would be.
    ScalarElement e, r;
    scalar_element(x, natural_dtype(kind), flags, name, e);
    r.dtype = unary_element(op, e.dtype, e.bytes, r.bytes, name);
    return element_object(r);
}

nb::object binary_function(Binary op, nb::handle a, nb::handle b, nb::handle out, const char* name,
                           NanPolicy nan = NanPolicy::Propagate) {
    const NDArray* a_array = array_ptr(a);
    const NDArray* b_array = array_ptr(b);
    PyScalar ka = a_array ? PyScalar::None : scalar_kind(a);
    PyScalar kb = b_array ? PyScalar::None : scalar_kind(b);
    if ((!a_array && ka == PyScalar::None) || (!b_array && kb == PyScalar::None)) {
        if (is_sparse(a) || is_sparse(b)) {
            if (!out.is_none()) {
                throw TypeError(std::string(name) +
                                ": out is not supported for a sparse matrix; convert with "
                                "pyst.sparse.to_dense(x) to write into an array");
            }
            return sparse_binary(op, a, b, name, nan);
        }
    }
    WarningFlags flags;
    if (!a_array && !b_array && out.is_none() && ka != PyScalar::None && ka != PyScalar::Str &&
        kb != PyScalar::None && kb != PyScalar::Str) {
        // Two Python numbers are computed directly, as zero-dimensional arrays would be.
        ScalarElement x, y, r;
        scalar_element(a, natural_dtype(ka), flags, name, x);
        scalar_element(b, weak_dtype(kb, x.dtype), flags, name, y);
        flags.total = 1;
        warn_cast(name, flags);
        r.dtype = binary_element(op, x.dtype, x.bytes, y.dtype, y.bytes, r.bytes, name, nan);
        return element_object(r);
    }
    ScalarOperand sa, sb;
    const NDArray* x = nullptr;
    const NDArray* y = nullptr;
    if (a_array || !b_array) {
        DType partner = a_array ? a_array->dtype() : DType::Bool;
        if (!a_array) {
            if (ka == PyScalar::None) {
                not_a_number(a, name);
            }
            partner = natural_dtype(ka);
            NDArray one = scalar_array(a, partner, flags, name);
            sa.array = one.with_geometry(one.offset(), {}, {});
            x = &sa.array;
        } else {
            x = a_array;
        }
        y = operand(b, partner, sb, flags, name);
        if (y == nullptr) {
            not_a_number(b, name);
        }
    } else {
        y = b_array;
        x = operand(a, y->dtype(), sa, flags, name);
        if (x == nullptr) {
            not_a_number(a, name);
        }
    }
    flags.total = 1;
    warn_cast(name, flags);
    const NDArray* o = out_arg(out, name);
    NDArray r = maybe_without_gil(std::max(x->size(), y->size()),
                                  [&] { return binary(op, *x, *y, o, name, nan); });
    return o != nullptr ? nb::borrow(out) : to_result(std::move(r));
}

NanPolicy nan_arg(const std::string& value, const char* name) {
    if (value == "propagate") {
        return NanPolicy::Propagate;
    }
    if (value == "omit") {
        return NanPolicy::Omit;
    }
    if (value == "raise") {
        return NanPolicy::Raise;
    }
    throw ValueError(std::string(name) +
                     ": nan must be \"propagate\", \"omit\" or \"raise\", got \"" + value +
                     "\"; pass one of these, for example nan=\"omit\"");
}

struct UnaryEntry {
    const char* name;
    Unary op;
    const char* doc;
};

constexpr UnaryEntry kUnaryFunctions[] = {
    {"exp", Unary::Exp, "Exponential, element-wise."},
    {"expm1", Unary::Expm1, "exp(x) - 1, accurate for small x, element-wise."},
    {"log", Unary::Log, "Natural logarithm, element-wise; nan for negative real input."},
    {"log1p", Unary::Log1p, "log(1 + x), accurate for small x, element-wise."},
    {"log2", Unary::Log2, "Base-2 logarithm, element-wise."},
    {"log10", Unary::Log10, "Base-10 logarithm, element-wise."},
    {"sqrt", Unary::Sqrt, "Square root, element-wise; nan for negative real input."},
    {"cbrt", Unary::Cbrt, "Real cube root, element-wise."},
    {"sin", Unary::Sin, "Sine, element-wise."},
    {"cos", Unary::Cos, "Cosine, element-wise."},
    {"tan", Unary::Tan, "Tangent, element-wise."},
    {"asin", Unary::Asin, "Inverse sine, element-wise."},
    {"acos", Unary::Acos, "Inverse cosine, element-wise."},
    {"atan", Unary::Atan, "Inverse tangent, element-wise."},
    {"sinh", Unary::Sinh, "Hyperbolic sine, element-wise."},
    {"cosh", Unary::Cosh, "Hyperbolic cosine, element-wise."},
    {"tanh", Unary::Tanh, "Hyperbolic tangent, element-wise."},
    {"asinh", Unary::Asinh, "Inverse hyperbolic sine, element-wise."},
    {"acosh", Unary::Acosh, "Inverse hyperbolic cosine, element-wise."},
    {"atanh", Unary::Atanh, "Inverse hyperbolic tangent, element-wise."},
    {"floor", Unary::Floor, "Round toward negative infinity, element-wise."},
    {"ceil", Unary::Ceil, "Round toward positive infinity, element-wise."},
    {"trunc", Unary::Trunc, "Round toward zero, element-wise."},
    {"rint", Unary::Rint, "Round to the nearest integer, ties to even, element-wise."},
    {"sign", Unary::Sign, "-1, 0 or 1 by sign (x / |x| for complex input), element-wise."},
    {"isnan", Unary::IsNan, "True where the value is nan."},
    {"isinf", Unary::IsInf, "True where the value is infinite."},
    {"isfinite", Unary::IsFinite, "True where the value is neither infinite nor nan."},
    {"real", Unary::Real, "Real part; the input itself for real dtypes."},
    {"imag", Unary::Imag, "Imaginary part; zeros for real dtypes."},
    {"conj", Unary::Conj, "Complex conjugate; the input itself for real dtypes."},
    {"angle", Unary::Angle, "Argument of complex numbers in radians, element-wise."},
    {"bit_count", Unary::BitCount, "Number of one bits of integers, element-wise."},
};

struct BinaryEntry {
    const char* name;
    Binary op;
    const char* doc;
};

constexpr BinaryEntry kBinaryFunctions[] = {
    {"atan2", Binary::Atan2, "Angle of the point (x, y) in radians, element-wise: atan2(y, x)."},
    {"hypot", Binary::Hypot, "sqrt(a**2 + b**2) without overflow or underflow, element-wise."},
    {"copysign", Binary::CopySign, "The magnitude of a with the sign of b, element-wise."},
    {"nextafter", Binary::NextAfter, "The next representable value after a toward b."},
};

// ---------------------------------------------------------------------------------------------
// Operators as type slots: CPython calls them directly, without looking up a special method.

const char* operator_name(Binary op) {
    switch (op) {
    case Binary::Add:
        return "__add__";
    case Binary::Subtract:
        return "__sub__";
    case Binary::Multiply:
        return "__mul__";
    case Binary::TrueDivide:
        return "__truediv__";
    case Binary::FloorDivide:
        return "__floordiv__";
    case Binary::Remainder:
        return "__mod__";
    case Binary::Power:
        return "__pow__";
    case Binary::BitAnd:
        return "__and__";
    case Binary::BitOr:
        return "__or__";
    case Binary::BitXor:
        return "__xor__";
    case Binary::LeftShift:
        return "__lshift__";
    case Binary::RightShift:
        return "__rshift__";
    default:
        return "";
    }
}

/** `a op b` for the slot of a binary operator: the array may be either operand. */
template <Binary Op>
PyObject* binary_slot(PyObject* a, PyObject* b) noexcept {
    try {
        if (const NDArray* x = array_ptr(a)) {
            return binary_operator(Op, *x, b, false, operator_name(Op)).release().ptr();
        }
        if (const NDArray* y = array_ptr(b)) {
            return binary_operator(Op, *y, a, true, operator_name(Op)).release().ptr();
        }
        Py_RETURN_NOTIMPLEMENTED;
    } catch (...) {
        set_python_error();
        return nullptr;
    }
}

/** `a ** b`; the three-argument form of pow is not defined for arrays. */
PyObject* power_slot(PyObject* a, PyObject* b, PyObject* modulus) noexcept {
    if (modulus != Py_None) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    return binary_slot<Binary::Power>(a, b);
}

template <Binary Op>
PyObject* inplace_slot(PyObject* self, PyObject* other) noexcept {
    try {
        const NDArray* a = array_ptr(self);
        if (a == nullptr) {
            Py_RETURN_NOTIMPLEMENTED;
        }
        return inplace_operator(Op, self, *a, other, operator_name(Op)).release().ptr();
    } catch (...) {
        set_python_error();
        return nullptr;
    }
}

PyObject* inplace_power_slot(PyObject* self, PyObject* other, PyObject* modulus) noexcept {
    if (modulus != Py_None) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    return inplace_slot<Binary::Power>(self, other);
}

PyObject* richcompare_slot(PyObject* self, PyObject* other, int op) noexcept {
    static constexpr std::pair<Binary, const char*> kComparisons[] = {
        {Binary::Less, "__lt__"},    {Binary::LessEqual, "__le__"},
        {Binary::Equal, "__eq__"},   {Binary::NotEqual, "__ne__"},
        {Binary::Greater, "__gt__"}, {Binary::GreaterEqual, "__ge__"},
    };
    try {
        const NDArray* a = array_ptr(self);
        if (a == nullptr || op < Py_LT || op > Py_GE) {
            Py_RETURN_NOTIMPLEMENTED;
        }
        const auto& [o, name] = kComparisons[op];
        return binary_operator(o, *a, other, false, name).release().ptr();
    } catch (...) {
        set_python_error();
        return nullptr;
    }
}

/** A slot of one array argument that returns `f(array)`. */
template <class F>
PyObject* array_slot(PyObject* self, F f) noexcept {
    try {
        const NDArray* a = array_ptr(self);
        if (a == nullptr) {
            Py_RETURN_NOTIMPLEMENTED;
        }
        return to_python(f(*a)).release().ptr();
    } catch (...) {
        set_python_error();
        return nullptr;
    }
}

PyObject* negative_slot(PyObject* self) noexcept {
    return array_slot(
        self, [](const NDArray& a) { return unary(Unary::Negative, a, nullptr, "__neg__"); });
}

PyObject* positive_slot(PyObject* self) noexcept {
    return array_slot(self, [](const NDArray& a) { return a.copy(); });
}

PyObject* absolute_slot(PyObject* self) noexcept {
    return array_slot(self,
                      [](const NDArray& a) { return unary(Unary::Absolute, a, nullptr, "abs"); });
}

PyObject* invert_slot(PyObject* self) noexcept {
    return array_slot(
        self, [](const NDArray& a) { return unary(Unary::Invert, a, nullptr, "__invert__"); });
}

PyObject* matmul_slot(PyObject* a, PyObject* b) noexcept {
    try {
        const NDArray* x = array_ptr(a);
        const NDArray* y = array_ptr(b);
        if (x == nullptr || y == nullptr) {
            Py_RETURN_NOTIMPLEMENTED;
        }
        return to_result(matmul(*x, *y)).release().ptr();
    } catch (...) {
        set_python_error();
        return nullptr;
    }
}

template <Binary Op>
void add_operator(std::vector<PyType_Slot>& slots, int forward, int inplace) {
    slots.push_back({forward, reinterpret_cast<void*>(&binary_slot<Op>)});
    slots.push_back({inplace, reinterpret_cast<void*>(&inplace_slot<Op>)});
}

// ---------------------------------------------------------------------------------------------
// Call entries of the element-wise functions.
//
// The element-wise functions are CPython built-in functions with the fast-call convention instead
// of nanobind functions: the interpreter calls them directly, and a call with one Python float
// (or two) computes it with the float64 loop and returns without parsing anything. Keyword
// arguments are read only when the call has some, so their checks and the messages for unknown
// or misspelled keywords cost nothing on calls without keywords.

/** The float64 loop of a unary function whose float64 input gives float64, or null. */
std::array<const UnaryLoop*, std::size(kUnaryFunctions)> g_unary_float{};

/** The complex128 loop of a unary function whose complex128 input gives complex128, or null. */
std::array<const UnaryLoop*, std::size(kUnaryFunctions)> g_unary_complex{};

/** The float64 loop of a binary function whose float64 inputs give float64, or null. */
std::array<const BinaryLoop*, std::size(kBinaryFunctions)> g_binary_float{};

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

/**
 * Read the arguments of a call of `name(<positional names>, *, out=None)` into `values` (one per
 * name in `names`, the last being out); throws the project's TypeError for a call that does not
 * match.
 */
void read_arguments(const char* name, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames,
                    const std::vector<std::string_view>& names, std::size_t positional,
                    std::vector<PyObject*>& values) {
    values.assign(names.size(), nullptr);
    if (nargs > static_cast<Py_ssize_t>(positional)) {
        throw TypeError(std::string(name) + ": takes " + std::to_string(positional) +
                        " positional argument" + (positional == 1 ? "" : "s") + ", got " +
                        std::to_string(nargs) + "; out is keyword-only, for example out=None");
    }
    for (Py_ssize_t i = 0; i < nargs; ++i) {
        values[static_cast<std::size_t>(i)] = args[i];
    }
    const Py_ssize_t n_kw = kwnames != nullptr ? PyTuple_GET_SIZE(kwnames) : 0;
    for (Py_ssize_t k = 0; k < n_kw; ++k) {
        const char* key = PyUnicode_AsUTF8(PyTuple_GET_ITEM(kwnames, k));
        if (key == nullptr) {
            throw nb::python_error();
        }
        auto found = std::find(names.begin(), names.end(), std::string_view(key));
        if (found == names.end()) {
            std::string_view best;
            std::size_t best_distance = std::min<std::size_t>(3, std::strlen(key));
            for (std::string_view candidate : names) {
                std::size_t d = edit_distance(key, candidate);
                if (d < best_distance) {
                    best = candidate;
                    best_distance = d;
                }
            }
            if (!best.empty()) {
                throw TypeError(std::string(name) + ": unknown keyword argument '" + key +
                                "'; did you mean '" + std::string(best) + "'?");
            }
            std::string listed;
            for (std::size_t i = 0; i < names.size(); ++i) {
                listed += std::string(i == 0                  ? ""
                                      : i + 1 == names.size() ? " and "
                                                              : ", ") +
                          "'" + std::string(names[i]) + "'";
            }
            throw TypeError(std::string(name) + ": unknown keyword argument '" + key +
                            "'; the keyword arguments are " + listed);
        }
        auto at = static_cast<std::size_t>(found - names.begin());
        if (values[at] != nullptr) {
            throw TypeError(std::string(name) + ": got two values for '" + std::string(names[at]) +
                            "'; pass it either by position or by keyword");
        }
        values[at] = args[nargs + k];
    }
    for (std::size_t i = 0; i < positional; ++i) {
        if (values[i] == nullptr) {
            throw TypeError(std::string(name) + ": missing argument '" + std::string(names[i]) +
                            "'; pass a value for '" + std::string(names[i]) + "'");
        }
    }
}

/** The general call of unary function I: arrays, other numbers, out, keywords. */
template <std::size_t I>
PyObject* unary_general(PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) noexcept {
    const UnaryEntry& e = kUnaryFunctions[I];
    try {
        if (kwnames == nullptr && nargs == 1) {
            return unary_function(e.op, args[0], nb::none(), e.name).release().ptr();
        }
        static const std::vector<std::string_view> names{"x", "out"};
        std::vector<PyObject*> values;
        read_arguments(e.name, args, nargs, kwnames, names, 1, values);
        nb::handle out = values[1] != nullptr ? nb::handle(values[1]) : nb::none();
        return unary_function(e.op, values[0], out, e.name).release().ptr();
    } catch (...) {
        set_python_error();
        return nullptr;
    }
}

template <std::size_t I>
PyObject* unary_entry(PyObject*, PyObject* const* args, Py_ssize_t nargs,
                      PyObject* kwnames) noexcept {
    if (kwnames == nullptr && nargs == 1 && PyFloat_CheckExact(args[0])) [[likely]] {
        // A Python float: the float64 loop on one element, as unary_element would run it.
        if (const UnaryLoop* loop = g_unary_float[I]) {
            const double x = PyFloat_AS_DOUBLE(args[0]);
            double r;
            loop->strided(reinterpret_cast<const char*>(&x), 0, reinterpret_cast<char*>(&r), 0, 1);
            return PyFloat_FromDouble(r);
        }
    } else if (kwnames == nullptr && nargs == 1 && PyComplex_CheckExact(args[0])) {
        // A Python complex: the complex128 loop on one element.
        if (const UnaryLoop* loop = g_unary_complex[I]) {
            const Py_complex v = reinterpret_cast<PyComplexObject*>(args[0])->cval;
            const double x[2] = {v.real, v.imag};
            double r[2];
            loop->strided(reinterpret_cast<const char*>(x), 0, reinterpret_cast<char*>(r), 0, 1);
            return PyComplex_FromDoubles(r[0], r[1]);
        }
    }
    return unary_general<I>(args, nargs, kwnames);
}

template <std::size_t I>
PyObject* binary_general(PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) noexcept {
    const BinaryEntry& e = kBinaryFunctions[I];
    try {
        if (kwnames == nullptr && nargs == 2) {
            return binary_function(e.op, args[0], args[1], nb::none(), e.name).release().ptr();
        }
        static const std::vector<std::string_view> names{"a", "b", "out"};
        std::vector<PyObject*> values;
        read_arguments(e.name, args, nargs, kwnames, names, 2, values);
        nb::handle out = values[2] != nullptr ? nb::handle(values[2]) : nb::none();
        return binary_function(e.op, values[0], values[1], out, e.name).release().ptr();
    } catch (...) {
        set_python_error();
        return nullptr;
    }
}

template <std::size_t I>
PyObject* binary_entry(PyObject*, PyObject* const* args, Py_ssize_t nargs,
                       PyObject* kwnames) noexcept {
    if (kwnames == nullptr && nargs == 2 && PyFloat_CheckExact(args[0]) &&
        PyFloat_CheckExact(args[1])) [[likely]] {
        if (const BinaryLoop* loop = g_binary_float[I]) {
            const double a = PyFloat_AS_DOUBLE(args[0]), b = PyFloat_AS_DOUBLE(args[1]);
            double r;
            loop->strided(reinterpret_cast<const char*>(&a), 0, reinterpret_cast<const char*>(&b),
                          0, reinterpret_cast<char*>(&r), 0, 1);
            return PyFloat_FromDouble(r);
        }
    }
    return binary_general<I>(args, nargs, kwnames);
}

/** The binary functions with a nan policy (maximum, minimum). */
struct NanEntry {
    const char* name;
    Binary op;
    const char* doc;
};

constexpr NanEntry kNanFunctions[] = {
    {"maximum", Binary::Maximum,
     "The larger of a and b, element-wise; nan=\"omit\" returns the other operand where one is "
     "nan."},
    {"minimum", Binary::Minimum,
     "The smaller of a and b, element-wise; nan=\"omit\" returns the other operand where one is "
     "nan."},
};

template <std::size_t I>
PyObject* nan_entry(PyObject*, PyObject* const* args, Py_ssize_t nargs,
                    PyObject* kwnames) noexcept {
    const NanEntry& e = kNanFunctions[I];
    try {
        if (kwnames == nullptr && nargs == 2) [[likely]] {
            return binary_function(e.op, args[0], args[1], nb::none(), e.name).release().ptr();
        }
        static const std::vector<std::string_view> names{"a", "b", "nan", "out"};
        std::vector<PyObject*> values;
        read_arguments(e.name, args, nargs, kwnames, names, 2, values);
        NanPolicy nan = NanPolicy::Propagate;
        if (values[2] != nullptr) {
            if (!PyUnicode_Check(values[2])) {
                throw TypeError(std::string(e.name) + ": nan must be a str, got " +
                                nb::type_name(nb::handle(values[2]).type()).c_str() +
                                "; pass \"propagate\", \"omit\" or \"raise\"");
            }
            nan = nan_arg(nb::cast<std::string>(nb::handle(values[2])), e.name);
        }
        nb::handle out = values[3] != nullptr ? nb::handle(values[3]) : nb::none();
        return binary_function(e.op, values[0], values[1], out, e.name, nan).release().ptr();
    } catch (...) {
        set_python_error();
        return nullptr;
    }
}

using FastCall = PyObject* (*)(PyObject*, PyObject* const*, Py_ssize_t, PyObject*);

template <std::size_t... I>
constexpr std::array<FastCall, sizeof...(I)> unary_entries(std::index_sequence<I...>) {
    return {&unary_entry<I>...};
}

template <std::size_t... I>
constexpr std::array<FastCall, sizeof...(I)> binary_entries(std::index_sequence<I...>) {
    return {&binary_entry<I>...};
}

template <std::size_t... I>
constexpr std::array<FastCall, sizeof...(I)> nan_entries(std::index_sequence<I...>) {
    return {&nan_entry<I>...};
}

/**
 * Add `name` to `m` as a built-in function with the fast-call convention. The method table and
 * the docstring (with the text signature CPython's inspect reads) live as long as the process.
 */
void add_fast_function(nb::module_& m, const char* name, FastCall entry, const std::string& doc) {
    static std::vector<std::unique_ptr<PyMethodDef>> defs;
    static std::vector<std::unique_ptr<std::string>> docs;
    docs.push_back(std::make_unique<std::string>(doc));
    auto def = std::make_unique<PyMethodDef>();
    def->ml_name = name;
    def->ml_meth = reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(entry));
    def->ml_flags = METH_FASTCALL | METH_KEYWORDS;
    def->ml_doc = docs.back()->c_str();
    nb::object module_name = m.attr("__name__");
    nb::object f = nb::steal(PyCFunction_NewEx(def.get(), nullptr, module_name.ptr()));
    if (!f.is_valid()) {
        throw nb::python_error();
    }
    defs.push_back(std::move(def));
    m.attr(name) = f;
}

void bind_fast_functions(nb::module_& m) {
    constexpr auto kUnary = unary_entries(std::make_index_sequence<std::size(kUnaryFunctions)>{});
    for (std::size_t i = 0; i < std::size(kUnaryFunctions); ++i) {
        const UnaryEntry& e = kUnaryFunctions[i];
        g_unary_float[i] = float64_unary_loop(e.op);
        g_unary_complex[i] = complex128_unary_loop(e.op);
        add_fast_function(m, e.name, kUnary[i],
                          std::string(e.name) + "(x, *, out=None)\n--\n\n" + e.doc);
    }
    constexpr auto kBinary =
        binary_entries(std::make_index_sequence<std::size(kBinaryFunctions)>{});
    for (std::size_t i = 0; i < std::size(kBinaryFunctions); ++i) {
        const BinaryEntry& e = kBinaryFunctions[i];
        g_binary_float[i] = float64_binary_loop(e.op);
        add_fast_function(m, e.name, kBinary[i],
                          std::string(e.name) + "(a, b, *, out=None)\n--\n\n" + e.doc);
    }
    constexpr auto kNan = nan_entries(std::make_index_sequence<std::size(kNanFunctions)>{});
    for (std::size_t i = 0; i < std::size(kNanFunctions); ++i) {
        const NanEntry& e = kNanFunctions[i];
        add_fast_function(m, e.name, kNan[i],
                          std::string(e.name) + "(a, b, *, nan='propagate', out=None)\n--\n\n" +
                              e.doc);
    }
}

/** Functions with a scalar path: the replaced function object and the kernel, per slot. */
constexpr std::size_t kMaxScalarPaths = 32;
std::array<PyObject*, kMaxScalarPaths> g_scalar_original{};
std::array<ScalarKernel, kMaxScalarPaths> g_scalar_kernel{};

template <std::size_t I>
PyObject* scalar_path_entry(PyObject*, PyObject* const* args, Py_ssize_t nargs,
                            PyObject* kwnames) noexcept {
    if (kwnames == nullptr && nargs == 1 && PyFloat_CheckExact(args[0])) [[likely]] {
        double y;
        if (g_scalar_kernel[I](PyFloat_AS_DOUBLE(args[0]), y)) [[likely]] {
            return PyFloat_FromDouble(y);
        }
    }
    return PyObject_Vectorcall(g_scalar_original[I], args, static_cast<std::size_t>(nargs),
                               kwnames);
}

template <std::size_t... I>
constexpr std::array<FastCall, sizeof...(I)> scalar_path_entries(std::index_sequence<I...>) {
    return {&scalar_path_entry<I>...};
}

} // namespace

void add_scalar_path(nb::module_& m, const char* name, const char* signature, ScalarKernel kernel) {
    static std::size_t used = 0;
    constexpr auto kEntries = scalar_path_entries(std::make_index_sequence<kMaxScalarPaths>{});
    if (used == kMaxScalarPaths) {
        throw std::logic_error("add_scalar_path: every slot is taken; raise kMaxScalarPaths");
    }
    nb::object original = m.attr(name);
    std::string doc = nb::cast<std::string>(original.attr("__doc__"));
    // nanobind's docstring starts with its own signature line; the text follows a blank line.
    std::size_t text = doc.find("\n\n");
    doc = std::string(name) + signature + "\n--\n\n" +
          (text == std::string::npos ? doc : doc.substr(text + 2));
    // The original lives as long as the process, as the module that held it.
    g_scalar_original[used] = original.release().ptr();
    g_scalar_kernel[used] = kernel;
    add_fast_function(m, name, kEntries[used], doc);
    ++used;
}

std::vector<PyType_Slot> elementwise_slots() {
    std::vector<PyType_Slot> slots;
    add_operator<Binary::Add>(slots, Py_nb_add, Py_nb_inplace_add);
    add_operator<Binary::Subtract>(slots, Py_nb_subtract, Py_nb_inplace_subtract);
    add_operator<Binary::Multiply>(slots, Py_nb_multiply, Py_nb_inplace_multiply);
    add_operator<Binary::TrueDivide>(slots, Py_nb_true_divide, Py_nb_inplace_true_divide);
    add_operator<Binary::FloorDivide>(slots, Py_nb_floor_divide, Py_nb_inplace_floor_divide);
    add_operator<Binary::Remainder>(slots, Py_nb_remainder, Py_nb_inplace_remainder);
    add_operator<Binary::BitAnd>(slots, Py_nb_and, Py_nb_inplace_and);
    add_operator<Binary::BitOr>(slots, Py_nb_or, Py_nb_inplace_or);
    add_operator<Binary::BitXor>(slots, Py_nb_xor, Py_nb_inplace_xor);
    add_operator<Binary::LeftShift>(slots, Py_nb_lshift, Py_nb_inplace_lshift);
    add_operator<Binary::RightShift>(slots, Py_nb_rshift, Py_nb_inplace_rshift);
    slots.push_back({Py_nb_power, reinterpret_cast<void*>(&power_slot)});
    slots.push_back({Py_nb_inplace_power, reinterpret_cast<void*>(&inplace_power_slot)});
    slots.push_back({Py_tp_richcompare, reinterpret_cast<void*>(&richcompare_slot)});
    slots.push_back({Py_nb_negative, reinterpret_cast<void*>(&negative_slot)});
    slots.push_back({Py_nb_positive, reinterpret_cast<void*>(&positive_slot)});
    slots.push_back({Py_nb_absolute, reinterpret_cast<void*>(&absolute_slot)});
    slots.push_back({Py_nb_invert, reinterpret_cast<void*>(&invert_slot)});
    slots.push_back({Py_nb_matrix_multiply, reinterpret_cast<void*>(&matmul_slot)});
    return slots;
}

bool elementwise_operand(nb::handle value, DType partner, NDArray& out, WarningFlags& flags,
                         const char* name) {
    if (const NDArray* a = array_ptr(value)) {
        out = *a;
        return true;
    }
    PyScalar kind = scalar_kind(value);
    if (kind == PyScalar::None) {
        return false;
    }
    NDArray one = scalar_array(value, weak_dtype(kind, partner), flags, name);
    out = one.with_geometry(one.offset(), {}, {});
    return true;
}

void bind_elementwise(nb::module_& m) {
    nb::object cls = m.attr("ndarray");
    m.def(
        "einsum",
        [](const std::string& subscripts, nb::handle operands_value, nb::handle) {
            nb::tuple operands = sequence_arg(operands_value, "einsum", "operands");
            std::vector<NDArray> ops;
            for (nb::handle h : operands) {
                if (!nb::isinstance<NDArray>(h)) {
                    throw TypeError(
                        "einsum: operands must be pystat.ndarray; convert with pyst.array");
                }
                ops.push_back(nb::cast<NDArray>(h));
            }
            return to_result(einsum(subscripts, ops));
        },
        nb::arg("subscripts"), nb::arg("operands"), nb::kw_only(), nb::arg("optimize") = true,
        "Sum of products over contracted indices, written as subscripts such as \"ij,jk->ik\".");
    // x rounded to a multiple of 10^k (k >= 1), ties to even, on the exact binary value: the
    // exact decimal expansion is rounded as text and read back, as Python's round() does.
    auto round_to_tens = [](double x, std::int64_t k) {
        double sign = std::signbit(x) ? -1.0 : 1.0;
        if (k > 400) {
            return sign * 0.0;
        }
        static thread_local std::string text(2048, '\0');
        auto r = std::to_chars(text.data(), text.data() + text.size(), std::fabs(x),
                               std::chars_format::fixed, 1100);
        std::string all(text.data(), r.ptr);
        std::size_t dot = all.find('.');
        std::string whole = all.substr(0, dot);
        std::string fraction = dot == std::string::npos ? "" : all.substr(dot + 1);
        auto kk = static_cast<std::size_t>(k);
        if (whole.size() < kk) {
            whole.insert(0, kk - whole.size(), '0');
        }
        std::size_t cut = whole.size() - kk; // digits kept: whole[0, cut)
        std::string kept = whole.substr(0, cut);
        char first = whole[cut];
        bool rest_zero = whole.find_first_not_of('0', cut + 1) == std::string::npos &&
                         fraction.find_first_not_of('0') == std::string::npos;
        bool up = first > '5' || (first == '5' && !rest_zero);
        if (first == '5' && rest_zero) {
            int last = kept.empty() ? 0 : kept.back() - '0';
            up = last % 2 == 1; // ties to even
        }
        if (kept.empty()) {
            kept = "0";
        }
        if (up) {
            int j = static_cast<int>(kept.size()) - 1;
            while (j >= 0 && kept[static_cast<std::size_t>(j)] == '9') {
                kept[static_cast<std::size_t>(j)] = '0';
                --j;
            }
            if (j < 0) {
                kept.insert(0, 1, '1');
            } else {
                ++kept[static_cast<std::size_t>(j)];
            }
        }
        std::string back = kept + "e" + std::to_string(k);
        double v = 0.0;
        std::from_chars(back.data(), back.data() + back.size(), v);
        return sign * v;
    };
    cls.attr("__round__") = nb::cpp_function(
        [round_to_tens](const NDArray& a, nb::handle ndigits) -> NDArray {
            if (ndigits.is_none()) {
                return unary(Unary::Rint, a, nullptr, "round");
            }
            std::int64_t digits = index_arg(ndigits, "round", "ndigits");
            if (info(a.dtype()).kind != 'f') {
                if (digits >= 0) {
                    return a.copy();
                }
                throw TypeError("round: negative ndigits needs a float dtype; convert with "
                                "x.astype(pyst.float64) first");
            }
            // Round the exact binary value to `digits` decimals, ties to even, as Python's
            // round() does: the correctly rounded decimal text read back as a float.
            NDArray out = a.copy();
            std::int64_t n = out.size();
            char text[512];
            auto round_one = [&]<class F>(F* p) {
                for (std::int64_t i = 0; i < n; ++i) {
                    if (!std::isfinite(p[i])) {
                        continue;
                    }
                    if (digits < 0) {
                        p[i] = static_cast<F>(round_to_tens(static_cast<double>(p[i]), -digits));
                        continue;
                    }
                    int precision = static_cast<int>(std::min<std::int64_t>(digits, 400));
                    auto r = std::to_chars(text, text + sizeof(text), static_cast<double>(p[i]),
                                           std::chars_format::fixed, precision);
                    double v = 0.0;
                    std::from_chars(text, r.ptr, v);
                    p[i] = static_cast<F>(v);
                }
            };
            if (a.dtype() == DType::Float32) {
                round_one(reinterpret_cast<float*>(out.data()));
            } else {
                round_one(reinterpret_cast<double*>(out.data()));
            }
            return out;
        },
        nb::is_method(), nb::arg("ndigits") = nb::none());

    bind_fast_functions(m);
}

} // namespace pyst::bind
