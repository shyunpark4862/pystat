// SPDX-License-Identifier: MIT
/**
 * @file
 * Operators of `ndarray` and the element-wise functions of the top level.
 */

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "array/cast.hpp"
#include "array/elementwise.hpp"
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

} // namespace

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

    for (const UnaryEntry& e : kUnaryFunctions) {
        Unary op = e.op;
        const char* name = e.name;
        m.def(
            e.name,
            [op, name](nb::handle x, nb::handle out) { return unary_function(op, x, out, name); },
            nb::arg("x"), nb::kw_only(), nb::arg("out") = nb::none(), e.doc);
    }
    for (const BinaryEntry& e : kBinaryFunctions) {
        Binary op = e.op;
        const char* name = e.name;
        m.def(
            e.name,
            [op, name](nb::handle a, nb::handle b, nb::handle out) {
                return binary_function(op, a, b, out, name);
            },
            nb::arg("a"), nb::arg("b"), nb::kw_only(), nb::arg("out") = nb::none(), e.doc);
    }
    for (auto [name, op] :
         {std::pair{"maximum", Binary::Maximum}, std::pair{"minimum", Binary::Minimum}}) {
        Binary o = op;
        const char* n = name;
        m.def(
            name,
            [o, n](nb::handle a, nb::handle b, const std::string& nan, nb::handle out) {
                return binary_function(o, a, b, out, n, nan_arg(nan, n));
            },
            nb::arg("a"), nb::arg("b"), nb::kw_only(), nb::arg("nan") = "propagate",
            nb::arg("out") = nb::none(),
            o == Binary::Maximum
                ? "The larger of a and b, element-wise; nan=\"omit\" returns the other operand "
                  "where one is nan."
                : "The smaller of a and b, element-wise; nan=\"omit\" returns the other operand "
                  "where one is nan.");
    }
}

} // namespace pyst::bind
