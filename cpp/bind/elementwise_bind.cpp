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

/** An operand: the array itself, or a Python scalar as a one-element array. */
bool operand(nb::handle value, DType partner, NDArray& out, WarningFlags& flags, const char* name) {
    if (nb::isinstance<NDArray>(value)) {
        out = nb::cast<NDArray>(value);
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

nb::object to_result(const NDArray& r) {
    if (r.ndim() == 0) {
        return first_to_python(r);
    }
    return nb::cast(r);
}

const NDArray* out_arg(nb::handle out, const char* name) {
    if (out.is_none()) {
        return nullptr;
    }
    if (!nb::isinstance<NDArray>(out)) {
        throw TypeError(std::string(name) + ": out must be a pystat.ndarray, got " +
                        nb::type_name(out.type()).c_str());
    }
    return nb::inst_ptr<NDArray>(out);
}

/** An operator: NotImplemented for operands it does not take, so Python can raise TypeError. */
nb::object binary_operator(Binary op, nb::handle self, nb::handle other, bool reflected,
                           const char* name) {
    NDArray a = nb::cast<NDArray>(self);
    NDArray b;
    WarningFlags flags;
    if (!operand(other, a.dtype(), b, flags, name)) {
        return nb::borrow(Py_NotImplemented);
    }
    flags.total = 1;
    emit_cast_warning(name, flags);
    NDArray r = reflected ? binary(op, b, a, nullptr, name) : binary(op, a, b, nullptr, name);
    return to_result(r);
}

/** An augmented assignment: compute, then store into self by the casting rules. */
nb::object inplace_operator(Binary op, nb::handle self, nb::handle other, const char* name) {
    NDArray a = nb::cast<NDArray>(self);
    if (!a.writeable()) {
        throw ValueError(std::string(name) + ": the array is read-only");
    }
    NDArray b;
    WarningFlags flags;
    if (!operand(other, a.dtype(), b, flags, name)) {
        return nb::borrow(Py_NotImplemented);
    }
    // The operand's own conversion and the write into a are warned about separately, so each
    // message counts the values of its own step; at most one warning per call.
    WarningFlags written;
    maybe_without_gil(a.size(), [&] { binary_assign(op, a, b, name, written); });
    emit_cast_warning(name, flags.count(Warning::Cast) > 0 ? flags : written);
    return nb::borrow(self);
}

/** A unary function: arrays give arrays, Python scalars give Python scalars. */
nb::object unary_function(Unary op, nb::handle x, nb::handle out, const char* name) {
    if (is_sparse(x)) {
        if (!out.is_none()) {
            throw TypeError(std::string(name) +
                            ": out is not supported for a sparse matrix; convert with "
                            "pyst.sparse.to_dense(x) to write into an array");
        }
        return sparse_unary(op, x, name);
    }
    if (nb::isinstance<NDArray>(x)) {
        NDArray xa = nb::cast<NDArray>(x);
        const NDArray* o = out_arg(out, name);
        return nb::cast(maybe_without_gil(xa.size(), [&] { return unary(op, xa, o, name); }));
    }
    PyScalar kind = scalar_kind(x);
    if (kind == PyScalar::None) {
        throw TypeError(std::string(name) + ": expected a pystat.ndarray or a Python number, got " +
                        nb::type_name(x.type()).c_str() + array_hint(x, "x"));
    }
    if (!out.is_none()) {
        throw ValueError(std::string(name) + ": out cannot be used with a scalar argument");
    }
    WarningFlags flags;
    NDArray one = scalar_array(x, natural_dtype(kind), flags, name);
    return to_result(unary(op, one.with_geometry(one.offset(), {}, {}), nullptr, name));
}

nb::object binary_function(Binary op, nb::handle a, nb::handle b, nb::handle out, const char* name,
                           NanPolicy nan = NanPolicy::Propagate) {
    if (is_sparse(a) || is_sparse(b)) {
        if (!out.is_none()) {
            throw TypeError(std::string(name) +
                            ": out is not supported for a sparse matrix; convert with "
                            "pyst.sparse.to_dense(x) to write into an array");
        }
        return sparse_binary(op, a, b, name, nan);
    }
    bool a_array = nb::isinstance<NDArray>(a);
    bool b_array = nb::isinstance<NDArray>(b);
    WarningFlags flags;
    NDArray x, y;
    auto fail = [&](nb::handle bad) {
        throw TypeError(std::string(name) + ": expected a pystat.ndarray or a Python number, got " +
                        nb::type_name(bad.type()).c_str() + array_hint(bad, "x"));
    };
    if (a_array || !b_array) {
        DType partner = a_array ? nb::cast<NDArray>(a).dtype() : DType::Bool;
        if (!a_array) {
            PyScalar ka = scalar_kind(a);
            if (ka == PyScalar::None) {
                fail(a);
            }
            partner = natural_dtype(ka);
            NDArray one = scalar_array(a, partner, flags, name);
            x = one.with_geometry(one.offset(), {}, {});
        } else {
            x = nb::cast<NDArray>(a);
        }
        if (!operand(b, partner, y, flags, name)) {
            fail(b);
        }
    } else {
        y = nb::cast<NDArray>(b);
        if (!operand(a, y.dtype(), x, flags, name)) {
            fail(a);
        }
    }
    flags.total = 1;
    emit_cast_warning(name, flags);
    const NDArray* o = out_arg(out, name);
    return to_result(maybe_without_gil(std::max(x.size(), y.size()),
                                       [&] { return binary(op, x, y, o, name, nan); }));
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
                     ": nan must be \"propagate\", \"omit\" or \"raise\", got \"" + value + "\"");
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

} // namespace

bool elementwise_operand(nb::handle value, DType partner, NDArray& out, WarningFlags& flags,
                         const char* name) {
    return operand(value, partner, out, flags, name);
}

void bind_elementwise(nb::module_& m) {
    nb::object cls = m.attr("ndarray");
    struct OperatorEntry {
        const char* forward;
        const char* reflected;
        const char* inplace;
        Binary op;
    };
    static const OperatorEntry operators[] = {
        {"__add__", "__radd__", "__iadd__", Binary::Add},
        {"__sub__", "__rsub__", "__isub__", Binary::Subtract},
        {"__mul__", "__rmul__", "__imul__", Binary::Multiply},
        {"__truediv__", "__rtruediv__", "__itruediv__", Binary::TrueDivide},
        {"__floordiv__", "__rfloordiv__", "__ifloordiv__", Binary::FloorDivide},
        {"__mod__", "__rmod__", "__imod__", Binary::Remainder},
        {"__pow__", "__rpow__", "__ipow__", Binary::Power},
        {"__and__", "__rand__", "__iand__", Binary::BitAnd},
        {"__or__", "__ror__", "__ior__", Binary::BitOr},
        {"__xor__", "__rxor__", "__ixor__", Binary::BitXor},
        {"__lshift__", "__rlshift__", "__ilshift__", Binary::LeftShift},
        {"__rshift__", "__rrshift__", "__irshift__", Binary::RightShift},
    };
    for (const OperatorEntry& e : operators) {
        Binary op = e.op;
        const char* name = e.forward;
        cls.attr(e.forward) = nb::cpp_function(
            [op, name](nb::handle self, nb::handle other) {
                return binary_operator(op, self, other, false, name);
            },
            nb::is_method());
        cls.attr(e.reflected) = nb::cpp_function(
            [op, name](nb::handle self, nb::handle other) {
                return binary_operator(op, self, other, true, name);
            },
            nb::is_method());
        cls.attr(e.inplace) = nb::cpp_function(
            [op, name](nb::handle self, nb::handle other) {
                return inplace_operator(op, self, other, name);
            },
            nb::is_method());
    }
    static const std::pair<const char*, Binary> comparisons[] = {
        {"__eq__", Binary::Equal},   {"__ne__", Binary::NotEqual},
        {"__lt__", Binary::Less},    {"__le__", Binary::LessEqual},
        {"__gt__", Binary::Greater}, {"__ge__", Binary::GreaterEqual},
    };
    for (const auto& [name, op] : comparisons) {
        Binary o = op;
        const char* n = name;
        cls.attr(name) = nb::cpp_function(
            [o, n](nb::handle self, nb::handle other) {
                return binary_operator(o, self, other, false, n);
            },
            nb::is_method());
    }
    cls.attr("__matmul__") = nb::cpp_function(
        [](nb::handle self, nb::handle other) -> nb::object {
            if (!nb::isinstance<NDArray>(other)) {
                return nb::borrow(Py_NotImplemented);
            }
            return to_result(matmul(nb::cast<NDArray>(self), nb::cast<NDArray>(other)));
        },
        nb::is_method());
    cls.attr("__rmatmul__") = nb::cpp_function(
        [](nb::handle self, nb::handle other) -> nb::object {
            if (!nb::isinstance<NDArray>(other)) {
                return nb::borrow(Py_NotImplemented);
            }
            return to_result(matmul(nb::cast<NDArray>(other), nb::cast<NDArray>(self)));
        },
        nb::is_method());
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
    cls.attr("__neg__") = nb::cpp_function(
        [](const NDArray& a) { return unary(Unary::Negative, a, nullptr, "__neg__"); },
        nb::is_method());
    cls.attr("__pos__") =
        nb::cpp_function([](const NDArray& a) { return a.copy(); }, nb::is_method());
    cls.attr("__abs__") =
        nb::cpp_function([](const NDArray& a) { return unary(Unary::Absolute, a, nullptr, "abs"); },
                         nb::is_method());
    cls.attr("__invert__") = nb::cpp_function(
        [](const NDArray& a) { return unary(Unary::Invert, a, nullptr, "__invert__"); },
        nb::is_method());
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
                throw TypeError("round: negative ndigits needs a float dtype");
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
