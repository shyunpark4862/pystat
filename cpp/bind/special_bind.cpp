// SPDX-License-Identifier: MIT
/**
 * @file
 * The `pystat.special` submodule: the shared element-wise call path of docs/design/special.md
 * section 1 and the registration of every function.
 */

#include <array>
#include <cmath>
#include <complex>
#include <string>
#include <tuple>
#include <vector>

#include <nanobind/nanobind.h>

#include "array/cast.hpp"
#include "array/iterate.hpp"
#include "array/ndarray.hpp"
#include "base/error.hpp"
#include "bind/bindings.hpp"
#include "bind/convert.hpp"
#include "special/domains.hpp"
#include "special/special.hpp"

namespace pyst::bind {

namespace {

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

[[noreturn]] void bad_argument(const char* name, nb::handle value, const char* what) {
    throw TypeError(
        std::string(name) + ": expected " + what + ", got " +
        (nb::isinstance<NDArray>(value)
             ? "an array of dtype " + std::string(info(nb::cast<NDArray>(value).dtype()).name)
             : std::string(nb::type_name(value.type()).c_str())));
}

/** True for a real dtype (bool, integer or float). */
bool real_dtype(DType d) {
    return d != DType::Complex64 && d != DType::Complex128 && d != DType::String;
}

bool integer_dtype(DType d) {
    return d == DType::UInt8 || d == DType::Int32 || d == DType::Int64;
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

/** The output array: `out` checked against shape and dtype, or a new one. */
NDArray result_array(const NDArray* out, DType d, const Shape& shape, const char* name) {
    if (out == nullptr) {
        return NDArray::allocate(d, shape);
    }
    if (!out->writeable()) {
        throw ValueError(std::string(name) + ": out is read-only");
    }
    if (out->shape() != shape || out->dtype() != d) {
        throw ValueError(std::string(name) + ": out must have the result's shape and dtype " +
                         std::string(info(d).name));
    }
    return *out;
}

/** One argument of an array call, as float64 values with broadcast strides. */
NDArray real_operand(nb::handle v, WarningFlags& flags, const char* name) {
    if (nb::isinstance<NDArray>(v)) {
        NDArray a = nb::cast<NDArray>(v);
        return a.dtype() == DType::Float64 ? a : cast(a, DType::Float64, flags);
    }
    NDArray one = scalar_array(v, DType::Float64, flags, name);
    return one.with_geometry(one.offset(), {}, {});
}

/**
 * Call the real kernel `f` of N arguments element-wise (docs/design/special.md section 1):
 * Python numbers give a Python float, arrays an array of the promoted float dtype.
 */
template <std::size_t N, std::size_t M, class F>
nb::object real_call(const char* name, const std::array<nb::handle, N>& args, nb::handle out,
                     const std::array<special::Box<N>, M>& domain, F f) {
    bool any_array = false;
    DType promoted = DType::Bool;
    for (nb::handle v : args) {
        if (nb::isinstance<NDArray>(v)) {
            DType d = nb::cast<NDArray>(v).dtype();
            if (!real_dtype(d)) {
                bad_argument(name, v, "a real number or a real array");
            }
            promoted = any_array ? promote(promoted, d).value() : d;
            any_array = true;
        } else {
            PyScalar k = scalar_kind(v);
            if (k != PyScalar::Bool && k != PyScalar::Int && k != PyScalar::Float) {
                bad_argument(name, v, "a real number or a real array");
            }
        }
    }
    WarningFlags flags;
    const NDArray* target = out_arg(out, name);
    if (!any_array && target == nullptr) {
        std::array<double, N> x{};
        for (std::size_t i = 0; i < N; ++i) {
            store_scalar(args[i], DType::Float64, reinterpret_cast<char*>(&x[i]), flags, name);
        }
        double r = std::apply(f, x);
        bool finite = true;
        for (double v : x) {
            finite = finite && std::isfinite(v);
        }
        if (finite && std::isfinite(r) && !special::inside(domain, x)) {
            flags.add(Warning::Accuracy);
        }
        flags.total = 1;
        emit_warnings(name, flags, special_warning_text());
        return nb::float_(r);
    }
    DType result = promoted == DType::Float32 ? DType::Float32 : DType::Float64;
    std::array<NDArray, N> ops;
    Shape shape;
    for (std::size_t i = 0; i < N; ++i) {
        ops[i] = real_operand(args[i], flags, name);
        shape = i == 0 ? ops[i].shape() : broadcast_shapes(shape, ops[i].shape(), name);
    }
    NDArray r = result_array(target, result, shape, name);
    std::array<char*, N + 1> base{};
    std::array<Shape, N + 1> strides;
    for (std::size_t i = 0; i < N; ++i) {
        base[i] = ops[i].data();
        strides[i] = broadcast_strides(ops[i], shape);
    }
    base[N] = r.data();
    strides[N] = r.strides();
    std::vector<WarningFlags> blocks(static_cast<std::size_t>(loop_blocks_upper_bound(shape)));
    auto loop = [&] {
        strided_loop<static_cast<int>(N + 1)>(
            shape, base, strides,
            [&](std::int64_t block, const std::array<char*, N + 1>& p,
                const std::array<std::int64_t, N + 1>& step, std::int64_t n) {
                std::int64_t outside = 0;
                for (std::int64_t k = 0; k < n; ++k) {
                    std::array<double, N> x{};
                    bool finite = true;
                    for (std::size_t i = 0; i < N; ++i) {
                        x[i] = *reinterpret_cast<const double*>(p[i] + k * step[i]);
                        finite = finite && std::isfinite(x[i]);
                    }
                    double v = std::apply(f, x);
                    if (finite && std::isfinite(v) && !special::inside(domain, x)) {
                        ++outside;
                    }
                    char* o = p[N] + k * step[N];
                    if (result == DType::Float64) {
                        *reinterpret_cast<double*>(o) = v;
                    } else {
                        *reinterpret_cast<float*>(o) = static_cast<float>(v);
                    }
                }
                blocks[static_cast<std::size_t>(block)].add(Warning::Accuracy, outside);
            });
    };
    if (r.size() >= kReleaseElements) {
        nb::gil_scoped_release release;
        loop();
    } else {
        loop();
    }
    WarningFlags counts;
    for (const WarningFlags& b : blocks) {
        counts.merge(b);
    }
    flags.add(Warning::Accuracy, counts.count(Warning::Accuracy));
    flags.total = r.size();
    emit_warnings(name, flags, special_warning_text());
    return target != nullptr ? nb::borrow(out) : nb::cast(r);
}

/** True when `v` is complex: a Python complex or an array of a complex dtype. */
bool is_complex_argument(nb::handle v) {
    if (nb::isinstance<NDArray>(v)) {
        DType d = nb::cast<NDArray>(v).dtype();
        return d == DType::Complex64 || d == DType::Complex128;
    }
    return scalar_kind(v) == PyScalar::Complex;
}

/**
 * Call the complex kernel `f` of one argument element-wise: a Python complex gives a Python
 * complex, an array of dtype complex64 or complex128 an array of the same dtype (evaluated in
 * complex128 and rounded once). The accuracy domain holds boxes over (real part, imaginary part).
 */
template <std::size_t M, class F>
nb::object complex_call(const char* name, nb::handle z, nb::handle out,
                        const std::array<special::Box<2>, M>& domain, F f) {
    using Complex = std::complex<double>;
    WarningFlags flags;
    const NDArray* target = out_arg(out, name);
    auto outside = [&](Complex a, Complex v) {
        return std::isfinite(a.real()) && std::isfinite(a.imag()) && std::isfinite(v.real()) &&
               std::isfinite(v.imag()) && !special::inside(domain, {a.real(), a.imag()});
    };
    if (!nb::isinstance<NDArray>(z) && target == nullptr) {
        Complex a(PyComplex_RealAsDouble(z.ptr()), PyComplex_ImagAsDouble(z.ptr()));
        Complex v = f(a);
        if (outside(a, v)) {
            flags.add(Warning::Accuracy);
        }
        flags.total = 1;
        emit_warnings(name, flags, special_warning_text());
        return nb::steal(PyComplex_FromDoubles(v.real(), v.imag()));
    }
    NDArray a;
    DType result = DType::Complex128;
    if (nb::isinstance<NDArray>(z)) {
        a = nb::cast<NDArray>(z);
        result = a.dtype();
        if (a.dtype() != DType::Complex128) {
            a = cast(a, DType::Complex128, flags);
        }
    } else {
        NDArray one = scalar_array(z, DType::Complex128, flags, name);
        a = one.with_geometry(one.offset(), {}, {});
    }
    Shape shape = a.shape();
    NDArray r = result_array(target, result, shape, name);
    std::array<char*, 2> base{a.data(), r.data()};
    std::array<Shape, 2> strides{broadcast_strides(a, shape), r.strides()};
    std::vector<WarningFlags> blocks(static_cast<std::size_t>(loop_blocks_upper_bound(shape)));
    auto loop = [&] {
        strided_loop<2>(shape, base, strides,
                        [&](std::int64_t block, const std::array<char*, 2>& p,
                            const std::array<std::int64_t, 2>& step, std::int64_t n) {
                            std::int64_t count = 0;
                            for (std::int64_t k = 0; k < n; ++k) {
                                Complex x = *reinterpret_cast<const Complex*>(p[0] + k * step[0]);
                                Complex v = f(x);
                                count += outside(x, v) ? 1 : 0;
                                char* o = p[1] + k * step[1];
                                if (result == DType::Complex128) {
                                    *reinterpret_cast<Complex*>(o) = v;
                                } else {
                                    *reinterpret_cast<std::complex<float>*>(o) =
                                        std::complex<float>(static_cast<float>(v.real()),
                                                            static_cast<float>(v.imag()));
                                }
                            }
                            blocks[static_cast<std::size_t>(block)].add(Warning::Accuracy, count);
                        });
    };
    if (r.size() >= kReleaseElements) {
        nb::gil_scoped_release release;
        loop();
    } else {
        loop();
    }
    WarningFlags counts;
    for (const WarningFlags& b : blocks) {
        counts.merge(b);
    }
    flags.add(Warning::Accuracy, counts.count(Warning::Accuracy));
    flags.total = r.size();
    emit_warnings(name, flags, special_warning_text());
    return target != nullptr ? nb::borrow(out) : nb::cast(r);
}

/** gcd or lcm element-wise over integer arguments; results wrap to the promoted dtype. */
template <class F>
nb::object integer_call(const char* name, nb::handle a, nb::handle b, nb::handle out, F f) {
    std::array<nb::handle, 2> args{a, b};
    bool any_array = false;
    DType promoted = DType::Int64;
    for (nb::handle v : args) {
        if (nb::isinstance<NDArray>(v)) {
            DType d = nb::cast<NDArray>(v).dtype();
            if (!integer_dtype(d)) {
                bad_argument(name, v, "an int or an integer array");
            }
            promoted = any_array ? promote(promoted, d).value() : d;
            any_array = true;
        } else if (scalar_kind(v) != PyScalar::Int) {
            bad_argument(name, v, "an int or an integer array");
        }
    }
    const NDArray* target = out_arg(out, name);
    if (!any_array && target == nullptr) {
        return nb::int_(f(index_arg(a, name, "a"), index_arg(b, name, "b")));
    }
    WarningFlags flags;
    std::array<NDArray, 2> ops;
    for (std::size_t i = 0; i < 2; ++i) {
        if (nb::isinstance<NDArray>(args[i])) {
            NDArray x = nb::cast<NDArray>(args[i]);
            ops[i] = x.dtype() == DType::Int64 ? x : cast(x, DType::Int64, flags);
        } else {
            NDArray one = NDArray::allocate(DType::Int64, {1});
            *reinterpret_cast<std::int64_t*>(one.data()) = index_arg(args[i], name, "a");
            ops[i] = one.with_geometry(one.offset(), {}, {});
        }
    }
    Shape shape = broadcast_shapes(ops[0].shape(), ops[1].shape(), name);
    NDArray r = result_array(target, promoted, shape, name);
    std::array<char*, 3> base{ops[0].data(), ops[1].data(), r.data()};
    std::array<Shape, 3> strides{broadcast_strides(ops[0], shape), broadcast_strides(ops[1], shape),
                                 r.strides()};
    strided_loop<3>(shape, base, strides,
                    [&](std::int64_t, const std::array<char*, 3>& p,
                        const std::array<std::int64_t, 3>& step, std::int64_t n) {
                        for (std::int64_t k = 0; k < n; ++k) {
                            std::int64_t v =
                                f(*reinterpret_cast<const std::int64_t*>(p[0] + k * step[0]),
                                  *reinterpret_cast<const std::int64_t*>(p[1] + k * step[1]));
                            char* o = p[2] + k * step[2];
                            if (promoted == DType::Int64) {
                                *reinterpret_cast<std::int64_t*>(o) = v;
                            } else if (promoted == DType::Int32) {
                                *reinterpret_cast<std::int32_t*>(o) = static_cast<std::int32_t>(v);
                            } else {
                                *reinterpret_cast<std::uint8_t*>(o) = static_cast<std::uint8_t>(v);
                            }
                        }
                    });
    return target != nullptr ? nb::borrow(out) : nb::cast(r);
}

/** A domain that holds every point (for results that carry no accuracy claim of their own). */
constexpr std::array<special::Box<1>, 1> kEverywhere{
    {special::Box<1>{{{{-special::kInf, special::kInf}}}}}};

bool flag_arg(nb::handle value, const char* name, const char* parameter) {
    if (!PyBool_Check(value.ptr())) {
        throw TypeError(std::string(name) + ": '" + parameter + "' must be True or False");
    }
    return value.ptr() == Py_True;
}

} // namespace

void bind_special(nb::module_& parent) {
    namespace sp = pyst::special;
    nb::module_ m = parent.def_submodule("special", "Special functions.");
    auto out = nb::arg("out").none() = nb::none();

    // Real functions of one argument.
#define PYST_UNARY(fn, domain, doc)                                                                \
    m.def(                                                                                         \
        #fn,                                                                                       \
        [](nb::handle x, nb::handle o) {                                                           \
            return real_call<1>(#fn, {x}, o, sp::domain, [](double a) { return sp::fn(a); });      \
        },                                                                                         \
        nb::arg("x"), nb::kw_only(), out, doc)
#define PYST_BINARY(fn, p, q, domain, doc)                                                         \
    m.def(                                                                                         \
        #fn,                                                                                       \
        [](nb::handle x, nb::handle y, nb::handle o) {                                             \
            return real_call<2>(#fn, {x, y}, o, sp::domain,                                        \
                                [](double a, double b) { return sp::fn(a, b); });                  \
        },                                                                                         \
        nb::arg(p), nb::arg(q), nb::kw_only(), out, doc)

    PYST_UNARY(logistic, kDomainLogistic, "Return the logistic function 1 / (1 + exp(-x)).");
    PYST_UNARY(logit, kDomainLogit, "Return the log-odds log(p / (1 - p)); nan outside [0, 1].");
    PYST_UNARY(softplus, kDomainSoftplus, "Return log(1 + exp(x)) without overflow.");
    PYST_BINARY(log_add_exp, "x", "y", kDomainLogAddExp, "Return log(exp(x) + exp(y)).");
    PYST_BINARY(log_sub_exp, "x", "y", kDomainLogSubExp,
                "Return log(exp(x) - exp(y)); nan where x < y.");
    PYST_BINARY(xlogy, "x", "y", kDomainXlogy, "Return x * log(y), with 0 where x is 0.");
    PYST_BINARY(xlog1py, "x", "y", kDomainXlog1py, "Return x * log(1 + y), with 0 where x is 0.");
    m.def(
        "erf",
        [](nb::handle x, nb::handle o) {
            if (is_complex_argument(x)) {
                return complex_call("erf", x, o, sp::kDomainErfComplex,
                                    [](std::complex<double> z) { return sp::erf(z); });
            }
            return real_call<1>("erf", {x}, o, sp::kDomainErf, [](double a) { return sp::erf(a); });
        },
        nb::arg("x"), nb::kw_only(), out, "Return the error function, of real or complex x.");
    PYST_UNARY(dawson, kDomainDawson,
               "Return Dawson's integral exp(-x**2) * integral of exp(t**2) "
               "from 0 to x.");
    PYST_UNARY(erfinv, kDomainErfinv, "Return the inverse of erf; nan outside [-1, 1].");
    PYST_UNARY(erfcinv, kDomainErfcinv, "Return the inverse of erfc; nan outside [0, 2].");

    m.def(
        "gamma",
        [](nb::handle x, nb::handle o) {
            if (is_complex_argument(x)) {
                return complex_call("gamma", x, o, sp::kDomainGammaComplex,
                                    [](std::complex<double> z) { return sp::gamma(z); });
            }
            return real_call<1>("gamma", {x}, o, sp::kDomainGamma,
                                [](double a) { return sp::gamma(a); });
        },
        nb::arg("x"), nb::kw_only(), out,
        "Return the gamma function of real or complex x; nan at the poles 0, -1, -2, ...");
    PYST_UNARY(reciprocal_gamma, kDomainReciprocalGamma,
               "Return 1 / gamma(x), an entire function that is 0 at the poles of gamma.");
    PYST_BINARY(polygamma, "n", "x", kDomainPolygamma,
                "Return the n-th derivative of the digamma function (n = 0 is digamma itself); "
                "n must be a non-negative integer.");
    PYST_BINARY(pochhammer, "x", "m", kDomainPochhammer,
                "Return the rising factorial gamma(x + m) / gamma(x).");
    PYST_BINARY(beta, "a", "b", kDomainBeta,
                "Return the beta function gamma(a) gamma(b) / "
                "gamma(a + b).");
    PYST_BINARY(log_beta, "a", "b", kDomainLogBeta, "Return log |beta(a, b)|.");
    PYST_BINARY(binomial, "n", "k", kDomainBinomial,
                "Return the binomial coefficient for real n and k; exact for integer results "
                "below 2**53.");
    m.def(
        "log_gamma",
        [](nb::handle x, nb::handle return_sign, nb::handle o) -> nb::object {
            if (is_complex_argument(x)) {
                if (flag_arg(return_sign, "log_gamma", "return_sign")) {
                    throw TypeError("log_gamma: return_sign=True takes real x only");
                }
                return complex_call("log_gamma", x, o, sp::kDomainLogGammaComplex,
                                    [](std::complex<double> z) { return sp::log_gamma(z); });
            }
            nb::object value = real_call<1>("log_gamma", {x}, o, sp::kDomainLogGamma,
                                            [](double a) { return sp::log_gamma(a); });
            if (!flag_arg(return_sign, "log_gamma", "return_sign")) {
                return value;
            }
            nb::object sign = real_call<1>("log_gamma", {x}, nb::none(), kEverywhere,
                                           [](double a) { return sp::gamma_sign(a); });
            return nb::make_tuple(value, sign);
        },
        nb::arg("x"), nb::kw_only(), nb::arg("return_sign") = false, out,
        "Return log |gamma(x)| for real x, the continuous principal branch of log gamma for "
        "complex x; `return_sign=True` gives (log |gamma(x)|, sign of gamma(x)).");
    m.def(
        "zeta",
        [](nb::handle s, nb::handle q, nb::handle o) {
            return real_call<2>("zeta", {s, q}, o, sp::kDomainZeta,
                                [](double a, double b) { return sp::zeta(a, b); });
        },
        nb::arg("s"), nb::arg("q") = 1.0, nb::kw_only(), out,
        "Return the Riemann zeta function (q = 1, s != 1) or the Hurwitz zeta function "
        "(s > 1, q > 0).");
    m.def(
        "gamma_inc",
        [](nb::handle a, nb::handle x, nb::handle upper, nb::handle o) {
            if (flag_arg(upper, "gamma_inc", "upper")) {
                return real_call<2>("gamma_inc", {a, x}, o, sp::kDomainGammaIncUpper,
                                    [](double s, double t) { return sp::gamma_inc(s, t, true); });
            }
            return real_call<2>("gamma_inc", {a, x}, o, sp::kDomainGammaInc,
                                [](double s, double t) { return sp::gamma_inc(s, t, false); });
        },
        nb::arg("a"), nb::arg("x"), nb::kw_only(), nb::arg("upper") = false, out,
        "Return the regularized lower incomplete gamma function P(a, x); `upper=True` gives "
        "Q(a, x) = 1 - P(a, x) without cancellation.");
    m.def(
        "gamma_inc_inv",
        [](nb::handle a, nb::handle p, nb::handle upper, nb::handle o) {
            if (flag_arg(upper, "gamma_inc_inv", "upper")) {
                return real_call<2>(
                    "gamma_inc_inv", {a, p}, o, sp::kDomainGammaIncInvUpper,
                    [](double s, double t) { return sp::gamma_inc_inv(s, t, true); });
            }
            return real_call<2>("gamma_inc_inv", {a, p}, o, sp::kDomainGammaIncInv,
                                [](double s, double t) { return sp::gamma_inc_inv(s, t, false); });
        },
        nb::arg("a"), nb::arg("p"), nb::kw_only(), nb::arg("upper") = false, out,
        "Return the x with gamma_inc(a, x) = p (with `upper=True`, the x with Q(a, x) = p).");
    m.def(
        "beta_inc",
        [](nb::handle a, nb::handle b, nb::handle x, nb::handle upper, nb::handle o) {
            if (flag_arg(upper, "beta_inc", "upper")) {
                return real_call<3>(
                    "beta_inc", {a, b, x}, o, sp::kDomainBetaIncUpper,
                    [](double s, double t, double u) { return sp::beta_inc(s, t, u, true); });
            }
            return real_call<3>(
                "beta_inc", {a, b, x}, o, sp::kDomainBetaInc,
                [](double s, double t, double u) { return sp::beta_inc(s, t, u, false); });
        },
        nb::arg("a"), nb::arg("b"), nb::arg("x"), nb::kw_only(), nb::arg("upper") = false, out,
        "Return the regularized incomplete beta function I_x(a, b); `upper=True` gives "
        "1 - I_x(a, b) without cancellation.");
    m.def(
        "beta_inc_inv",
        [](nb::handle a, nb::handle b, nb::handle p, nb::handle upper, nb::handle o) {
            if (flag_arg(upper, "beta_inc_inv", "upper")) {
                return real_call<3>(
                    "beta_inc_inv", {a, b, p}, o, sp::kDomainBetaIncInvUpper,
                    [](double s, double t, double u) { return sp::beta_inc_inv(s, t, u, true); });
            }
            return real_call<3>(
                "beta_inc_inv", {a, b, p}, o, sp::kDomainBetaIncInv,
                [](double s, double t, double u) { return sp::beta_inc_inv(s, t, u, false); });
        },
        nb::arg("a"), nb::arg("b"), nb::arg("p"), nb::kw_only(), nb::arg("upper") = false, out,
        "Return the x with beta_inc(a, b, x) = p (with `upper=True`, the x with "
        "1 - I_x(a, b) = p).");
    PYST_BINARY(owens_t, "h", "a", kDomainOwensT,
                "Return Owen's T function T(h, a) = 1/(2 pi) * integral_0^a exp(-h**2 (1 + x**2) / "
                "2) / (1 + x**2) dx.");
    m.def(
        "bessel_i",
        [](nb::handle nu, nb::handle x, nb::handle scaled, nb::handle log, nb::handle o) {
            bool s = flag_arg(scaled, "bessel_i", "scaled");
            bool l = flag_arg(log, "bessel_i", "log");
            if (l) {
                return real_call<2>(
                    "bessel_i", {nu, x}, o, sp::kDomainBesselILog,
                    [s](double a, double b) { return sp::bessel_i(a, b, s, true); });
            }
            if (s) {
                return real_call<2>(
                    "bessel_i", {nu, x}, o, sp::kDomainBesselIScaled,
                    [](double a, double b) { return sp::bessel_i(a, b, true, false); });
            }
            return real_call<2>("bessel_i", {nu, x}, o, sp::kDomainBesselI, [](double a, double b) {
                return sp::bessel_i(a, b, false, false);
            });
        },
        nb::arg("nu"), nb::arg("x"), nb::kw_only(), nb::arg("scaled") = false,
        nb::arg("log") = false, out,
        "Return the modified Bessel function of the first kind I_nu(x) of real order; "
        "`scaled=True` gives exp(-|x|) I_nu(x), `log=True` its logarithm.");
    m.def(
        "bessel_k",
        [](nb::handle nu, nb::handle x, nb::handle scaled, nb::handle log, nb::handle o) {
            bool s = flag_arg(scaled, "bessel_k", "scaled");
            bool l = flag_arg(log, "bessel_k", "log");
            if (l) {
                return real_call<2>(
                    "bessel_k", {nu, x}, o, sp::kDomainBesselKLog,
                    [s](double a, double b) { return sp::bessel_k(a, b, s, true); });
            }
            if (s) {
                return real_call<2>(
                    "bessel_k", {nu, x}, o, sp::kDomainBesselKScaled,
                    [](double a, double b) { return sp::bessel_k(a, b, true, false); });
            }
            return real_call<2>("bessel_k", {nu, x}, o, sp::kDomainBesselK, [](double a, double b) {
                return sp::bessel_k(a, b, false, false);
            });
        },
        nb::arg("nu"), nb::arg("x"), nb::kw_only(), nb::arg("scaled") = false,
        nb::arg("log") = false, out,
        "Return the modified Bessel function of the second kind K_nu(x) of real order, x > 0; "
        "`scaled=True` gives exp(x) K_nu(x), `log=True` its logarithm.");
    m.def(
        "bessel_j",
        [](nb::handle nu, nb::handle x, nb::handle o) {
            return real_call<2>("bessel_j", {nu, x}, o, sp::kDomainBesselJ, [](double a, double b) {
                double j = 0;
                double y = 0;
                sp::bessel_jy(a, b, j, y);
                return j;
            });
        },
        nb::arg("nu"), nb::arg("x"), nb::kw_only(), out,
        "Return the Bessel function of the first kind J_nu(x) of real order.");
    m.def(
        "bessel_y",
        [](nb::handle nu, nb::handle x, nb::handle o) {
            return real_call<2>("bessel_y", {nu, x}, o, sp::kDomainBesselY, [](double a, double b) {
                double j = 0;
                double y = 0;
                sp::bessel_jy(a, b, j, y);
                return y;
            });
        },
        nb::arg("nu"), nb::arg("x"), nb::kw_only(), out,
        "Return the Bessel function of the second kind Y_nu(x) of real order, x > 0.");
    m.def(
        "airy_ai",
        [](nb::handle x, nb::handle derivative, nb::handle o) {
            if (flag_arg(derivative, "airy_ai", "derivative")) {
                return real_call<1>("airy_ai", {x}, o, sp::kDomainAiryAiDerivative,
                                    [](double a) { return sp::airy(a, false, true); });
            }
            return real_call<1>("airy_ai", {x}, o, sp::kDomainAiryAi,
                                [](double a) { return sp::airy(a, false, false); });
        },
        nb::arg("x"), nb::kw_only(), nb::arg("derivative") = false, out,
        "Return the Airy function Ai(x); `derivative=True` gives Ai'(x).");
    m.def(
        "airy_bi",
        [](nb::handle x, nb::handle derivative, nb::handle o) {
            if (flag_arg(derivative, "airy_bi", "derivative")) {
                return real_call<1>("airy_bi", {x}, o, sp::kDomainAiryBiDerivative,
                                    [](double a) { return sp::airy(a, true, true); });
            }
            return real_call<1>("airy_bi", {x}, o, sp::kDomainAiryBi,
                                [](double a) { return sp::airy(a, true, false); });
        },
        nb::arg("x"), nb::kw_only(), nb::arg("derivative") = false, out,
        "Return the Airy function Bi(x); `derivative=True` gives Bi'(x).");
    m.def(
        "hyp1f1",
        [](nb::handle a, nb::handle b, nb::handle x, nb::handle o) {
            return real_call<3>("hyp1f1", {a, b, x}, o, sp::kDomainHyp1f1,
                                [](double p, double q, double z) { return sp::hyp1f1(p, q, z); });
        },
        nb::arg("a"), nb::arg("b"), nb::arg("x"), nb::kw_only(), out,
        "Return Kummer's confluent hypergeometric function 1F1(a; b; x).");
    m.def(
        "hyp2f1",
        [](nb::handle a, nb::handle b, nb::handle c, nb::handle x, nb::handle o) {
            return real_call<4>(
                "hyp2f1", {a, b, c, x}, o, sp::kDomainHyp2f1,
                [](double p, double q, double r, double z) { return sp::hyp2f1(p, q, r, z); });
        },
        nb::arg("a"), nb::arg("b"), nb::arg("c"), nb::arg("x"), nb::kw_only(), out,
        "Return the Gauss hypergeometric function 2F1(a, b; c; x) for x < 1.");
    PYST_UNARY(ei, kDomainEi, "Return the exponential integral Ei(x).");
    PYST_BINARY(en, "n", "x", kDomainEn,
                "Return the generalized exponential integral E_n(x) for integer n >= 0 and "
                "x >= 0.");
    PYST_UNARY(si, kDomainSi, "Return the sine integral Si(x).");
    PYST_UNARY(ci, kDomainCi, "Return the cosine integral Ci(x); nan for x < 0.");
    m.def(
        "fresnel",
        [](nb::handle x, nb::handle o) -> nb::object {
            if (!o.is_none()) {
                throw ValueError("fresnel: 'out' is not supported for a pair of results");
            }
            nb::object s = real_call<1>("fresnel", {x}, nb::none(), sp::kDomainFresnelS,
                                        [](double a) { return sp::fresnel_s(a); });
            nb::object c = real_call<1>("fresnel", {x}, nb::none(), sp::kDomainFresnelC,
                                        [](double a) { return sp::fresnel_c(a); });
            return nb::make_tuple(s, c);
        },
        nb::arg("x"), nb::kw_only(), out,
        "Return the Fresnel integrals (S(x), C(x)) of sin(pi t**2 / 2) and cos(pi t**2 / 2).");
    m.def(
        "lambert_w",
        [](nb::handle x, nb::handle branch, nb::handle o) {
            std::int64_t k = index_arg(branch, "lambert_w", "branch");
            if (k != 0 && k != -1) {
                throw ValueError("lambert_w: 'branch' must be 0 or -1, got " + std::to_string(k));
            }
            if (k == 0) {
                return real_call<1>("lambert_w", {x}, o, sp::kDomainLambertW,
                                    [](double a) { return sp::lambert_w(a, 0.0); });
            }
            return real_call<1>("lambert_w", {x}, o, sp::kDomainLambertWMinusOne,
                                [](double a) { return sp::lambert_w(a, -1.0); });
        },
        nb::arg("x"), nb::kw_only(), nb::arg("branch") = 0, out,
        "Return Lambert W on branch 0 (x >= -1/e) or -1 (-1/e <= x < 0).");
    m.def(
        "carlson_rf",
        [](nb::handle x, nb::handle y, nb::handle z, nb::handle o) {
            return real_call<3>(
                "carlson_rf", {x, y, z}, o, sp::kDomainCarlsonRf,
                [](double a, double b, double c) { return sp::carlson_rf(a, b, c); });
        },
        nb::arg("x"), nb::arg("y"), nb::arg("z"), nb::kw_only(), out,
        "Return Carlson's symmetric elliptic integral of the first kind R_F(x, y, z).");
    m.def(
        "carlson_rd",
        [](nb::handle x, nb::handle y, nb::handle z, nb::handle o) {
            return real_call<3>(
                "carlson_rd", {x, y, z}, o, sp::kDomainCarlsonRd,
                [](double a, double b, double c) { return sp::carlson_rd(a, b, c); });
        },
        nb::arg("x"), nb::arg("y"), nb::arg("z"), nb::kw_only(), out,
        "Return Carlson's symmetric elliptic integral of the second kind R_D(x, y, z).");
    m.def(
        "carlson_rg",
        [](nb::handle x, nb::handle y, nb::handle z, nb::handle o) {
            return real_call<3>(
                "carlson_rg", {x, y, z}, o, sp::kDomainCarlsonRg,
                [](double a, double b, double c) { return sp::carlson_rg(a, b, c); });
        },
        nb::arg("x"), nb::arg("y"), nb::arg("z"), nb::kw_only(), out,
        "Return Carlson's completely symmetric elliptic integral R_G(x, y, z).");
    m.def(
        "carlson_rj",
        [](nb::handle x, nb::handle y, nb::handle z, nb::handle p, nb::handle o) {
            return real_call<4>(
                "carlson_rj", {x, y, z, p}, o, sp::kDomainCarlsonRj,
                [](double a, double b, double c, double d) { return sp::carlson_rj(a, b, c, d); });
        },
        nb::arg("x"), nb::arg("y"), nb::arg("z"), nb::arg("p"), nb::kw_only(), out,
        "Return Carlson's symmetric elliptic integral of the third kind R_J(x, y, z, p); the "
        "Cauchy principal value for p < 0.");
    m.def(
        "elliptic_k",
        [](nb::handle mm, nb::handle phi, nb::handle o) {
            if (phi.is_none()) {
                return real_call<1>("elliptic_k", {mm}, o, sp::kDomainEllipticK,
                                    [](double a) { return sp::elliptic_k(a); });
            }
            return real_call<2>("elliptic_k", {mm, phi}, o, sp::kDomainEllipticF,
                                [](double a, double b) { return sp::elliptic_f(b, a); });
        },
        nb::arg("m"), nb::arg("phi").none() = nb::none(), nb::kw_only(), out,
        "Return the complete elliptic integral of the first kind K(m), or the incomplete "
        "F(phi | m) when `phi` is given; m = k**2.");
    m.def(
        "elliptic_e",
        [](nb::handle mm, nb::handle phi, nb::handle o) {
            if (phi.is_none()) {
                return real_call<1>("elliptic_e", {mm}, o, sp::kDomainEllipticE,
                                    [](double a) { return sp::elliptic_e(a); });
            }
            return real_call<2>("elliptic_e", {mm, phi}, o, sp::kDomainEllipticEIncomplete,
                                [](double a, double b) { return sp::elliptic_e_incomplete(b, a); });
        },
        nb::arg("m"), nb::arg("phi").none() = nb::none(), nb::kw_only(), out,
        "Return the complete elliptic integral of the second kind E(m), or the incomplete "
        "E(phi | m) when `phi` is given.");
    m.def(
        "elliptic_pi",
        [](nb::handle n, nb::handle mm, nb::handle phi, nb::handle o) {
            if (phi.is_none()) {
                return real_call<2>("elliptic_pi", {n, mm}, o, sp::kDomainEllipticPi,
                                    [](double a, double b) { return sp::elliptic_pi(a, b); });
            }
            return real_call<3>(
                "elliptic_pi", {n, mm, phi}, o, sp::kDomainEllipticPiIncomplete,
                [](double a, double b, double c) { return sp::elliptic_pi_incomplete(a, c, b); });
        },
        nb::arg("n"), nb::arg("m"), nb::arg("phi").none() = nb::none(), nb::kw_only(), out,
        "Return the complete elliptic integral of the third kind Pi(n | m), or the incomplete "
        "Pi(n; phi | m) when `phi` is given; the Cauchy principal value for n > 1.");
    m.def(
        "jacobi_elliptic",
        [](nb::handle u, nb::handle mm, nb::handle o) -> nb::object {
            if (!o.is_none()) {
                throw ValueError("jacobi_elliptic: 'out' is not supported for a triple of results");
            }
            auto part = [&](int which, const auto& domain) {
                return real_call<2>("jacobi_elliptic", {u, mm}, nb::none(), domain,
                                    [which](double a, double b) {
                                        double s = 0;
                                        double c = 0;
                                        double d = 0;
                                        sp::jacobi_elliptic(a, b, s, c, d);
                                        return which == 0 ? s : which == 1 ? c : d;
                                    });
            };
            return nb::make_tuple(part(0, sp::kDomainJacobiSn), part(1, sp::kDomainJacobiCn),
                                  part(2, sp::kDomainJacobiDn));
        },
        nb::arg("u"), nb::arg("m"), nb::kw_only(), out,
        "Return Jacobi's elliptic functions (sn, cn, dn) of u with parameter m.");
    m.def(
        "erfc",
        [](nb::handle x, nb::handle scaled, nb::handle o) {
            bool s = flag_arg(scaled, "erfc", "scaled");
            if (is_complex_argument(x)) {
                if (s) {
                    return complex_call("erfc", x, o, sp::kDomainErfcScaledComplex,
                                        [](std::complex<double> z) { return sp::erfcx(z); });
                }
                return complex_call("erfc", x, o, sp::kDomainErfcComplex,
                                    [](std::complex<double> z) { return sp::erfc(z); });
            }
            if (s) {
                return real_call<1>("erfc", {x}, o, sp::kDomainErfcScaled,
                                    [](double a) { return sp::erfcx(a); });
            }
            return real_call<1>("erfc", {x}, o, sp::kDomainErfc,
                                [](double a) { return sp::erfc(a); });
        },
        nb::arg("x"), nb::kw_only(), nb::arg("scaled") = false, out,
        "Return the complementary error function 1 - erf(x); `scaled=True` gives "
        "exp(x**2) * erfc(x).");
    m.def(
        "gcd",
        [](nb::handle a, nb::handle b, nb::handle o) {
            return integer_call("gcd", a, b, o,
                                [](std::int64_t x, std::int64_t y) { return sp::gcd(x, y); });
        },
        nb::arg("a"), nb::arg("b"), nb::kw_only(), out,
        "Return the greatest common divisor of integers (non-negative).");
    m.def(
        "lcm",
        [](nb::handle a, nb::handle b, nb::handle o) {
            return integer_call("lcm", a, b, o,
                                [](std::int64_t x, std::int64_t y) { return sp::lcm(x, y); });
        },
        nb::arg("a"), nb::arg("b"), nb::kw_only(), out,
        "Return the least common multiple of integers (non-negative, 0 when either is 0).");
#undef PYST_UNARY
#undef PYST_BINARY
}

} // namespace pyst::bind
