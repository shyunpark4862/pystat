// SPDX-License-Identifier: MIT
/**
 * @file
 * The `pystat.fft` submodule: argument checking for axes, lengths, norms and the other options;
 * the transforms run without the GIL above a size threshold.
 */

#include <cmath>
#include <set>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "array/ndarray.hpp"
#include "base/error.hpp"
#include "bind/bindings.hpp"
#include "bind/convert.hpp"
#include "fft/fft.hpp"

namespace pyst::bind {

namespace {

namespace ff = pyst::fft;

/** Above this many input or output values a transform runs without the GIL. */
constexpr std::int64_t kReleaseElements = std::int64_t{1} << 14;

std::string type_of(nb::handle value) {
    return value.is_none() ? "None" : nb::type_name(value.type()).c_str();
}

NDArray array_arg(nb::handle value, const char* function) {
    if (!nb::isinstance<NDArray>(value)) {
        throw TypeError(std::string(function) + ": expected pystat.ndarray for 'x', got " +
                        type_of(value) + array_hint(value, "x"));
    }
    NDArray a = nb::cast<NDArray>(value);
    if (a.dtype() == DType::String) {
        throw TypeError(std::string(function) +
                        ": transforms are not defined for strings; convert the values with "
                        "pyst.astype first");
    }
    return a;
}

/** An int option (booleans are not ints). */
std::int64_t int_arg(nb::handle value, const char* function, const char* parameter,
                     const char* hint) {
    if (PyBool_Check(value.ptr()) || !PyIndex_Check(value.ptr())) {
        throw TypeError(std::string(function) + ": expected an int for '" + parameter + "', got " +
                        type_of(value) + "; " + hint);
    }
    return index_arg(value, function, parameter);
}

/** axis (an int or a tuple of ints) and n (None, an int, or a tuple with one length per axis).
 */
ff::AxesSpec axes_arg(const NDArray& x, nb::handle axis, nb::handle n, const char* function) {
    ff::AxesSpec spec;
    int nd = x.ndim();
    auto one_axis = [&](nb::handle h) {
        if (PyBool_Check(h.ptr()) || !PyIndex_Check(h.ptr())) {
            throw TypeError(std::string(function) +
                            ": expected an int or a tuple of ints for 'axis', got " + type_of(h) +
                            "; give one axis, or a tuple such as axis=(0, 1)");
        }
        std::int64_t a = index_arg(h, function, "axis");
        std::int64_t b = a < 0 ? a + nd : a;
        if (b < 0 || b >= nd) {
            throw ValueError(std::string(function) + ": axis " + std::to_string(a) +
                             " is out of range for an array of " + std::to_string(nd) +
                             " dimensions; give an axis from " + std::to_string(-nd) + " to " +
                             std::to_string(nd - 1));
        }
        return static_cast<int>(b);
    };
    if (nb::isinstance<nb::tuple>(axis)) {
        for (nb::handle h : nb::borrow<nb::tuple>(axis)) {
            spec.axes.push_back(one_axis(h));
        }
    } else {
        spec.axes.push_back(one_axis(axis));
    }
    std::set<int> seen;
    for (int a : spec.axes) {
        if (!seen.insert(a).second) {
            throw ValueError(std::string(function) + ": axis " + std::to_string(a) +
                             " appears more than once in 'axis'; give each axis once");
        }
    }
    auto one_n = [&](nb::handle h) {
        if (PyBool_Check(h.ptr()) || !PyIndex_Check(h.ptr())) {
            throw TypeError(std::string(function) +
                            ": expected None, an int or a tuple of ints for 'n', got " +
                            type_of(h) + "; give the transform length");
        }
        std::int64_t v = index_arg(h, function, "n");
        if (v < 1) {
            throw ValueError(std::string(function) + ": n must be positive, got " +
                             std::to_string(v) + "; give a length of at least 1");
        }
        return v;
    };
    if (n.is_none()) {
        spec.n.assign(spec.axes.size(), -1);
    } else if (nb::isinstance<nb::tuple>(n)) {
        nb::tuple t = nb::borrow<nb::tuple>(n);
        if (nb::len(t) != spec.axes.size()) {
            throw ValueError(std::string(function) + ": 'n' has " + std::to_string(nb::len(t)) +
                             " lengths for " + std::to_string(spec.axes.size()) +
                             " axes; give one length per axis");
        }
        for (nb::handle h : t) {
            spec.n.push_back(one_n(h));
        }
    } else {
        std::int64_t v = one_n(n);
        if (spec.axes.size() != 1) {
            throw ValueError(std::string(function) + ": 'n' is one length for " +
                             std::to_string(spec.axes.size()) +
                             " axes; give a tuple with one length per axis");
        }
        spec.n.push_back(v);
    }
    return spec;
}

ff::Norm norm_arg(nb::handle value, const char* function) {
    const char* hint = "; use \"backward\", \"ortho\" or \"forward\"";
    if (!nb::isinstance<nb::str>(value)) {
        throw TypeError(std::string(function) + ": expected a str for 'norm', got " +
                        type_of(value) + hint);
    }
    std::string name = nb::cast<std::string>(value);
    if (name == "backward") {
        return ff::Norm::Backward;
    }
    if (name == "ortho") {
        return ff::Norm::Ortho;
    }
    if (name == "forward") {
        return ff::Norm::Forward;
    }
    throw ValueError(std::string(function) + ": unknown norm '" + name + "'" + hint);
}

/** The number of values of x, or of the result when n pads it, for the GIL threshold. */
std::int64_t work_size(const NDArray& x, const ff::AxesSpec& spec) {
    Shape shape = x.shape();
    for (std::size_t i = 0; i < spec.axes.size(); ++i) {
        if (spec.n[i] > 0) {
            shape[static_cast<std::size_t>(spec.axes[i])] = spec.n[i];
        }
    }
    std::int64_t padded = 1;
    for (std::int64_t d : shape) {
        padded *= d;
    }
    return std::max(x.size(), padded);
}

/** Run a transform, without the GIL when it is large. */
template <class F>
NDArray run(std::int64_t size, F&& f) {
    if (size >= kReleaseElements) {
        return without_gil(f);
    }
    return f();
}

} // namespace

void bind_fft(nb::module_& parent) {
    nb::module_ m = parent.def_submodule("fft", "Fourier and trigonometric transforms.");
    for (bool inverse : {false, true}) {
        const char* name = inverse ? "ifft" : "fft";
        m.def(
            name,
            [inverse, name](nb::handle x, nb::handle n, nb::handle axis, nb::handle norm) {
                NDArray a = array_arg(x, name);
                ff::AxesSpec spec = axes_arg(a, axis, n, name);
                ff::Norm nm = norm_arg(norm, name);
                return run(work_size(a, spec), [&] { return ff::fft(a, spec, nm, inverse); });
            },
            nb::arg("x").none(), nb::kw_only(), nb::arg("n").none() = nb::none(),
            nb::arg("axis").none() = -1, nb::arg("norm").none() = "backward",
            inverse ? "Inverse discrete Fourier transform over the given axes."
                    : "Discrete Fourier transform over the given axes (any length).");
    }
    m.def(
        "rfft",
        [](nb::handle x, nb::handle n, nb::handle axis, nb::handle norm) {
            NDArray a = array_arg(x, "rfft");
            ff::AxesSpec spec = axes_arg(a, axis, n, "rfft");
            ff::Norm nm = norm_arg(norm, "rfft");
            return run(work_size(a, spec), [&] { return ff::rfft(a, spec, nm); });
        },
        nb::arg("x").none(), nb::kw_only(), nb::arg("n").none() = nb::none(),
        nb::arg("axis").none() = -1, nb::arg("norm").none() = "backward",
        "Transform of real input: the n//2 + 1 non-redundant values along the last of `axis`.");
    m.def(
        "irfft",
        [](nb::handle x, nb::handle n, nb::handle axis, nb::handle norm) {
            NDArray a = array_arg(x, "irfft");
            ff::AxesSpec spec = axes_arg(a, axis, n, "irfft");
            ff::Norm nm = norm_arg(norm, "irfft");
            return run(2 * work_size(a, spec), [&] { return ff::irfft(a, spec, nm); });
        },
        nb::arg("x").none(), nb::kw_only(), nb::arg("n").none() = nb::none(),
        nb::arg("axis").none() = -1, nb::arg("norm").none() = "backward",
        "Inverse of rfft: real output of length n (default 2 (m - 1)) along the last of `axis`.");
    for (bool sine : {false, true}) {
        for (bool inverse : {false, true}) {
            const char* name = sine ? (inverse ? "idst" : "dst") : (inverse ? "idct" : "dct");
            const char* doc =
                sine ? (inverse ? "Inverse of dst of the same type, n and norm."
                                : "Discrete sine transform of type 1, 2, 3 or 4 over the axes.")
                     : (inverse ? "Inverse of dct of the same type, n and norm."
                                : "Discrete cosine transform of type 1, 2, 3 or 4 over the axes.");
            m.def(
                name,
                [sine, inverse, name](nb::handle x, nb::handle type, nb::handle n, nb::handle axis,
                                      nb::handle norm) {
                    NDArray a = array_arg(x, name);
                    auto t = static_cast<int>(int_arg(type, name, "type", "use 1, 2, 3 or 4"));
                    ff::AxesSpec spec = axes_arg(a, axis, n, name);
                    ff::Norm nm = norm_arg(norm, name);
                    return run(work_size(a, spec),
                               [&] { return ff::trig(a, spec, nm, t, sine, inverse); });
                },
                nb::arg("x").none(), nb::kw_only(), nb::arg("type").none() = 2,
                nb::arg("n").none() = nb::none(), nb::arg("axis").none() = -1,
                nb::arg("norm").none() = "backward", doc);
        }
    }
    for (bool real : {false, true}) {
        const char* name = real ? "rfft_frequencies" : "fft_frequencies";
        m.def(
            name,
            [real, name](nb::handle n_value, nb::handle spacing_value, nb::handle dtype) {
                std::int64_t n = int_arg(n_value, name, "n", "give the transform length");
                if (n < 1) {
                    throw ValueError(std::string(name) + ": n must be positive, got " +
                                     std::to_string(n) + "; give the transform length");
                }
                PyObject* s = spacing_value.ptr();
                if (PyBool_Check(s) || (!PyFloat_Check(s) && !PyLong_Check(s))) {
                    throw TypeError(std::string(name) + ": expected a float for 'spacing', got " +
                                    type_of(spacing_value) + "; give the sample spacing");
                }
                double spacing = nb::cast<double>(spacing_value);
                if (!(spacing > 0) || !std::isfinite(spacing)) {
                    throw ValueError(std::string(name) +
                                     ": spacing must be positive and finite; give the sample "
                                     "spacing");
                }
                DType d = dtype_arg(dtype, name, "dtype");
                if (d != DType::Float32 && d != DType::Float64) {
                    throw ValueError(
                        std::string(name) + ": dtype must be float32 or float64, got " +
                        std::string(info(d).name) + "; give dtype=\"float32\" or \"float64\"");
                }
                return ff::frequencies(n, spacing, d, real);
            },
            nb::arg("n").none(), nb::kw_only(), nb::arg("spacing").none() = 1.0,
            nb::arg("dtype").none() = "float64",
            real ? "The frequencies of an rfft of length n: k / (n spacing) for k <= n//2."
                 : "The frequencies of an fft of length n, in its output order.");
    }
    for (bool inverse : {false, true}) {
        const char* name = inverse ? "ifft_shift" : "fft_shift";
        m.def(
            name,
            [inverse, name](nb::handle x, nb::handle axis) {
                NDArray a = array_arg(x, name);
                ff::AxesSpec spec = axes_arg(a, axis, nb::none(), name);
                return run(a.size(), [&] { return ff::shift(a, spec.axes, inverse); });
            },
            nb::arg("x").none(), nb::kw_only(), nb::arg("axis").none() = -1,
            inverse ? "Inverse of fft_shift: the centred spectrum back to transform order."
                    : "Move the zero frequency to the centre along the axes.");
    }
    m.def(
        "next_fast_len",
        [](nb::handle n_value, nb::handle real) {
            std::int64_t n = int_arg(n_value, "next_fast_len", "n", "give the length to round up");
            if (!PyBool_Check(real.ptr())) {
                throw TypeError("next_fast_len: expected True or False for 'real', got " +
                                type_of(real) + "; give real=True for real-input transforms");
            }
            bool r = real.ptr() == Py_True;
            if (n < 1) {
                throw ValueError("next_fast_len: n must be positive, got " + std::to_string(n) +
                                 "; give a length of at least 1");
            }
            std::int64_t m = ff::next_fast_len(n, r);
            if (m < 0) {
                throw ValueError("next_fast_len: no length of at least " + std::to_string(n) +
                                 " with factors 2, 3, 5 and 7" + (r ? " that is even" : "") +
                                 " fits in int64; give n of at most " +
                                 std::to_string(ff::largest_fast_len(r)));
            }
            return m;
        },
        nb::arg("n").none(), nb::kw_only(), nb::arg("real").none() = false,
        "The smallest length >= n whose prime factors are 2, 3, 5 and 7 (even when real=True).");
}

} // namespace pyst::bind
