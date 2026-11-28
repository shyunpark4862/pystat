// SPDX-License-Identifier: MIT
/**
 * @file
 * The `pystat.fft` submodule: argument checking for axes, lengths and norms.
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

NDArray array_arg(nb::handle value, const char* function) {
    if (!nb::isinstance<NDArray>(value)) {
        throw TypeError(std::string(function) + ": expected pystat.ndarray for 'x', got " +
                        nb::type_name(value.type()).c_str() + "; convert with pyst.array(x)");
    }
    NDArray a = nb::cast<NDArray>(value);
    if (a.dtype() == DType::String) {
        throw TypeError(std::string(function) + ": transforms are not defined for strings");
    }
    return a;
}

/** axes (an int or a tuple of ints) and n (None, an int, or a tuple of the same length). */
ff::AxesSpec axes_arg(const NDArray& x, nb::handle axes, nb::handle n, const char* function) {
    ff::AxesSpec spec;
    int nd = x.ndim();
    auto one_axis = [&](nb::handle h) {
        std::int64_t a = index_arg(h, function, "axes");
        std::int64_t b = a < 0 ? a + nd : a;
        if (b < 0 || b >= nd) {
            throw ValueError(std::string(function) + ": axis " + std::to_string(a) +
                             " is out of range for " + std::to_string(nd) + " dimensions");
        }
        return static_cast<int>(b);
    };
    if (nb::isinstance<nb::tuple>(axes)) {
        for (nb::handle h : nb::borrow<nb::tuple>(axes)) {
            spec.axes.push_back(one_axis(h));
        }
    } else {
        spec.axes.push_back(one_axis(axes));
    }
    std::set<int> seen(spec.axes.begin(), spec.axes.end());
    if (seen.size() != spec.axes.size()) {
        throw ValueError(std::string(function) + ": axes must not repeat");
    }
    auto one_n = [&](nb::handle h) {
        std::int64_t v = index_arg(h, function, "n");
        if (v < 1) {
            throw ValueError(std::string(function) + ": n must be positive");
        }
        return v;
    };
    if (n.is_none()) {
        spec.n.assign(spec.axes.size(), -1);
    } else if (nb::isinstance<nb::tuple>(n)) {
        nb::tuple t = nb::borrow<nb::tuple>(n);
        if (nb::len(t) != spec.axes.size()) {
            throw ValueError(std::string(function) + ": n must have one entry per axis");
        }
        for (nb::handle h : t) {
            spec.n.push_back(one_n(h));
        }
    } else {
        if (spec.axes.size() != 1) {
            throw ValueError(std::string(function) + ": give n as a tuple, one entry per axis");
        }
        spec.n.push_back(one_n(n));
    }
    return spec;
}

} // namespace

void bind_fft(nb::module_& parent) {
    nb::module_ m = parent.def_submodule("fft", "Fourier and trigonometric transforms.");
    for (bool inverse : {false, true}) {
        const char* name = inverse ? "ifft" : "fft";
        m.def(
            name,
            [inverse, name](nb::handle x, nb::handle n, nb::handle axes, const std::string& norm) {
                NDArray a = array_arg(x, name);
                return nb::cast(
                    ff::fft(a, axes_arg(a, axes, n, name), ff::parse_norm(norm, name), inverse));
            },
            nb::arg("x"), nb::kw_only(), nb::arg("n") = nb::none(), nb::arg("axes") = -1,
            nb::arg("norm") = "backward",
            inverse ? "Inverse discrete Fourier transform over the given axes."
                    : "Discrete Fourier transform over the given axes (any length).");
    }
    m.def(
        "rfft",
        [](nb::handle x, nb::handle n, nb::handle axes, const std::string& norm) {
            NDArray a = array_arg(x, "rfft");
            return nb::cast(
                ff::rfft(a, axes_arg(a, axes, n, "rfft"), ff::parse_norm(norm, "rfft")));
        },
        nb::arg("x"), nb::kw_only(), nb::arg("n") = nb::none(), nb::arg("axes") = -1,
        nb::arg("norm") = "backward",
        "Transform of real input: the n//2 + 1 non-redundant values along the last of `axes`.");
    m.def(
        "irfft",
        [](nb::handle x, nb::handle n, nb::handle axes, const std::string& norm) {
            NDArray a = array_arg(x, "irfft");
            return nb::cast(
                ff::irfft(a, axes_arg(a, axes, n, "irfft"), ff::parse_norm(norm, "irfft")));
        },
        nb::arg("x"), nb::kw_only(), nb::arg("n") = nb::none(), nb::arg("axes") = -1,
        nb::arg("norm") = "backward",
        "Inverse of rfft: real output of length n (default 2 (m - 1)) along the last of `axes`.");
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
                [sine, inverse, name](nb::handle x, nb::handle type, nb::handle n, nb::handle axes,
                                      const std::string& norm) {
                    NDArray a = array_arg(x, name);
                    auto t = static_cast<int>(index_arg(type, name, "type"));
                    return nb::cast(ff::trig(a, axes_arg(a, axes, n, name),
                                             ff::parse_norm(norm, name), t, sine, inverse));
                },
                nb::arg("x"), nb::kw_only(), nb::arg("type") = 2, nb::arg("n") = nb::none(),
                nb::arg("axes") = -1, nb::arg("norm") = "backward", doc);
        }
    }
    for (bool real : {false, true}) {
        const char* name = real ? "rfftfreq" : "fftfreq";
        m.def(
            name,
            [real, name](nb::handle n_value, double spacing, nb::handle dtype) {
                std::int64_t n = index_arg(n_value, name, "n");
                if (n < 1) {
                    throw ValueError(std::string(name) + ": n must be positive");
                }
                if (!(spacing > 0) || !std::isfinite(spacing)) {
                    throw ValueError(std::string(name) + ": spacing must be positive and finite");
                }
                DType d = dtype_arg(dtype, name, "dtype");
                if (d != DType::Float32 && d != DType::Float64) {
                    throw TypeError(std::string(name) + ": dtype must be float32 or float64");
                }
                return ff::frequencies(n, spacing, d, real);
            },
            nb::arg("n"), nb::kw_only(), nb::arg("spacing") = 1.0, nb::arg("dtype") = "float64",
            real ? "The frequencies of an rfft of length n: k / (n spacing) for k <= n//2."
                 : "The frequencies of an fft of length n, in its output order.");
    }
    for (bool inverse : {false, true}) {
        const char* name = inverse ? "ifftshift" : "fftshift";
        m.def(
            name,
            [inverse, name](nb::handle x, nb::handle axes) {
                NDArray a = array_arg(x, name);
                ff::AxesSpec spec = axes_arg(a, axes, nb::none(), name);
                return ff::shift(a, spec.axes, inverse);
            },
            nb::arg("x"), nb::kw_only(), nb::arg("axes") = -1,
            inverse ? "Inverse of fftshift: the centred spectrum back to transform order."
                    : "Move the zero frequency to the centre along the axes.");
    }
    m.def(
        "next_fast_len",
        [](std::int64_t n, nb::handle real) {
            if (!PyBool_Check(real.ptr())) {
                throw TypeError("next_fast_len: 'real' must be True or False");
            }
            if (n < 1) {
                throw ValueError("next_fast_len: n must be positive");
            }
            return ff::next_fast_len(n, real.ptr() == Py_True);
        },
        nb::arg("n"), nb::kw_only(), nb::arg("real") = false,
        "The smallest length >= n whose prime factors are 2, 3, 5 and 7 (even when real=True).");
}

} // namespace pyst::bind
