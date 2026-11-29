// SPDX-License-Identifier: MIT
/**
 * @file
 * The `pystat.fft` submodule: argument checking for axes, lengths, norms and the other options;
 * the transforms run without the GIL above a size threshold.
 */

#include <cmath>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "array/ndarray.hpp"
#include "base/error.hpp"
#include "bind/bindings.hpp"
#include "bind/call.hpp"
#include "bind/convert.hpp"
#include "fft/fft.hpp"

namespace pyst::bind {

namespace {

namespace ff = pyst::fft;

/** A data argument of a transform: an array of numbers. */
const NDArray& transform_arg(nb::handle value, const char* function) {
    const NDArray& a = array_arg(value, function, "x");
    if (a.dtype() == DType::String) {
        throw TypeError(std::string(function) +
                        ": transforms are not defined for strings; convert the values with "
                        "x.astype(pyst.float64) first");
    }
    return a;
}

/** axis (an int or a tuple of ints) and n (None, an int, or a tuple with one length per axis).
 */
ff::AxesSpec transform_axes(const NDArray& x, nb::handle axis, nb::handle n, const char* function) {
    ff::AxesSpec spec;
    spec.axes = axes_arg(axis, x.ndim(), function);
    auto one_n = [&](nb::handle h) {
        std::int64_t v = index_arg(h, function, "n");
        if (v < 1) {
            throw ValueError(std::string(function) + ": n must be positive, got " +
                             std::to_string(v) + "; give a length of at least 1");
        }
        return v;
    };
    if (n.is_none()) {
        spec.n.assign(spec.axes.size(), -1);
    } else if (PyTuple_Check(n.ptr())) {
        nb::tuple t = nb::borrow<nb::tuple>(n);
        if (t.size() != spec.axes.size()) {
            throw ValueError(std::string(function) + ": 'n' has " + std::to_string(t.size()) +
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
    std::string name = choice_arg(value, function, "norm", {"backward", "ortho", "forward"});
    return name == "backward" ? ff::Norm::Backward
           : name == "ortho"  ? ff::Norm::Ortho
                              : ff::Norm::Forward;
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

} // namespace

void bind_fft(nb::module_& parent) {
    nb::module_ m = parent.def_submodule("fft", "Fourier and trigonometric transforms.");
    for (bool inverse : {false, true}) {
        const char* name = inverse ? "ifft" : "fft";
        def(
            m, name,
            [inverse, name](nb::handle x, nb::handle n, nb::handle axis, nb::handle norm) {
                const NDArray& a = transform_arg(x, name);
                ff::AxesSpec spec = transform_axes(a, axis, n, name);
                ff::Norm nm = norm_arg(norm, name);
                return maybe_without_gil(work_size(a, spec),
                                         [&] { return ff::fft(a, spec, nm, inverse); });
            },
            nb::arg("x"), nb::kw_only(), nb::arg("n") = nb::none(), nb::arg("axis") = -1,
            nb::arg("norm") = "backward",
            inverse ? "Inverse discrete Fourier transform over the given axes."
                    : "Discrete Fourier transform over the given axes (any length).");
    }
    def(
        m, "rfft",
        [](nb::handle x, nb::handle n, nb::handle axis, nb::handle norm) {
            const NDArray& a = transform_arg(x, "rfft");
            ff::AxesSpec spec = transform_axes(a, axis, n, "rfft");
            ff::Norm nm = norm_arg(norm, "rfft");
            return maybe_without_gil(work_size(a, spec), [&] { return ff::rfft(a, spec, nm); });
        },
        nb::arg("x"), nb::kw_only(), nb::arg("n") = nb::none(), nb::arg("axis") = -1,
        nb::arg("norm") = "backward",
        "Transform of real input: the n//2 + 1 non-redundant values along the last of `axis`.");
    def(
        m, "irfft",
        [](nb::handle x, nb::handle n, nb::handle axis, nb::handle norm) {
            const NDArray& a = transform_arg(x, "irfft");
            ff::AxesSpec spec = transform_axes(a, axis, n, "irfft");
            ff::Norm nm = norm_arg(norm, "irfft");
            return maybe_without_gil(2 * work_size(a, spec),
                                     [&] { return ff::irfft(a, spec, nm); });
        },
        nb::arg("x"), nb::kw_only(), nb::arg("n") = nb::none(), nb::arg("axis") = -1,
        nb::arg("norm") = "backward",
        "Inverse of rfft: real output of length n (default 2 (m - 1)) along the last of `axis`.");
    for (bool sine : {false, true}) {
        for (bool inverse : {false, true}) {
            const char* name = sine ? (inverse ? "idst" : "dst") : (inverse ? "idct" : "dct");
            const char* doc =
                sine ? (inverse ? "Inverse of dst of the same type, n and norm."
                                : "Discrete sine transform of type 1, 2, 3 or 4 over the axes.")
                     : (inverse ? "Inverse of dct of the same type, n and norm."
                                : "Discrete cosine transform of type 1, 2, 3 or 4 over the axes.");
            def(
                m, name,
                [sine, inverse, name](nb::handle x, nb::handle type, nb::handle n, nb::handle axis,
                                      nb::handle norm) {
                    const NDArray& a = transform_arg(x, name);
                    auto t = static_cast<int>(index_arg(type, name, "type"));
                    ff::AxesSpec spec = transform_axes(a, axis, n, name);
                    ff::Norm nm = norm_arg(norm, name);
                    return maybe_without_gil(work_size(a, spec), [&] {
                        return ff::trig(a, spec, nm, t, sine, inverse);
                    });
                },
                nb::arg("x"), nb::kw_only(), nb::arg("type") = 2, nb::arg("n") = nb::none(),
                nb::arg("axis") = -1, nb::arg("norm") = "backward", doc);
        }
    }
    for (bool real : {false, true}) {
        const char* name = real ? "rfft_frequencies" : "fft_frequencies";
        def(
            m, name,
            [real, name](nb::handle n_value, nb::handle spacing_value, nb::handle dtype) {
                std::int64_t n = index_arg(n_value, name, "n");
                if (n < 1) {
                    throw ValueError(std::string(name) + ": n must be positive, got " +
                                     std::to_string(n) + "; give the transform length");
                }
                double spacing = float_arg(spacing_value, name, "spacing");
                if (!(spacing > 0) || !std::isfinite(spacing)) {
                    throw ValueError(std::string(name) +
                                     ": spacing must be positive and finite; give the sample "
                                     "spacing");
                }
                DType d = dtype.is_none() ? DType::Float64 : dtype_arg(dtype, name, "dtype");
                if (d != DType::Float32 && d != DType::Float64) {
                    throw ValueError(
                        std::string(name) + ": dtype must be float32 or float64, got " +
                        std::string(info(d).name) + "; give dtype=\"float32\" or \"float64\"");
                }
                return ff::frequencies(n, spacing, d, real);
            },
            nb::arg("n"), nb::kw_only(), nb::arg("spacing") = 1.0, nb::arg("dtype") = nb::none(),
            real ? "The frequencies of an rfft of length n: k / (n spacing) for k <= n//2; "
                   "dtype=None gives float64."
                 : "The frequencies of an fft of length n, in its output order; dtype=None gives "
                   "float64.");
    }
    for (bool inverse : {false, true}) {
        const char* name = inverse ? "ifft_shift" : "fft_shift";
        def(
            m, name,
            [inverse, name](nb::handle x, nb::handle axis) {
                const NDArray& a = transform_arg(x, name);
                ff::AxesSpec spec = transform_axes(a, axis, nb::none(), name);
                return maybe_without_gil(a.size(),
                                         [&] { return ff::shift(a, spec.axes, inverse); });
            },
            nb::arg("x"), nb::kw_only(), nb::arg("axis") = -1,
            inverse ? "Inverse of fft_shift: the centred spectrum back to transform order."
                    : "Move the zero frequency to the centre along the axes.");
    }
    def(
        m, "next_fast_len",
        [](nb::handle n_value, nb::handle real) {
            std::int64_t n = index_arg(n_value, "next_fast_len", "n");
            bool r = bool_arg(real, "next_fast_len", "real");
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
        nb::arg("n"), nb::kw_only(), nb::arg("real") = false,
        "The smallest length >= n whose prime factors are 2, 3, 5 and 7 (even when real=True).");
}

} // namespace pyst::bind
