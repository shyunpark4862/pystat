// SPDX-License-Identifier: MIT
/**
 * @file
 * The `pystat.random` submodule: the generator, sampling primitives and quasi-random points.
 */

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "array/cast.hpp"
#include "array/ndarray.hpp"
#include "array/string_heap.hpp"
#include "base/error.hpp"
#include "bind/bindings.hpp"
#include "bind/call.hpp"
#include "bind/convert.hpp"
#include "random/generator.hpp"
#include "random/qmc.hpp"
#include "random/sample.hpp"

namespace pyst::bind {

namespace {

using random::Draws;
using random::Generator;

/** Probabilities must sum to one within this relative tolerance (they are then normalized). */
const double kProbabilityTolerance = std::sqrt(DBL_EPSILON);

/** The 64-bit words of a non-negative Python int, least significant first (at least one). */
std::vector<std::uint64_t> int_words(nb::handle value, const char* name) {
    PyObject* o = value.ptr();
    if (PyBool_Check(o) || !PyLong_Check(o)) {
        throw TypeError(std::string(name) +
                        ": a seed must be a non-negative int or a sequence of them, got " +
                        type_of(value) + "; pass an int such as 12345");
    }
    if (PyObject_RichCompareBool(o, nb::int_(0).ptr(), Py_LT) == 1) {
        throw ValueError(std::string(name) +
                         ": a seed must not be negative; pass an int of 0 or more");
    }
    Py_ssize_t bytes = PyLong_AsNativeBytes(
        o, nullptr, 0, Py_ASNATIVEBYTES_LITTLE_ENDIAN | Py_ASNATIVEBYTES_UNSIGNED_BUFFER);
    if (bytes < 0) {
        throw nb::python_error();
    }
    std::size_t count = std::max<std::size_t>(1, (static_cast<std::size_t>(bytes) + 7) / 8);
    std::vector<std::uint64_t> words(count, 0);
    if (PyLong_AsNativeBytes(o, words.data(), static_cast<Py_ssize_t>(count * 8),
                             Py_ASNATIVEBYTES_LITTLE_ENDIAN | Py_ASNATIVEBYTES_UNSIGNED_BUFFER) <
        0) {
        throw nb::python_error();
    }
    // Drop high zero words so that the word count depends on the value only.
    while (words.size() > 1 && words.back() == 0) {
        words.pop_back();
    }
    return words;
}

random::Key seed_key(nb::handle seed, const char* name) {
    if (seed.is_none()) {
        return random::entropy_key();
    }
    if (PyList_Check(seed.ptr()) || PyTuple_Check(seed.ptr())) {
        std::vector<std::uint64_t> all;
        for (nb::handle item : sequence_arg(seed, name, "seed")) {
            std::vector<std::uint64_t> w = int_words(item, name);
            all.push_back(w.size());
            all.insert(all.end(), w.begin(), w.end());
        }
        return random::key_from_words(all, 1);
    }
    return random::key_from_words(int_words(seed, name), 0);
}

/** The output shape, or no value for a scalar result (shape None or ()). */
std::optional<Shape> out_shape(nb::handle shape, const char* name) {
    if (shape.is_none()) {
        return std::nullopt;
    }
    Shape s = shape_arg(shape, name);
    shape_size(s, name);
    if (s.empty()) {
        return std::nullopt;
    }
    return s;
}

/** A C-contiguous int64 copy of an integer array or Python int, or TypeError. */
NDArray int64_operand(nb::handle v, const char* name, const char* parameter) {
    if (const NDArray* given = array_ptr(v)) {
        const NDArray& a = *given;
        DType d = a.dtype();
        if (d != DType::UInt8 && d != DType::Int32 && d != DType::Int64) {
            throw TypeError(std::string(name) + ": '" + parameter +
                            "' must be an int or an integer array, got dtype " +
                            std::string(info(d).name) + "; convert with " + parameter +
                            ".astype(pyst.int64)");
        }
        WarningFlags widening; // Widening to int64 is exact.
        return cast(a, DType::Int64, widening);
    }
    std::int64_t x = index_arg(v, name, parameter);
    NDArray out = NDArray::allocate(DType::Int64, {});
    *reinterpret_cast<std::int64_t*>(out.data()) = x;
    return out;
}

/** `a` broadcast to `shape` as a contiguous array (a scalar stays one element). */
NDArray broadcast_to(const NDArray& a, const Shape& shape) {
    if (a.size() == 1 && a.ndim() == 0) {
        return a;
    }
    NDArray out = NDArray::allocate(a.dtype(), shape);
    copy_into(a, out);
    return out;
}

/**
 * Copy `count` units of `size` bytes from src[idx[k] * size] to dst[k * size]: word copies for the
 * sizes of an element, memcpy otherwise; in parallel blocks when there are many (each unit is
 * written once, so the blocks do not change the result).
 */
void gather_units(char* dst, const char* src, const std::int64_t* idx, std::int64_t count,
                  std::int64_t size) {
    auto range = [&](std::int64_t lo, std::int64_t hi) {
        if (size == 1 || size == 4 || size == 8 || size == 16) {
            with_item_word(size, [&]<class W>() {
                auto* d = reinterpret_cast<W*>(dst);
                const auto* s = reinterpret_cast<const W*>(src);
                for (std::int64_t k = lo; k < hi; ++k) {
                    std::memcpy(d + k, s + idx[k], sizeof(W));
                }
            });
            return;
        }
        for (std::int64_t k = lo; k < hi; ++k) {
            std::memcpy(dst + k * size, src + idx[k] * size, static_cast<std::size_t>(size));
        }
    };
    // Blocks and the serial threshold count bytes, in units of 8-byte elements.
    std::int64_t unit = std::max<std::int64_t>(size, 1);
    parallel_blocks(
        count, std::max<std::int64_t>(1, kBlockElements * 8 / unit),
        [&](std::int64_t, std::int64_t begin, std::int64_t end) { range(begin, end); },
        (kSerialElements * 8 + unit - 1) / unit);
}

/** Rows of `a` (along axis 0) at `rows`, giving shape `lead + a.shape[1:]`. */
NDArray take_rows(const NDArray& a, const std::int64_t* rows, std::int64_t count, const Shape& lead,
                  const char* name) {
    NDArray c = a.c_contiguous() ? a : a.copy();
    Shape shape = lead;
    shape.insert(shape.end(), a.shape().begin() + 1, a.shape().end());
    NDArray out = NDArray::allocate(a.dtype(), shape, false, false, name);
    out.share_strings(c);
    std::int64_t extent = a.shape()[0];
    std::int64_t row_bytes = extent == 0 ? 0 : c.size() / extent * c.itemsize();
    gather_units(out.data(), c.data(), rows, count, row_bytes);
    return out;
}

nb::object uniform(nb::handle shape, nb::handle dtype, nb::handle rng) {
    const char* name = "uniform";
    DType d = dtype.is_none() ? DType::Float64 : dtype_arg(dtype, name, "dtype");
    if (d != DType::Float64 && d != DType::Float32) {
        throw ValueError(std::string(name) + ": 'dtype' must be float32 or float64, got " +
                         std::string(info(d).name) + "; pass dtype=\"float64\" or \"float32\"");
    }
    std::optional<Shape> s = out_shape(shape, name);
    Draws draws = generator_arg(rng, name).reserve();
    if (!s) {
        std::uint64_t w = draws.first(0);
        return d == DType::Float64 ? nb::cast(random::unit_double(w))
                                   : nb::cast(static_cast<double>(random::unit_float(w)));
    }
    NDArray out = NDArray::allocate(d, *s, false, false, name);
    maybe_without_gil(out.size(), [&] {
        if (d == DType::Float64) {
            random::fill_uniform(draws, out.size(), reinterpret_cast<double*>(out.data()));
        } else {
            random::fill_uniform(draws, out.size(), reinterpret_cast<float*>(out.data()));
        }
    });
    return to_python(std::move(out));
}

nb::object integers(nb::handle low, nb::handle high, nb::handle shape, nb::handle dtype,
                    nb::handle rng) {
    const char* name = "integers";
    DType d = dtype.is_none() ? DType::Int64 : dtype_arg(dtype, name, "dtype");
    if (d != DType::UInt8 && d != DType::Int32 && d != DType::Int64) {
        throw ValueError(std::string(name) + ": 'dtype' must be uint8, int32 or int64, got " +
                         std::string(info(d).name) +
                         "; pass dtype=\"int64\", \"int32\" or \"uint8\"");
    }
    NDArray lo = int64_operand(low, name, "low");
    NDArray hi = int64_operand(high, name, "high");
    Shape bounds = broadcast_shapes(lo.shape(), hi.shape(), name);
    std::optional<Shape> s = out_shape(shape, name);
    if (!s && !bounds.empty()) {
        s = bounds;
    }
    Shape target = s.value_or(Shape{});
    if (s && broadcast_shapes(bounds, target, name) != target) {
        throw ValueError(std::string(name) + ": 'low' and 'high' do not broadcast to the shape " +
                         "given by 'shape'; pass a shape whose trailing extents match "
                         "theirs, or shape=None for their broadcast shape");
    }
    // Scalar bounds are read with step 0; arrays are broadcast to the result's shape.
    bool scalar_bounds = lo.ndim() == 0 && hi.ndim() == 0;
    NDArray lb = scalar_bounds ? lo : broadcast_to(lo, target);
    NDArray hb = scalar_bounds ? hi : broadcast_to(hi, target);
    std::int64_t n = s ? shape_size(target, name) : 1;
    std::int64_t ls = scalar_bounds || (lb.size() == 1 && lb.ndim() == 0) ? 0 : 1;
    std::int64_t hs = scalar_bounds || (hb.size() == 1 && hb.ndim() == 0) ? 0 : 1;
    const auto* lp = reinterpret_cast<const std::int64_t*>(lb.data());
    const auto* hp = reinterpret_cast<const std::int64_t*>(hb.data());
    std::int64_t min = d == DType::UInt8 ? 0 : d == DType::Int32 ? INT32_MIN : INT64_MIN;
    std::int64_t max = d == DType::UInt8 ? 255 : d == DType::Int32 ? INT32_MAX : INT64_MAX;
    std::int64_t checked = ls == 0 && hs == 0 ? std::min<std::int64_t>(n, 1) : n;
    for (std::int64_t i = 0; i < checked; ++i) {
        std::int64_t a = lp[i * ls];
        std::int64_t b = hp[i * hs];
        if (a >= b) {
            throw ValueError(std::string(name) + ": 'low' must be less than 'high', got " +
                             std::to_string(a) + " and " + std::to_string(b) +
                             "; the range is [low, high), so pass high=low+1 or more");
        }
        if (a < min || b - 1 > max) {
            throw ValueError(std::string(name) + ": the range [" + std::to_string(a) + ", " +
                             std::to_string(b) + ") does not fit in " + std::string(info(d).name) +
                             "; pass a wider dtype, for example dtype=\"int64\"");
        }
    }
    Draws draws = generator_arg(rng, name).reserve();
    if (!s) {
        auto base = static_cast<std::uint64_t>(*lp);
        std::uint64_t range = static_cast<std::uint64_t>(*hp) - base;
        return nb::int_(
            static_cast<std::int64_t>(base + random::bounded(draws, 0, draws.first(0), range)));
    }
    NDArray out = NDArray::allocate(d, *s, false, false, name);
    maybe_without_gil(n, [&] {
        if (d == DType::Int64) {
            random::fill_integers(draws, n, lp, ls, hp, hs,
                                  reinterpret_cast<std::int64_t*>(out.data()));
        } else if (d == DType::Int32) {
            random::fill_integers(draws, n, lp, ls, hp, hs,
                                  reinterpret_cast<std::int32_t*>(out.data()));
        } else {
            random::fill_integers(draws, n, lp, ls, hp, hs,
                                  reinterpret_cast<std::uint8_t*>(out.data()));
        }
    });
    return to_python(std::move(out));
}

NDArray permutation(nb::handle x, nb::handle axis, nb::handle independent, nb::handle rng) {
    const char* name = "permutation";
    bool each = bool_arg(independent, name, "independent");
    const NDArray* given = array_ptr(x);
    if (given == nullptr) {
        throw TypeError(std::string(name) + ": expected a pystat.ndarray for 'x', got " +
                        type_of(x) +
                        "; for a permutation of 0 .. n-1 write permutation(pyst.arange(0, n))");
    }
    const NDArray& a = *given;
    if (a.ndim() == 0) {
        throw ValueError(std::string(name) + ": 'x' must have at least one dimension; "
                                             "reshape it, for example x.reshape((1,))");
    }
    int ax = axis_arg(axis, a.ndim(), name);
    std::vector<int> order;
    if (!each) {
        order.push_back(ax);
    }
    for (int k = 0; k < a.ndim(); ++k) {
        if (k != ax) {
            order.push_back(k);
        }
    }
    if (each) {
        order.push_back(ax);
    }
    bool identity = true;
    for (std::size_t k = 0; k < order.size(); ++k) {
        identity = identity && order[k] == static_cast<int>(k);
    }
    // The permuted axis is moved first (or last for independent lanes); C-contiguous input in
    // that order is read in place.
    NDArray moved = identity && a.c_contiguous() ? a : a.transposed(order).copy();
    std::int64_t n = a.shape()[static_cast<std::size_t>(ax)];
    std::int64_t lanes = n == 0 ? 0 : a.size() / n;
    std::int64_t item = a.itemsize();
    NDArray out = NDArray::allocate(a.dtype(), moved.shape());
    out.share_strings(moved);
    Draws draws = generator_arg(rng, name).reserve();
    maybe_without_gil(a.size(), [&] {
        if (!each) {
            std::vector<std::int64_t> idx(static_cast<std::size_t>(n));
            random::random_order(draws, 0, n, idx.data());
            gather_units(out.data(), moved.data(), idx.data(), n, lanes * item);
            return;
        }
        // Every lane draws from its own place in the stream, so the blocks only split the work.
        std::int64_t per = std::max<std::int64_t>(1, kBlockElements / std::max<std::int64_t>(1, n));
        parallel_blocks(
            lanes, per,
            [&](std::int64_t, std::int64_t begin, std::int64_t end) {
                std::vector<std::int64_t> idx(static_cast<std::size_t>(n));
                for (std::int64_t lane = begin; lane < end; ++lane) {
                    random::random_order(draws, static_cast<std::uint64_t>(lane * n), n,
                                         idx.data());
                    gather_units(out.data() + lane * n * item, moved.data() + lane * n * item,
                                 idx.data(), n, item);
                }
            },
            1);
    });
    if (identity) {
        return out;
    }
    std::vector<int> inverse(order.size());
    for (std::size_t k = 0; k < order.size(); ++k) {
        inverse[static_cast<std::size_t>(order[k])] = static_cast<int>(k);
    }
    return out.transposed(inverse).copy();
}

/** Checked and normalized probabilities for `n` outcomes. */
std::vector<double> probabilities(nb::handle p, std::int64_t n, const char* name) {
    const NDArray& a = array_arg(p, name, "p");
    if (info(a.dtype()).kind == 'c' || a.dtype() == DType::String) {
        throw TypeError(std::string(name) + ": 'p' must hold real numbers, got dtype " +
                        std::string(info(a.dtype()).name) +
                        "; pass real probabilities, for example p.astype(pyst.float64)");
    }
    if (a.ndim() != 1 || a.shape()[0] != n) {
        throw ValueError(std::string(name) +
                         ": 'p' must be one-dimensional with one entry per "
                         "outcome (" +
                         std::to_string(n) + "); pass an array of shape (" + std::to_string(n) +
                         ",)");
    }
    // Integers widen to float64 (conventions section 2); the probabilities they can hold, 0 and
    // 1, and every float32 value convert exactly.
    WarningFlags widening;
    NDArray c = cast(a, DType::Float64, widening);
    const auto* values = reinterpret_cast<const double*>(c.data());
    std::vector<double> q(values, values + n);
    for (double value : q) {
        if (!(value >= 0) || !std::isfinite(value)) {
            throw ValueError(std::string(name) +
                             ": 'p' must hold finite non-negative probabilities; replace "
                             "negative, nan and inf entries before the call");
        }
    }
    // Compensated, so that the tolerance check does not depend on rounding of the sum.
    double sum = random::compensated_sum(q.data(), q.size());
    if (!(std::fabs(sum - 1.0) <= kProbabilityTolerance)) {
        throw ValueError(std::string(name) + ": 'p' must sum to 1, got " + std::to_string(sum) +
                         "; divide the weights by their sum");
    }
    for (double& v : q) {
        v /= sum;
    }
    return q;
}

nb::object choice(nb::handle a, nb::handle shape, nb::handle replace, nb::handle p,
                  nb::handle rng) {
    const char* name = "choice";
    bool with_replacement = bool_arg(replace, name, "replace");
    const NDArray* given = array_ptr(a);
    if (given == nullptr) {
        throw TypeError(std::string(name) + ": expected a pystat.ndarray for 'x', got " +
                        type_of(a) + "; to draw from 0 .. n-1 write choice(pyst.arange(0, n))");
    }
    const NDArray& source = *given;
    if (source.ndim() == 0) {
        throw ValueError(std::string(name) + ": 'x' must have at least one dimension; "
                                             "reshape it, for example x.reshape((1,))");
    }
    std::int64_t n = source.shape()[0];
    std::optional<Shape> s = out_shape(shape, name);
    std::int64_t count = s ? shape_size(*s, name) : 1;
    std::vector<double> q;
    if (!p.is_none()) {
        q = probabilities(p, n, name);
    }
    std::int64_t possible = n;
    if (!q.empty() && !with_replacement) {
        possible = std::count_if(q.begin(), q.end(), [](double v) { return v > 0; });
    }
    if (count > 0 && n == 0) {
        throw ValueError(std::string(name) +
                         ": cannot choose from an empty population; pass an array "
                         "with at least one element along axis 0");
    }
    if (!with_replacement && count > possible) {
        throw ValueError(std::string(name) + ": cannot take " + std::to_string(count) +
                         " samples without replacement from " + std::to_string(possible) +
                         (q.empty() ? " items" : " items with positive probability") +
                         "; pass replace=True or draw at most " + std::to_string(possible) +
                         " samples");
    }
    Draws draws = generator_arg(rng, name).reserve();
    NDArray idx = NDArray::allocate(DType::Int64, s.value_or(Shape{1}), false, false, name);
    auto* out = reinterpret_cast<std::int64_t*>(idx.data());
    maybe_without_gil(count, [&] {
        if (with_replacement && q.empty()) {
            std::int64_t zero = 0;
            random::fill_integers(draws, count, &zero, 0, &n, 0, out);
        } else if (with_replacement) {
            random::AliasTable t = random::alias_table(q.data(), n);
            random::fill_alias(draws, t, count, out);
        } else if (q.empty()) {
            random::random_order_prefix(draws, n, count, out);
        } else {
            random::weighted_order_prefix(draws, q.data(), n, count, out);
        }
    });
    NDArray rows = take_rows(source, out, count, s.value_or(Shape{}), name);
    if (!s && rows.ndim() == 0) {
        return element_to_python(rows.data(), rows.dtype(), rows.strings().get());
    }
    return to_python(std::move(rows));
}

nb::list spawn(nb::handle n, nb::handle rng) {
    std::int64_t count = index_arg(n, "spawn", "n");
    if (count < 0) {
        throw ValueError("spawn: 'n' must not be negative; pass n=0 or more");
    }
    nb::list out;
    for (Generator& g : generator_arg(rng, "spawn").spawn(static_cast<std::uint64_t>(count))) {
        out.append(nb::cast(std::move(g)));
    }
    return out;
}

/** An internal sampler: standard normal (0), exponential (1) or gamma (2). */
NDArray internal_sample(int kind, double shape_parameter, nb::handle shape, nb::handle rng,
                        const char* name) {
    Shape s = shape_arg(shape, name);
    Draws draws = generator_arg(rng, name).reserve();
    NDArray out = NDArray::allocate(DType::Float64, s, false, false, name);
    auto* o = reinterpret_cast<double*>(out.data());
    maybe_without_gil(out.size(), [&] {
        if (kind == 0) {
            random::fill_normal(draws, out.size(), o);
        } else if (kind == 1) {
            random::fill_exponential(draws, out.size(), o);
        } else {
            random::fill_gamma(draws, shape_parameter, out.size(), o);
        }
    });
    return out;
}

/** A float array of shape (n, dim) from the quasi-random arguments. */
std::pair<std::int64_t, std::int64_t> points_shape(nb::handle n, nb::handle dim, const char* name) {
    std::int64_t rows = index_arg(n, name, "n");
    std::int64_t cols = index_arg(dim, name, "dimensions");
    if (rows < 0) {
        throw ValueError(std::string(name) + ": 'n' must not be negative; pass n=0 or more");
    }
    if (cols < 1) {
        throw ValueError(std::string(name) +
                         ": 'dimensions' must be at least 1; pass dimensions=1 or "
                         "more");
    }
    return {rows, cols};
}

NDArray halton(nb::handle n, nb::handle dim, nb::handle scramble, nb::handle start,
               nb::handle rng) {
    const char* name = "halton";
    auto [rows, cols] = points_shape(n, dim, name);
    bool scrambled = bool_arg(scramble, name, "scramble");
    std::int64_t first = index_arg(start, name, "start");
    if (first < 0) {
        throw ValueError(std::string(name) + ": 'start' must not be negative; pass start=0 or "
                                             "more");
    }
    if (!scrambled && !rng.is_none()) {
        throw ValueError(std::string(name) +
                         ": rng applies to scramble=True only; leave it out for the unscrambled "
                         "sequence");
    }
    std::optional<Draws> draws;
    if (scrambled) {
        draws = generator_arg(rng, name).reserve();
    }
    NDArray out = NDArray::allocate(DType::Float64, {rows, cols}, false, false, name);
    maybe_without_gil(out.size(), [&] {
        random::halton(rows, cols, first, draws ? &*draws : nullptr,
                       reinterpret_cast<double*>(out.data()));
    });
    return out;
}

NDArray sobol(nb::handle n, nb::handle dim, nb::handle scramble, nb::handle start, nb::handle rng) {
    const char* name = "sobol";
    auto [rows, cols] = points_shape(n, dim, name);
    if (cols > random::sobol_max_dim()) {
        throw ValueError(std::string(name) + ": 'dimensions' must be at most " +
                         std::to_string(random::sobol_max_dim()) +
                         ", the dimensions with published direction numbers; use "
                         "halton for more dimensions");
    }
    bool scrambled = bool_arg(scramble, name, "scramble");
    std::int64_t first = index_arg(start, name, "start");
    if (first < 0) {
        throw ValueError(std::string(name) + ": 'start' must not be negative; pass start=0 or "
                                             "more");
    }
    if (!scrambled && !rng.is_none()) {
        throw ValueError(std::string(name) +
                         ": rng applies to scramble=True only; leave it out for the unscrambled "
                         "sequence");
    }
    std::optional<Draws> draws;
    if (scrambled) {
        draws = generator_arg(rng, name).reserve();
    }
    NDArray out = NDArray::allocate(DType::Float64, {rows, cols}, false, false, name);
    maybe_without_gil(out.size(), [&] {
        random::sobol(rows, cols, first, draws ? &*draws : nullptr,
                      reinterpret_cast<double*>(out.data()));
    });
    return out;
}

NDArray latin_hypercube(nb::handle n, nb::handle dim, nb::handle centered, nb::handle rng) {
    const char* name = "latin_hypercube";
    auto [rows, cols] = points_shape(n, dim, name);
    bool center = bool_arg(centered, name, "centered");
    Draws draws = generator_arg(rng, name).reserve();
    NDArray out = NDArray::allocate(DType::Float64, {rows, cols}, false, false, name);
    maybe_without_gil(out.size(), [&] {
        random::latin_hypercube(rows, cols, center, draws, reinterpret_cast<double*>(out.data()));
    });
    return out;
}

double discrepancy(nb::handle x, nb::handle method_value) {
    const char* name = "discrepancy";
    const NDArray& a = array_arg(x, name, "x");
    std::string method =
        choice_arg(method_value, name, "method", {"centered", "wrap_around", "mixture", "l2_star"});
    if (info(a.dtype()).kind == 'c' || a.dtype() == DType::String) {
        throw TypeError(std::string(name) + ": 'x' must hold real numbers, got dtype " +
                        std::string(info(a.dtype()).name) +
                        "; pass real points, for example x.astype(pyst.float64)");
    }
    if (a.ndim() != 2 || a.shape()[0] == 0 || a.shape()[1] == 0) {
        throw ValueError(std::string(name) +
                         ": 'x' must be a non-empty two-dimensional array of points (n, d); "
                         "pass one row per point, for example x.reshape((n, d))");
    }
    random::Discrepancy m{};
    if (method == "centered") {
        m = random::Discrepancy::Centered;
    } else if (method == "wrap_around") {
        m = random::Discrepancy::WrapAround;
    } else if (method == "mixture") {
        m = random::Discrepancy::Mixture;
    } else {
        m = random::Discrepancy::L2Star;
    }
    // Integers widen to float64 (conventions section 2); points in the unit cube, and every
    // float32 value, convert exactly.
    WarningFlags widening;
    NDArray c = cast(a, DType::Float64, widening);
    const auto* v = reinterpret_cast<const double*>(c.data());
    for (std::int64_t i = 0; i < c.size(); ++i) {
        if (!(v[i] >= 0.0 && v[i] <= 1.0)) {
            throw ValueError(std::string(name) + ": points must lie in the unit cube [0, 1]^d; "
                                                 "scale each column to [0, 1] first");
        }
    }
    double result = 0;
    maybe_without_gil(c.size() * a.shape()[0],
                      [&] { result = random::discrepancy(v, a.shape()[0], a.shape()[1], m); });
    return result;
}

} // namespace

random::Generator& generator_arg(nb::handle rng, const char* function) {
    if (rng.is_none()) {
        return random::default_generator();
    }
    if (!nb::isinstance<Generator>(rng)) {
        throw TypeError(std::string(function) + ": 'rng' must be a pystat.random.Generator, got " +
                        type_of(rng) + "; create one with pyst.random.Generator(seed)");
    }
    return nb::cast<Generator&>(rng);
}

void bind_random(nb::module_& parent) {
    nb::module_ m = parent.def_submodule("random", "Random numbers and quasi-random points.");

    nb::class_<Generator>(m, "Generator",
                          "A Philox4x64-10 random-number generator. It holds a key and a stream "
                          "position only; sampling functions take it as `rng=`.")
        .def(
            "__init__",
            [](Generator* g, nb::handle seed) {
                new (g) Generator(seed_key(seed, "Generator"), 0);
            },
            nb::arg("seed").none() = nb::none(),
            "Create a generator from a non-negative int or a sequence of them; `None` takes "
            "operating-system entropy.")
        .def("__copy__", [](const Generator& g) { return Generator(g); })
        .def(
            "__deepcopy__", [](const Generator& g, nb::handle) { return Generator(g); },
            nb::arg("memo"))
        .def("__getstate__",
             [](const Generator& g) {
                 return nb::make_tuple("pystat.random.Generator", 1, g.key()[0], g.key()[1],
                                       g.position());
             })
        .def("__setstate__",
             [](Generator* g, const nb::tuple& state) {
                 if (state.size() != 5 ||
                     nb::cast<std::string>(state[0]) != "pystat.random.Generator" ||
                     nb::cast<int>(state[1]) != 1) {
                     throw ValueError("Generator: unrecognized saved state; restore only states "
                                      "saved by pickle from a pystat Generator");
                 }
                 new (g) Generator(
                     {nb::cast<std::uint64_t>(state[2]), nb::cast<std::uint64_t>(state[3])},
                     nb::cast<std::uint64_t>(state[4]));
             })
        .def("__repr__", [](const Generator& g) {
            return "<pyst.random.Generator position=" + std::to_string(g.position()) + ">";
        });

    def(
        m, "seed",
        [](nb::handle value) {
            random::default_generator() = Generator(seed_key(value, "seed"), 0);
        },
        nb::arg("value"),
        "Replace the process-wide default generator with `Generator(value)`; `None` returns to "
        "fresh operating-system entropy.");
    def(m, "spawn", &spawn, nb::arg("n"), nb::kw_only(), nb::arg("rng") = nb::none(),
        "Return `n` statistically independent generators derived from `rng`.");
    def(m, "uniform", &uniform, nb::kw_only(), nb::arg("shape") = nb::none(),
        nb::arg("dtype") = nb::none(), nb::arg("rng") = nb::none(),
        "Return uniform floats on [0, 1): exact multiples of 2**-53 (2**-24 for float32). "
        "`shape=None` gives a Python float.");
    def(m, "integers", &integers, nb::arg("low"), nb::arg("high"), nb::kw_only(),
        nb::arg("shape") = nb::none(), nb::arg("dtype") = nb::none(), nb::arg("rng") = nb::none(),
        "Return unbiased integers in [low, high). `low` and `high` may be integer arrays that "
        "broadcast to `shape`.");
    def(m, "permutation", &permutation, nb::arg("x"), nb::kw_only(), nb::arg("axis") = nb::int_(-1),
        nb::arg("independent") = false, nb::arg("rng") = nb::none(),
        "Return a shuffled copy of an array along `axis`; `independent=True` shuffles every "
        "slice along `axis` separately.");
    def(m, "choice", &choice, nb::arg("x"), nb::kw_only(), nb::arg("shape") = nb::none(),
        nb::arg("replace") = true, nb::arg("p") = nb::none(), nb::arg("rng") = nb::none(),
        "Draw from the rows of an array, with or without replacement, optionally with "
        "probabilities `p`.");
    def(m, "sobol", &sobol, nb::arg("n"), nb::arg("dimensions"), nb::kw_only(),
        nb::arg("scramble") = true, nb::arg("start") = nb::int_(0), nb::arg("rng") = nb::none(),
        "Return n Sobol points in [0, 1)^dimensions (Joe-Kuo direction numbers, up to 21201 "
        "dimensions), starting at index `start`; `scramble=True` applies nested scrambling "
        "drawn from `rng`.");
    def(m, "halton", &halton, nb::arg("n"), nb::arg("dimensions"), nb::kw_only(),
        nb::arg("scramble") = true, nb::arg("start") = nb::int_(0), nb::arg("rng") = nb::none(),
        "Return n Halton points in [0, 1)^dimensions, starting at index `start`; `scramble=True` "
        "applies random digit permutations drawn from `rng`.");
    def(m, "latin_hypercube", &latin_hypercube, nb::arg("n"), nb::arg("dimensions"), nb::kw_only(),
        nb::arg("centered") = false, nb::arg("rng") = nb::none(),
        "Return a Latin hypercube sample of n points in [0, 1)^dimensions: one point in each of n "
        "strata per coordinate.");
    def(m, "discrepancy", &discrepancy, nb::arg("x"), nb::kw_only(), nb::arg("method") = "centered",
        "Return the L2 discrepancy of the points `x` (shape (n, d)) in the unit cube: "
        "'centered', 'wrap_around', 'mixture' or 'l2_star'.");

    def(
        m, "_standard_normal",
        [](nb::handle shape, nb::handle rng) {
            return internal_sample(0, 0, shape, rng, "_standard_normal");
        },
        nb::arg("shape"), nb::kw_only(), nb::arg("rng") = nb::none(),
        "Internal: standard normal values from the ziggurat kernel.");
    def(
        m, "_standard_exponential",
        [](nb::handle shape, nb::handle rng) {
            return internal_sample(1, 0, shape, rng, "_standard_exponential");
        },
        nb::arg("shape"), nb::kw_only(), nb::arg("rng") = nb::none(),
        "Internal: standard exponential values from the ziggurat kernel.");
    def(
        m, "_standard_gamma",
        [](nb::handle a_value, nb::handle shape, nb::handle rng) {
            double a = float_arg(a_value, "_standard_gamma", "a");
            if (!(a > 0) || !std::isfinite(a)) {
                throw ValueError("_standard_gamma: the shape parameter must be positive and "
                                 "finite; pass a > 0");
            }
            return internal_sample(2, a, shape, rng, "_standard_gamma");
        },
        nb::arg("a"), nb::arg("shape"), nb::kw_only(), nb::arg("rng") = nb::none(),
        "Internal: gamma values with shape `a` and scale 1.");
    def(
        m, "_philox",
        [](nb::handle counter_value, nb::handle key_value) {
            auto words = [](nb::handle value, const char* parameter) {
                std::vector<std::uint64_t> out;
                for (nb::handle h : sequence_arg(value, "_philox", parameter)) {
                    out.push_back(nb::cast<std::uint64_t>(h));
                }
                return out;
            };
            std::vector<std::uint64_t> counter = words(counter_value, "counter");
            std::vector<std::uint64_t> key = words(key_value, "key");
            if (counter.size() != 4 || key.size() != 2) {
                throw ValueError("_philox: expected four counter words and two key words; "
                                 "pass lists of four and two ints");
            }
            random::Block b =
                random::philox({counter[0], counter[1], counter[2], counter[3]}, {key[0], key[1]});
            return std::vector<std::uint64_t>(b.begin(), b.end());
        },
        nb::arg("counter"), nb::arg("key"), "Internal: one Philox4x64-10 block.");
}

} // namespace pyst::bind
