// SPDX-License-Identifier: MIT
/**
 * @file
 * Reduction and scan kernels.
 */

#include "array/reduce.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <string_view>
#include <type_traits>
#include <utility>

#include "array/cast.hpp"
#include "array/iterate.hpp"
#include "array/string_heap.hpp"
#include "base/error.hpp"
#include "base/thread_pool.hpp"

namespace pyst {

namespace {

template <class T>
inline constexpr bool is_complex_v = false;
template <class T>
inline constexpr bool is_complex_v<std::complex<T>> = true;

/** Elements of one chunk of a row; chunks are the unit of parallel work and of combination. */
constexpr std::int64_t kChunk = 8192;

template <class F>
decltype(auto) visit(DType d, F&& f) {
    switch (d) {
    case DType::Bool:
        return f.template operator()<bool>();
    case DType::UInt8:
        return f.template operator()<std::uint8_t>();
    case DType::Int32:
        return f.template operator()<std::int32_t>();
    case DType::Int64:
        return f.template operator()<std::int64_t>();
    case DType::Float32:
        return f.template operator()<float>();
    case DType::Float64:
        return f.template operator()<double>();
    case DType::Complex64:
        return f.template operator()<std::complex<float>>();
    case DType::Complex128:
    case DType::String:
        break;
    }
    return f.template operator()<std::complex<double>>();
}

/** Accumulator of sums and products: int64 for integers, double precision for floating types. */
template <class T>
struct Acc {
    using type =
        std::conditional_t<is_complex_v<T>, std::complex<double>,
                           std::conditional_t<std::is_floating_point_v<T>, double, std::int64_t>>;
};
template <class T>
using acc_t = typename Acc<T>::type;

template <class T>
bool is_nan(T v) {
    if constexpr (is_complex_v<T>) {
        return std::isnan(v.real()) || std::isnan(v.imag());
    } else if constexpr (std::is_floating_point_v<T>) {
        return std::isnan(v);
    } else {
        return false;
    }
}

template <class A>
A wrap_mul(A x, A y) {
    if constexpr (std::is_same_v<A, std::int64_t>) {
        return static_cast<A>(static_cast<std::uint64_t>(x) * static_cast<std::uint64_t>(y));
    } else {
        return x * y;
    }
}

template <class A>
A wrap_add(A x, A y) {
    if constexpr (std::is_same_v<A, std::int64_t>) {
        return static_cast<A>(static_cast<std::uint64_t>(x) + static_cast<std::uint64_t>(y));
    } else {
        return x + y;
    }
}

/**
 * Pairwise combination of map(p[0..n)) with `op`: eight running partial results for runs up to
 * 128 elements, halves above. The grouping depends only on n, so results are reproducible.
 */
template <class A, class T, class Map, class Op>
A pairwise(const T* p, std::int64_t n, A identity, Map map, Op op) {
    if (n < 8) {
        A s = identity;
        for (std::int64_t i = 0; i < n; ++i) {
            s = op(s, map(p[i]));
        }
        return s;
    }
    if (n <= 128) {
        A r[8];
        for (int k = 0; k < 8; ++k) {
            r[k] = map(p[k]);
        }
        std::int64_t i = 8;
        for (; i + 8 <= n; i += 8) {
            for (int k = 0; k < 8; ++k) {
                r[k] = op(r[k], map(p[i + k]));
            }
        }
        A s = op(op(op(r[0], r[1]), op(r[2], r[3])), op(op(r[4], r[5]), op(r[6], r[7])));
        for (; i < n; ++i) {
            s = op(s, map(p[i]));
        }
        return s;
    }
    std::int64_t half = n / 2;
    half -= half % 8;
    return op(pairwise<A>(p, half, identity, map, op),
              pairwise<A>(p + half, n - half, identity, map, op));
}

/** x arranged as a contiguous (rows, cols) array: kept axes outside, reduced axes inside. */
struct Arranged {
    NDArray data;
    std::int64_t rows = 1;
    std::int64_t cols = 1;
    Shape kept;
};

Arranged arrange(const NDArray& x, const std::vector<int>& axes) {
    std::vector<bool> reduced(static_cast<std::size_t>(x.ndim()), axes.empty());
    for (int a : axes) {
        reduced[static_cast<std::size_t>(a)] = true;
    }
    std::vector<int> order;
    Arranged r;
    for (int d = 0; d < x.ndim(); ++d) {
        if (!reduced[static_cast<std::size_t>(d)]) {
            order.push_back(d);
            r.kept.push_back(x.shape()[static_cast<std::size_t>(d)]);
            r.rows *= x.shape()[static_cast<std::size_t>(d)];
        }
    }
    for (int d = 0; d < x.ndim(); ++d) {
        if (reduced[static_cast<std::size_t>(d)]) {
            order.push_back(d);
            r.cols *= x.shape()[static_cast<std::size_t>(d)];
        }
    }
    NDArray view = x.transposed(order);
    // TODO: reduce strided views in place instead of through a contiguous copy; an optimization
    // of the benchmark cycle.
    r.data = view.c_contiguous() ? view : view.copy();
    return r;
}

Shape result_shape(const NDArray& x, const std::vector<int>& axes, bool keepdims,
                   const Shape& kept) {
    if (!keepdims) {
        return kept;
    }
    Shape s = x.shape();
    for (std::size_t d = 0; d < s.size(); ++d) {
        if (axes.empty() ||
            std::find(axes.begin(), axes.end(), static_cast<int>(d)) != axes.end()) {
            s[d] = 1;
        }
    }
    return s;
}

/**
 * Evaluate `chunk(row, begin, end)` for every chunk of every row in parallel, then
 * `finish(row, partials, count)` for every row. Work splits depend on rows and cols only.
 */
template <class P, class ChunkFn, class FinishFn>
void per_row(std::int64_t rows, std::int64_t cols, ChunkFn chunk, FinishFn finish) {
    std::int64_t chunks = cols == 0 ? 1 : (cols + kChunk - 1) / kChunk;
    std::int64_t tasks = rows * chunks;
    std::vector<P> partial(static_cast<std::size_t>(tasks));
    std::int64_t per_task = std::max<std::int64_t>(1, std::min(cols, kChunk));
    std::int64_t tasks_per_block = rows * cols < kSerialElements
                                       ? tasks
                                       : std::max<std::int64_t>(1, kBlockElements / per_task);
    std::int64_t blocks = tasks == 0 ? 0 : (tasks + tasks_per_block - 1) / tasks_per_block;
    parallel_for(blocks, [&](std::int64_t b) {
        std::int64_t last = std::min(tasks, (b + 1) * tasks_per_block);
        for (std::int64_t t = b * tasks_per_block; t < last; ++t) {
            std::int64_t row = t / chunks, c = t % chunks;
            partial[static_cast<std::size_t>(t)] =
                chunk(row, c * kChunk, std::min(cols, (c + 1) * kChunk));
        }
    });
    std::int64_t row_block =
        std::max<std::int64_t>(1, kBlockElements / std::max<std::int64_t>(1, chunks));
    parallel_for((rows + row_block - 1) / row_block, [&](std::int64_t b) {
        std::int64_t last = std::min(rows, (b + 1) * row_block);
        for (std::int64_t row = b * row_block; row < last; ++row) {
            finish(row, partial.data() + row * chunks, chunks);
        }
    });
}

template <class A, class Op>
A combine_pairwise(const A* p, std::int64_t n, A identity, Op op) {
    return pairwise<A>(p, n, identity, [](A v) { return v; }, op);
}

template <class T>
void store(char* base, std::int64_t index, T v) {
    std::memcpy(base + index * static_cast<std::int64_t>(sizeof(T)), &v, sizeof(T));
}

DType sum_dtype(DType d) {
    switch (d) {
    case DType::Bool:
    case DType::UInt8:
    case DType::Int32:
    case DType::Int64:
        return DType::Int64;
    default:
        return d;
    }
}

DType mean_dtype(DType d) {
    switch (d) {
    case DType::Bool:
    case DType::UInt8:
    case DType::Int32:
    case DType::Int64:
        return DType::Float64;
    default:
        return d;
    }
}

DType real_dtype(DType d) {
    if (d == DType::Complex64) {
        return DType::Float32;
    }
    if (d == DType::Complex128) {
        return DType::Float64;
    }
    return d;
}

NDArray prepare(const Shape& shape, DType dtype, const NDArray* out, const std::string& name) {
    if (out == nullptr) {
        return NDArray::allocate(dtype, shape);
    }
    if (out->shape() != shape || out->dtype() != dtype) {
        throw ValueError(name + ": out must have the result's shape and dtype " +
                         std::string(info(dtype).name));
    }
    if (!out->writeable()) {
        throw ValueError(name + ": out is read-only");
    }
    return *out;
}

/** Write a contiguous result into a possibly strided `out`. */
NDArray deliver(const NDArray& contiguous, NDArray target) {
    if (target.buffer() != contiguous.buffer()) {
        copy_into(contiguous, target);
    }
    return target;
}

template <class T>
bool any_nan(const Arranged& a) {
    if constexpr (std::is_floating_point_v<T> || is_complex_v<T>) {
        const T* p = reinterpret_cast<const T*>(a.data.data());
        std::int64_t n = a.rows * a.cols;
        for (std::int64_t i = 0; i < n; ++i) {
            if (is_nan(p[i])) {
                return true;
            }
        }
    }
    return false;
}

} // namespace

std::vector<int> normalize_axes(const std::vector<std::int64_t>& axes, int ndim,
                                const std::string& name) {
    std::vector<int> out;
    for (std::int64_t a : axes) {
        std::int64_t b = a < 0 ? a + ndim : a;
        if (b < 0 || b >= ndim) {
            throw ValueError(name + ": axis " + std::to_string(a) + " is out of range for " +
                             std::to_string(ndim) + " dimensions");
        }
        if (std::find(out.begin(), out.end(), static_cast<int>(b)) != out.end()) {
            throw ValueError(name + ": axis " + std::to_string(a) + " appears more than once");
        }
        out.push_back(static_cast<int>(b));
    }
    std::sort(out.begin(), out.end());
    return out;
}

namespace {

/** min, max, argmin and argmax of strings: code-point order, the first of equal values. */
NDArray reduce_strings(Reduce op, const NDArray& x_in, const ReduceOptions& o,
                       const std::string& name) {
    if (op != Reduce::Min && op != Reduce::Max && op != Reduce::ArgMin && op != Reduce::ArgMax) {
        throw TypeError(name +
                        ": not defined for dtype string; strings support min, max, argmin and "
                        "argmax among the reductions");
    }
    if (o.weights != nullptr) {
        throw ValueError(name + ": weights are not accepted");
    }
    Arranged a = arrange(x_in, o.axes);
    Shape shape = result_shape(x_in, o.axes, o.keepdims, a.kept);
    if (a.cols == 0 && a.rows > 0) {
        throw ValueError(name + ": the input is empty along the reduced axes");
    }
    bool arg = op == Reduce::ArgMin || op == Reduce::ArgMax;
    bool want_max = op == Reduce::Max || op == Reduce::ArgMax;
    const auto* e = reinterpret_cast<const StringElement*>(a.data.data());
    const StringHeap* heap = a.data.strings().get();
    NDArray r = NDArray::allocate(arg ? DType::Int64 : DType::String, a.kept);
    // Serial: new strings go to the result's heap in row order, a deterministic layout.
    for (std::int64_t row = 0; row < a.rows; ++row) {
        const StringElement* q = e + row * a.cols;
        std::int64_t best = 0;
        std::string_view value = string_of(q[0], heap);
        for (std::int64_t i = 1; i < a.cols; ++i) {
            std::string_view v = string_of(q[i], heap);
            if (want_max ? v > value : v < value) {
                best = i;
                value = v;
            }
        }
        if (arg) {
            reinterpret_cast<std::int64_t*>(r.data())[row] = best;
        } else {
            StringElement made = r.strings()->make(value);
            std::memcpy(r.data() + row * static_cast<std::int64_t>(sizeof(StringElement)), &made,
                        sizeof(made));
        }
    }
    NDArray shaped = r.with_geometry(r.offset(), shape, contiguous_strides(shape, r.itemsize()));
    if (o.out == nullptr) {
        return shaped;
    }
    return deliver(shaped, prepare(shape, shaped.dtype(), o.out, name));
}

} // namespace

NDArray reduce(Reduce op, const NDArray& x_in, const ReduceOptions& o, const std::string& name) {
    if (x_in.dtype() == DType::String) {
        return reduce_strings(op, x_in, o, name);
    }
    Arranged a = arrange(x_in, o.axes);
    Shape shape = result_shape(x_in, o.axes, o.keepdims, a.kept);
    // Set when nan="omit" leaves a line without values: like an empty reduction.
    std::atomic<bool> omitted_all{false};
    // Set when the (weighted) count of observations is not above ddof.
    std::atomic<bool> too_few{false};
    const std::int64_t rows = a.rows, cols = a.cols;
    bool no_identity =
        op != Reduce::Sum && op != Reduce::Prod && op != Reduce::Any && op != Reduce::All;
    if (cols == 0 && no_identity && rows > 0) {
        throw ValueError(name + ": the input is empty along the reduced axes");
    }
    if ((op == Reduce::Var || op == Reduce::Std) && o.ddof < 0) {
        throw ValueError(name + ": ddof must be non-negative, got " + std::to_string(o.ddof) +
                         "; give ddof >= 0");
    }
    if ((op == Reduce::Var || op == Reduce::Std) && cols - o.ddof <= 0 && rows > 0 &&
        o.weights == nullptr) {
        throw ValueError(name + ": needs more than ddof=" + std::to_string(o.ddof) +
                         " observations, got " + std::to_string(cols));
    }
    Arranged w;
    if (o.weights != nullptr) {
        if (op != Reduce::Mean && op != Reduce::Var && op != Reduce::Std &&
            op != Reduce::LogSumExp) {
            throw ValueError(name + ": weights are not accepted");
        }
        Shape joint = broadcast_shapes(o.weights->shape(), x_in.shape(), name.c_str());
        if (joint != x_in.shape()) {
            throw ValueError(name + ": weights must broadcast to the shape of x");
        }
        NDArray full = NDArray::allocate(DType::Float64, x_in.shape());
        WarningFlags ignored;
        cast_into(*o.weights, full, ignored);
        w = arrange(full, o.axes);
    }
    NDArray result;
    visit(x_in.dtype(), [&]<class T>() {
        using A = acc_t<T>;
        const T* data = reinterpret_cast<const T*>(a.data.data());
        const double* weights =
            o.weights ? reinterpret_cast<const double*>(w.data.data()) : nullptr;
        if (o.nan == NanPolicy::Raise && any_nan<T>(a)) {
            throw ValueError(name + ": the input contains nan and nan=\"raise\"");
        }
        bool omit = o.nan == NanPolicy::Omit;
        auto row_ptr = [&](std::int64_t row) {
            return data + row * cols;
        };

        switch (op) {
        case Reduce::Sum:
        case Reduce::Mean: {
            bool mean = op == Reduce::Mean;
            DType rd = mean ? mean_dtype(x_in.dtype()) : sum_dtype(x_in.dtype());
            NDArray r = NDArray::allocate(rd, a.kept);
            struct P {
                A sum{};
                // Weighted sums are real or complex even for integer data.
                std::conditional_t<is_complex_v<T>, std::complex<double>, double> wsum{};
                double weight = 0;
                std::int64_t count = 0;
                // The mean of integers: float64 sums (integers are widened, so 2^62 + 2^62 does
                // not wrap).
                double fsum = 0;
            };
            constexpr bool kInteger = std::is_integral_v<T>;
            per_row<P>(
                rows, cols,
                [&](std::int64_t row, std::int64_t b, std::int64_t e) {
                    P p;
                    const T* q = row_ptr(row) + b;
                    std::int64_t n = e - b;
                    if (weights != nullptr) {
                        const double* wq = weights + row * cols + b;
                        for (std::int64_t i = 0; i < n; ++i) {
                            if (omit && is_nan(q[i])) {
                                continue;
                            }
                            using W = decltype(p.wsum);
                            p.wsum += static_cast<W>(q[i]) * wq[i];
                            p.weight += wq[i];
                        }
                        return p;
                    }
                    bool float_mean = false;
                    if constexpr (kInteger) {
                        if (mean) {
                            p.fsum = pairwise<double>(
                                q, n, 0.0, [](T v) { return static_cast<double>(v); },
                                [](double s, double t) { return s + t; });
                            float_mean = true;
                        }
                    }
                    if (!float_mean) {
                        p.sum = pairwise<A>(
                            q, n, A{},
                            [omit](T v) { return omit && is_nan(v) ? A{} : static_cast<A>(v); },
                            [](A s, A t) { return wrap_add(s, t); });
                    }
                    p.count = n;
                    if (omit) {
                        for (std::int64_t i = 0; i < n; ++i) {
                            p.count -= is_nan(q[i]) ? 1 : 0;
                        }
                    }
                    return p;
                },
                [&](std::int64_t row, const P* p, std::int64_t n) {
                    std::vector<A> sums(static_cast<std::size_t>(n));
                    std::vector<double> fsums(static_cast<std::size_t>(n));
                    std::int64_t count = 0;
                    double weight = 0;
                    decltype(p[0].wsum) wtotal{};
                    for (std::int64_t k = 0; k < n; ++k) {
                        sums[static_cast<std::size_t>(k)] = p[k].sum;
                        fsums[static_cast<std::size_t>(k)] = p[k].fsum;
                        count += p[k].count;
                        weight += p[k].weight;
                        wtotal += p[k].wsum;
                    }
                    if (weights != nullptr) {
                        auto m = wtotal / weight;
                        if constexpr (is_complex_v<T>) {
                            store(r.data(), row, static_cast<T>(m));
                        } else if constexpr (std::is_same_v<T, float>) {
                            store(r.data(), row, static_cast<float>(m));
                        } else {
                            store(r.data(), row, static_cast<double>(m));
                        }
                        return;
                    }
                    A total = combine_pairwise<A>(sums.data(), n, A{},
                                                  [](A s, A t) { return wrap_add(s, t); });
                    if (!mean) {
                        if constexpr (is_complex_v<T>) {
                            store(r.data(), row, static_cast<T>(total));
                        } else if constexpr (std::is_floating_point_v<T>) {
                            store(r.data(), row, static_cast<T>(total));
                        } else {
                            store(r.data(), row, static_cast<std::int64_t>(total));
                        }
                        return;
                    }
                    double denominator = weights != nullptr ? weight : static_cast<double>(count);
                    if (weights == nullptr && count == 0) {
                        omitted_all = true;
                    }
                    if constexpr (kInteger) {
                        double ftotal = combine_pairwise<double>(
                            fsums.data(), n, 0.0, [](double s, double t) { return s + t; });
                        store(r.data(), row, ftotal / denominator);
                    } else if constexpr (is_complex_v<T>) {
                        std::complex<double> m = std::complex<double>(total) / denominator;
                        store(r.data(), row, static_cast<T>(m));
                    } else {
                        double m = static_cast<double>(total) / denominator;
                        if constexpr (std::is_same_v<T, float>) {
                            store(r.data(), row, static_cast<float>(m));
                        } else {
                            store(r.data(), row, m);
                        }
                    }
                });
            result = r;
            return;
        }
        case Reduce::Prod: {
            NDArray r = NDArray::allocate(sum_dtype(x_in.dtype()), a.kept);
            per_row<A>(
                rows, cols,
                [&](std::int64_t row, std::int64_t b, std::int64_t e) {
                    return pairwise<A>(
                        row_ptr(row) + b, e - b, A{1},
                        [omit](T v) { return omit && is_nan(v) ? A{1} : static_cast<A>(v); },
                        [](A s, A t) { return wrap_mul(s, t); });
                },
                [&](std::int64_t row, const A* p, std::int64_t n) {
                    A total =
                        combine_pairwise<A>(p, n, A{1}, [](A s, A t) { return wrap_mul(s, t); });
                    if constexpr (std::is_floating_point_v<T> || is_complex_v<T>) {
                        store(r.data(), row, static_cast<T>(total));
                    } else {
                        store(r.data(), row, static_cast<std::int64_t>(total));
                    }
                });
            result = r;
            return;
        }
        case Reduce::Any:
        case Reduce::All: {
            bool any = op == Reduce::Any;
            NDArray r = NDArray::allocate(DType::Bool, a.kept);
            per_row<char>(
                rows, cols,
                [&](std::int64_t row, std::int64_t b, std::int64_t e) -> char {
                    const T* q = row_ptr(row);
                    for (std::int64_t i = b; i < e; ++i) {
                        if ((q[i] != T{}) == any) {
                            return any ? 1 : 0;
                        }
                    }
                    return any ? 0 : 1;
                },
                [&](std::int64_t row, const char* p, std::int64_t n) {
                    bool v = !any;
                    for (std::int64_t k = 0; k < n; ++k) {
                        v = any ? (v || p[k] != 0) : (v && p[k] != 0);
                    }
                    store(r.data(), row, v);
                });
            result = r;
            return;
        }
        case Reduce::Min:
        case Reduce::Max:
        case Reduce::ArgMin:
        case Reduce::ArgMax: {
            if constexpr (is_complex_v<T>) {
                if (op == Reduce::Min || op == Reduce::Max || op == Reduce::ArgMin ||
                    op == Reduce::ArgMax) {
                    // Ordered by real part, then imaginary part.
                }
            }
            bool want_max = op == Reduce::Max || op == Reduce::ArgMax;
            bool arg = op == Reduce::ArgMin || op == Reduce::ArgMax;
            auto better = [want_max](T x, T y) {
                if constexpr (is_complex_v<T>) {
                    bool less =
                        x.real() < y.real() || (x.real() == y.real() && x.imag() < y.imag());
                    bool greater =
                        x.real() > y.real() || (x.real() == y.real() && x.imag() > y.imag());
                    return want_max ? greater : less;
                } else {
                    return want_max ? x > y : x < y;
                }
            };
            struct P {
                T value{};
                std::int64_t index = -1; ///< -1: no value yet (all nan under omit)
                bool nan = false;
            };
            NDArray r = NDArray::allocate(arg ? DType::Int64 : x_in.dtype(), a.kept);
            per_row<P>(
                rows, cols,
                [&](std::int64_t row, std::int64_t b, std::int64_t e) {
                    P p;
                    const T* q = row_ptr(row);
                    for (std::int64_t i = b; i < e; ++i) {
                        if (is_nan(q[i])) {
                            if (!omit) {
                                p.value = q[i];
                                p.index = i;
                                p.nan = true;
                                return p;
                            }
                            continue;
                        }
                        if (p.index < 0 || better(q[i], p.value)) {
                            p.value = q[i];
                            p.index = i;
                        }
                    }
                    return p;
                },
                [&](std::int64_t row, const P* p, std::int64_t n) {
                    P best;
                    for (std::int64_t k = 0; k < n; ++k) {
                        if (p[k].nan) {
                            best = p[k];
                            break;
                        }
                        if (p[k].index >= 0 && (best.index < 0 || better(p[k].value, best.value))) {
                            best = p[k];
                        }
                    }
                    if (best.index < 0) {
                        omitted_all = true;
                    }
                    if (arg) {
                        store(r.data(), row, best.index < 0 ? std::int64_t{0} : best.index);
                    } else if (best.index < 0) {
                        if constexpr (std::is_floating_point_v<T>) {
                            store(r.data(), row, std::numeric_limits<T>::quiet_NaN());
                        } else if constexpr (is_complex_v<T>) {
                            using Q = typename T::value_type;
                            store(r.data(), row,
                                  T(std::numeric_limits<Q>::quiet_NaN(),
                                    std::numeric_limits<Q>::quiet_NaN()));
                        }
                    } else {
                        store(r.data(), row, best.value);
                    }
                });
            result = r;
            return;
        }
        case Reduce::Var:
        case Reduce::Std:
        case Reduce::LogSumExp: {
            using R =
                std::conditional_t<is_complex_v<T> || std::is_floating_point_v<T>,
                                   std::conditional_t<std::is_same_v<T, float> ||
                                                          std::is_same_v<T, std::complex<float>>,
                                                      float, double>,
                                   double>;
            DType rd = op == Reduce::LogSumExp ? mean_dtype(real_dtype(x_in.dtype()))
                                               : mean_dtype(real_dtype(x_in.dtype()));
            if (op == Reduce::LogSumExp && is_complex_v<T>) {
                throw TypeError(name + ": not defined for complex dtypes");
            }
            NDArray r = NDArray::allocate(rd, a.kept);
            auto rows_block =
                std::max<std::int64_t>(1, kBlockElements / std::max<std::int64_t>(1, cols));
            parallel_for((rows + rows_block - 1) / rows_block, [&](std::int64_t blk) {
                std::int64_t last = std::min(rows, (blk + 1) * rows_block);
                for (std::int64_t row = blk * rows_block; row < last; ++row) {
                    const T* q = row_ptr(row);
                    const double* wq = weights ? weights + row * cols : nullptr;
                    auto keep = [&](std::int64_t i) {
                        return !(omit && is_nan(q[i]));
                    };
                    if (op == Reduce::LogSumExp) {
                        double m = -std::numeric_limits<double>::infinity();
                        bool nan = false;
                        for (std::int64_t i = 0; i < cols; ++i) {
                            if (!keep(i)) {
                                continue;
                            }
                            if constexpr (!is_complex_v<T>) {
                                double v = static_cast<double>(q[i]);
                                nan = nan || std::isnan(v);
                                m = std::max(m, v);
                            }
                        }
                        double s = 0;
                        if constexpr (!is_complex_v<T>) {
                            std::vector<double> terms;
                            terms.reserve(static_cast<std::size_t>(cols));
                            for (std::int64_t i = 0; i < cols; ++i) {
                                if (keep(i)) {
                                    double t = std::isinf(m)
                                                   ? (static_cast<double>(q[i]) == m ? 1.0 : 0.0)
                                                   : std::exp(static_cast<double>(q[i]) - m);
                                    terms.push_back(wq ? wq[i] * t : t);
                                }
                            }
                            s = combine_pairwise<double>(
                                terms.data(), static_cast<std::int64_t>(terms.size()), 0.0,
                                [](double u, double v) { return u + v; });
                        }
                        double v = nan ? std::numeric_limits<double>::quiet_NaN() : m + std::log(s);
                        store(r.data(), row, static_cast<R>(v));
                        continue;
                    }
                    // Two passes: the mean, then the sum of squared deviations from it.
                    using M = std::conditional_t<is_complex_v<T>, std::complex<double>, double>;
                    std::vector<M> values;
                    std::vector<double> ws;
                    for (std::int64_t i = 0; i < cols; ++i) {
                        if (keep(i)) {
                            values.push_back(static_cast<M>(q[i]));
                            ws.push_back(wq ? wq[i] : 1.0);
                        }
                    }
                    std::int64_t n = static_cast<std::int64_t>(values.size());
                    if (n == 0) {
                        omitted_all = true;
                    }
                    std::vector<M> weighted(values.size());
                    for (std::size_t i = 0; i < values.size(); ++i) {
                        weighted[i] = values[i] * ws[i];
                    }
                    M total = combine_pairwise<M>(weighted.data(), n, M{},
                                                  [](M u, M v) { return u + v; });
                    double wsum = combine_pairwise<double>(
                        ws.data(), n, 0.0, [](double u, double v) { return u + v; });
                    M mean = total / wsum;
                    // Corrected two-pass algorithm (Chan, Golub and LeVeque): the sum of the
                    // weighted deviations c is zero in exact arithmetic, and subtracting
                    // |c|^2 / sum(w) removes the first-order effect of the rounded mean.
                    std::vector<double> squares(values.size());
                    std::vector<M> deviations(values.size());
                    for (std::size_t i = 0; i < values.size(); ++i) {
                        M d = values[i] - mean;
                        deviations[i] = ws[i] * d;
                        if constexpr (is_complex_v<T>) {
                            squares[i] = ws[i] * std::norm(d);
                        } else {
                            squares[i] = ws[i] * d * d;
                        }
                    }
                    double ss = combine_pairwise<double>(squares.data(), n, 0.0,
                                                         [](double u, double v) { return u + v; });
                    M correction = combine_pairwise<M>(deviations.data(), n, M{},
                                                       [](M u, M v) { return u + v; });
                    if constexpr (is_complex_v<T>) {
                        ss -= std::norm(correction) / wsum;
                    } else {
                        ss -= correction * correction / wsum;
                    }
                    double denominator = wsum - static_cast<double>(o.ddof);
                    if (n > 0 && !(denominator > 0)) {
                        too_few = true;
                    }
                    double var = denominator > 0 ? ss / denominator
                                                 : std::numeric_limits<double>::quiet_NaN();
                    store(r.data(), row, static_cast<R>(op == Reduce::Std ? std::sqrt(var) : var));
                }
            });
            result = r;
            return;
        }
        }
    });
    if (omitted_all) {
        throw ValueError(name + ": every value along the reduced axes is nan, so nothing is left "
                                "after nan=\"omit\"; reduce fewer values or use "
                                "nan=\"propagate\"");
    }
    if (too_few) {
        throw ValueError(name + ": needs more than ddof=" + std::to_string(o.ddof) +
                         " observations (or a total weight above ddof); use a smaller ddof");
    }
    NDArray shaped =
        result.with_geometry(result.offset(), shape, contiguous_strides(shape, result.itemsize()));
    if (o.out == nullptr) {
        return shaped;
    }
    NDArray target = prepare(shape, shaped.dtype(), o.out, name);
    return deliver(shaped, target);
}

NDArray scan(Scan op, const NDArray& x_in, std::optional<int> axis, NanPolicy nan,
             const NDArray* out, const std::string& name) {
    if (x_in.dtype() == DType::String) {
        throw TypeError(name + ": not defined for dtype string");
    }
    NDArray x = axis ? x_in : x_in.reshaped({x_in.size()});
    int ax = axis ? *axis : 0;
    std::vector<int> order;
    for (int d = 0; d < x.ndim(); ++d) {
        if (d != ax) {
            order.push_back(d);
        }
    }
    order.push_back(ax);
    NDArray view = x.transposed(order);
    NDArray c = view.c_contiguous() ? view : view.copy();
    std::int64_t cols = x.shape()[static_cast<std::size_t>(ax)];
    std::int64_t rows = cols == 0 ? 0 : x.size() / cols;
    bool extreme = op == Scan::CumMax || op == Scan::CumMin;
    DType rd = extreme ? x.dtype() : sum_dtype(x.dtype());
    if (extreme && (x.dtype() == DType::Complex64 || x.dtype() == DType::Complex128)) {
        throw TypeError(name + ": not defined for complex dtypes");
    }
    NDArray r = NDArray::allocate(rd, view.shape());
    visit(x.dtype(), [&]<class T>() {
        if (nan == NanPolicy::Raise) {
            Arranged probe;
            probe.data = c;
            probe.rows = rows;
            probe.cols = cols;
            if (any_nan<T>(probe)) {
                throw ValueError(name + ": the input contains nan and nan=\"raise\"");
            }
        }
        const T* data = reinterpret_cast<const T*>(c.data());
        std::int64_t rows_block =
            std::max<std::int64_t>(1, kBlockElements / std::max<std::int64_t>(1, cols));
        parallel_for((rows + rows_block - 1) / rows_block, [&](std::int64_t blk) {
            std::int64_t last = std::min(rows, (blk + 1) * rows_block);
            for (std::int64_t row = blk * rows_block; row < last; ++row) {
                const T* q = data + row * cols;
                if constexpr (!is_complex_v<T>) {
                    if (extreme) {
                        bool have = false;
                        T best{};
                        bool seen_nan = false;
                        for (std::int64_t i = 0; i < cols; ++i) {
                            T v = q[i];
                            if (is_nan(v)) {
                                if (nan == NanPolicy::Omit) {
                                    store(r.data(), row * cols + i, have ? best : v);
                                    continue;
                                }
                                seen_nan = true;
                            }
                            if (seen_nan) {
                                store(r.data(), row * cols + i,
                                      std::numeric_limits<T>::quiet_NaN());
                                continue;
                            }
                            if (!have || (op == Scan::CumMax ? v > best : v < best)) {
                                best = v;
                                have = true;
                            }
                            store(r.data(), row * cols + i, best);
                        }
                        continue;
                    }
                }
                using A = acc_t<T>;
                A running = op == Scan::CumProd ? A{1} : A{};
                for (std::int64_t i = 0; i < cols; ++i) {
                    T v = q[i];
                    if (!(nan == NanPolicy::Omit && is_nan(v))) {
                        running = op == Scan::CumProd ? wrap_mul(running, static_cast<A>(v))
                                                      : wrap_add(running, static_cast<A>(v));
                    }
                    if constexpr (std::is_floating_point_v<T> || is_complex_v<T>) {
                        store(r.data(), row * cols + i, static_cast<T>(running));
                    } else {
                        store(r.data(), row * cols + i, static_cast<std::int64_t>(running));
                    }
                }
            }
        });
    });
    // Undo the axis move so the result has the input's shape.
    std::vector<int> inverse(order.size());
    for (std::size_t k = 0; k < order.size(); ++k) {
        inverse[static_cast<std::size_t>(order[k])] = static_cast<int>(k);
    }
    NDArray shaped = r.transposed(inverse);
    NDArray target = prepare(shaped.shape(), shaped.dtype(), out, name);
    copy_into(shaped, target);
    return target;
}

NDArray softmax(const NDArray& x_in, const std::vector<int>& axes, bool log) {
    std::string name = log ? "log_softmax" : "softmax";
    NDArray x = x_in;
    if (x.dtype() != DType::Float32 && x.dtype() != DType::Float64) {
        if (x.dtype() == DType::Complex64 || x.dtype() == DType::Complex128 ||
            x.dtype() == DType::String) {
            throw TypeError(name + ": not defined for dtype " + std::string(info(x.dtype()).name));
        }
        WarningFlags ignored;
        x = cast(x, DType::Float64, ignored);
    }
    ReduceOptions keep;
    keep.axes = axes;
    keep.keepdims = true;
    NDArray m = reduce(Reduce::Max, x, keep, name);
    NDArray shifted = binary(Binary::Subtract, x, m, nullptr, name);
    NDArray e = unary(Unary::Exp, shifted, nullptr, name);
    NDArray s = reduce(Reduce::Sum, e, keep, name);
    if (log) {
        return binary(Binary::Subtract, shifted, unary(Unary::Log, s, nullptr, name), nullptr,
                      name);
    }
    return binary(Binary::TrueDivide, e, s, nullptr, name);
}

} // namespace pyst
