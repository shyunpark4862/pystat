// SPDX-License-Identifier: MIT
/**
 * @file
 * Element-wise drivers of the batched special-function kernels.
 */

#include "special/driver.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <type_traits>
#include <utility>
#include <vector>

#include "array/iterate.hpp"

namespace pyst::special {

namespace {

/** Elements per call of a batched kernel: the conversion buffers stay in the L1 cache. */
constexpr std::int64_t kChunk = 256;

/** The measured work of one element of the integer kernels (gcd, lcm), as a cost. */
constexpr std::int64_t kIntegerCost = 100;

/**
 * The fewest elements of a parallel block of a one-dimensional loop. Kernels that take
 * microseconds per element (iterative inverses, hypergeometric series) are worth spreading over
 * the threads from a few hundred elements on, below the smallest block of strided_loop.
 */
constexpr std::int64_t kMinFlatBlock = 64;

/** Elements per block of the one-dimensional loops of element_loop. */
constexpr std::int64_t flat_block(std::int64_t cost) {
    return std::clamp(kBlockWork / std::max<std::int64_t>(cost, 1), kMinFlatBlock, kBlockElements);
}

/**
 * Work below which a one-dimensional loop runs on the calling thread. Handing blocks to the pool
 * costs some 10 to 20 microseconds before the first result on the target machine, so the kernels
 * gain from threads only beyond about 50 microseconds of work.
 */
constexpr std::int64_t kFlatSerialWork = std::int64_t{1} << 18;

/** True when a one-dimensional loop of n elements runs on the calling thread. */
constexpr bool serial(std::int64_t n, std::int64_t cost) {
    return n <= flat_block(cost) || n * std::max<std::int64_t>(cost, 1) < kFlatSerialWork;
}

/** An upper bound on the number of blocks of element_loop, to size per-block counts. */
std::int64_t element_blocks_upper_bound(const Shape& shape, std::int64_t cost) {
    std::int64_t total = 1;
    for (std::int64_t e : shape) {
        total *= e;
    }
    return std::max(loop_blocks_upper_bound(shape, cost), total / flat_block(cost) + 2);
}

/**
 * Run `inner(block, pointers, steps, n)` over the broadcast shape, as strided_loop does. A loop
 * that coalesces to one dimension is cut into blocks of about kBlockWork / cost elements (at
 * least kMinFlatBlock), so that expensive kernels run in parallel on short inputs too; other
 * shapes go to strided_loop with the cost. Every element is evaluated alone, so the blocks never
 * change a result; per-block counts are combined in block order.
 * element_blocks_upper_bound bounds the number of blocks.
 */
template <int N, class Inner>
void element_loop(const Shape& shape, const std::array<char*, N>& base,
                  const std::array<Shape, N>& strides, std::int64_t cost, Inner&& inner) {
    const LoopGeometry<N> g = coalesce<N>(shape, strides);
    if (g.nd != 1 || cost <= 0) {
        strided_loop<N>(shape, base, strides, inner, cost);
        return;
    }
    const std::int64_t n = g.shape[0];
    std::array<std::int64_t, N> steps{};
    for (std::size_t k = 0; k < N; ++k) {
        steps[k] = g.strides[k][0];
    }
    const std::int64_t per_block = flat_block(cost);
    const std::int64_t n_blocks = (n + per_block - 1) / per_block;
    auto run_block = [&](std::int64_t block) {
        const std::int64_t start = block * per_block;
        std::array<char*, N> p;
        for (std::size_t k = 0; k < N; ++k) {
            p[k] = base[k] + start * steps[k];
        }
        inner(block, p, steps, std::min(per_block, n - start));
    };
    if (serial(n, cost)) {
        for (std::int64_t block = 0; block < n_blocks; ++block) {
            run_block(block);
        }
    } else {
        parallel_for(n_blocks, run_block);
    }
}

template <class T>
T load(const char* p) {
    T v;
    std::memcpy(&v, p, sizeof(T));
    return v;
}

template <class T>
void store(char* p, T v) {
    std::memcpy(p, &v, sizeof(T));
}

/** Convert n elements of dtype d, `step` bytes apart, to R (float64, or float32 for float32
 * elements). */
template <class R>
void load_real(const char* p, std::int64_t step, DType d, R* out, std::int64_t n) {
    auto convert = [&]<class T>(T) {
        if (step == static_cast<std::int64_t>(sizeof(T))) {
            // A loop of constant stride, which vectorizes.
            for (std::int64_t i = 0; i < n; ++i) {
                out[i] = static_cast<R>(load<T>(p + i * static_cast<std::int64_t>(sizeof(T))));
            }
            return;
        }
        for (std::int64_t i = 0; i < n; ++i) {
            out[i] = static_cast<R>(load<T>(p + i * step));
        }
    };
    switch (d) {
    case DType::Bool:
        convert(bool{});
        break;
    case DType::UInt8:
        convert(std::uint8_t{});
        break;
    case DType::Int32:
        convert(std::int32_t{});
        break;
    case DType::Int64:
        convert(std::int64_t{});
        break;
    case DType::Float32:
        convert(float{});
        break;
    default:
        convert(double{});
        break;
    }
}

/** Store n values into elements of dtype d (float64 or float32), `step` bytes apart, rounded once
 * where d is narrower. */
template <class R>
void store_real(char* p, std::int64_t step, DType d, const R* v, std::int64_t n) {
    auto put = [&]<class T>(T) {
        if (step == static_cast<std::int64_t>(sizeof(T))) {
            // A loop of constant stride, which vectorizes.
            for (std::int64_t i = 0; i < n; ++i) {
                store(p + i * static_cast<std::int64_t>(sizeof(T)), static_cast<T>(v[i]));
            }
            return;
        }
        for (std::int64_t i = 0; i < n; ++i) {
            store(p + i * step, static_cast<T>(v[i]));
        }
    };
    if (d == DType::Float32) {
        put(float{});
    } else {
        put(double{});
    }
}

/** The byte range of an array inside its buffer. */
std::pair<std::int64_t, std::int64_t> extent(const NDArray& a) {
    std::int64_t lo = a.offset();
    std::int64_t hi = a.offset();
    for (std::size_t d = 0; d < a.shape().size(); ++d) {
        std::int64_t span = (a.shape()[d] - 1) * a.strides()[d];
        (span < 0 ? lo : hi) += span;
    }
    return {lo, hi + a.itemsize()};
}

/**
 * `arg`, or a copy of it when it overlaps a result other than element for element: an element
 * read after another element's result was written would otherwise see the new value.
 */
NDArray without_overlap(const NDArray& arg, std::span<const NDArray> results) {
    if (arg.size() == 0) {
        return arg;
    }
    auto [lo, hi] = extent(arg);
    for (const NDArray& r : results) {
        if (r.buffer() != arg.buffer() || r.size() == 0) {
            continue;
        }
        bool same = arg.offset() == r.offset() && arg.dtype() == r.dtype() &&
                    broadcast_strides(arg, r.shape()) == r.strides();
        auto [rlo, rhi] = extent(r);
        if (!same && lo < rhi && rlo < hi) {
            return arg.copy();
        }
    }
    return arg;
}

/** The dtype of the elements of a kernel of R. */
template <class R>
constexpr DType kKernelDType = std::is_same_v<R, float> ? DType::Float32 : DType::Float64;

/**
 * True when a run of elements of dtype `d`, `step` bytes apart, can be handed to a kernel of R as
 * an array: R's dtype without gaps. Every array is item-aligned, so the address needs no check.
 */
template <class R>
bool direct(std::int64_t step, DType d) {
    return d == kKernelDType<R> && step == static_cast<std::int64_t>(sizeof(R));
}

std::int64_t sum(const SmallVector<std::int64_t, 8>& counts) {
    std::int64_t total = 0;
    for (std::int64_t c : counts) {
        total += c;
    }
    return total;
}

/**
 * Evaluate on the calling thread when every operand is contiguous or a single element and the
 * loop would run serially: float64 arguments and results are read and written in place, other
 * dtypes pass through the conversion buffers, and none of the geometry of the general loop is
 * built. Returns false, having evaluated nothing, when the operands do not qualify.
 */
template <class R, std::size_t N, std::size_t K, class Kernel>
bool evaluate_flat(const Kernel& kernel, std::span<const NDArray* const> args,
                   std::span<const NDArray> results, std::int64_t cost, std::int64_t& outside) {
    const std::int64_t n = results[0].size();
    if (!serial(n, cost)) {
        return false;
    }
    // Each argument is read in place (kInPlace), converted from a contiguous run (kConverted),
    // or one element repeated (kRepeated).
    enum Kind { kInPlace, kConverted, kRepeated };
    std::array<Kind, N> kind{};
    std::array<std::array<R, kChunk>, N> xs;
    for (std::size_t i = 0; i < N; ++i) {
        const NDArray& a = *args[i];
        if (a.size() == 1 && n > 1) {
            R v = 0;
            load_real(a.data(), 0, a.dtype(), &v, 1);
            std::fill_n(xs[i].data(), std::min(kChunk, n), v);
            kind[i] = kRepeated;
            continue;
        }
        // An argument broadcast to the results with as many elements has their shape up to
        // leading ones, so a contiguous one is in their order. One with fewer elements repeats
        // along some axis and takes the general loop.
        if (a.size() != n || !a.c_contiguous()) {
            return false;
        }
        for (const NDArray& r : results) {
            // An argument in a result's memory is read in place only as the same elements.
            if (r.data() != a.data() && may_share_memory(r, a)) {
                return false;
            }
        }
        kind[i] = direct<R>(a.itemsize(), a.dtype()) ? kInPlace : kConverted;
    }
    for (const NDArray& r : results) {
        if (!r.c_contiguous()) {
            return false;
        }
    }
    std::array<std::array<R, kChunk>, K> ys;
    DomainCount count;
    for (std::int64_t start = 0; start < n; start += kChunk) {
        const std::int64_t m = std::min(kChunk, n - start);
        std::array<const R*, N> x{};
        std::array<R*, K> y{};
        for (std::size_t i = 0; i < N; ++i) {
            const NDArray& a = *args[i];
            const std::int64_t step = a.itemsize();
            if (kind[i] == kInPlace) {
                x[i] = reinterpret_cast<const R*>(a.data() + start * step);
                continue;
            }
            if (kind[i] == kConverted) {
                load_real(a.data() + start * step, step, a.dtype(), xs[i].data(), m);
            }
            x[i] = xs[i].data();
        }
        for (std::size_t k = 0; k < K; ++k) {
            const NDArray& r = results[k];
            char* q = r.data() + start * r.itemsize();
            y[k] = direct<R>(r.itemsize(), r.dtype()) ? reinterpret_cast<R*>(q) : ys[k].data();
        }
        kernel(x.data(), y.data(), m, count);
        for (std::size_t k = 0; k < K; ++k) {
            const NDArray& r = results[k];
            if (y[k] == ys[k].data()) {
                store_real(r.data() + start * r.itemsize(), r.itemsize(), r.dtype(), ys[k].data(),
                           m);
            }
        }
    }
    outside = count.outside;
    return true;
}

template <class R, std::size_t N, std::size_t K, class Kernel>
WarningFlags evaluate_typed(const Kernel& kernel, std::span<const NDArray* const> args_in,
                            std::span<const NDArray> results, std::int64_t cost) {
    WarningFlags flags;
    flags.total = results[0].size();
    std::int64_t flat_outside = 0;
    if (evaluate_flat<R, N, K>(kernel, args_in, results, cost, flat_outside)) {
        flags.add(Warning::Accuracy, flat_outside);
        return flags;
    }
    constexpr int kOperands = static_cast<int>(N + K);
    const Shape& shape = results[0].shape();
    std::array<NDArray, N> args;
    std::array<char*, N + K> base{};
    std::array<Shape, N + K> strides;
    std::array<DType, N + K> dtypes{};
    for (std::size_t i = 0; i < N; ++i) {
        args[i] = without_overlap(*args_in[i], results);
        base[i] = args[i].data();
        strides[i] = broadcast_strides(args[i], shape);
        dtypes[i] = args[i].dtype();
    }
    for (std::size_t k = 0; k < K; ++k) {
        base[N + k] = results[k].data();
        strides[N + k] = results[k].strides();
        dtypes[N + k] = results[k].dtype();
    }
    // Per-block counts; small inputs have one or two blocks, kept inside the object.
    SmallVector<std::int64_t, 8> outside(
        static_cast<std::size_t>(element_blocks_upper_bound(shape, cost)), 0);
    element_loop<kOperands>(shape, base, strides, cost,
                            [&](std::int64_t block, const std::array<char*, N + K>& p,
                                const std::array<std::int64_t, N + K>& step, std::int64_t n) {
                                std::array<std::array<R, kChunk>, N> xs;
                                std::array<std::array<R, kChunk>, K> ys;
                                DomainCount count;
                                for (std::int64_t start = 0; start < n; start += kChunk) {
                                    std::int64_t m = std::min(kChunk, n - start);
                                    std::array<const R*, N> x{};
                                    std::array<R*, K> y{};
                                    for (std::size_t i = 0; i < N; ++i) {
                                        const char* q = p[i] + start * step[i];
                                        if (direct<R>(step[i], dtypes[i])) {
                                            x[i] = reinterpret_cast<const R*>(q);
                                        } else {
                                            load_real(q, step[i], dtypes[i], xs[i].data(), m);
                                            x[i] = xs[i].data();
                                        }
                                    }
                                    for (std::size_t k = 0; k < K; ++k) {
                                        char* q = p[N + k] + start * step[N + k];
                                        y[k] = direct<R>(step[N + k], dtypes[N + k])
                                                   ? reinterpret_cast<R*>(q)
                                                   : ys[k].data();
                                    }
                                    kernel(x.data(), y.data(), m, count);
                                    for (std::size_t k = 0; k < K; ++k) {
                                        if (y[k] == ys[k].data()) {
                                            store_real(p[N + k] + start * step[N + k], step[N + k],
                                                       dtypes[N + k], ys[k].data(), m);
                                        }
                                    }
                                }
                                outside[static_cast<std::size_t>(block)] += count.outside;
                            });
    flags.add(Warning::Accuracy, sum(outside));
    return flags;
}

/**
 * evaluate_typed with the float32 kernel when there is one and every argument and result is
 * float32, with the float64 kernel otherwise.
 */
template <std::size_t N, std::size_t K>
WarningFlags evaluate_real(const RealBatch& kernel, const Real32Batch& kernel32,
                           std::span<const NDArray* const> args, std::span<const NDArray> results,
                           std::int64_t cost, std::int64_t cost32) {
    if (kernel32) {
        bool narrow = true;
        for (const NDArray* a : args) {
            narrow = narrow && a->dtype() == DType::Float32;
        }
        for (const NDArray& r : results) {
            narrow = narrow && r.dtype() == DType::Float32;
        }
        if (narrow) {
            return evaluate_typed<float, N, K>(kernel32, args, results, cost32);
        }
    }
    return evaluate_typed<double, N, K>(kernel, args, results, cost);
}

template <std::size_t N>
WarningFlags evaluate_arguments(const RealBatch& kernel, const Real32Batch& kernel32,
                                std::span<const NDArray* const> args,
                                std::span<const NDArray> results, std::int64_t cost,
                                std::int64_t cost32) {
    switch (results.size()) {
    case 1:
        return evaluate_real<N, 1>(kernel, kernel32, args, results, cost, cost32);
    case 2:
        return evaluate_real<N, 2>(kernel, kernel32, args, results, cost, cost32);
    default:
        return evaluate_real<N, 3>(kernel, kernel32, args, results, cost, cost32);
    }
}

} // namespace

WarningFlags evaluate(const RealBatch& kernel, const Real32Batch& kernel32,
                      std::span<const NDArray* const> args, std::span<const NDArray> results,
                      std::int64_t cost, std::int64_t cost32) {
    switch (args.size()) {
    case 1:
        return evaluate_arguments<1>(kernel, kernel32, args, results, cost, cost32);
    case 2:
        return evaluate_arguments<2>(kernel, kernel32, args, results, cost, cost32);
    case 3:
        return evaluate_arguments<3>(kernel, kernel32, args, results, cost, cost32);
    default:
        return evaluate_arguments<4>(kernel, kernel32, args, results, cost, cost32);
    }
}

WarningFlags evaluate(const RealBatch& kernel, std::span<const NDArray* const> args,
                      std::span<const NDArray> results, std::int64_t cost) {
    return evaluate(kernel, Real32Batch{}, args, results, cost, cost);
}

WarningFlags evaluate(const ComplexBatch& kernel, const NDArray& z, const NDArray& result,
                      std::int64_t cost) {
    const Shape& shape = result.shape();
    NDArray a = without_overlap(z, std::span<const NDArray>(&result, 1));
    std::array<char*, 2> base{a.data(), result.data()};
    std::array<Shape, 2> strides{broadcast_strides(a, shape), result.strides()};
    const bool wide_in = a.dtype() == DType::Complex128;
    const bool wide_out = result.dtype() == DType::Complex128;
    // Per-block counts; small inputs have one or two blocks, kept inside the object.
    SmallVector<std::int64_t, 8> outside(
        static_cast<std::size_t>(element_blocks_upper_bound(shape, cost)), 0);
    element_loop<2>(shape, base, strides, cost,
                    [&](std::int64_t block, const std::array<char*, 2>& p,
                        const std::array<std::int64_t, 2>& step, std::int64_t n) {
                        std::array<Complex, kChunk> xs;
                        std::array<Complex, kChunk> ys;
                        DomainCount count;
                        for (std::int64_t start = 0; start < n; start += kChunk) {
                            std::int64_t m = std::min(kChunk, n - start);
                            const char* q = p[0] + start * step[0];
                            for (std::int64_t i = 0; i < m; ++i) {
                                xs[static_cast<std::size_t>(i)] =
                                    wide_in ? load<Complex>(q + i * step[0])
                                            : Complex(load<std::complex<float>>(q + i * step[0]));
                            }
                            kernel(xs.data(), ys.data(), m, count);
                            char* o = p[1] + start * step[1];
                            for (std::int64_t i = 0; i < m; ++i) {
                                Complex v = ys[static_cast<std::size_t>(i)];
                                if (wide_out) {
                                    store(o + i * step[1], v);
                                } else {
                                    store(o + i * step[1],
                                          std::complex<float>(static_cast<float>(v.real()),
                                                              static_cast<float>(v.imag())));
                                }
                            }
                        }
                        outside[static_cast<std::size_t>(block)] += count.outside;
                    });
    WarningFlags flags;
    flags.add(Warning::Accuracy, sum(outside));
    flags.total = result.size();
    return flags;
}

void evaluate(const IntegerBatch& kernel, const NDArray& a, const NDArray& b,
              const NDArray& result) {
    const Shape& shape = result.shape();
    const std::int64_t total = result.size();
    std::array<DType, 3> dtypes{a.dtype(), b.dtype(), result.dtype()};
    // The dtype is chosen outside the loops, so that the conversions vectorize.
    auto load_integer = [](const char* q, std::int64_t step, DType d, std::int64_t* out,
                           std::int64_t n) {
        auto convert = [&]<class T>(T) {
            if (step == static_cast<std::int64_t>(sizeof(T))) {
                for (std::int64_t i = 0; i < n; ++i) {
                    out[i] = static_cast<std::int64_t>(
                        load<T>(q + i * static_cast<std::int64_t>(sizeof(T))));
                }
                return;
            }
            for (std::int64_t i = 0; i < n; ++i) {
                out[i] = static_cast<std::int64_t>(load<T>(q + i * step));
            }
        };
        if (d == DType::Int64) {
            convert(std::int64_t{});
        } else if (d == DType::Int32) {
            convert(std::int32_t{});
        } else {
            convert(std::uint8_t{});
        }
    };
    auto body = [&](std::int64_t, const std::array<char*, 3>& p,
                    const std::array<std::int64_t, 3>& step, std::int64_t n) {
        // Contiguous int64 runs go to the kernel in place, others through the buffers.
        auto in_place = [&](std::size_t i) {
            return dtypes[i] == DType::Int64 &&
                   step[i] == static_cast<std::int64_t>(sizeof(std::int64_t));
        };
        if (in_place(0) && in_place(1) && in_place(2)) {
            kernel(reinterpret_cast<const std::int64_t*>(p[0]),
                   reinterpret_cast<const std::int64_t*>(p[1]),
                   reinterpret_cast<std::int64_t*>(p[2]), n);
            return;
        }
        std::array<std::array<std::int64_t, kChunk>, 3> v;
        for (std::int64_t start = 0; start < n; start += kChunk) {
            std::int64_t m = std::min(kChunk, n - start);
            for (std::size_t i = 0; i < 2; ++i) {
                load_integer(p[i] + start * step[i], step[i], dtypes[i], v[i].data(), m);
            }
            kernel(v[0].data(), v[1].data(), v[2].data(), m);
            char* o = p[2] + start * step[2];
            auto put = [&]<class T>(T) {
                if (step[2] == static_cast<std::int64_t>(sizeof(T))) {
                    for (std::int64_t i = 0; i < m; ++i) {
                        store(o + i * static_cast<std::int64_t>(sizeof(T)),
                              static_cast<T>(v[2][static_cast<std::size_t>(i)]));
                    }
                    return;
                }
                for (std::int64_t i = 0; i < m; ++i) {
                    store(o + i * step[2], static_cast<T>(v[2][static_cast<std::size_t>(i)]));
                }
            };
            if (dtypes[2] == DType::Int64) {
                put(std::int64_t{});
            } else if (dtypes[2] == DType::Int32) {
                put(std::int32_t{});
            } else {
                put(std::uint8_t{});
            }
        }
    };
    // Small contiguous calls (or single elements repeated) on this thread without the geometry
    // of strided_loop. An argument qualifies only with as many elements as the result (then it
    // has the result's shape up to leading ones), and in the result's buffer only as the same
    // elements.
    auto flat_step = [&](const NDArray& v, std::int64_t& step) {
        if (v.size() == 1 && total > 1) {
            step = 0;
            return true;
        }
        step = v.itemsize();
        return v.size() == total && v.c_contiguous() &&
               (v.buffer() != result.buffer() || v.data() == result.data());
    };
    std::array<std::int64_t, 3> steps{0, 0, result.itemsize()};
    if (total * kIntegerCost < kSerialWork && flat_step(a, steps[0]) && flat_step(b, steps[1]) &&
        result.c_contiguous()) {
        body(0, {a.data(), b.data(), result.data()}, steps, total);
        return;
    }
    std::array<NDArray, 2> args{without_overlap(a, std::span<const NDArray>(&result, 1)),
                                without_overlap(b, std::span<const NDArray>(&result, 1))};
    std::array<char*, 3> base{args[0].data(), args[1].data(), result.data()};
    std::array<Shape, 3> strides{broadcast_strides(args[0], shape),
                                 broadcast_strides(args[1], shape), result.strides()};
    strided_loop<3>(shape, base, strides, body);
}

} // namespace pyst::special
