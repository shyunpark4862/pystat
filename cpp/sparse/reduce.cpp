// SPDX-License-Identifier: MIT
/**
 * @file
 * Reductions of sparse matrices (docs/design/sparse.md section 4): every line is reduced as its
 * stored values together with its implicit zeros, so results follow the dense definitions.
 */

#include "sparse/reduce.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

#include <arm_neon.h>

#include "array/cast.hpp"
#include "array/element.hpp"
#include "array/iterate.hpp"
#include "base/error.hpp"
#include "base/thread_pool.hpp"
#include "base/workspace.hpp"

namespace pyst::sparse {

namespace {

using pyst::detail::is_nan;

/** The order of the dense reductions: complex values compare by real, then imaginary part. */
template <class T>
bool less(T x, T y) {
    if constexpr (requires { x.real(); }) {
        return x.real() < y.real() || (x.real() == y.real() && x.imag() < y.imag());
    } else {
        return x < y;
    }
}

template <class T>
T nan_value() {
    if constexpr (requires(T z) { z.real(); }) {
        using R = typename T::value_type;
        return T(std::numeric_limits<R>::quiet_NaN(), std::numeric_limits<R>::quiet_NaN());
    } else if constexpr (std::is_floating_point_v<T>) {
        return std::numeric_limits<T>::quiet_NaN();
    } else {
        return T(0);
    }
}

/** Pairwise sum of n values of a(t) for t in [lo, lo + n). */
template <class A, class Get>
A pairwise(std::int64_t lo, std::int64_t n, Get get) {
    if (n <= 64) {
        A s{};
        for (std::int64_t t = lo; t < lo + n; ++t) {
            s += get(t);
        }
        return s;
    }
    std::int64_t half = n / 2;
    return pairwise<A>(lo, half, get) + pairwise<A>(lo + half, n - half, get);
}

/** The smallest index in [0, width) that line [s, e) of idx does not store, or width. */
std::int64_t first_gap(const std::int32_t* idx, std::int64_t s, std::int64_t e,
                       std::int64_t width) {
    std::int64_t k = 0;
    for (std::int64_t t = s; t < e; ++t, ++k) {
        if (idx[t] != k) {
            return k;
        }
    }
    return k < width ? k : width;
}

[[noreturn]] void raise_nan(const std::string& name) {
    throw ValueError(name + ": the input contains nan and nan=\"raise\"; pass nan=\"omit\" to "
                            "skip nan values");
}

/** The dtype of the dense reduction of an array of dtype d (one probe on a 1 x 1 array). */
DType result_dtype(Reduce op, DType d, const std::string& name) {
    NDArray probe = NDArray::allocate(d, {1, 1}, true);
    ReduceOptions o;
    o.axes = {1};
    return pyst::reduce(op, probe, o, name).dtype();
}

/**
 * Reduce every major line of `a` (length `width` each, implicit zeros included). The result has
 * one value per line, in dtype `out`.
 */
template <class T>
NDArray reduce_lines(const SparseMatrix& a, Reduce op, NanPolicy nan, std::int64_t ddof, DType out,
                     const std::string& name) {
    std::int64_t lines = a.major();
    std::int64_t width = a.minor();
    const T* v = reinterpret_cast<const T*>(a.data.data());
    const std::int64_t* p = a.ptr();
    const std::int32_t* ix = a.idx();
    constexpr bool kFloat = std::is_floating_point_v<T> || is_complex_v<T>;
    using Acc =
        std::conditional_t<is_complex_v<T>, std::complex<double>,
                           std::conditional_t<std::is_floating_point_v<T>, double, std::int64_t>>;
    bool omit = nan == NanPolicy::Omit;
    bool raise = nan == NanPolicy::Raise;
    if (raise && kFloat) {
        for (std::int64_t t = 0; t < a.nnz(); ++t) {
            if (is_nan(v[t])) {
                raise_nan(name);
            }
        }
    }
    auto keep = [&](std::int64_t t) {
        return !(omit && is_nan(v[t]));
    };
    NDArray result;
    switch (op) {
    case Reduce::Sum:
    case Reduce::Mean:
    case Reduce::Var:
    case Reduce::Std: {
        bool mean_like = op != Reduce::Sum;
        if (mean_like && width == 0 && lines > 0) {
            throw ValueError(name + ": the input is empty along the reduced axes; "
                                    "reduce over axes of nonzero length");
        }
        using M = std::conditional_t<is_complex_v<T>, std::complex<double>, double>;
        std::vector<M> stats(static_cast<std::size_t>(lines));
        std::vector<Acc> sums(static_cast<std::size_t>(lines));
        parallel_lines(lines, a.nnz(), [&](std::int64_t i) {
            std::int64_t s = p[i], n = p[i + 1] - p[i];
            Acc sum = pairwise<Acc>(
                s, n, [&](std::int64_t t) { return keep(t) ? static_cast<Acc>(v[t]) : Acc{}; });
            sums[static_cast<std::size_t>(i)] = sum;
            if (!mean_like) {
                return;
            }
            std::int64_t dropped = 0;
            if (omit) {
                for (std::int64_t t = s; t < s + n; ++t) {
                    dropped += keep(t) ? 0 : 1;
                }
            }
            double count = static_cast<double>(width - dropped);
            M mean = static_cast<M>(sum) / count;
            if (op == Reduce::Mean) {
                stats[static_cast<std::size_t>(i)] = mean;
                return;
            }
            // Squared deviations of the stored values, plus the implicit zeros' (0 - mean)^2.
            double dev = pairwise<double>(s, n, [&](std::int64_t t) {
                if (!keep(t)) {
                    return 0.0;
                }
                M d = static_cast<M>(v[t]) - mean;
                if constexpr (is_complex_v<T>) {
                    return std::norm(d);
                } else {
                    return d * d;
                }
            });
            double zeros = count - static_cast<double>(n - dropped);
            if constexpr (is_complex_v<T>) {
                dev += zeros * std::norm(mean);
            } else {
                dev += zeros * mean * mean;
            }
            double var = dev / (count - static_cast<double>(ddof));
            stats[static_cast<std::size_t>(i)] = op == Reduce::Std ? std::sqrt(var) : var;
        });
        if (mean_like && width - ddof <= 0) {
            throw ValueError(name + ": needs more than ddof=" + std::to_string(ddof) +
                             " observations, got " + std::to_string(width) +
                             "; pass a ddof below the number of observations");
        }
        DType compute = !mean_like ? (is_complex_v<T>               ? DType::Complex128
                                      : std::is_floating_point_v<T> ? DType::Float64
                                                                    : DType::Int64)
                        : (is_complex_v<T> && op == Reduce::Mean) ? DType::Complex128
                                                                  : DType::Float64;
        result = NDArray::allocate(compute, {lines});
        for (std::int64_t i = 0; i < lines; ++i) {
            if (!mean_like) {
                reinterpret_cast<Acc*>(result.data())[i] = sums[static_cast<std::size_t>(i)];
            } else if constexpr (is_complex_v<T>) {
                if (op == Reduce::Mean) {
                    reinterpret_cast<std::complex<double>*>(result.data())[i] =
                        stats[static_cast<std::size_t>(i)];
                } else {
                    reinterpret_cast<double*>(result.data())[i] =
                        stats[static_cast<std::size_t>(i)].real();
                }
            } else {
                reinterpret_cast<double*>(result.data())[i] = stats[static_cast<std::size_t>(i)];
            }
        }
        break;
    }
    case Reduce::Any:
    case Reduce::All: {
        result = NDArray::allocate(DType::Bool, {lines});
        bool* r = reinterpret_cast<bool*>(result.data());
        parallel_lines(lines, a.nnz(), [&](std::int64_t i) {
            bool any = false, all = p[i + 1] - p[i] == width;
            for (std::int64_t t = p[i]; t < p[i + 1]; ++t) {
                bool nonzero = !(v[t] == T(0));
                any = any || nonzero;
                all = all && nonzero;
            }
            r[i] = op == Reduce::Any ? any : all;
        });
        break;
    }
    default: {
        {
            if (width == 0) {
                throw ValueError(name + ": the input is empty along the reduced axes; "
                                        "reduce over axes of nonzero length");
            }
            bool largest = op == Reduce::Max || op == Reduce::ArgMax;
            bool arg = op == Reduce::ArgMin || op == Reduce::ArgMax;
            result = NDArray::allocate(arg ? DType::Int64 : a.dtype(), {lines});
            parallel_lines(lines, a.nnz(), [&](std::int64_t i) {
                std::int64_t s = p[i], e = p[i + 1];
                // The best stored value (first in index order), nan first under "propagate".
                std::int64_t best = -1;
                for (std::int64_t t = s; t < e; ++t) {
                    if (is_nan(v[t])) {
                        if (!omit) {
                            best = t;
                            break;
                        }
                        continue;
                    }
                    if (best < 0 || (largest ? less(v[best], v[t]) : less(v[t], v[best]))) {
                        best = t;
                    }
                }
                std::int64_t gap = first_gap(ix, s, e, width);
                T value{};
                std::int64_t index = 0;
                bool zero_wins;
                if (best < 0) {
                    zero_wins = gap < width;
                } else if (is_nan(v[best])) {
                    zero_wins = false;
                } else if (gap >= width) {
                    zero_wins = false;
                } else if (v[best] == T(0)) {
                    zero_wins = gap < ix[best];
                } else {
                    zero_wins = largest ? less(v[best], T(0)) : less(T(0), v[best]);
                }
                if (zero_wins) {
                    value = T(0);
                    index = gap;
                } else if (best >= 0) {
                    value = v[best];
                    index = ix[best];
                } else {
                    // Only nan values under "omit": the result is nan, as for dense input.
                    value = nan_value<T>();
                    index = 0;
                }
                if (arg) {
                    reinterpret_cast<std::int64_t*>(result.data())[i] = index;
                } else {
                    reinterpret_cast<T*>(result.data())[i] = value;
                }
            });
        }
        break;
    }
    }
    if (result.dtype() == out) {
        return result;
    }
    WarningFlags ignored;
    return cast(result, out, ignored);
}

/** Mean, Var or Std of the whole matrix: the global sum and count, then the squared deviations
 * of the stored values per line, plus those of the implicit zeros. */
template <class T>
NDArray whole_moments(const SparseMatrix& a, Reduce op, NanPolicy nan, std::int64_t ddof, DType out,
                      const std::string& name) {
    using M = std::conditional_t<is_complex_v<T>, std::complex<double>, double>;
    if (a.rows == 0 || a.cols == 0) {
        throw ValueError(name + ": the input is empty along the reduced axes; "
                                "reduce over axes of nonzero length");
    }
    const T* v = reinterpret_cast<const T*>(a.data.data());
    const std::int64_t* p = a.ptr();
    std::int64_t lines = a.major();
    bool omit = nan == NanPolicy::Omit;
    if (nan == NanPolicy::Raise) {
        for (std::int64_t t = 0; t < a.nnz(); ++t) {
            if (is_nan(v[t])) {
                raise_nan(name);
            }
        }
    }
    auto keep = [&](std::int64_t t) {
        return !(omit && is_nan(v[t]));
    };
    std::vector<M> sums(static_cast<std::size_t>(lines));
    std::vector<std::int64_t> kept(static_cast<std::size_t>(lines));
    parallel_lines(lines, a.nnz(), [&](std::int64_t i) {
        sums[static_cast<std::size_t>(i)] = pairwise<M>(p[i], p[i + 1] - p[i], [&](std::int64_t t) {
            return keep(t) ? static_cast<M>(v[t]) : M{};
        });
        std::int64_t k = 0;
        for (std::int64_t t = p[i]; t < p[i + 1]; ++t) {
            k += keep(t) ? 1 : 0;
        }
        kept[static_cast<std::size_t>(i)] = k;
    });
    std::int64_t stored = 0;
    std::int64_t dropped = 0;
    for (std::int64_t i = 0; i < lines; ++i) {
        stored += kept[static_cast<std::size_t>(i)];
        dropped += p[i + 1] - p[i] - kept[static_cast<std::size_t>(i)];
    }
    double count =
        static_cast<double>(a.rows) * static_cast<double>(a.cols) - static_cast<double>(dropped);
    M total =
        pairwise<M>(0, lines, [&](std::int64_t i) { return sums[static_cast<std::size_t>(i)]; });
    M mean = total / count;
    NDArray result;
    if (op == Reduce::Mean) {
        result = NDArray::allocate(is_complex_v<T> ? DType::Complex128 : DType::Float64, {});
        *reinterpret_cast<M*>(result.data()) = mean;
    } else {
        if (count - static_cast<double>(ddof) <= 0) {
            throw ValueError(name + ": needs more than ddof=" + std::to_string(ddof) +
                             " observations, got " +
                             std::to_string(static_cast<std::int64_t>(count)) +
                             "; pass a ddof below the number of observations");
        }
        auto square = [](M d) {
            if constexpr (is_complex_v<T>) {
                return std::norm(d);
            } else {
                return d * d;
            }
        };
        std::vector<double> devs(static_cast<std::size_t>(lines));
        parallel_lines(lines, a.nnz(), [&](std::int64_t i) {
            devs[static_cast<std::size_t>(i)] =
                pairwise<double>(p[i], p[i + 1] - p[i], [&](std::int64_t t) {
                    return keep(t) ? square(static_cast<M>(v[t]) - mean) : 0.0;
                });
        });
        double dev = pairwise<double>(
            0, lines, [&](std::int64_t i) { return devs[static_cast<std::size_t>(i)]; });
        dev += (count - static_cast<double>(stored)) * square(mean);
        double var = dev / (count - static_cast<double>(ddof));
        result = NDArray::allocate(DType::Float64, {});
        *reinterpret_cast<double*>(result.data()) = op == Reduce::Std ? std::sqrt(var) : var;
    }
    if (result.dtype() == out) {
        return result;
    }
    WarningFlags ignored;
    return cast(result, out, ignored);
}

/** A compensated (Neumaier) sum, for accumulating across lines without a pairwise tree. */
template <class M>
struct Compensated {
    M sum{};
    M err{};
    void add(M x) {
        if constexpr (requires { x.real(); }) {
            double r = sum.real(), i = sum.imag(), er = err.real(), ei = err.imag();
            step(r, er, x.real());
            step(i, ei, x.imag());
            sum = M(r, i);
            err = M(er, ei);
        } else {
            step(sum, err, x);
        }
    }
    /** The correction: the accumulated error while the sum is finite, zero once it is not (an
     * infinite or NaN sum makes the error NaN, and the sum alone is the result then). */
    M correction() const {
        if constexpr (requires { sum.real(); }) {
            return M(std::isfinite(sum.real()) ? err.real() : 0.0,
                     std::isfinite(sum.imag()) ? err.imag() : 0.0);
        } else {
            return std::isfinite(sum) ? err : M(0);
        }
    }
    M value() const { return sum + correction(); }
    static void step(double& s, double& e, double x) {
        // The exact rounding error of s + x by Knuth's TwoSum, without a comparison of the
        // magnitudes: the same error as Neumaier's selected correction, in fewer operations.
        double t = s + x;
        double z = t - s;
        e += (s - (t - z)) + (x - z);
        s = t;
    }
};

/**
 * Any or All across the major lines (one result per minor index), without transposing the
 * storage: the blocks of scatter_blocks mark (Any) or count (All) the nonzero stored values of
 * each position in their own buffers, which are combined in block order. A position is all
 * nonzero when every line stores a nonzero value there.
 */
template <class T>
NDArray cross_any_all(const SparseMatrix& a, Reduce op, NanPolicy nan, const std::string& name) {
    constexpr bool kFloat = std::is_floating_point_v<T> || is_complex_v<T>;
    std::int64_t lines = a.major();
    std::int64_t width = a.minor();
    const T* v = reinterpret_cast<const T*>(a.data.data());
    const std::int64_t* p = a.ptr();
    const std::int32_t* ix = a.idx();
    if (nan == NanPolicy::Raise && kFloat) {
        for (std::int64_t t = 0; t < a.nnz(); ++t) {
            if (is_nan(v[t])) {
                raise_nan(name);
            }
        }
    }
    std::vector<std::int64_t> bounds = scatter_blocks(p, lines, width);
    std::int64_t blocks = static_cast<std::int64_t>(bounds.size()) - 1;
    auto range = [&](std::int64_t b) {
        return std::pair{p[bounds[static_cast<std::size_t>(b)]],
                         p[bounds[static_cast<std::size_t>(b + 1)]]};
    };
    NDArray result = NDArray::allocate(DType::Bool, {width});
    bool* r = reinterpret_cast<bool*>(result.data());
    if (op == Reduce::Any) {
        std::vector<std::uint8_t> buf(
            static_cast<std::size_t>(std::max<std::int64_t>(blocks, 1) * width), 0);
        parallel_for(blocks, [&](std::int64_t b) {
            std::uint8_t* m = buf.data() + b * width;
            auto [s, e] = range(b);
            for (std::int64_t t = s; t < e; ++t) {
                m[ix[t]] |= v[t] == T(0) ? 0 : 1;
            }
        });
        for (std::int64_t j = 0; j < width; ++j) {
            std::uint8_t any = 0;
            for (std::int64_t b = 0; b < blocks; ++b) {
                any |= buf[static_cast<std::size_t>(b * width + j)];
            }
            r[j] = any != 0;
        }
        return result;
    }
    std::vector<std::int64_t> buf(
        static_cast<std::size_t>(std::max<std::int64_t>(blocks, 1) * width), 0);
    parallel_for(blocks, [&](std::int64_t b) {
        std::int64_t* c = buf.data() + b * width;
        auto [s, e] = range(b);
        for (std::int64_t t = s; t < e; ++t) {
            c[ix[t]] += v[t] == T(0) ? 0 : 1;
        }
    });
    for (std::int64_t j = 0; j < width; ++j) {
        std::int64_t count = 0;
        for (std::int64_t b = 0; b < blocks; ++b) {
            count += buf[static_cast<std::size_t>(b * width + j)];
        }
        r[j] = count == lines;
    }
    return result;
}

/**
 * Sum, Mean, Var or Std across the major lines (one result per minor index). The lines are cut
 * into blocks of about 2^18 stored values (boundaries depend on the data only); each block
 * accumulates into its own compensated buffer and the buffers are added in block order, so the
 * result does not depend on the thread count.
 */
template <class T>
NDArray cross_moments(const SparseMatrix& a, Reduce op, NanPolicy nan, std::int64_t ddof, DType out,
                      const std::string& name) {
    constexpr bool kInt = !is_complex_v<T> && !std::is_floating_point_v<T>;
    using M = std::conditional_t<is_complex_v<T>, std::complex<double>, double>;
    std::int64_t lines = a.major();
    std::int64_t width = a.minor();
    const T* v = reinterpret_cast<const T*>(a.data.data());
    const std::int64_t* p = a.ptr();
    const std::int32_t* ix = a.idx();
    bool omit = nan == NanPolicy::Omit;
    if (nan == NanPolicy::Raise) {
        for (std::int64_t t = 0; t < a.nnz(); ++t) {
            if (is_nan(v[t])) {
                raise_nan(name);
            }
        }
    }
    bool mean_like = op != Reduce::Sum;
    if (mean_like && lines == 0 && width > 0) {
        throw ValueError(name + ": the input is empty along the reduced axes; "
                                "reduce over axes of nonzero length");
    }
    std::vector<std::int64_t> bounds = scatter_blocks(p, lines, width);
    std::int64_t blocks = static_cast<std::int64_t>(bounds.size()) - 1;
    auto keep = [&](std::int64_t t) {
        return !(omit && is_nan(v[t]));
    };
    // Integer sums are exact in int64 (wrapping like the dense sum).
    if constexpr (kInt) {
        if (!mean_like) {
            std::vector<std::int64_t> buf(
                static_cast<std::size_t>(std::max<std::int64_t>(blocks, 1) * width), 0);
            parallel_for(blocks, [&](std::int64_t b) {
                std::int64_t* r = buf.data() + b * width;
                for (std::int64_t t = p[bounds[static_cast<std::size_t>(b)]];
                     t < p[bounds[static_cast<std::size_t>(b + 1)]]; ++t) {
                    r[ix[t]] = static_cast<std::int64_t>(
                        static_cast<std::uint64_t>(r[ix[t]]) +
                        static_cast<std::uint64_t>(static_cast<std::int64_t>(v[t])));
                }
            });
            NDArray result = NDArray::allocate(DType::Int64, {width});
            auto* o = reinterpret_cast<std::int64_t*>(result.data());
            for (std::int64_t j = 0; j < width; ++j) {
                std::uint64_t total = 0;
                for (std::int64_t b = 0; b < blocks; ++b) {
                    total +=
                        static_cast<std::uint64_t>(buf[static_cast<std::size_t>(b * width + j)]);
                }
                o[j] = static_cast<std::int64_t>(total);
            }
            WarningFlags ignored;
            return result.dtype() == out ? result : cast(result, out, ignored);
        }
    }
    // The block buffers live in a per-thread workspace reused from call to call (a fresh
    // allocation of the large ones costs page faults comparable to the scatter itself); each
    // block clears its own part.
    auto buffers = workspace<Compensated<M>, kSparseSlots + 2>(blocks * width);
    Compensated<M>* buf = buffers;
    auto accumulate = [&](auto value_of, std::vector<std::int64_t>* dropped) {
        if (dropped) {
            dropped->assign(static_cast<std::size_t>(std::max<std::int64_t>(blocks, 1) * width), 0);
        }
        parallel_for(blocks, [&](std::int64_t b) {
            Compensated<M>* r = buf + b * width;
            std::fill(r, r + width, Compensated<M>{});
            std::int64_t* d = dropped ? dropped->data() + b * width : nullptr;
            for (std::int64_t t = p[bounds[static_cast<std::size_t>(b)]];
                 t < p[bounds[static_cast<std::size_t>(b + 1)]]; ++t) {
                if (!keep(t)) {
                    if (d) {
                        ++d[ix[t]];
                    }
                    continue;
                }
                r[ix[t]].add(value_of(t, ix[t]));
            }
        });
    };
    // put(j, value) for every position j: the block buffers added in block order, in tiles of
    // positions so that each buffer is read contiguously; tiles are independent.
    auto combine = [&](auto put) {
        constexpr std::int64_t kTile = 512;
        parallel_blocks(
            width, kTile,
            [&](std::int64_t, std::int64_t lo, std::int64_t hi) {
                // Raw storage, so that only the n entries in use are initialized (a default
                // initialized array would clear all kTile of them on every call).
                alignas(Compensated<M>) std::byte raw[kTile * sizeof(Compensated<M>)];
                auto* c = reinterpret_cast<Compensated<M>*>(raw);
                std::int64_t n = hi - lo;
                std::uninitialized_fill(c, c + n, Compensated<M>{});
                for (std::int64_t b = 0; b < blocks; ++b) {
                    const Compensated<M>* x = buf + b * width + lo;
                    for (std::int64_t i = 0; i < n; ++i) {
                        c[i].add(x[i].sum);
                        c[i].add(x[i].correction());
                    }
                }
                for (std::int64_t i = 0; i < n; ++i) {
                    put(lo + i, c[i].value());
                }
            },
            kSerialElements / std::max<std::int64_t>(blocks, 1));
    };
    if (!mean_like) {
        accumulate([&](std::int64_t t, std::int32_t) { return static_cast<M>(v[t]); }, nullptr);
        NDArray result =
            NDArray::allocate(is_complex_v<T> ? DType::Complex128 : DType::Float64, {width});
        M* o = reinterpret_cast<M*>(result.data());
        combine([&](std::int64_t j, M value) { o[j] = value; });
        WarningFlags ignored;
        return result.dtype() == out ? result : cast(result, out, ignored);
    }
    std::vector<std::int64_t> dropped;
    accumulate([&](std::int64_t t, std::int32_t) { return static_cast<M>(v[t]); },
               omit ? &dropped : nullptr);
    std::vector<M> total(static_cast<std::size_t>(width));
    std::vector<double> count(static_cast<std::size_t>(width), static_cast<double>(lines));
    std::vector<double> stored(static_cast<std::size_t>(width), 0);
    if (op == Reduce::Var || op == Reduce::Std) {
        for (std::int64_t t = 0; t < a.nnz(); ++t) {
            stored[static_cast<std::size_t>(ix[t])] += keep(t) ? 1 : 0;
        }
    }
    combine([&](std::int64_t j, M value) { total[static_cast<std::size_t>(j)] = value; });
    if (omit) {
        for (std::int64_t j = 0; j < width; ++j) {
            for (std::int64_t b = 0; b < blocks; ++b) {
                count[static_cast<std::size_t>(j)] -=
                    static_cast<double>(dropped[static_cast<std::size_t>(b * width + j)]);
            }
        }
    }
    NDArray result;
    {
        std::vector<M> mean(static_cast<std::size_t>(width));
        for (std::int64_t j = 0; j < width; ++j) {
            mean[static_cast<std::size_t>(j)] =
                total[static_cast<std::size_t>(j)] / count[static_cast<std::size_t>(j)];
        }
        if (op == Reduce::Mean) {
            result =
                NDArray::allocate(is_complex_v<T> ? DType::Complex128 : DType::Float64, {width});
            std::copy(mean.begin(), mean.end(), reinterpret_cast<M*>(result.data()));
        } else {
            if (static_cast<double>(lines - ddof) <= 0 && width > 0) {
                throw ValueError(name + ": needs more than ddof=" + std::to_string(ddof) +
                                 " observations, got " + std::to_string(lines) +
                                 "; pass a ddof below the number of observations");
            }
            auto square = [](M d) -> M {
                if constexpr (is_complex_v<T>) {
                    return M(std::norm(d), 0);
                } else {
                    return d * d;
                }
            };
            accumulate(
                [&](std::int64_t t, std::int32_t j) {
                    return square(static_cast<M>(v[t]) - mean[static_cast<std::size_t>(j)]);
                },
                nullptr);
            std::vector<M> devs(static_cast<std::size_t>(width));
            combine([&](std::int64_t j, M value) { devs[static_cast<std::size_t>(j)] = value; });
            result = NDArray::allocate(DType::Float64, {width});
            auto* o = reinterpret_cast<double*>(result.data());
            for (std::int64_t j = 0; j < width; ++j) {
                auto ju = static_cast<std::size_t>(j);
                M dev = devs[ju] + (count[ju] - stored[ju]) * square(mean[ju]);
                double var;
                if constexpr (is_complex_v<T>) {
                    var = dev.real() / (count[ju] - static_cast<double>(ddof));
                } else {
                    var = dev / (count[ju] - static_cast<double>(ddof));
                }
                o[j] = op == Reduce::Std ? std::sqrt(var) : var;
            }
        }
    }
    WarningFlags ignored;
    return result.dtype() == out ? result : cast(result, out, ignored);
}

} // namespace

namespace {

/**
 * Under nan="omit", a result line whose every entry is a stored nan has no value left, like an
 * empty reduction (the dense rule): an error for the reductions without an identity.
 */
/** The extreme of the stored values of one block, the count of those that are not nan, and
 * whether a nan was seen. */
template <class T>
struct Extreme {
    T best{};
    std::int64_t values = 0;
    bool nan = false;
};

/** Lane-wise Min or Max of four vectors of float64 or float32 with NEON: the propagating forms
 * (vmaxq, vminq) for "propagate" and "raise", whose result is nan exactly when a nan was read,
 * and the number-preferring forms (vmaxnmq, vminnmq) for "omit", which start from nan and stay
 * nan only when every value read was nan. */
template <class T>
Extreme<T> block_extreme_neon(const T* v, std::int64_t s, std::int64_t e, bool largest, bool omit) {
    constexpr bool kDouble = std::is_same_v<T, double>;
    using V = std::conditional_t<kDouble, float64x2_t, float32x4_t>;
    constexpr std::int64_t kWidth = kDouble ? 2 : 4;
    auto dup = [](T x) {
        if constexpr (kDouble) {
            return vdupq_n_f64(x);
        } else {
            return vdupq_n_f32(x);
        }
    };
    auto load = [](const T* q) {
        if constexpr (kDouble) {
            return vld1q_f64(q);
        } else {
            return vld1q_f32(q);
        }
    };
    auto pick = [largest, omit](V x, V y) {
        if constexpr (kDouble) {
            return omit ? (largest ? vmaxnmq_f64(x, y) : vminnmq_f64(x, y))
                        : (largest ? vmaxq_f64(x, y) : vminq_f64(x, y));
        } else {
            return omit ? (largest ? vmaxnmq_f32(x, y) : vminnmq_f32(x, y))
                        : (largest ? vmaxq_f32(x, y) : vminq_f32(x, y));
        }
    };
    T init =
        omit ? std::numeric_limits<T>::quiet_NaN()
             : (largest ? -std::numeric_limits<T>::infinity() : std::numeric_limits<T>::infinity());
    V acc0 = dup(init), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    std::int64_t t = s;
    for (; t + 4 * kWidth <= e; t += 4 * kWidth) {
        acc0 = pick(acc0, load(v + t));
        acc1 = pick(acc1, load(v + t + kWidth));
        acc2 = pick(acc2, load(v + t + 2 * kWidth));
        acc3 = pick(acc3, load(v + t + 3 * kWidth));
    }
    for (; t + kWidth <= e; t += kWidth) {
        acc0 = pick(acc0, load(v + t));
    }
    V acc = pick(pick(acc0, acc1), pick(acc2, acc3));
    for (; t < e; ++t) {
        acc = pick(acc, dup(v[t]));
    }
    T lanes[kWidth];
    if constexpr (kDouble) {
        vst1q_f64(lanes, acc);
    } else {
        vst1q_f32(lanes, acc);
    }
    T best = lanes[0];
    for (std::int64_t k = 1; k < kWidth; ++k) {
        V x = dup(best), y = dup(lanes[k]);
        T r[kWidth];
        if constexpr (kDouble) {
            vst1q_f64(r, pick(x, y));
        } else {
            vst1q_f32(r, pick(x, y));
        }
        best = r[0];
    }
    Extreme<T> out;
    if (best != best) {
        // Propagating: a nan was read. Number-preferring: every value was nan.
        out.nan = true;
        return out;
    }
    out.best = best;
    out.values = e - s;
    if (omit) {
        // Whether some nan was skipped does not matter under "omit".
        out.values = 1;
    }
    return out;
}

/** Min or Max of the stored values in [s, e); nan never wins a comparison under "omit". */
template <class T>
Extreme<T> block_extreme(const T* v, std::int64_t s, std::int64_t e, bool largest, bool omit) {
    if constexpr (std::is_same_v<T, double> || std::is_same_v<T, float>) {
        return block_extreme_neon(v, s, e, largest, omit);
    } else {
        Extreme<T> r;
        for (std::int64_t t = s; t < e; ++t) {
            if (is_nan(v[t])) {
                r.nan = true;
                continue;
            }
            if (r.values == 0 || (largest ? less(r.best, v[t]) : less(v[t], r.best))) {
                r.best = v[t];
            }
            ++r.values;
        }
        return r;
    }
}

/**
 * Min or Max over the whole matrix straight from the data array, in parallel blocks combined in
 * block order (the value of an extreme does not depend on the order). Returns nothing when the
 * result is a zero and implicit zeros exist: then which zero comes first in C order (a stored
 * -0.0 or an implicit +0.0) decides, and the caller takes the line-wise path.
 */
template <class T>
std::optional<NDArray> whole_extreme(const SparseMatrix& a, bool largest, NanPolicy nan,
                                     const std::string& name) {
    const T* v = reinterpret_cast<const T*>(a.data.data());
    std::int64_t n = a.nnz();
    bool zeros = n < a.rows * a.cols;
    std::int64_t blocks = std::max<std::int64_t>(1, (n + kBlockElements - 1) / kBlockElements);
    std::vector<Extreme<T>> parts(static_cast<std::size_t>(blocks));
    auto run = [&](std::int64_t b) {
        parts[static_cast<std::size_t>(b)] =
            block_extreme(v, b * kBlockElements, std::min(n, (b + 1) * kBlockElements), largest,
                          nan == NanPolicy::Omit);
    };
    // The vectorized comparisons take about 0.1 ns per value, so waking the pool (some 10 us)
    // pays only from about 2^18 values.
    if (n < 8 * kSerialElements) {
        for (std::int64_t b = 0; b < blocks; ++b) {
            run(b);
        }
    } else {
        parallel_for(blocks, run);
    }
    Extreme<T> total;
    for (const Extreme<T>& p : parts) {
        total.nan = total.nan || p.nan;
        if (p.values > 0 && (total.values == 0 ||
                             (largest ? less(total.best, p.best) : less(p.best, total.best)))) {
            total.best = p.best;
        }
        total.values += p.values;
    }
    NDArray out = NDArray::allocate(a.dtype(), {});
    T* o = reinterpret_cast<T*>(out.data());
    if (total.nan && nan == NanPolicy::Raise) {
        raise_nan(name);
    }
    if (total.nan && nan == NanPolicy::Propagate) {
        // The first nan in C order, as for dense input (complex nan values differ in their
        // other part): in CSR the first in storage order, in CSC the one with the smallest flat
        // index among the first nan of each column.
        const std::int64_t* p = a.ptr();
        const std::int32_t* ix = a.idx();
        std::int64_t first = -1, flat = 0;
        for (std::int64_t j = 0; j < a.major(); ++j) {
            for (std::int64_t t = p[j]; t < p[j + 1]; ++t) {
                if (is_nan(v[t])) {
                    std::int64_t f = a.csr ? 0 : ix[t] * a.cols + j;
                    if (first < 0 || f < flat) {
                        first = t;
                        flat = f;
                    }
                    break;
                }
            }
            if (a.csr && first >= 0) {
                break;
            }
        }
        *o = v[first];
        return out;
    }
    if (zeros) {
        if (total.values > 0 && total.best == T(0)) {
            return std::nullopt;
        }
        if (total.values == 0 || (largest ? less(total.best, T(0)) : less(T(0), total.best))) {
            *o = T(0);
            return out;
        }
    }
    // Under "omit" with only nan values and no implicit zeros, check_omitted has raised.
    *o = total.values > 0 ? total.best : nan_value<T>();
    return out;
}

void check_omitted(const SparseMatrix& a, std::optional<int> axis, const std::string& name) {
    std::int64_t lines = a.major(), width = a.minor();
    const std::int64_t* p = a.ptr();
    const std::int32_t* ix = a.idx();
    std::vector<std::uint8_t> nan_flag(static_cast<std::size_t>(a.nnz()));
    visit_numeric(a.dtype(), [&]<class T>() {
        const T* v = reinterpret_cast<const T*>(a.data.data());
        for (std::int64_t t = 0; t < a.nnz(); ++t) {
            nan_flag[static_cast<std::size_t>(t)] = is_nan(v[t]) ? 1 : 0;
        }
        return 0;
    });
    bool along_major = axis && ((*axis == 1) == a.csr);
    bool empty_line = false;
    if (!axis) {
        // The whole matrix: every entry stored, and every one nan.
        empty_line =
            lines * width > 0 && a.nnz() == lines * width &&
            std::all_of(nan_flag.begin(), nan_flag.end(), [](std::uint8_t f) { return f; });
    } else if (along_major) {
        for (std::int64_t i = 0; i < lines && !empty_line; ++i) {
            std::int64_t n = p[i + 1] - p[i];
            empty_line = width > 0 && n == width &&
                         std::all_of(nan_flag.begin() + p[i], nan_flag.begin() + p[i + 1],
                                     [](std::uint8_t f) { return f; });
        }
    } else {
        std::vector<std::int64_t> nans(static_cast<std::size_t>(width), 0);
        for (std::int64_t t = 0; t < a.nnz(); ++t) {
            nans[static_cast<std::size_t>(ix[t])] += nan_flag[static_cast<std::size_t>(t)];
        }
        empty_line = lines > 0 && std::any_of(nans.begin(), nans.end(),
                                              [lines](std::int64_t c) { return c == lines; });
    }
    if (empty_line) {
        throw ValueError(name + ": every value along the reduced axes is nan, so nothing is left "
                                "after nan=\"omit\"; reduce fewer values or use "
                                "nan=\"propagate\"");
    }
}

} // namespace

NDArray reduce(const SparseMatrix& a, Reduce op, std::optional<int> axis, bool keepdims,
               NanPolicy nan, std::int64_t ddof, const std::string& name) {
    if (nan == NanPolicy::Omit && op != Reduce::Sum && op != Reduce::Any && op != Reduce::All &&
        op != Reduce::Prod && op != Reduce::LogSumExp) {
        check_omitted(a, axis, name);
    }
    switch (op) {
    case Reduce::Prod:
    case Reduce::LogSumExp:
        throw TypeError(name + ": not defined for sparse matrices (its value at zero is not "
                               "zero); convert with pyst.sparse.to_dense(a) first");
    default:
        break;
    }
    DType out = result_dtype(op, a.dtype(), name);
    if (!axis) {
        // The whole matrix, in C order for the arg- reductions.
        SparseMatrix c =
            (op == Reduce::ArgMin || op == Reduce::ArgMax) && !a.csr ? asformat(a, true) : a;
        // The lines are reduced, then their results combined.
        if (op == Reduce::Sum || op == Reduce::Any || op == Reduce::All) {
            NDArray per = visit_numeric(c.dtype(), [&]<class T>() {
                return reduce_lines<T>(c, op, nan, 0, op == Reduce::Sum ? out : DType::Bool, name);
            });
            ReduceOptions o;
            o.nan = NanPolicy::Propagate;
            if (op == Reduce::All && c.minor() == 0) {
                NDArray t = NDArray::allocate(DType::Bool, {}, false);
                *reinterpret_cast<bool*>(t.data()) = true;
                return t;
            }
            return pyst::reduce(op, per, o, name);
        }
        if (op == Reduce::Mean || op == Reduce::Var || op == Reduce::Std) {
            return visit_numeric(c.dtype(), [&]<class T>() {
                return whole_moments<T>(c, op, nan, ddof, out, name);
            });
        }
        if (c.rows * c.cols == 0) {
            throw ValueError(name + ": the input is empty along the reduced axes; "
                                    "reduce over axes of nonzero length");
        }
        bool arg = op == Reduce::ArgMin || op == Reduce::ArgMax;
        if (!arg && out == c.dtype()) {
            std::optional<NDArray> fast = visit_numeric(c.dtype(), [&]<class T>() {
                return whole_extreme<T>(c, op == Reduce::Max, nan, name);
            });
            if (fast) {
                return *fast;
            }
        }
        // ArgMin, ArgMax and zero results: reduce rows (C order), then pick among the row
        // results.
        SparseMatrix rows = c.csr ? c : asformat(c, true);
        NDArray value = visit_numeric(rows.dtype(), [&]<class T>() {
            return reduce_lines<T>(rows,
                                   arg ? (op == Reduce::ArgMin ? Reduce::Min : Reduce::Max) : op,
                                   nan, 0, rows.dtype(), name);
        });
        NDArray where =
            arg ? visit_numeric(rows.dtype(),
                                [&]<class T>() {
                                    return reduce_lines<T>(rows, op, nan, 0, DType::Int64, name);
                                })
                : NDArray();
        ReduceOptions o;
        o.nan = nan == NanPolicy::Omit ? NanPolicy::Omit : NanPolicy::Propagate;
        if (!arg) {
            return pyst::reduce(op, value, o, name);
        }
        NDArray k = pyst::reduce(op, value, o, name);
        std::int64_t row = *reinterpret_cast<std::int64_t*>(k.data());
        NDArray flat_index = NDArray::allocate(DType::Int64, {});
        *reinterpret_cast<std::int64_t*>(flat_index.data()) =
            row * rows.cols + reinterpret_cast<const std::int64_t*>(where.data())[row];
        return flat_index;
    }
    // Axis 1 reduces within rows (CSR lines), axis 0 within columns (CSC lines). Sums and
    // moments across the lines use block buffers; the other reductions transpose the storage.
    bool want_csr = *axis == 1;
    bool moments =
        op == Reduce::Sum || op == Reduce::Mean || op == Reduce::Var || op == Reduce::Std;
    NDArray r;
    if (a.csr != want_csr && moments) {
        r = visit_numeric(a.dtype(),
                          [&]<class T>() { return cross_moments<T>(a, op, nan, ddof, out, name); });
    } else if (a.csr != want_csr && (op == Reduce::Any || op == Reduce::All)) {
        r = visit_numeric(a.dtype(), [&]<class T>() { return cross_any_all<T>(a, op, nan, name); });
    } else {
        SparseMatrix lines = a.csr == want_csr ? a : asformat(a, want_csr);
        r = visit_numeric(lines.dtype(), [&]<class T>() {
            return reduce_lines<T>(lines, op, nan, ddof, out, name);
        });
    }
    if (keepdims) {
        return r.reshaped(*axis == 1 ? Shape{a.rows, 1} : Shape{1, a.cols});
    }
    return r;
}

} // namespace pyst::sparse
