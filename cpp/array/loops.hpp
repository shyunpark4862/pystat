// SPDX-License-Identifier: MIT
/**
 * @file
 * Typed inner loops of the element-wise kernels, and the driver that runs them over broadcast
 * operands of any dtype.
 *
 * The driver (run_binary, run_unary) walks the operands with strided_loop, classifies every
 * operand of each inner run (iterate.hpp: contiguous, scalar or strided) and calls the matching
 * typed loop. Contiguous loops are plain loops over typed pointers, which clang vectorizes; an
 * operand whose dtype differs from the compute dtype is converted per chunk into a buffer first
 * (cast on load), never through a temporary array.
 */

#pragma once

#include <algorithm>
#include <complex>
#include <concepts>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "array/ndarray.hpp"

namespace pyst {

/** The dtype whose elements have C++ type T (numeric dtypes). */
template <class T>
constexpr DType dtype_of() {
    if constexpr (std::is_same_v<T, bool>) {
        return DType::Bool;
    } else if constexpr (std::is_same_v<T, std::uint8_t>) {
        return DType::UInt8;
    } else if constexpr (std::is_same_v<T, std::int32_t>) {
        return DType::Int32;
    } else if constexpr (std::is_same_v<T, std::int64_t>) {
        return DType::Int64;
    } else if constexpr (std::is_same_v<T, float>) {
        return DType::Float32;
    } else if constexpr (std::is_same_v<T, double>) {
        return DType::Float64;
    } else if constexpr (std::is_same_v<T, std::complex<float>>) {
        return DType::Complex64;
    } else {
        static_assert(std::is_same_v<T, std::complex<double>>);
        return DType::Complex128;
    }
}

/**
 * The typed loops of one binary operation for one compute type and one result type, behind
 * type-erased pointers so that they fit a dispatch table. Every pointer computes the same
 * function of each element pair; only the access pattern differs.
 *
 * The dense loops take `a`, `b` and `out` as typed pointers of contiguous, aligned runs, or as one
 * element (read unaligned) for a scalar operand. Loops named "into" are for an output that is the
 * very same elements as one input: clang vectorizes them without the runtime overlap check that
 * would send an in-place call of the general loop to its scalar version. For other outputs clang
 * checks overlap itself.
 */
struct BinaryLoop {
    using Dense = void (*)(const void* a, const void* b, void* out, std::int64_t n);
    Dense contiguous;        ///< All three contiguous.
    Dense contiguous_into_a; ///< All three contiguous, `out` is `a`.
    Dense contiguous_into_b; ///< All three contiguous, `out` is `b`.
    Dense scalar_a;          ///< `a` scalar, `b` and `out` contiguous.
    Dense scalar_a_into_b;   ///< `a` scalar, `out` is `b`.
    Dense scalar_b;          ///< `b` scalar, `a` and `out` contiguous.
    Dense scalar_b_into_a;   ///< `b` scalar, `out` is `a`.
    /** Any layout, through byte steps. */
    void (*strided)(const char* a, std::int64_t a_step, const char* b, std::int64_t b_step,
                    char* out, std::int64_t out_step, std::int64_t n);
    DType compute;     ///< dtype of both inputs as the loops read them.
    DType result;      ///< dtype of the output.
    std::int32_t cost; ///< Work per element in units of one addition (strided_loop).
};

/** The typed loops of one unary operation; see BinaryLoop. */
struct UnaryLoop {
    using Dense = void (*)(const void* x, void* out, std::int64_t n);
    Dense contiguous;      ///< `x` and `out` contiguous.
    Dense contiguous_into; ///< `x` and `out` contiguous, `out` is `x`.
    /** Any layout, through byte steps. */
    void (*strided)(const char* x, std::int64_t x_step, char* out, std::int64_t out_step,
                    std::int64_t n);
    DType compute;
    DType result;
    std::int32_t cost;
};

/**
 * Apply `loop` to `a` and `b`, broadcast to the shape of `out`, writing `out`. Inputs of another
 * dtype than `loop.compute` are converted on load by the casting rules (warnings are not counted).
 *
 * @pre `out` has the broadcast shape and dtype `loop.result`, and either does not overlap an input
 *      or is the very same view as it.
 */
void run_binary(const BinaryLoop& loop, const NDArray& a, const NDArray& b, const NDArray& out);

/** Apply `loop` to `x`, writing `out`; as run_binary. */
void run_unary(const UnaryLoop& loop, const NDArray& x, const NDArray& out);

namespace loops {

// The loops below are the only place where element-wise operations are applied. Each is a plain
// counted loop so that clang vectorizes it when the operation allows (NEON, 128 bits); the
// per-element operation is the same in every variant and in the vector body and its scalar tail,
// so results do not depend on the layout, on run boundaries or on threads.

/**
 * A binary operation that evaluates several elements at once with vector intrinsics provides
 * `block(a, a_step, b, b_step, out, n)`, out[i] = op(a[i a_step], b[i b_step]) for steps 0 or 1,
 * with the same values as `operator()` element by element and with out allowed to be the very
 * same elements as a or b. The dense loops then hand it their whole run.
 */
template <class Op, class C, class R>
concept HasBlock = requires(const Op op, const C* a, const C* b, R* out, std::int64_t n) {
    op.block(a, n, b, n, out, n);
};

/**
 * The step dispatch of a `block`: `run.template operator()<A, B>(start, m)` for consecutive
 * chunks [start, start + m) of the n elements, at most `chunk` long, with A and B the steps of
 * the two operands as template arguments (at most one of a_step and b_step is 0), so that each
 * combination compiles to its own loop.
 */
template <class Run>
void for_block_steps(std::int64_t a_step, std::int64_t b_step, std::int64_t n, std::int64_t chunk,
                     Run&& run) {
    for (std::int64_t start = 0; start < n; start += chunk) {
        const std::int64_t m = std::min(chunk, n - start);
        if (a_step != 0 && b_step != 0) {
            run.template operator()<1, 1>(start, m);
        } else if (a_step == 0) {
            run.template operator()<0, 1>(start, m);
        } else {
            run.template operator()<1, 0>(start, m);
        }
    }
}

template <class C, class R, class Op>
void binary_contiguous(const C* a, const C* b, R* out, std::int64_t n) {
    const Op op{};
    if constexpr (HasBlock<Op, C, R>) {
        op.block(a, 1, b, 1, out, n);
        return;
    }
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = op(a[i], b[i]);
    }
}

template <class C, class Op>
void binary_into_a(C* a, const C* b, std::int64_t n) {
    const Op op{};
    if constexpr (HasBlock<Op, C, C>) {
        op.block(a, 1, b, 1, a, n);
        return;
    }
    for (std::int64_t i = 0; i < n; ++i) {
        a[i] = op(a[i], b[i]);
    }
}

template <class C, class Op>
void binary_into_b(const C* a, C* b, std::int64_t n) {
    const Op op{};
    if constexpr (HasBlock<Op, C, C>) {
        op.block(a, 1, b, 1, b, n);
        return;
    }
    for (std::int64_t i = 0; i < n; ++i) {
        b[i] = op(a[i], b[i]);
    }
}

template <class C, class R, class Op>
void binary_scalar_a(C a, const C* b, R* out, std::int64_t n) {
    const Op op{};
    if constexpr (HasBlock<Op, C, R>) {
        op.block(&a, 0, b, 1, out, n);
        return;
    }
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = op(a, b[i]);
    }
}

template <class C, class Op>
void binary_scalar_a_into_b(C a, C* b, std::int64_t n) {
    const Op op{};
    if constexpr (HasBlock<Op, C, C>) {
        op.block(&a, 0, b, 1, b, n);
        return;
    }
    for (std::int64_t i = 0; i < n; ++i) {
        b[i] = op(a, b[i]);
    }
}

template <class C, class R, class Op>
void binary_scalar_b(const C* a, C b, R* out, std::int64_t n) {
    const Op op{};
    if constexpr (HasBlock<Op, C, R>) {
        op.block(a, 1, &b, 0, out, n);
        return;
    }
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = op(a[i], b);
    }
}

template <class C, class Op>
void binary_scalar_b_into_a(C* a, C b, std::int64_t n) {
    const Op op{};
    if constexpr (HasBlock<Op, C, C>) {
        op.block(a, 1, &b, 0, a, n);
        return;
    }
    for (std::int64_t i = 0; i < n; ++i) {
        a[i] = op(a[i], b);
    }
}

/**
 * A unary operation whose rare cases would keep its loop from vectorizing (a call into the
 * platform library, say) splits itself into `fast(v)`, without them, and `rare(v)` and
 * `slow(v)`; its `operator()` is `rare(v) ? slow(v) : fast(v)`. The contiguous loops then compute
 * `fast` for every element in a vectorized pass and recompute the rare elements with `slow`, which
 * gives the same values as `operator()`.
 */
template <class Op, class C>
concept HasRareCases = requires(const Op op, C v) {
    op.fast(v);
    op.rare(v);
    op.slow(v);
};

/**
 * An operation with rare cases whose fast pass clang does not vectorize by itself provides
 * `fast_block(x, out, n)`: out[i] = fast(x[i]) for every i, by vector intrinsics, returning
 * whether any element is rare.
 */
template <class Op, class C, class R>
concept HasFastBlock = requires(const Op op, const C* x, R* out, std::int64_t n) {
    { op.fast_block(x, out, n) } -> std::same_as<bool>;
};

/**
 * A unary operation that evaluates several elements at once with vector intrinsics provides
 * `block(x, out, n)`: out[i] = op(x[i]) for every i, with the same values as `operator()` element
 * by element and with out allowed to be the very same elements as x. The dense loops then hand it
 * their whole run.
 */
template <class Op, class C, class R>
concept HasUnaryBlock =
    requires(const Op op, const C* x, R* out, std::int64_t n) { op.block(x, out, n); };

/** Elements of the input that unary_into keeps while it overwrites them. */
inline constexpr std::int64_t kRareBlock = 256;

template <class C, class R, class Op>
void unary_contiguous(const C* x, R* out, std::int64_t n) {
    const Op op{};
    if constexpr (HasUnaryBlock<Op, C, R>) {
        op.block(x, out, n);
    } else if constexpr (HasRareCases<Op, C>) {
        bool any = false;
        if constexpr (HasFastBlock<Op, C, R>) {
            any = op.fast_block(x, out, n);
        } else {
            for (std::int64_t i = 0; i < n; ++i) {
                out[i] = op.fast(x[i]);
                any |= op.rare(x[i]);
            }
        }
        if (any) {
            for (std::int64_t i = 0; i < n; ++i) {
                if (op.rare(x[i])) {
                    out[i] = op.slow(x[i]);
                }
            }
        }
    } else {
        for (std::int64_t i = 0; i < n; ++i) {
            out[i] = op(x[i]);
        }
    }
}

template <class C, class Op>
void unary_into(C* x, std::int64_t n) {
    const Op op{};
    if constexpr (HasUnaryBlock<Op, C, C>) {
        op.block(x, x, n);
    } else if constexpr (HasRareCases<Op, C>) {
        C kept[kRareBlock];
        for (std::int64_t start = 0; start < n; start += kRareBlock) {
            std::int64_t m = std::min(kRareBlock, n - start);
            std::memcpy(kept, x + start, static_cast<std::size_t>(m) * sizeof(C));
            unary_contiguous<C, C, Op>(kept, x + start, m);
        }
    } else {
        for (std::int64_t i = 0; i < n; ++i) {
            x[i] = op(x[i]);
        }
    }
}

template <class T>
T load(const void* p) {
    T v;
    std::memcpy(&v, p, sizeof(T));
    return v;
}

template <class T>
void store(void* p, T v) {
    std::memcpy(p, &v, sizeof(T));
}

template <class C, class R, class Op>
void binary_strided(const char* a, std::int64_t a_step, const char* b, std::int64_t b_step,
                    char* out, std::int64_t out_step, std::int64_t n) {
    const Op op{};
    for (std::int64_t i = 0; i < n; ++i) {
        store<R>(out + i * out_step, op(load<C>(a + i * a_step), load<C>(b + i * b_step)));
    }
}

template <class C, class R, class Op>
void unary_strided(const char* x, std::int64_t x_step, char* out, std::int64_t out_step,
                   std::int64_t n) {
    const Op op{};
    for (std::int64_t i = 0; i < n; ++i) {
        store<R>(out + i * out_step, op(load<C>(x + i * x_step)));
    }
}

// Type-erased entries of the tables. An "into" loop exists only when C and R are the same type;
// otherwise the general loop serves.

template <class C, class R, class Op>
void erased_contiguous(const void* a, const void* b, void* out, std::int64_t n) {
    binary_contiguous<C, R, Op>(static_cast<const C*>(a), static_cast<const C*>(b),
                                static_cast<R*>(out), n);
}

template <class C, class R, class Op>
void erased_into_a(const void* a, const void* b, void* out, std::int64_t n) {
    if constexpr (std::is_same_v<C, R>) {
        binary_into_a<C, Op>(static_cast<C*>(out), static_cast<const C*>(b), n);
    } else {
        erased_contiguous<C, R, Op>(a, b, out, n);
    }
}

template <class C, class R, class Op>
void erased_into_b(const void* a, const void* b, void* out, std::int64_t n) {
    if constexpr (std::is_same_v<C, R>) {
        binary_into_b<C, Op>(static_cast<const C*>(a), static_cast<C*>(out), n);
    } else {
        erased_contiguous<C, R, Op>(a, b, out, n);
    }
}

template <class C, class R, class Op>
void erased_scalar_a(const void* a, const void* b, void* out, std::int64_t n) {
    binary_scalar_a<C, R, Op>(load<C>(a), static_cast<const C*>(b), static_cast<R*>(out), n);
}

template <class C, class R, class Op>
void erased_scalar_a_into_b(const void* a, const void* b, void* out, std::int64_t n) {
    if constexpr (std::is_same_v<C, R>) {
        binary_scalar_a_into_b<C, Op>(load<C>(a), static_cast<C*>(out), n);
    } else {
        erased_scalar_a<C, R, Op>(a, b, out, n);
    }
}

template <class C, class R, class Op>
void erased_scalar_b(const void* a, const void* b, void* out, std::int64_t n) {
    binary_scalar_b<C, R, Op>(static_cast<const C*>(a), load<C>(b), static_cast<R*>(out), n);
}

template <class C, class R, class Op>
void erased_scalar_b_into_a(const void* a, const void* b, void* out, std::int64_t n) {
    if constexpr (std::is_same_v<C, R>) {
        binary_scalar_b_into_a<C, Op>(static_cast<C*>(out), load<C>(b), n);
    } else {
        erased_scalar_b<C, R, Op>(a, b, out, n);
    }
}

template <class C, class R, class Op>
void erased_unary(const void* x, void* out, std::int64_t n) {
    unary_contiguous<C, R, Op>(static_cast<const C*>(x), static_cast<R*>(out), n);
}

template <class C, class R, class Op>
void erased_unary_into(const void* x, void* out, std::int64_t n) {
    if constexpr (std::is_same_v<C, R>) {
        unary_into<C, Op>(static_cast<C*>(out), n);
    } else {
        erased_unary<C, R, Op>(x, out, n);
    }
}

} // namespace loops

/** The loops of the binary operation `Op` computing in C with results of type R. */
template <class C, class R, class Op, std::int32_t Cost>
inline constexpr BinaryLoop kBinaryLoop{&loops::erased_contiguous<C, R, Op>,
                                        &loops::erased_into_a<C, R, Op>,
                                        &loops::erased_into_b<C, R, Op>,
                                        &loops::erased_scalar_a<C, R, Op>,
                                        &loops::erased_scalar_a_into_b<C, R, Op>,
                                        &loops::erased_scalar_b<C, R, Op>,
                                        &loops::erased_scalar_b_into_a<C, R, Op>,
                                        &loops::binary_strided<C, R, Op>,
                                        dtype_of<C>(),
                                        dtype_of<R>(),
                                        Cost};

/** The loops of the unary operation `Op` computing in C with results of type R. */
template <class C, class R, class Op, std::int32_t Cost>
inline constexpr UnaryLoop kUnaryLoop{&loops::erased_unary<C, R, Op>,
                                      &loops::erased_unary_into<C, R, Op>,
                                      &loops::unary_strided<C, R, Op>,
                                      dtype_of<C>(),
                                      dtype_of<R>(),
                                      Cost};

} // namespace pyst
