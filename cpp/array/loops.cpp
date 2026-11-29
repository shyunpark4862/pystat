// SPDX-License-Identifier: MIT
/**
 * @file
 * The driver of the typed element-wise loops: layout dispatch per inner run and cast on load.
 */

#include "array/loops.hpp"

#include <algorithm>
#include <array>

#include "array/cast.hpp"
#include "array/iterate.hpp"

namespace pyst {

namespace {

/** Elements converted per chunk when an input is cast on load: a few kilobytes, in L1. */
constexpr std::int64_t kChunk = 512;

/** The largest element (complex128). */
constexpr std::int64_t kMaxItem = 16;

/** Size and alignment of the elements of a dtype as the typed loops access them. */
struct Access {
    std::int64_t size;
    std::int64_t alignment;
};

Access access(DType d) {
    const std::int64_t size = info(d).itemsize;
    // A complex number is aligned as its parts.
    return {size, info(d).kind == 'c' ? size / 2 : size};
}

/** One operand of a run as the typed loop will read it. */
struct Input {
    const char* p;
    std::int64_t step;
};

void dispatch(const BinaryLoop& loop, Access in, Access res, Input a, Input b, char* out,
              std::int64_t out_step, std::int64_t n) {
    if (classify(out, out_step, res.size, res.alignment) == Layout::Contiguous) {
        const Layout la = classify(a.p, a.step, in.size, in.alignment);
        const Layout lb = classify(b.p, b.step, in.size, in.alignment);
        if (la == Layout::Contiguous && lb == Layout::Contiguous) {
            const BinaryLoop::Dense f = a.p == out   ? loop.contiguous_into_a
                                        : b.p == out ? loop.contiguous_into_b
                                                     : loop.contiguous;
            f(a.p, b.p, out, n);
            return;
        }
        if (la == Layout::Scalar && lb == Layout::Contiguous) {
            (b.p == out ? loop.scalar_a_into_b : loop.scalar_a)(a.p, b.p, out, n);
            return;
        }
        if (la == Layout::Contiguous && lb == Layout::Scalar) {
            (a.p == out ? loop.scalar_b_into_a : loop.scalar_b)(a.p, b.p, out, n);
            return;
        }
    }
    loop.strided(a.p, a.step, b.p, b.step, out, out_step, n);
}

void dispatch(const UnaryLoop& loop, Access in, Access res, Input x, char* out,
              std::int64_t out_step, std::int64_t n) {
    if (classify(out, out_step, res.size, res.alignment) == Layout::Contiguous &&
        classify(x.p, x.step, in.size, in.alignment) == Layout::Contiguous) {
        (x.p == out ? loop.contiguous_into : loop.contiguous)(x.p, out, n);
        return;
    }
    loop.strided(x.p, x.step, out, out_step, n);
}

/**
 * Converts one input to the compute dtype chunk by chunk. A scalar input (step 0) is converted
 * once per run.
 */
class Loader {
public:
    Loader(CastLoop cast, std::int64_t size) : cast_(cast), size_(size) {}

    /** Prepare a run that starts at `p` with step `step`. */
    void begin(const char* p, std::int64_t step) {
        p_ = p;
        step_ = step;
        if (cast_ != nullptr && step == 0) {
            cast_(buffer_.data(), size_, p, 0, 1);
        }
    }

    /** The input for elements [start, start + m) of the run. */
    Input chunk(std::int64_t start, std::int64_t m) {
        if (cast_ == nullptr) {
            return {p_ + start * step_, step_};
        }
        if (step_ == 0) {
            return {buffer_.data(), 0};
        }
        cast_(buffer_.data(), size_, p_ + start * step_, step_, m);
        return {buffer_.data(), size_};
    }

private:
    CastLoop cast_;
    std::int64_t size_;
    const char* p_ = nullptr;
    std::int64_t step_ = 0;
    alignas(16) std::array<char, static_cast<std::size_t>(kChunk* kMaxItem)> buffer_;
};

CastLoop loader_cast(DType from, DType to) {
    return from == to ? nullptr : cast_loop(from, to);
}

/**
 * The step of `x` in a loop over the C-contiguous array `out` when strided_loop would walk it as
 * one run: the item size for a C-contiguous array of out's shape, 0 for a zero-dimensional one;
 * -1 otherwise.
 */
std::int64_t single_run_step(const NDArray& x, const NDArray& out) {
    if (x.ndim() == 0) {
        return 0;
    }
    return x.shape() == out.shape() && x.c_contiguous() ? x.itemsize() : -1;
}

/**
 * True when strided_loop would make a single run of `n` elements of a loop of `cost` over
 * operands that are single runs and a C-contiguous `out`: one block on the calling thread. The
 * drivers then call dispatch on it directly, with the same pointers, steps and length, which
 * skips building the iteration on small calls.
 */
bool single_run(const NDArray& out, std::int64_t n, std::int64_t cost) {
    return n > 0 && n <= block_elements(cost) && out.ndim() > 0 && out.c_contiguous();
}

} // namespace

void run_binary(const BinaryLoop& loop, const NDArray& a, const NDArray& b, const NDArray& out) {
    const Access in = access(loop.compute);
    const Access res = access(loop.result);
    const CastLoop cast_a = loader_cast(a.dtype(), loop.compute);
    const CastLoop cast_b = loader_cast(b.dtype(), loop.compute);
    const std::int64_t cost =
        loop.cost + (cast_a != nullptr ? kCastCost : 0) + (cast_b != nullptr ? kCastCost : 0);
    if (cast_a == nullptr && cast_b == nullptr) {
        const std::int64_t n = out.size();
        if (single_run(out, n, cost)) {
            const std::int64_t sa = single_run_step(a, out);
            const std::int64_t sb = single_run_step(b, out);
            if (sa >= 0 && sb >= 0) {
                dispatch(loop, in, res, {a.data(), sa}, {b.data(), sb}, out.data(), out.itemsize(),
                         n);
                return;
            }
        }
    }
    std::array<char*, 3> base{out.data(), a.data(), b.data()};
    std::array<Shape, 3> strides{out.strides(), broadcast_strides(a, out.shape()),
                                 broadcast_strides(b, out.shape())};
    if (cast_a == nullptr && cast_b == nullptr) {
        strided_loop<3>(
            out.shape(), base, strides,
            [&](std::int64_t, const std::array<char*, 3>& p, const std::array<std::int64_t, 3>& s,
                std::int64_t n) {
                dispatch(loop, in, res, {p[1], s[1]}, {p[2], s[2]}, p[0], s[0], n);
            },
            cost);
        return;
    }
    strided_loop<3>(
        out.shape(), base, strides,
        [&](std::int64_t, const std::array<char*, 3>& p, const std::array<std::int64_t, 3>& s,
            std::int64_t n) {
            Loader la(cast_a, in.size);
            Loader lb(cast_b, in.size);
            la.begin(p[1], s[1]);
            lb.begin(p[2], s[2]);
            for (std::int64_t start = 0; start < n; start += kChunk) {
                const std::int64_t m = std::min(kChunk, n - start);
                dispatch(loop, in, res, la.chunk(start, m), lb.chunk(start, m), p[0] + start * s[0],
                         s[0], m);
            }
        },
        cost);
}

void run_unary(const UnaryLoop& loop, const NDArray& x, const NDArray& out) {
    const Access in = access(loop.compute);
    const Access res = access(loop.result);
    const CastLoop cast_x = loader_cast(x.dtype(), loop.compute);
    const std::int64_t cost = loop.cost + (cast_x != nullptr ? kCastCost : 0);
    if (cast_x == nullptr) {
        const std::int64_t n = out.size();
        const std::int64_t sx = single_run_step(x, out);
        if (single_run(out, n, cost) && sx >= 0) {
            dispatch(loop, in, res, {x.data(), sx}, out.data(), out.itemsize(), n);
            return;
        }
    }
    std::array<char*, 2> base{out.data(), x.data()};
    std::array<Shape, 2> strides{out.strides(), broadcast_strides(x, out.shape())};
    if (cast_x == nullptr) {
        strided_loop<2>(
            out.shape(), base, strides,
            [&](std::int64_t, const std::array<char*, 2>& p, const std::array<std::int64_t, 2>& s,
                std::int64_t n) { dispatch(loop, in, res, {p[1], s[1]}, p[0], s[0], n); },
            cost);
        return;
    }
    strided_loop<2>(
        out.shape(), base, strides,
        [&](std::int64_t, const std::array<char*, 2>& p, const std::array<std::int64_t, 2>& s,
            std::int64_t n) {
            Loader lx(cast_x, in.size);
            lx.begin(p[1], s[1]);
            for (std::int64_t start = 0; start < n; start += kChunk) {
                const std::int64_t m = std::min(kChunk, n - start);
                dispatch(loop, in, res, lx.chunk(start, m), p[0] + start * s[0], s[0], m);
            }
        },
        cost);
}

} // namespace pyst
