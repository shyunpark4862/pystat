// SPDX-License-Identifier: MIT
/**
 * @file
 * One-dimensional complex FFT plans (docs/design/fft.md): Stockham autosort with radices 2, 3, 4,
 * 5, 7, 8, 11 and 13, a generic odd radix up to 127 and stages of Bluestein plans for larger
 * prime factors, Bluestein's algorithm for the whole length where it is estimated cheaper.
 * Plans are cached per length and precision. A long single row runs in parallel blocks (on the
 * calling thread inside another parallel loop), so batches can run inside parallel loops.
 */

#pragma once

#include <complex>
#include <cstdint>
#include <memory>
#include <vector>

namespace pyst::fft {

template <class T>
class RealPlan;

/** A plan for complex transforms of one length in precision T (float or double). */
template <class T>
class Plan {
public:
    using C = std::complex<T>;

    explicit Plan(std::int64_t n);

    std::int64_t size() const { return n_; }

    /**
     * out = DFT(in) (forward, exponent -2πi jk/n) or the unscaled inverse (+2πi), for `count`
     * interleaved columns: value j of column b is in[j count + b] and out[j count + b]. Each
     * column gets the bits of a transform of that column alone. `in` and `out` may alias.
     * `work` must hold work_size() * count values. The result is multiplied by `scale` unless
     * it is 1 (each value rounded once more, as by a pass over the result).
     */
    void execute(const C* in, C* out, bool inverse, C* work, std::int64_t count = 1,
                 T scale = T(1)) const;

    /**
     * execute for `count` neighbouring columns of strided arrays: value j of column b is
     * in[j in_stride + b] and out[j out_stride + b] (strides of at least `count`). `in` may be
     * `out` with the same stride. `work` holds strided_work_size() * count values. The result is
     * multiplied by `scale` as in execute.
     */
    void execute_strided(const C* in, std::int64_t in_stride, C* out, std::int64_t out_stride,
                         std::int64_t count, bool inverse, C* work, T scale = T(1)) const;

    /** The workspace of one column, in complex values. */
    std::int64_t work_size() const { return work_; }

    /** The workspace of one column of execute_strided, in complex values. */
    std::int64_t strided_work_size() const;

private:
    friend class RealPlan<T>;

    struct Stage {
        int radix;
        std::int64_t m;         // remaining length after this stage, n / (s r)
        std::int64_t s;         // stride: product of the earlier radices
        std::vector<C> twiddle; // w_(m r)^(p u) for p < m, 1 <= u < r, forward direction
        std::vector<C> inverse; // their conjugates, for the inverse direction
        std::vector<T> cs;      // cos(2π t/r) and sin(2π t/r) for the odd radices above 5
        std::vector<T> sn;
        // A prime radix whose transforms run as Bluestein plans of length r over columns.
        std::shared_ptr<const Plan<T>> sub;
    };

    /** The lanes of one stage: value index i of lane l at src[i ls + l] and dst[i ld + l], with
     * s the stage stride of the value index and w lanes. A part of a stage (section 2, Long
     * transforms) runs only p0 <= p < p1, reads its inputs with the distance m in place of the
     * stage's own, and takes the twiddles of p + tw_row. */
    struct Lanes {
        std::int64_t s;
        std::int64_t w;
        std::int64_t ls;
        std::int64_t ld;
        std::int64_t m = 0; // 0: the stage's m
        std::int64_t p0 = 0;
        std::int64_t p1 = -1; // -1: the whole stage
        std::int64_t tw_row = 0;
        T scale = T(1); // the last stage multiplies its outputs by it
    };

    void stockham(const C* in, std::int64_t in_stride, C* out, std::int64_t out_stride,
                  std::int64_t count, bool inverse, C* work, T scale) const;
    /** stockham for one contiguous row of radices R..., all known at compile time. */
    template <int... R>
    static void fixed_row(const Stage* stages, const C* in, C* out, C* work, bool inverse, T scale);
    using FixedRow = void (*)(const Stage*, const C*, C*, C*, bool, T);
    /** The fixed_row of these radices, or null. */
    static FixedRow fixed_for(const std::vector<std::int64_t>& radices);
    void columns(std::size_t first, std::size_t last, std::int64_t base, const C* in,
                 std::int64_t in_stride, C* out, std::int64_t out_stride, std::int64_t count,
                 bool inverse, C* work, T scale) const;
    void split_row(const C* in, C* out, bool inverse, C* work, T scale) const;
    template <class V, bool Tw, bool Part, bool Sc>
    static void run_pack(const Stage& st, const Lanes& l, const C* src, C* dst, const C* tw,
                         T sign);
    template <bool Part>
    static void run_stage_as(const Stage& st, const Lanes& l, const C* src, C* dst, bool inverse);
    static void run_stage(const Stage& st, const Lanes& l, const C* src, C* dst, bool inverse);
    static void run_sub(const Stage& st, const Lanes& l, const C* src, C* dst, bool inverse);

    std::int64_t n_;
    std::int64_t work_ = 0;
    std::vector<Stage> stages_;
    // Short rows of radices 2, 4 and 8: the stages with constant loop bounds, or null.
    FixedRow fixed_ = nullptr;
    // Long rows: the first split_ stages (radices of product base_) and the others run as two
    // passes over blocks of independent groups; 0 when the row runs stage by stage.
    std::size_t split_ = 0;
    std::int64_t base_ = 1;
    // Bluestein: chirp w_k = exp(-πi k²/n), the transform of its conjugate padded to m.
    bool bluestein_ = false;
    std::int64_t m_ = 0;
    std::vector<C> chirp_;
    std::vector<C> kernel_;
    std::shared_ptr<const Plan<T>> inner_;
};

/** The cached plan for length n (thread-safe). */
template <class T>
std::shared_ptr<const Plan<T>> plan(std::int64_t n);

/**
 * A plan for real transforms of length n: the n/2 + 1 non-redundant values of the spectrum of
 * real input, and back. Even lengths transform the input as n/2 complex values and separate the
 * two interleaved halves; odd lengths use a complex transform of length n.
 */
template <class T>
class RealPlan {
public:
    using C = std::complex<T>;

    explicit RealPlan(std::int64_t n);

    /**
     * out[k] = sum_j in[j] exp(-2πi jk/n) for k <= n/2, for `count` interleaved columns as in
     * Plan::execute. `work` holds work_size() * count values. The result is multiplied by
     * `scale` as in Plan::execute.
     */
    void forward(const T* in, C* out, C* work, std::int64_t count = 1, T scale = T(1)) const;

    /** out[j] = sum_k X_k exp(2πi jk/n) for the Hermitian X with X_k = in[k], k <= n/2, for
     * `count` interleaved columns, multiplied by `scale` as in Plan::execute; the imaginary
     * parts of in[0] and, for even n, in[n/2] are ignored. */
    void inverse(const C* in, T* out, C* work, std::int64_t count = 1, T scale = T(1)) const;

    /** The workspace of one column, in complex values. */
    std::int64_t work_size() const { return work_; }

    /** The number of rows forward_rows transforms at once, or 0 for a length without that
     * kernel. */
    std::int64_t row_group() const { return rows_ == nullptr ? 0 : kRowGroup; }

    /**
     * forward for row_group() rows at once, row r at in + r in_row and its half spectrum at
     * out + r out_row, multiplied by `scale`: each row gets the bits of forward of that row
     * alone.
     */
    void forward_rows(const T* in, std::int64_t in_row, C* out, std::int64_t out_row,
                      T scale) const {
        rows_(*this, in, in_row, out, out_row, scale);
    }

private:
    // One row per lane of a 128-bit vector.
    static constexpr std::int64_t kRowGroup = 16 / static_cast<std::int64_t>(sizeof(T));
    using Rows = void (*)(const RealPlan&, const T*, std::int64_t, C*, std::int64_t, T);
    template <int... R>
    static void split_forward(const RealPlan& p, const T* in, std::int64_t in_row, C* out,
                              std::int64_t out_row, T scale);
    /** The split_forward of these radices of the half length, or null. */
    static Rows rows_for(const std::vector<std::int64_t>& radices);

    /** The separation of the pairs k, h - k for k0 <= k < k1 of the half-length spectrum. */
    void separate(C* out, std::int64_t k0, std::int64_t k1, std::int64_t h, std::int64_t count,
                  T scale) const;

    std::int64_t n_;
    std::int64_t work_ = 0;
    std::shared_ptr<const Plan<T>> complex_;
    std::vector<C> twiddle_; // exp(-2πi k/n) for k <= n/2 (even n)
    // Short even lengths whose half length has radices 2, 4 and 8: forward_rows, or null.
    Rows rows_ = nullptr;
};

/** The cached real plan for length n (thread-safe). */
template <class T>
std::shared_ptr<const RealPlan<T>> real_plan(std::int64_t n);

/** exp(-2πi j / n) to full precision (double-double arithmetic). */
std::complex<double> unit_root(std::int64_t j, std::int64_t n);

} // namespace pyst::fft
