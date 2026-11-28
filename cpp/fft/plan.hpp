// SPDX-License-Identifier: MIT
/**
 * @file
 * One-dimensional complex FFT plans (docs/design/fft.md): Stockham autosort with radices 2, 3, 4
 * and 5 and generic odd radices, Bluestein's algorithm for lengths with a large prime factor.
 * Plans are cached per length and precision; executing one is single-threaded, so batches can
 * run inside parallel loops.
 */

#pragma once

#include <complex>
#include <cstdint>
#include <memory>
#include <vector>

namespace pyst::fft {

/** A plan for complex transforms of one length in precision T (float or double). */
template <class T>
class Plan {
public:
    using C = std::complex<T>;

    explicit Plan(std::int64_t n);

    std::int64_t size() const { return n_; }

    /**
     * out = DFT(in) (forward, exponent -2πi jk/n) or the unscaled inverse (+2πi). `in` and `out`
     * may alias. `work` must hold work_size() values.
     */
    void execute(const C* in, C* out, bool inverse, C* work) const;

    std::int64_t work_size() const { return work_; }

private:
    struct Stage {
        int radix;
        std::int64_t m;         // remaining length after this stage, n / (s r)
        std::int64_t s;         // stride: product of the earlier radices
        std::vector<C> twiddle; // w_(m r)^(p u) for p < m, 1 <= u < r, forward direction
        std::vector<C> inverse; // their conjugates, for the inverse direction
        std::vector<T> cs;      // cos(2π t/r) and sin(2π t/r) for the odd radices above 5
        std::vector<T> sn;
    };

    void stockham(const C* in, C* out, bool inverse, C* work) const;
    template <class V, bool Tw>
    static void run_pack(const Stage& st, const C* src, C* dst, const C* tw, T sign);
    template <bool Tw>
    static void run_stage(const Stage& st, const C* src, C* dst, const C* tw, T sign);

    std::int64_t n_;
    std::int64_t work_ = 0;
    std::vector<Stage> stages_;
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

    /** out[k] = sum_j in[j] exp(-2πi jk/n) for k <= n/2. `work` holds work_size() values. */
    void forward(const T* in, C* out, C* work) const;

    /** out[j] = sum_k X_k exp(2πi jk/n) for the Hermitian X with X_k = in[k], k <= n/2; the
     * imaginary parts of in[0] and, for even n, in[n/2] are ignored. */
    void inverse(const C* in, T* out, C* work) const;

    std::int64_t work_size() const { return work_; }

private:
    std::int64_t n_;
    std::int64_t work_ = 0;
    std::shared_ptr<const Plan<T>> complex_;
    std::vector<C> twiddle_; // exp(-2πi k/n) for k <= n/2 (even n)
};

/** The cached real plan for length n (thread-safe). */
template <class T>
std::shared_ptr<const RealPlan<T>> real_plan(std::int64_t n);

/** exp(-2πi j / n) to full precision (double-double arithmetic). */
std::complex<double> unit_root(std::int64_t j, std::int64_t n);

} // namespace pyst::fft
