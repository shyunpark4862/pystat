// SPDX-License-Identifier: MIT
/**
 * @file
 * The transforms of pyst.fft on arrays: complex and real FFTs, DCT and DST of types I–IV over
 * any set of axes (docs/design/fft.md).
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "array/ndarray.hpp"

namespace pyst::fft {

/** The norm option: which direction is scaled, by 1/N or by 1/√N both ways. */
enum class Norm { Backward, Ortho, Forward };

Norm parse_norm(const std::string& name, const char* function);

/** Axes normalized and checked, and the transform length per axis (-1: the input length). */
struct AxesSpec {
    std::vector<int> axes;
    std::vector<std::int64_t> n;
};

/** fft or ifft over the axes, in the given order. */
NDArray fft(const NDArray& x, const AxesSpec& spec, Norm norm, bool inverse);

/** rfft (real input, last axis halved) and irfft (Hermitian half-spectrum, real output). */
NDArray rfft(const NDArray& x, const AxesSpec& spec, Norm norm);
NDArray irfft(const NDArray& x, const AxesSpec& spec, Norm norm);

/** DCT or DST of type 1 to 4, or their inverses. */
NDArray trig(const NDArray& x, const AxesSpec& spec, Norm norm, int type, bool sine, bool inverse);

/** The sample frequencies of an fft (or, for `real`, an rfft) of length n with sample spacing
 * `spacing`, in dtype d (float32 or float64). */
NDArray frequencies(std::int64_t n, double spacing, DType d, bool real);

/** fftshift (the zero frequency to the centre) or, for `inverse`, ifftshift, over the axes. */
NDArray shift(const NDArray& x, const std::vector<int>& axes, bool inverse);

/** The smallest length >= n with prime factors 2, 3, 5 and 7 only (even for `real`; 1 for
 * n <= 1), or -1 when it exceeds the int64 range. */
std::int64_t next_fast_len(std::int64_t n, bool real);

/** The largest n for which next_fast_len(n, real) is in the int64 range. */
std::int64_t largest_fast_len(bool real);

} // namespace pyst::fft
