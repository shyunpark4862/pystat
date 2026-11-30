// SPDX-License-Identifier: MIT
/**
 * @file
 * Linear operators for the methods that need only products: the Krylov solvers of pystat.sparse
 * and the partial decompositions of pystat.linalg (docs/design/sparse.md section 9). An
 * `Operator` is what a caller passes (shape, natural dtype, a factory); the method realizes it
 * once as a `LinearMap` in its computation dtype and applies that map to raw buffers, so a
 * product costs no allocation. Sparse matrices run as CSR kernels in C++; everything else is a
 * function. Results do not depend on the thread count.
 */

#pragma once

#include <cstdint>
#include <functional>
#include <memory>

#include "array/ndarray.hpp"

namespace pyst::linalg {

/** y = op(x) on buffers of the map's dtype: x has `cols` values (`rows` for an adjoint). */
using MapFunction = std::function<void(const void* x, void* y)>;

/** A linear map in a fixed computation dtype. */
class LinearMap {
public:
    std::int64_t rows = 0;
    std::int64_t cols = 0;
    DType dtype = DType::Float64;

    /**
     * A CSR matrix: indptr (int64, rows + 1), indices (int32) and values in `dtype`. The
     * transpose (cols x rows, same layout), when given, serves the adjoint: a^H y uses its
     * conjugated values.
     */
    static LinearMap csr(std::int64_t rows, std::int64_t cols, DType dtype, NDArray indptr,
                         NDArray indices, NDArray values, NDArray t_indptr = NDArray(),
                         NDArray t_indices = NDArray(), NDArray t_values = NDArray());

    /** A map given by functions; `adjoint` may be empty. */
    static LinearMap function(std::int64_t rows, std::int64_t cols, DType dtype,
                              MapFunction forward, MapFunction adjoint = {});

    [[nodiscard]] bool has_adjoint() const;

    /** y = a x; T must be the map's dtype. */
    template <class T>
    void apply(const T* x, T* y) const {
        check_type(sizeof(T), false);
        forward_(x, y);
    }

    /** y = a^H x; T must be the map's dtype. */
    template <class T>
    void apply_adjoint(const T* x, T* y) const {
        check_type(sizeof(T), true);
        adjoint_(x, y);
    }

private:
    void check_type(std::size_t size, bool adjoint) const;
    MapFunction forward_;
    MapFunction adjoint_;
};

/** An operator argument: its shape and natural dtype, and how to realize it in a computation
 * dtype (with its adjoint when `adjoint` is set). */
struct Operator {
    std::int64_t rows = 0;
    std::int64_t cols = 0;
    DType dtype = DType::Float64;
    bool has_adjoint = false;
    std::function<LinearMap(DType compute, bool adjoint)> realize;
    /** The matrix itself when the operator is a two-dimensional dense array, for methods that
     * multiply blocks of vectors at once (one gemm instead of a product per vector); empty
     * otherwise. */
    NDArray dense;
};

/**
 * Thrown by a function map when a Python callback raised: the Python error is set again on the
 * thread, and the binding turns this into the original exception once it holds the GIL.
 */
struct PythonErrorPending : std::exception {
    [[nodiscard]] const char* what() const noexcept override { return "Python error pending"; }
};

} // namespace pyst::linalg
