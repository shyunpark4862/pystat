// SPDX-License-Identifier: MIT
/**
 * @file
 * Matrix product kernels. Floating-point products of contiguous matrices call Accelerate's BLAS
 * outside pystat's parallel regions; integer products use an exact loop that wraps on overflow.
 */

#include "array/matmul.hpp"

#include <algorithm>
#include <complex>
#include <cstring>
#include <map>
#include <string>

#include <Accelerate/Accelerate.h>

#include "array/cast.hpp"
#include "array/elementwise.hpp"
#include "base/error.hpp"
#include "base/thread_pool.hpp"

namespace pyst {

namespace {

NDArray as_contiguous(const NDArray& a, DType d) {
    if (a.dtype() == d && a.c_contiguous()) {
        return a;
    }
    WarningFlags ignored;
    NDArray out = NDArray::allocate(d, a.shape());
    cast_into(a, out, ignored);
    return out;
}

template <class T>
void gemm(std::int64_t m, std::int64_t n, std::int64_t k, const T* a, const T* b, T* c) {
    if (m == 0 || n == 0) {
        return;
    }
    if (k == 0) {
        // An empty sum; BLAS rejects the zero leading dimension.
        std::fill(c, c + m * n, T{});
        return;
    }
    if constexpr (std::is_same_v<T, double>) {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0, a, k, b, n, 0.0, c, n);
    } else if constexpr (std::is_same_v<T, float>) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0F, a, k, b, n, 0.0F, c,
                    n);
    } else if constexpr (std::is_same_v<T, std::complex<double>>) {
        std::complex<double> one(1.0, 0.0), zero(0.0, 0.0);
        cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, &one, a, k, b, n, &zero, c,
                    n);
    } else if constexpr (std::is_same_v<T, std::complex<float>>) {
        std::complex<float> one(1.0F, 0.0F), zero(0.0F, 0.0F);
        cblas_cgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, &one, a, k, b, n, &zero, c,
                    n);
    } else {
        // Integers: exact products that wrap like the element-wise integer operators.
        using U = std::make_unsigned_t<T>;
        parallel_for(m, [&](std::int64_t i) {
            for (std::int64_t j = 0; j < n; ++j) {
                c[i * n + j] = 0;
            }
            for (std::int64_t p = 0; p < k; ++p) {
                U x = static_cast<U>(a[i * k + p]);
                for (std::int64_t j = 0; j < n; ++j) {
                    c[i * n + j] = static_cast<T>(static_cast<U>(c[i * n + j]) +
                                                  static_cast<U>(x * static_cast<U>(b[p * n + j])));
                }
            }
        });
    }
}

} // namespace

NDArray matmul(const NDArray& a_in, const NDArray& b_in) {
    DType compute, result;
    binary_dtypes(Binary::Multiply, a_in.dtype(), b_in.dtype(), "__matmul__", compute, result);
    // Integer products accumulate in int64 like sums (conventions section 7, Bounds).
    if (compute == DType::Bool || compute == DType::UInt8 || compute == DType::Int32) {
        compute = result = DType::Int64;
    }
    bool vector_a = a_in.ndim() == 1, vector_b = b_in.ndim() == 1;
    NDArray a = vector_a ? a_in.reshaped({1, a_in.shape()[0]}) : a_in;
    NDArray b = vector_b ? b_in.reshaped({b_in.shape()[0], 1}) : b_in;
    std::int64_t m = a.shape()[static_cast<std::size_t>(a.ndim() - 2)];
    std::int64_t k = a.shape()[static_cast<std::size_t>(a.ndim() - 1)];
    std::int64_t k2 = b.shape()[static_cast<std::size_t>(b.ndim() - 2)];
    std::int64_t n = b.shape()[static_cast<std::size_t>(b.ndim() - 1)];
    if (k != k2) {
        throw ValueError("__matmul__: inner extents differ (" + std::to_string(k) + " and " +
                         std::to_string(k2) +
                         "); the last axis of the left operand must match the second-to-last "
                         "axis of the right one");
    }
    Shape batch_a(a.shape().begin(), a.shape().end() - 2);
    Shape batch_b(b.shape().begin(), b.shape().end() - 2);
    Shape batch = broadcast_shapes(batch_a, batch_b, "__matmul__");
    Shape full_a = batch, full_b = batch, out_shape = batch;
    full_a.insert(full_a.end(), {m, k});
    full_b.insert(full_b.end(), {k, n});
    out_shape.insert(out_shape.end(), {m, n});
    NDArray ab =
        as_contiguous(a.with_geometry(a.offset(), full_a, broadcast_strides(a, full_a)), compute);
    NDArray bb =
        as_contiguous(b.with_geometry(b.offset(), full_b, broadcast_strides(b, full_b)), compute);
    NDArray out = NDArray::allocate(compute, out_shape);
    std::int64_t batches = shape_size(batch, "__matmul__");
    std::int64_t item = out.itemsize();
    auto run = [&]<class T>() {
        for (std::int64_t t = 0; t < batches; ++t) {
            gemm<T>(m, n, k, reinterpret_cast<const T*>(ab.data() + t * m * k * item),
                    reinterpret_cast<const T*>(bb.data() + t * k * n * item),
                    reinterpret_cast<T*>(out.data() + t * m * n * item));
        }
    };
    switch (compute) {
    case DType::UInt8:
        run.template operator()<std::uint8_t>();
        break;
    case DType::Int32:
        run.template operator()<std::int32_t>();
        break;
    case DType::Int64:
        run.template operator()<std::int64_t>();
        break;
    case DType::Float32:
        run.template operator()<float>();
        break;
    case DType::Float64:
        run.template operator()<double>();
        break;
    case DType::Complex64:
        run.template operator()<std::complex<float>>();
        break;
    case DType::Complex128:
        run.template operator()<std::complex<double>>();
        break;
    default:
        throw TypeError("__matmul__: not defined for these dtypes");
    }
    Shape final_shape = batch;
    if (!vector_a) {
        final_shape.push_back(m);
    }
    if (!vector_b) {
        final_shape.push_back(n);
    }
    return out.reshaped(final_shape);
}

NDArray einsum(const std::string& subscripts, const std::vector<NDArray>& operands) {
    std::string spec;
    for (char c : subscripts) {
        if (c != ' ') {
            spec += c;
        }
    }
    if (spec.find("...") != std::string::npos) {
        // TODO: ellipsis subscripts follow with the einsum contraction planner.
        throw ValueError("einsum: '...' is not available yet; name every axis");
    }
    std::string inputs = spec, output;
    bool explicit_output = false;
    if (auto arrow = spec.find("->"); arrow != std::string::npos) {
        inputs = spec.substr(0, arrow);
        output = spec.substr(arrow + 2);
        explicit_output = true;
    }
    std::vector<std::string> terms;
    std::size_t start = 0;
    while (true) {
        std::size_t comma = inputs.find(',', start);
        terms.push_back(inputs.substr(start, comma - start));
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    if (terms.size() != operands.size()) {
        throw ValueError("einsum: " + std::to_string(terms.size()) + " subscript terms for " +
                         std::to_string(operands.size()) +
                         " operands; give one comma-separated term per operand");
    }
    std::map<char, std::int64_t> extent;
    std::map<char, int> occurrences;
    for (std::size_t t = 0; t < terms.size(); ++t) {
        if (static_cast<int>(terms[t].size()) != operands[t].ndim()) {
            throw ValueError("einsum: term '" + terms[t] + "' does not match an operand with " +
                             std::to_string(operands[t].ndim()) +
                             " dimensions; write one letter per axis of the operand");
        }
        for (std::size_t d = 0; d < terms[t].size(); ++d) {
            char c = terms[t][d];
            if (!std::isalpha(static_cast<unsigned char>(c))) {
                throw ValueError(
                    "einsum: subscripts must be letters; name each axis with a letter, "
                    "for example \"ij,jk->ik\"");
            }
            std::int64_t e = operands[t].shape()[d];
            auto it = extent.find(c);
            if (it != extent.end() && it->second != e) {
                throw ValueError(std::string("einsum: index '") + c + "' has extents " +
                                 std::to_string(it->second) + " and " + std::to_string(e) +
                                 "; use one letter only for axes of equal extent");
            }
            extent[c] = e;
            ++occurrences[c];
        }
    }
    if (!explicit_output) {
        for (auto& [c, count] : occurrences) {
            if (count == 1) {
                output += c;
            }
        }
    }
    for (std::size_t i = 0; i < output.size(); ++i) {
        char c = output[i];
        if (extent.find(c) == extent.end()) {
            throw ValueError(std::string("einsum: output index '") + c +
                             "' is not an input index; every output index must appear in an "
                             "operand's term");
        }
        if (output.find(c, i + 1) != std::string::npos) {
            throw ValueError(std::string("einsum: output index '") + c +
                             "' appears twice; write each output index once");
        }
    }
    std::string summed;
    for (auto& [c, e] : extent) {
        if (output.find(c) == std::string::npos) {
            summed += c;
        }
    }
    for (const NDArray& op : operands) {
        if (op.dtype() == DType::String) {
            throw TypeError("einsum: operands must be numeric, got a string array; strings do "
                            "not enter numerical functions");
        }
    }
    DType dtype = operands.front().dtype();
    for (const NDArray& op : operands) {
        auto joint = promote(dtype, op.dtype());
        if (!joint) {
            throw TypeError("einsum: strings and numbers cannot be multiplied; pass numeric "
                            "operands only");
        }
        dtype = *joint;
    }
    // Integer products accumulate in int64 and return int64, like sums and `@`.
    if (info(dtype).kind == 'b' || info(dtype).kind == 'i' || info(dtype).kind == 'u') {
        dtype = DType::Int64;
    }
    bool complex = info(dtype).kind == 'c';
    DType acc =
        complex ? DType::Complex128 : (info(dtype).kind == 'f' ? DType::Float64 : DType::Int64);
    std::vector<NDArray> ops;
    for (const NDArray& op : operands) {
        WarningFlags ignored;
        ops.push_back(cast(op, acc, ignored));
    }
    Shape out_shape;
    for (char c : output) {
        out_shape.push_back(extent[c]);
    }
    std::string loop = output + summed;
    Shape loop_extent;
    for (char c : loop) {
        loop_extent.push_back(extent[c]);
    }
    // Element strides of every operand along each loop index (zero where the index is absent).
    std::vector<std::vector<std::int64_t>> step(ops.size(),
                                                std::vector<std::int64_t>(loop.size(), 0));
    for (std::size_t t = 0; t < ops.size(); ++t) {
        for (std::size_t d = 0; d < terms[t].size(); ++d) {
            std::size_t position = loop.find(terms[t][d]);
            step[t][position] += ops[t].strides()[d] / ops[t].itemsize();
        }
    }
    std::int64_t outputs = shape_size(out_shape, "einsum");
    std::int64_t inner = shape_size(
        Shape(loop_extent.begin() + static_cast<std::ptrdiff_t>(output.size()), loop_extent.end()),
        "einsum");
    NDArray out = NDArray::allocate(acc, out_shape);
    auto run = [&]<class T>() {
        T* o = reinterpret_cast<T*>(out.data());
        parallel_for(outputs, [&](std::int64_t index) {
            std::vector<std::int64_t> coord(loop.size(), 0);
            std::int64_t rest = index;
            for (std::size_t d = output.size(); d-- > 0;) {
                coord[d] = rest % loop_extent[d];
                rest /= loop_extent[d];
            }
            // Integer sums wrap like the integer operators; unsigned arithmetic keeps that defined.
            using W = std::conditional_t<std::is_integral_v<T>, std::uint64_t, T>;
            W total{};
            for (std::int64_t s = 0; s < inner; ++s) {
                std::int64_t r = s;
                for (std::size_t d = loop.size(); d-- > output.size();) {
                    coord[d] = r % loop_extent[d];
                    r /= loop_extent[d];
                }
                W product{1};
                for (std::size_t t = 0; t < ops.size(); ++t) {
                    std::int64_t offset = 0;
                    for (std::size_t d = 0; d < loop.size(); ++d) {
                        offset += coord[d] * step[t][d];
                    }
                    product *= static_cast<W>(reinterpret_cast<const T*>(ops[t].data())[offset]);
                }
                total += product;
            }
            o[index] = static_cast<T>(total);
        });
    };
    if (acc == DType::Complex128) {
        run.template operator()<std::complex<double>>();
    } else if (acc == DType::Float64) {
        run.template operator()<double>();
    } else {
        run.template operator()<std::int64_t>();
    }
    if (acc == dtype) {
        return out;
    }
    WarningFlags ignored;
    return cast(out, dtype, ignored);
}

} // namespace pyst
