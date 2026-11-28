// SPDX-License-Identifier: MIT
/**
 * @file
 * Construction, views and copies of arrays.
 */

#include "array/ndarray.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

#include "array/cast.hpp"
#include "array/iterate.hpp"
#include "array/string_heap.hpp"
#include "base/error.hpp"

namespace pyst {

std::int64_t shape_size(const Shape& shape, const char* function) {
    if (shape.size() > static_cast<std::size_t>(kMaxDims)) {
        throw ValueError(std::string(function) + ": at most " + std::to_string(kMaxDims) +
                         " dimensions are supported, got " + std::to_string(shape.size()) +
                         "; merge axes with reshape");
    }
    bool empty = false;
    for (std::int64_t e : shape) {
        if (e < 0) {
            throw ValueError(std::string(function) + ": shape extents must be non-negative, got " +
                             std::to_string(e) + "; give each extent as a count");
        }
        empty = empty || e == 0;
    }
    // A zero extent anywhere makes the size 0, whatever order the extents come in.
    if (empty) {
        return 0;
    }
    std::int64_t n = 1;
    for (std::int64_t e : shape) {
        if (n > std::numeric_limits<std::int64_t>::max() / e) {
            throw ValueError(std::string(function) +
                             ": the shape has too many elements (more than 2^63 - 1); use "
                             "smaller extents");
        }
        n *= e;
    }
    return n;
}

Shape contiguous_strides(const Shape& shape, std::int64_t itemsize) {
    Shape strides(shape.size());
    // An empty array addresses no element, so its strides need not reach past the first one;
    // they stay itemsize there, which keeps the products of huge extents from overflowing.
    bool empty = std::find(shape.begin(), shape.end(), std::int64_t{0}) != shape.end();
    std::int64_t step = itemsize;
    for (std::size_t d = shape.size(); d-- > 0;) {
        strides[d] = step;
        if (!empty) {
            step *= std::max<std::int64_t>(shape[d], 1);
        }
    }
    return strides;
}

NDArray NDArray::allocate(DType dtype, const Shape& shape, bool zeroed) {
    std::int64_t n = shape_size(shape, "array");
    std::int64_t itemsize = info(dtype).itemsize;
    if (n > std::numeric_limits<std::int64_t>::max() / itemsize) {
        throw ValueError("array: the shape has too many elements to fit in memory; use a smaller "
                         "shape");
    }
    NDArray a;
    a.buffer_ = Buffer::allocate(static_cast<std::size_t>(n * itemsize), zeroed);
    a.base_ = static_cast<char*>(a.buffer_->data());
    a.dtype_ = dtype;
    a.shape_ = shape;
    a.strides_ = contiguous_strides(shape, itemsize);
    if (dtype == DType::String) {
        // Zeroed memory reads as empty strings; other contents are written before use.
        std::memset(a.buffer_->data(), 0, a.buffer_->size());
        a.strings_ = std::make_shared<StringHeap>();
    }
    return a;
}

NDArray NDArray::view_of(BufferRef buffer, std::int64_t offset, DType dtype, Shape shape,
                         Shape strides, bool writeable) {
    NDArray a;
    a.writeable_ = writeable && buffer->writeable();
    a.base_ = static_cast<char*>(buffer->data());
    a.buffer_ = std::move(buffer);
    a.offset_ = offset;
    a.dtype_ = dtype;
    a.shape_ = std::move(shape);
    a.strides_ = std::move(strides);
    return a;
}

NDArray NDArray::borrowed_scalar(void* data, DType dtype) {
    NDArray a;
    a.base_ = static_cast<char*>(data);
    a.dtype_ = dtype;
    a.writeable_ = false;
    return a;
}

std::int64_t NDArray::size() const {
    std::int64_t n = 1;
    for (std::int64_t e : shape_) {
        n *= e;
    }
    return n;
}

bool NDArray::c_contiguous() const {
    std::int64_t step = itemsize();
    for (std::size_t d = shape_.size(); d-- > 0;) {
        if (shape_[d] != 1 && strides_[d] != step) {
            return false;
        }
        step *= shape_[d];
    }
    return true;
}

NDArray NDArray::with_geometry(std::int64_t offset, Shape shape, Shape strides) const {
    NDArray a;
    a.buffer_ = buffer_;
    a.base_ = base_;
    a.offset_ = offset;
    a.dtype_ = dtype_;
    a.shape_ = std::move(shape);
    a.strides_ = std::move(strides);
    a.writeable_ = writeable_;
    a.strings_ = strings_;
    return a;
}

NDArray NDArray::transposed(const std::vector<int>& axes) const {
    if (axes.size() != shape_.size()) {
        throw ValueError("transpose: 'order' must list each of the " + std::to_string(ndim()) +
                         " axes once; give each axis from 0 to " + std::to_string(ndim() - 1) +
                         " exactly once");
    }
    std::vector<bool> seen(shape_.size(), false);
    Shape shape, strides;
    for (int axis : axes) {
        int a = axis < 0 ? axis + ndim() : axis;
        if (a < 0 || a >= ndim() || seen[static_cast<std::size_t>(a)]) {
            throw ValueError("transpose: 'order' must list each of the " + std::to_string(ndim()) +
                             " axes once; give each axis from 0 to " + std::to_string(ndim() - 1) +
                             " exactly once");
        }
        seen[static_cast<std::size_t>(a)] = true;
        shape.push_back(shape_[static_cast<std::size_t>(a)]);
        strides.push_back(strides_[static_cast<std::size_t>(a)]);
    }
    return with_geometry(offset_, std::move(shape), std::move(strides));
}

NDArray NDArray::reversed_axes() const {
    Shape shape(shape_.rbegin(), shape_.rend());
    Shape strides(strides_.rbegin(), strides_.rend());
    return with_geometry(offset_, std::move(shape), std::move(strides));
}

NDArray NDArray::reshaped(const Shape& requested) const {
    Shape shape = requested;
    std::int64_t known = 1;
    int unknown = -1;
    for (std::size_t d = 0; d < shape.size(); ++d) {
        if (shape[d] == -1) {
            if (unknown >= 0) {
                throw ValueError("reshape: at most one extent may be -1; give the other extents "
                                 "explicitly");
            }
            unknown = static_cast<int>(d);
        } else if (shape[d] < 0) {
            throw ValueError("reshape: extents must be non-negative or -1, got " +
                             std::to_string(shape[d]) + "; use -1 for the extent to infer");
        } else {
            known *= shape[d];
        }
    }
    std::int64_t n = size();
    if (unknown >= 0) {
        if (known == 0 || n % known != 0) {
            throw ValueError("reshape: cannot infer the extent -1 for " + std::to_string(n) +
                             " elements; the other extents must have a nonzero product that "
                             "divides " +
                             std::to_string(n));
        }
        shape[static_cast<std::size_t>(unknown)] = n / known;
    }
    if (shape_size(shape, "reshape") != n) {
        throw ValueError("reshape: cannot reshape " + std::to_string(n) + " elements into " +
                         std::to_string(shape_size(shape, "reshape")) +
                         "; the extents must multiply to " + std::to_string(n));
    }
    if (c_contiguous()) {
        return with_geometry(offset_, shape, contiguous_strides(shape, itemsize()));
    }
    NDArray c = copy();
    return c.with_geometry(c.offset_, shape, contiguous_strides(shape, itemsize()));
}

NDArray NDArray::copy() const {
    NDArray out = allocate(dtype_, shape_);
    out.strings_ = strings_;
    copy_into(*this, out);
    out.writeable_ = true;
    return out;
}

NDArray NDArray::read_only() const {
    NDArray a = *this;
    a.writeable_ = false;
    return a;
}

Shape broadcast_shapes(const Shape& a, const Shape& b, const char* function) {
    std::size_t nd = std::max(a.size(), b.size());
    Shape out(nd);
    for (std::size_t i = 0; i < nd; ++i) {
        std::int64_t x = i < nd - a.size() ? 1 : a[i - (nd - a.size())];
        std::int64_t y = i < nd - b.size() ? 1 : b[i - (nd - b.size())];
        if (x != y && x != 1 && y != 1) {
            auto text = [](const Shape& s) {
                std::string t = "(";
                for (std::size_t k = 0; k < s.size(); ++k) {
                    t += (k ? ", " : "") + std::to_string(s[k]);
                }
                return t + (s.size() == 1 ? ",)" : ")");
            };
            throw ValueError(std::string(function) + ": shapes " + text(a) + " and " + text(b) +
                             " do not broadcast; aligned from the last axis, each pair of "
                             "extents must be equal or one of them 1");
        }
        out[i] = x == 1 ? y : x;
    }
    return out;
}

Shape broadcast_strides(const NDArray& array, const Shape& target) {
    Shape strides(target.size(), 0);
    std::size_t lead = target.size() - array.shape().size();
    for (std::size_t d = 0; d < array.shape().size(); ++d) {
        strides[lead + d] = array.shape()[d] == 1 ? 0 : array.strides()[d];
    }
    return strides;
}

void copy_into(const NDArray& source, const NDArray& target) {
    if (target.dtype() == DType::String && source.strings() != target.strings()) {
        // Elements of another heap are rebuilt in the target's heap. Inline strings are copied
        // as they are; long ones are appended per block, so the layout of the target's heap does
        // not depend on the thread count.
        StringHeap* heap = target.strings().get();
        const StringHeap* from = source.strings().get();
        std::array<char*, 2> base{target.data(), source.data()};
        std::array<Shape, 2> strides{target.strides(), broadcast_strides(source, target.shape())};
        if (target.size() < kSerialElements) {
            // One block on the calling thread: appending directly keeps small assignments from
            // creating a heap block each.
            strided_loop<2>(target.shape(), base, strides,
                            [&](std::int64_t, std::array<char*, 2> p, std::array<std::int64_t, 2> s,
                                std::int64_t n) {
                                for (std::int64_t i = 0; i < n; ++i) {
                                    StringElement e;
                                    std::memcpy(&e, p[1] + i * s[1], sizeof(e));
                                    if (e.length > kInlineBytes) {
                                        e = heap->make(from->view(e));
                                    }
                                    std::memcpy(p[0] + i * s[0], &e, sizeof(e));
                                }
                            });
            return;
        }
        StringAppender out(*heap, loop_blocks_upper_bound(target.shape()));
        strided_loop<2>(target.shape(), base, strides,
                        [&](std::int64_t block, std::array<char*, 2> p,
                            std::array<std::int64_t, 2> s, std::int64_t n) {
                            if (s[1] == 0) {
                                // A broadcast source element is stored once per run.
                                StringElement e;
                                std::memcpy(&e, p[1], sizeof(e));
                                if (e.length > kInlineBytes) {
                                    e = out.make(block, from->view(e));
                                }
                                for (std::int64_t i = 0; i < n; ++i) {
                                    std::memcpy(p[0] + i * s[0], &e, sizeof(e));
                                }
                                return;
                            }
                            std::size_t bytes = 0;
                            for (std::int64_t i = 0; i < n; ++i) {
                                std::uint32_t length;
                                std::memcpy(&length, p[1] + i * s[1], sizeof(length));
                                bytes += length > kInlineBytes ? length : 0;
                            }
                            out.reserve(block, bytes);
                            for (std::int64_t i = 0; i < n; ++i) {
                                StringElement e;
                                std::memcpy(&e, p[1] + i * s[1], sizeof(e));
                                if (e.length > kInlineBytes) {
                                    e = out.make(block, from->view(e));
                                }
                                std::memcpy(p[0] + i * s[0], &e, sizeof(e));
                            }
                        });
        out.publish();
        return;
    }
    std::int64_t item = target.itemsize();
    std::array<char*, 2> base{target.data(), source.data()};
    std::array<Shape, 2> strides{target.strides(), broadcast_strides(source, target.shape())};
    strided_loop<2>(target.shape(), base, strides,
                    [item](std::int64_t, std::array<char*, 2> p, std::array<std::int64_t, 2> s,
                           std::int64_t n) {
                        if (s[0] == item && s[1] == item) {
                            std::memmove(p[0], p[1], static_cast<std::size_t>(n * item));
                            return;
                        }
                        for (std::int64_t i = 0; i < n; ++i) {
                            std::memcpy(p[0] + i * s[0], p[1] + i * s[1],
                                        static_cast<std::size_t>(item));
                        }
                    });
}

NDArray concat(const std::vector<NDArray>& arrays, std::int64_t axis, const char* name) {
    if (arrays.empty()) {
        throw ValueError(std::string(name) + ": needs at least one array; pass a non-empty list");
    }
    const NDArray& first = arrays.front();
    int ndim = first.ndim();
    std::int64_t ax = axis < 0 ? axis + ndim : axis;
    if (ax < 0 || ax >= ndim) {
        throw ValueError(std::string(name) + ": axis " + std::to_string(axis) +
                         " is out of range for " + std::to_string(ndim) +
                         " dimensions; pass an axis from " + std::to_string(-ndim) + " to " +
                         std::to_string(ndim - 1));
    }
    DType dtype = first.dtype();
    Shape shape = first.shape();
    shape[static_cast<std::size_t>(ax)] = 0;
    for (const NDArray& a : arrays) {
        if (a.ndim() != ndim) {
            throw ValueError(std::string(name) + ": every array needs " + std::to_string(ndim) +
                             " dimensions; reshape the arrays to the same number of dimensions");
        }
        for (int d = 0; d < ndim; ++d) {
            if (d != ax && a.shape()[static_cast<std::size_t>(d)] !=
                               first.shape()[static_cast<std::size_t>(d)]) {
                throw ValueError(std::string(name) + ": extents differ on axis " +
                                 std::to_string(d) +
                                 "; the arrays may differ only along the joined axis");
            }
        }
        auto joint = promote(dtype, a.dtype());
        if (!joint) {
            throw TypeError(std::string(name) +
                            ": strings and numbers cannot be joined; convert the "
                            "arrays to one kind with astype first");
        }
        dtype = *joint;
        shape[static_cast<std::size_t>(ax)] += a.shape()[static_cast<std::size_t>(ax)];
    }
    NDArray out = NDArray::allocate(dtype, shape);
    if (dtype == DType::String) {
        bool shared = true;
        for (const NDArray& a : arrays) {
            shared = shared && a.strings() == first.strings();
        }
        if (shared) {
            out.share_strings(first);
        }
    }
    std::int64_t position = 0;
    for (const NDArray& a : arrays) {
        Shape part = shape;
        part[static_cast<std::size_t>(ax)] = a.shape()[static_cast<std::size_t>(ax)];
        NDArray target =
            out.with_geometry(out.offset() + position * out.strides()[static_cast<std::size_t>(ax)],
                              part, out.strides());
        if (a.dtype() == dtype) {
            copy_into(a, target);
        } else {
            WarningFlags ignored;
            cast_into(a, target, ignored);
        }
        position += part[static_cast<std::size_t>(ax)];
    }
    return out;
}

} // namespace pyst
