// SPDX-License-Identifier: MIT
/**
 * @file
 * A vector of trivially copyable values that keeps its first few elements inside the object.
 */

#pragma once

#include <algorithm>
#include <compare>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <new>
#include <type_traits>
#include <utility>

#include "base/error.hpp"

namespace pyst {

/**
 * A contiguous sequence with the interface of std::vector for trivially copyable T. Up to N
 * elements live inside the object, so creating, copying and destroying a short sequence
 * allocates nothing; longer sequences move to the heap. Array shapes and strides are such
 * sequences: almost every array has few dimensions, and arrays are made on every call.
 */
template <class T, std::size_t N>
class SmallVector {
    static_assert(std::is_trivially_copyable_v<T>);

public:
    using value_type = T;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using reference = T&;
    using const_reference = const T&;
    using pointer = T*;
    using const_pointer = const T*;
    using iterator = T*;
    using const_iterator = const T*;
    using reverse_iterator = std::reverse_iterator<iterator>;
    using const_reverse_iterator = std::reverse_iterator<const_iterator>;

    SmallVector() noexcept = default;

    explicit SmallVector(size_type n) { resize(n); }

    SmallVector(size_type n, const T& value) { assign(n, value); }

    SmallVector(std::initializer_list<T> values) { assign(values.begin(), values.end()); }

    template <std::input_iterator It>
    SmallVector(It first, It last) {
        assign(first, last);
    }

    SmallVector(const SmallVector& other) { copy_vector(other); }

    SmallVector(SmallVector&& other) noexcept { steal(other); }

    SmallVector& operator=(const SmallVector& other) {
        if (this != &other) {
            copy_vector(other);
        }
        return *this;
    }

    SmallVector& operator=(SmallVector&& other) noexcept {
        if (this != &other) {
            release();
            steal(other);
        }
        return *this;
    }

    SmallVector& operator=(std::initializer_list<T> values) {
        assign(values.begin(), values.end());
        return *this;
    }

    ~SmallVector() { release(); }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    size_type size() const noexcept { return size_; }
    size_type capacity() const noexcept { return capacity_; }
    bool empty() const noexcept { return size_ == 0; }

    T& operator[](size_type i) noexcept { return data_[i]; }
    const T& operator[](size_type i) const noexcept { return data_[i]; }
    T& front() noexcept { return data_[0]; }
    const T& front() const noexcept { return data_[0]; }
    T& back() noexcept { return data_[size_ - 1]; }
    const T& back() const noexcept { return data_[size_ - 1]; }

    iterator begin() noexcept { return data_; }
    const_iterator begin() const noexcept { return data_; }
    const_iterator cbegin() const noexcept { return data_; }
    iterator end() noexcept { return data_ + size_; }
    const_iterator end() const noexcept { return data_ + size_; }
    const_iterator cend() const noexcept { return data_ + size_; }
    reverse_iterator rbegin() noexcept { return reverse_iterator(end()); }
    const_reverse_iterator rbegin() const noexcept { return const_reverse_iterator(end()); }
    reverse_iterator rend() noexcept { return reverse_iterator(begin()); }
    const_reverse_iterator rend() const noexcept { return const_reverse_iterator(begin()); }

    void reserve(size_type n) {
        if (n > capacity_) {
            grow(n);
        }
    }

    void clear() noexcept { size_ = 0; }

    void resize(size_type n) { resize(n, T{}); }

    void resize(size_type n, const T& value) {
        reserve(n);
        for (size_type i = size_; i < n; ++i) {
            data_[i] = value;
        }
        size_ = n;
    }

    void assign(size_type n, const T& value) {
        size_ = 0;
        resize(n, value);
    }

    template <std::input_iterator It>
    void assign(It first, It last) {
        if constexpr (std::is_same_v<It, T*> || std::is_same_v<It, const T*>) {
            copy_from(first, static_cast<size_type>(last - first));
            return;
        }
        size_ = 0;
        if constexpr (std::forward_iterator<It>) {
            reserve(static_cast<size_type>(std::distance(first, last)));
        }
        for (; first != last; ++first) {
            push_back(static_cast<T>(*first));
        }
    }

    void push_back(const T& value) {
        if (size_ == capacity_) {
            // `value` may be an element of this vector: copy it before the storage moves.
            T copy = value;
            grow(2 * capacity_);
            data_[size_++] = copy;
            return;
        }
        data_[size_++] = value;
    }

    template <class... Args>
    T& emplace_back(Args&&... args) {
        push_back(T(std::forward<Args>(args)...));
        return back();
    }

    void pop_back() noexcept { --size_; }

    iterator insert(const_iterator pos, const T& value) { return insert(pos, size_type{1}, value); }

    iterator insert(const_iterator pos, size_type n, const T& value) {
        const auto at = static_cast<size_type>(pos - data_);
        T copy = value;
        make_gap(at, n);
        for (size_type i = 0; i < n; ++i) {
            data_[at + i] = copy;
        }
        return data_ + at;
    }

    template <std::input_iterator It>
    iterator insert(const_iterator pos, It first, It last) {
        const auto at = static_cast<size_type>(pos - data_);
        SmallVector values(first, last);
        make_gap(at, values.size());
        std::copy(values.begin(), values.end(), data_ + at);
        return data_ + at;
    }

    iterator insert(const_iterator pos, std::initializer_list<T> values) {
        return insert(pos, values.begin(), values.end());
    }

    iterator erase(const_iterator pos) noexcept { return erase(pos, pos + 1); }

    iterator erase(const_iterator first, const_iterator last) noexcept {
        const auto at = static_cast<size_type>(first - data_);
        const auto n = static_cast<size_type>(last - first);
        std::copy(data_ + at + n, data_ + size_, data_ + at);
        size_ -= n;
        return data_ + at;
    }

    friend bool operator==(const SmallVector& a, const SmallVector& b) noexcept {
        // A plain loop: std::equal becomes a call to memcmp, which costs more than comparing the
        // few elements of a shape.
        if (a.size_ != b.size_) {
            return false;
        }
        for (size_type i = 0; i < a.size_; ++i) {
            if (!(a.data_[i] == b.data_[i])) {
                return false;
            }
        }
        return true;
    }

    friend auto operator<=>(const SmallVector& a, const SmallVector& b) noexcept {
        return std::lexicographical_compare_three_way(a.begin(), a.end(), b.begin(), b.end());
    }

private:
    bool inline_storage() const noexcept { return data_ == inline_; }

    void release() noexcept {
        if (!inline_storage()) {
            std::free(data_);
        }
        data_ = inline_;
        size_ = 0;
        capacity_ = N;
    }

    /** Take the elements of `other`, leaving it empty. */
    void steal(SmallVector& other) noexcept {
        if (other.inline_storage()) {
            // A copy of all N slots has a fixed size, which compiles to a few register moves.
            std::memcpy(inline_, other.inline_, sizeof(inline_));
            size_ = other.size_;
        } else {
            data_ = other.data_;
            size_ = other.size_;
            capacity_ = other.capacity_;
            other.data_ = other.inline_;
            other.capacity_ = N;
        }
        other.size_ = 0;
    }

    void copy_vector(const SmallVector& other) {
        if (other.size_ <= N) {
            // Both vectors have room for at least N elements: copy N slots, a fixed-size copy
            // without a call into the library.
            std::memcpy(data_, other.data_, sizeof(inline_));
            size_ = other.size_;
            return;
        }
        copy_from(other.data_, other.size_);
    }

    void copy_from(const T* p, size_type n) {
        size_ = 0;
        reserve(n);
        if (n > 0) {
            std::memmove(data_, p, n * sizeof(T));
        }
        size_ = n;
    }

    // Out of line, so that the common calls that fit stay small enough to inline.
    [[gnu::noinline]] void grow(size_type n) {
        n = std::max<size_type>(n, N + 1);
        auto* p = static_cast<T*>(std::malloc(n * sizeof(T)));
        if (p == nullptr) {
            allocation_failed(n * sizeof(T));
        }
        if (size_ > 0) {
            std::memcpy(p, data_, size_ * sizeof(T));
        }
        if (!inline_storage()) {
            std::free(data_);
        }
        data_ = p;
        capacity_ = n;
    }

    /** Open `n` unset elements at position `at`. */
    void make_gap(size_type at, size_type n) {
        reserve(size_ + n);
        std::copy_backward(data_ + at, data_ + size_, data_ + size_ + n);
        size_ += n;
    }

    T* data_ = inline_;
    size_type size_ = 0;
    size_type capacity_ = N;
    T inline_[N];
};

} // namespace pyst
