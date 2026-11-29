// SPDX-License-Identifier: MIT
/**
 * @file
 * Exception types thrown by C++ code and translated into Python exceptions by the bindings.
 */

#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>

namespace pyst {

/** The argument has the wrong type; becomes Python's TypeError. */
class TypeError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/** The argument has the right type but an invalid value; becomes Python's ValueError. */
class ValueError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/** Integer division by zero; becomes Python's ZeroDivisionError. */
class ZeroDivisionError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/** A linear-algebra operation failed, for example on a singular matrix; becomes LinAlgError. */
class LinAlgError : public ValueError {
public:
    using ValueError::ValueError;
};

/** An allocation failed; becomes Python's MemoryError. */
class MemoryError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/** Throw the MemoryError of an allocation of `bytes` bytes that failed. */
[[noreturn]] void allocation_failed(std::size_t bytes);

} // namespace pyst
