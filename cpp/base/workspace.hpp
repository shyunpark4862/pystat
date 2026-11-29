// SPDX-License-Identifier: MIT
/**
 * @file
 * Per-thread workspaces: scratch buffers that kernels reuse across calls instead of allocating
 * them each time.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "base/assert.hpp"

namespace pyst {

/**
 * Bytes above which a workspace is freed when its last user is done, so that one large call does
 * not leave a thread holding a huge buffer for the rest of the process. Smaller workspaces stay
 * for the next call. The cap is above the buffers of the transforms and factorizations that run
 * repeatedly at the sizes of the benchmarks: a real FFT of 2^22 points needs more than 64 MiB,
 * and reallocating it each call costs a fifth of its time.
 */
inline constexpr std::size_t kWorkspaceCap = std::size_t{1} << 27;

/**
 * First slot of the workspaces of pystat.fft; linalg's slots lie below it. Separate ranges keep
 * the workspaces of different modules from sharing a buffer.
 */
inline constexpr int kFftSlots = 16;

/** First slot of the workspaces of pystat.sparse, after the ranges of linalg and pystat.fft. */
inline constexpr int kSparseSlots = 32;

namespace detail {

template <class T>
struct WorkspaceStore {
    std::vector<T> buffer;
    int users = 0;
};

template <class T, int Slot>
WorkspaceStore<T>& workspace_store() {
    thread_local WorkspaceStore<T> store;
    return store;
}

} // namespace detail

/**
 * The calling thread's workspace number `Slot` of element type T, with room for at least the
 * elements asked for, held while the handle lives. The handle converts to T*, so it stands where
 * a pointer to the buffer is used.
 *
 * Users of one slot may nest (a kernel and a routine it calls) as long as an inner user does not
 * ask for more than the outer one holds, which would move the buffer under it. When the
 * outermost handle goes, a buffer above kWorkspaceCap is freed. Growing keeps the old elements
 * and value-initializes the new ones.
 */
template <class T, int Slot>
class Workspace {
public:
    explicit Workspace(std::int64_t n) : store_(detail::workspace_store<T, Slot>()) {
        if (static_cast<std::int64_t>(store_.buffer.size()) < n) {
            PYST_ASSERT(store_.users == 0);
            store_.buffer.resize(static_cast<std::size_t>(n));
        }
        ++store_.users;
        data_ = store_.buffer.data();
    }

    ~Workspace() {
        if (--store_.users == 0 && store_.buffer.capacity() * sizeof(T) > kWorkspaceCap) {
            std::vector<T>().swap(store_.buffer);
        }
    }

    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;

    T* data() const { return data_; }

    /** The buffer: implicit, so that the handle is used as the buffer's pointer. */
    operator T*() const { return data_; }

private:
    detail::WorkspaceStore<T>& store_;
    T* data_ = nullptr;
};

/** The handle of workspace `Slot` of type T with room for n elements (see Workspace). */
template <class T, int Slot>
Workspace<T, Slot> workspace(std::int64_t n) {
    return Workspace<T, Slot>(n);
}

} // namespace pyst
