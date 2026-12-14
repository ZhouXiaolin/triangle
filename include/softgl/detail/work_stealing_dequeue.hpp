/*
 * Copyright (C) 2016 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef SOFTGL_DETAIL_WORK_STEALING_DEQUEUE_HPP
#define SOFTGL_DETAIL_WORK_STEALING_DEQUEUE_HPP

#include <atomic>
#include <type_traits>

#include <assert.h>
#include <stddef.h>
#include <stdint.h>

namespace gl {
namespace detail {

template <typename TYPE, size_t COUNT>
class WorkStealingDequeue {
    static_assert(!(COUNT & (COUNT - 1)), "COUNT must be a power of two");
    static constexpr size_t MASK = COUNT - 1;

    using index_t = int64_t;

    std::atomic<index_t> mTop    = { 0 };
    std::atomic<index_t> mBottom = { 0 };

    TYPE mItems[COUNT];

    TYPE getItemAt(index_t index) noexcept { return mItems[index & MASK]; }

    void setItemAt(index_t index, TYPE item) noexcept { mItems[index & MASK] = item; }

public:
    using value_type = TYPE;

    inline bool try_push(TYPE item) noexcept;
    inline TYPE pop() noexcept;
    inline TYPE steal() noexcept;

    size_t getSize() const noexcept { return COUNT; }

    size_t getCount() const noexcept {
        index_t bottom = mBottom.load(std::memory_order_relaxed);
        index_t top = mTop.load(std::memory_order_relaxed);
        return bottom - top;
    }
};

template <typename TYPE, size_t COUNT>
bool WorkStealingDequeue<TYPE, COUNT>::try_push(TYPE item) noexcept {
    index_t bottom = mBottom.load(std::memory_order_relaxed);

    if (bottom - mTop.load(std::memory_order_acquire) >= index_t(COUNT))
        return false;

    setItemAt(bottom, item);

    mBottom.store(bottom + 1, std::memory_order_seq_cst);
    return true;
}

template <typename TYPE, size_t COUNT>
TYPE WorkStealingDequeue<TYPE, COUNT>::pop() noexcept {
    index_t bottom = mBottom.fetch_sub(1, std::memory_order_seq_cst) - 1;

    assert( bottom >= -1 );

    index_t top = mTop.load(std::memory_order_seq_cst);

    if (top < bottom) {
        return getItemAt(bottom);
    }

    TYPE item{};
    if (top == bottom) {
        item = getItemAt(bottom);

        if (mTop.compare_exchange_strong(top, top + 1,
                std::memory_order_seq_cst,
                std::memory_order_relaxed)) {
            top++;
        } else {
            item = TYPE();
        }
    } else {
        assert(top - bottom == 1);
    }

    mBottom.store(top, std::memory_order_seq_cst);
    return item;
}

template <typename TYPE, size_t COUNT>
TYPE WorkStealingDequeue<TYPE, COUNT>::steal() noexcept {
    while (true) {

        index_t top = mTop.load(std::memory_order_seq_cst);

        index_t bottom = mBottom.load(std::memory_order_seq_cst);

        if (top >= bottom) {
            return TYPE();
        }

        TYPE item(getItemAt(top));
        if (mTop.compare_exchange_strong(top, top + 1,
                std::memory_order_seq_cst,
                std::memory_order_relaxed)) {
            return item;
        }
        static_assert(std::is_trivially_destructible_v<TYPE>);
    }
}

}
}

#endif
