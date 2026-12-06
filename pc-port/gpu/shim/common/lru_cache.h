// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

// The port's copy of shadPS4's common/lru_cache.h (gpu/shim comes first in the include path),
// with two fixes from GitHub issue #45 (texture GC freeze under steady collector pressure):
// - An item carries a live flag. A second Free of an id, or a Touch after its Free, does nothing.
//   Before, a second Free queued the id twice for reuse (two images then shared one list item),
//   and a Touch after Free linked a freed item back into the list. Either way the list could end
//   in a cycle and the collector spun forever holding the texture cache lock.
// - ForEachItemBelow's RETURNS_BOOL compared std::invoke_result<...> (the trait itself) with
//   bool, so it was always false and a callback's "stop" (return true) never ended the walk: the
//   texture collector's 256-image and deletion budgets did not stop it. That changes what the
//   collector does, so it waits for an A/B: ISS_GC_EARLY_STOP=1 stops the walk; default off (the
//   old full walk).
#pragma once

#include <cstdlib>
#include <deque>
#include <type_traits>

#include "common/types.h"

namespace Common {

template <typename ObjectType, typename TickType>
class LeastRecentlyUsedCache {
    struct Item {
        ObjectType obj;
        TickType tick;
        Item* next{};
        Item* prev{};
        bool live{};
    };

public:
    LeastRecentlyUsedCache() : first_item{}, last_item{} {}
    ~LeastRecentlyUsedCache() = default;

    size_t Insert(ObjectType obj, TickType tick) {
        const auto new_id = Build();
        auto& item = item_pool[new_id];
        item.obj = obj;
        item.tick = tick;
        item.live = true;
        Attach(item);
        return new_id;
    }

    void Touch(size_t id, TickType tick) {
        if (id >= item_pool.size()) {
            return;
        }
        auto& item = item_pool[id];
        if (!item.live || item.tick >= tick) {
            return;
        }
        item.tick = tick;
        if (&item == last_item) {
            return;
        }
        Detach(item);
        Attach(item);
    }

    void Free(size_t id) {
        if (id >= item_pool.size()) {
            return;
        }
        auto& item = item_pool[id];
        if (!item.live) {
            return;
        }
        item.live = false;
        Detach(item);
        item.prev = nullptr;
        item.next = nullptr;
        free_items.push_back(id);
    }

    template <typename Func>
    void ForEachItemBelow(TickType tick, Func&& func) {
        static constexpr bool RETURNS_BOOL =
            std::is_same_v<std::invoke_result_t<Func, ObjectType>, bool>;
        static const bool early_stop = [] {
            const char* p = std::getenv("ISS_GC_EARLY_STOP");
            return p && p[0] == '1';
        }();
        Item* iterator = first_item;
        while (iterator) {
            if (static_cast<s64>(tick) - static_cast<s64>(iterator->tick) < 0) {
                return;
            }
            Item* next = iterator->next;
            if constexpr (RETURNS_BOOL) {
                if (func(iterator->obj) && early_stop) {
                    return;
                }
            } else {
                func(iterator->obj);
            }
            iterator = next;
        }
    }

private:
    size_t Build() {
        if (free_items.empty()) {
            const size_t item_id = item_pool.size();
            auto& item = item_pool.emplace_back();
            item.next = nullptr;
            item.prev = nullptr;
            return item_id;
        }
        const size_t item_id = free_items.front();
        free_items.pop_front();
        auto& item = item_pool[item_id];
        item.next = nullptr;
        item.prev = nullptr;
        return item_id;
    }

    void Attach(Item& item) {
        if (!first_item) {
            first_item = &item;
        }
        if (!last_item) {
            last_item = &item;
        } else {
            item.prev = last_item;
            last_item->next = &item;
            item.next = nullptr;
            last_item = &item;
        }
    }

    void Detach(Item& item) {
        if (item.prev) {
            item.prev->next = item.next;
        }
        if (item.next) {
            item.next->prev = item.prev;
        }
        if (&item == first_item) {
            first_item = item.next;
            if (first_item) {
                first_item->prev = nullptr;
            }
        }
        if (&item == last_item) {
            last_item = item.prev;
            if (last_item) {
                last_item->next = nullptr;
            }
        }
    }

    std::deque<Item> item_pool;
    std::deque<size_t> free_items;
    Item* first_item{};
    Item* last_item{};
};

} // namespace Common
