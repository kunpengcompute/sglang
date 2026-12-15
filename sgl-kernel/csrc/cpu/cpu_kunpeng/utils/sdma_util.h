/*
 * Copyright 2026 Huawei Technologies Co., Ltd.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ==============================================================================
 */

#pragma once

#include <kupl.h>
#include <torch/all.h>
#include <torch/library.h>
#include <torch/extension.h>

#include <cstdlib>
#include <vector>

namespace utils {
const inline int QUEUE_NUM = 3;

// Pool sizing (SGLANG_KUNPENG_SDMA_MAX_EVENTS). The SDMA driver caps
// in-flight events at 1024 per process; the launcher therefore sets this to
// 1024, not the block-wise worst case. With the two ping-pong index-K HBM
// mirrors:
//   whole-layer swap : the mirror is (1048640, 128) bf16 = 256 MiB, copied in
//                      14 MiB chunks -> ceil(256/14) = 19 events per layer,
//                      38 events in flight with two mirrors.
//   block-wise swap  : one event per 64-token page. Two mirrors keep two
//                      layers in flight, so the swap manager budgets both
//                      mirrors at half of this pool and caps block-wise swap
//                      at 256 pages per layer
//                      (SGLANG_KUNPENG_INDEX_K_BLOCKWISE_MAX_BLOCKS, halved to
//                      128 with fp8 index-K); a step past that falls back to
//                      the whole-layer chunked copy. Index-K must keep that
//                      half free: the rest of the forward (KV store, main-KV
//                      swap, draft residency) shares this same event pool.
// If a deployment cannot set the variable, keep 512 as the fallback default;
// driver-created events below the requested count shrink the pool with a
// warning instead of silently truncating it.
const inline int DEFAULT_EVENT_NUM = 512;
const inline int MIN_EVENT_NUM = 512;

inline int& sdma_event_num_requested()
{
    static int n = []() {
        const char* env = std::getenv("SGLANG_KUNPENG_SDMA_MAX_EVENTS");
        int v = (env != nullptr && *env != '\0') ? std::atoi(env) : DEFAULT_EVENT_NUM;
        return v < MIN_EVENT_NUM ? MIN_EVENT_NUM : v;
    }();
    return n;
}

inline std::vector<kupl_event_h>& sdma_events()
{
    static std::vector<kupl_event_h> v;
    return v;
}

inline std::vector<int>& sdma_wait_flags()
{
    static std::vector<int> v;
    return v;
}

// Effective pool size.  It shrinks to the number of events the driver really
// created, so get_sdma_event_num() and the Python event tables always agree.
inline int sdma_event_num()
{
    return static_cast<int>(sdma_events().size());
}

inline kupl_queue_h que[QUEUE_NUM];

inline void kupl_sdma_init()
{
    const int requested = sdma_event_num_requested();
    auto& event = sdma_events();
    auto& wait_flag = sdma_wait_flags();
    event.assign(requested, nullptr);
    wait_flag.assign(requested, 0);

    int created = 0;
    for (int i = 0; i < requested; i++) {
        event[i] = kupl_event_create();
        if (event[i] == nullptr) {
            break;
        }
        if (i < QUEUE_NUM) {
            que[i] = kupl_queue_create();
            TORCH_CHECK(que[i] != nullptr, "SDMA init failed: queue[", i, "] creation returned null");
        }
        ++created;
    }
    if (created < requested) {
        event.resize(created);
        wait_flag.resize(created);
        TORCH_WARN("SDMA event pool: requested ", requested,
                   " events via SGLANG_KUNPENG_SDMA_MAX_EVENTS, driver created only ",
                   created, "; event tables are sized to ", created);
    }
    TORCH_CHECK(created > 0, "SDMA init failed: no kupl_event could be created");
}

inline void kupl_sdma_async(int event_id, void* dest, const void* src, int byte_counts, int que_id = 0)
{
    auto& event = sdma_events();
    auto& wait_flag = sdma_wait_flags();
    TORCH_CHECK(que_id < QUEUE_NUM, "SDMA async failed: que_id ", que_id, " >= QUEUE_NUM ", QUEUE_NUM);
    TORCH_CHECK(event_id >= 0 && event_id < static_cast<int>(event.size()),
                "SDMA async failed: event_id ", event_id, " out of range [0,", event.size(), ")");
    TORCH_CHECK(wait_flag[event_id] == 0, "SDMA async failed: event_id ", event_id, " is already in use");
    wait_flag[event_id] = 1;
    int ret = kupl_memcpy_async(dest, src, byte_counts, nullptr, event[event_id]);
    TORCH_CHECK(ret == KUPL_OK, "SDMA async failed: kupl_memcpy_async returned ", ret);
}

inline void kupl_sdma_wait(int event_id)
{
    auto& event = sdma_events();
    auto& wait_flag = sdma_wait_flags();
    TORCH_CHECK(event_id >= 0 && event_id < static_cast<int>(event.size()),
                "SDMA wait failed: event_id ", event_id, " out of range");
    TORCH_CHECK(wait_flag[event_id] == 1, "SDMA wait failed: event_id ", event_id, " is not pending");
    kupl_event_wait(event[event_id]);
    wait_flag[event_id] = 0;
}

inline int kupl_get_free_event_id()
{
    auto& wait_flag = sdma_wait_flags();
    const int n = static_cast<int>(wait_flag.size());
    for (int e_id = 0; e_id < n; e_id++) {
        if (wait_flag[e_id] == 0) {
            return e_id;
        }
    }
    TORCH_CHECK(false, "SDMA: no free event ID available (all ", n,
                " events in use). The pool is capped at the driver's 1024-event "
                "limit (SGLANG_KUNPENG_SDMA_MAX_EVENTS); block-wise index-K swap "
                "is limited to 256 pages per layer and falls back to whole-layer "
                "swap past that, so check that every swap-in is drained by "
                "kupl_sdma_wait_all before assuming this is only a capacity problem.");
    return -1;
}

inline void kupl_sdma_close(int event_id)
{
    auto& event = sdma_events();
    if (event_id >= 0 && event_id < static_cast<int>(event.size()) && event[event_id] != nullptr) {
        kupl_event_destroy(event[event_id]);
        event[event_id] = nullptr;
    }
}

inline void kupl_sdma_clear()
{
    auto& wait_flag = sdma_wait_flags();
    for (int i = 0; i < static_cast<int>(wait_flag.size()); i++) {
        if (wait_flag[i] == 1) {
            kupl_sdma_wait(i);
        }
        kupl_sdma_close(i);
    }
    for (int i = 0; i < QUEUE_NUM; i++) {
        if (que[i] != nullptr) {
            kupl_queue_destroy(que[i]);
            que[i] = nullptr;
        }
    }
}

};  // namespace utils
