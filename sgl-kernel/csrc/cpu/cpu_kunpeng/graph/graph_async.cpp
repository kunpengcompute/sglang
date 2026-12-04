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
/*
 * Async graph run: submit Graph::run to a kupl queue so a kupl worker
 * executes the graph in pure C++ without touching the Python GIL, removing
 * the GIL contention that blocks overlap scheduling.
 */

#include "graph.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "kupl.h"

struct GraphTaskArgs {
    Graph *graph;
    std::vector<torch::Tensor> inputs;
    std::vector<torch::Tensor> result;
    char error[512] = {};
    bool ok = false;
    double submit_time = 0.0;   // just before kupl_queue_submit
    double worker_start = 0.0;  // steady_clock seconds
    double worker_end = 0.0;
};

static inline double steady_now_secs() {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Worker entry: pure C++, no GIL, no Python objects.
static void graph_task_body(void* args)
{
    auto* ta = static_cast<GraphTaskArgs*>(args);
    ta->worker_start = steady_now_secs();
    try {
        ta->result = ta->graph->run(ta->inputs);
        ta->ok = true;
    } catch (const std::exception &e) {
        ta->ok = false;
        std::snprintf(ta->error, sizeof(ta->error), "%s", e.what());
    } catch (...) {
        ta->ok = false;
        std::snprintf(ta->error, sizeof(ta->error), "unknown exception");
    }
    ta->worker_end = steady_now_secs();
}

void Graph::submit(const std::vector<torch::Tensor>& inputs)
{
    std::lock_guard<std::mutex> lock(async_mutex_);
    if (pending_args_ != nullptr) {
        throw std::runtime_error("Graph::submit: previous task not waited");
    }
    if (async_queue_ == nullptr) {
        int n = kupl_get_num_executors();
        if (n <= 1) {
            throw std::runtime_error(
                "Graph::submit: KUPL executor count must be > 1 for async run");
        }
        // Executor 0 is the main thread; run the graph on executors 1..n-1.
        std::vector<int> executors(n - 1);
        for (int i = 0; i < n - 1; i++) executors[i] = i + 1;
        async_egroup_ = kupl_egroup_create(executors.data(), executors.size());
        async_queue_ = kupl_queue_create();
    }

    auto* ta = new GraphTaskArgs();
    ta->graph = this;
    ta->inputs = inputs;

    kupl_queue_item_desc_t desc = {};
    desc.func = graph_task_body;
    desc.args = ta;
    desc.egroup = async_egroup_;
    desc.field_mask = KUPL_QUEUE_ITEM_DESC_FIELD_EGROUP;

    ta->submit_time = steady_now_secs();
    if (kupl_queue_submit(async_queue_, &desc) != 0) {
        delete ta;
        throw std::runtime_error("Graph::submit: kupl_queue_submit failed");
    }
    pending_args_ = ta;
}

std::vector<torch::Tensor> Graph::wait()
{
    GraphTaskArgs* ta;
    {
        std::lock_guard<std::mutex> lock(async_mutex_);
        ta = pending_args_;
        if (ta == nullptr) {
            throw std::runtime_error("Graph::wait: no pending task");
        }
    }

    kupl_queue_wait(async_queue_);   // blocks until the submitted task finishes

    {
        std::lock_guard<std::mutex> lock(async_mutex_);
        pending_args_ = nullptr;
    }

    if (!ta->ok) {
        std::string err = ta->error;
        delete ta;
        throw std::runtime_error("Graph::wait: async run failed: " + err);
    }

    worker_start_ = ta->worker_start;
    worker_end_ = ta->worker_end;

    std::vector<torch::Tensor> out = std::move(ta->result);
    delete ta;
    return out;
}

std::pair<double, double> Graph::get_worker_timestamps() const
{
    return {worker_start_, worker_end_};
}

Graph::~Graph()
{
    GraphTaskArgs* ta;
    {
        std::lock_guard<std::mutex> lock(async_mutex_);
        ta = pending_args_;
        pending_args_ = nullptr;
    }
    // Safety net: wait for an un-tracked task before destroying the queue.
    if (ta != nullptr) {
        kupl_queue_wait(async_queue_);
        delete ta;
    }
    if (async_queue_) kupl_queue_destroy(async_queue_);
    if (async_egroup_) kupl_egroup_destroy(async_egroup_);
}
