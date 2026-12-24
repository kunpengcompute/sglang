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

#include <torch/extension.h>

#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "tensor_meta.h"
#include "op_record.h"
#include "memory_pool.h"

// Opaque kupl handles (full definitions live in kupl.h).
struct kupl_queue;
struct kupl_egroup;
typedef struct kupl_queue *kupl_queue_h;
typedef struct kupl_egroup *kupl_egroup_h;
struct GraphTaskArgs;

class Graph
{
public:
    Graph(std::vector<StorageBuf> storages, std::vector<TensorView> views, std::vector<OpRecord> ops,
          std::vector<int> output_view_ids, int num_inputs, const std::unordered_map<int, torch::Tensor> &fixed,
          torch::Tensor external_pool = {}, torch::Tensor external_shm_pool = {}, int memory_alignment = 4096);
    ~Graph();
    void bind_stable_args(const std::vector<std::string>& names);

    bool has_hidden_states = false;
    // Backward-compatible: hold fixed tensor references to keep memory alive.
    // data_ptr is already set during begin_capture; this only stores references.
    void set_fixed(const std::unordered_map<int, torch::Tensor> &fixed)
    {
        hold_fixed(fixed);
    }
    std::vector<torch::Tensor> run(const std::vector<torch::Tensor> &inputs);

    // Async run: submit run to a kupl queue; a kupl worker calls run without
    // touching the Python GIL. wait() blocks until the task finishes. Only one
    // in-flight submit is allowed per graph (submit -> wait -> submit).
    void submit(const std::vector<torch::Tensor> &inputs);
    std::vector<torch::Tensor> wait();
    // Worker-thread start/end timestamps (steady_clock seconds) from the last
    // completed async run, for overlap tracer integration.
    std::pair<double, double> get_worker_timestamps() const;

    // Read-only planner snapshot; never called from replay's hot path.
    auto describe_plan() const
    {
        return std::make_tuple(storages_, views_, op_records_, num_inputs_,
                               planned_regular_bytes_, pool_.size(),
                               planned_shm_bytes_, shm_pool_.size());
    }

    void enable_profile(bool enable);
    std::vector<uint64_t> get_profile_row() const
    {
        return profile_row_;
    }
    const std::vector<std::string> &profile_op_names() const
    {
        return op_names_;
    }

private:
    void finalize(const std::unordered_map<int, torch::Tensor> &fixed, torch::Tensor external_pool,
                  torch::Tensor external_shm_pool, int memory_alignment);
    void compute_death_ops();
    void plan_memory(torch::Tensor external_pool, torch::Tensor external_shm_pool, int memory_alignment);
    void detect_outputs();
    void precompute_replay();
    void hold_fixed(const std::unordered_map<int, torch::Tensor> &fixed);

    int num_inputs_ = 0;
    std::vector<int> input_storage_ids_;              // runtime input storage IDs (first N)
    std::vector<int> fixed_storage_ids_;              // fixed tensor storage IDs
    std::vector<at::Tensor> fixed_tensors_;           // live Python tensor refs for fixed (GC guard)
    std::vector<std::vector<int>> input_alias_vids_;  // per-input alias view IDs

    std::vector<StorageBuf> storages_;
    std::vector<TensorView> views_;
    std::vector<OpRecord> op_records_;
    size_t planned_regular_bytes_ = 0;
    size_t planned_shm_bytes_ = 0;
    MemoryPool pool_;
    MemoryPool shm_pool_;
    std::vector<int> input_view_ids_;  // = input_storage_ids_ (primary view == storage_id)
    std::vector<int> output_view_ids_;
    std::vector<std::string> op_names_;
    int total_ops_ = 0;

    // --- pre-computed replay data (zero-allocation hot path) ---

    std::vector<at::Tensor> cached_tensors_;

    std::vector<DispatchFn> op_dispatch_;

    std::vector<int> flat_vids_;
    std::vector<int> op_vid_begin_;
    std::vector<int> op_vid_count_;
    int max_tensor_count_ = 0;

    std::vector<at::Tensor> saved_;
    std::vector<at::Tensor> op_tensors_;
    std::vector<std::vector<at::Tensor>> bound_args_;

    bool profile_enabled_ = false;
    std::vector<uint64_t> profile_row_;

    // --- async run (kupl queue) state ---
    kupl_queue_h async_queue_ = nullptr;
    kupl_egroup_h async_egroup_ = nullptr;
    GraphTaskArgs* pending_args_ = nullptr;
    std::mutex async_mutex_;
    double worker_start_ = 0.0;  // steady_clock seconds, set by wait()
    double worker_end_ = 0.0;
};
