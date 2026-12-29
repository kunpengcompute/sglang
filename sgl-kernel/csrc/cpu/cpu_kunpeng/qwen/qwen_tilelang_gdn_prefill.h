#pragma once

#include <ATen/ATen.h>
#include <cstdint>

// Scratch outputs the Python shape adapter appends to
// qwen_gdn_prefill_multi_checkpoint when the TileLang recurrence can run.
constexpr int64_t QWEN_TL_GDN_PREFILL_SCRATCH_COUNT = 17;
// Fixed leading checkpoint dimension compiled into the tracking kernel.
// Must match tilelang_gdn_prefill.TRACK_CAP.
constexpr int64_t QWEN_TL_GDN_PREFILL_TRACK_CAP = 64;

// Run the TileLang chunked recurrence with multi-checkpoint snapshots.
// scratch is the 17-tensor padded-input/workspace list in the shape-adapter
// order.  Returns false when the shape/tracking metadata is not supported so
// the caller keeps the native recurrence.
bool qwen_tilelang_gdn_prefill_multi_track_run(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
    const at::Tensor &g, const at::Tensor &beta, at::Tensor &state,
    const at::Tensor &qsl, at::Tensor &output,
    const at::Tensor &track_states, const at::Tensor &track_offsets,
    const at::Tensor &track_tokens,
    const at::Tensor *scratch, int64_t scratch_count);
