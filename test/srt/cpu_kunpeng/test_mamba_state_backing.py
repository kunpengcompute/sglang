# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Mamba state backing placement: DDR by default, HBW pool via SGLANG_KUNPENG_MAMBA_STATE_DDR=0."""

import pytest
import torch

from sglang.srt.configs.mamba_utils import (
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
)
from sglang.srt.mem_cache import memory_pool as mp


def _cache_params() -> Mamba2CacheParams:
    shape = Mamba2StateShape.create(
        tp_world_size=1,
        intermediate_size=16,
        n_groups=1,
        num_heads=2,
        head_dim=4,
        state_size=4,
        conv_kernel=4,
    )
    return Mamba2CacheParams(
        shape=shape,
        layers=[0, 1],
        dtype=Mamba2StateDType(conv=torch.bfloat16, temporal=torch.float32),
    )


def _build_pool(
    monkeypatch,
    *,
    state_ddr=None,
    checkpoint_hbw=False,
    draft_tokens=0,
    fail_label=None,
    fail_message=None,
):
    """Build a MambaPool over a fake HBW pool and return ``(pool, calls)``.

    ``state_ddr`` sets SGLANG_KUNPENG_MAMBA_STATE_DDR to ``"1"`` or ``"0"``;
    ``None`` leaves it unset, which selects the default (DDR). ``calls``
    records ``(shape, dtype, label)`` for every HBW allocation. An allocation
    whose label equals ``fail_label`` is rejected with ``fail_message``, or
    with the allocator's exhaustion wording by default.
    """
    if state_ddr is None:
        monkeypatch.delenv("SGLANG_KUNPENG_MAMBA_STATE_DDR", raising=False)
    else:
        monkeypatch.setenv("SGLANG_KUNPENG_MAMBA_STATE_DDR", state_ddr)
    if checkpoint_hbw:
        monkeypatch.setenv("SGLANG_KUNPENG_MAMBA_CHECKPOINT_HBW", "1")
    else:
        monkeypatch.delenv("SGLANG_KUNPENG_MAMBA_CHECKPOINT_HBW", raising=False)
    import sglang.srt.utils as srt_utils

    monkeypatch.setattr(srt_utils, "is_kunpeng_hbw_pool", lambda: True)

    calls = []

    class _FakeHbwPool:
        def alloc(self, size, dtype, label=None):
            calls.append((tuple(size), dtype, label))
            if label == fail_label:
                raise RuntimeError(
                    fail_message
                    or f"HBW pool exhausted (category: {label}): requested 1 bytes"
                )
            return torch.zeros(size=size, dtype=dtype)

    from sglang.srt.hardware_backend.cpu_kunpeng.allocator import (
        kunpeng_hbw_allocator as hbw,
    )

    monkeypatch.setattr(
        hbw.KunpengHBWPool,
        "get_instance",
        classmethod(lambda cls, *args, **kwargs: _FakeHbwPool()),
    )
    spec = {"speculative_num_draft_tokens": draft_tokens} if draft_tokens else {}
    pool = mp.MambaPool(
        size=2,
        spec_state_size=4,
        cache_params=_cache_params(),
        mamba_layer_ids=[0, 1],
        device="cpu",
        **spec,
    )
    return pool, calls


def _labels(calls):
    return [label for _, _, label in calls]


def test_mamba_state_defaults_to_ddr(monkeypatch):
    pool, calls = _build_pool(monkeypatch)
    assert pool.state_in_hbw is False
    assert pool.state_backing == "cpu-ddr"
    assert calls == []
    assert pool.mamba_cache.temporal.shape == (2, 3, 2, 4, 4)


def test_mamba_state_hbw_switch_uses_the_pool(monkeypatch):
    pool, calls = _build_pool(monkeypatch, state_ddr="0")
    assert pool.state_in_hbw is True
    assert pool.state_backing == "hbw"
    assert _labels(calls) == ["mamba_state", "mamba_state"]
    assert pool.mamba_cache.temporal.shape == (2, 3, 2, 4, 4)


def test_mtp_checkpoints_follow_their_own_switch(monkeypatch):
    """STATE_DDR moves only the main state; CHECKPOINT_HBW moves the rest."""
    pool, calls = _build_pool(
        monkeypatch, state_ddr="0", checkpoint_hbw=True, draft_tokens=2
    )
    assert pool.state_in_hbw is True
    assert _labels(calls) == [
        "mamba_state",
        "mamba_state",
        "mamba_checkpoint",
        "mamba_checkpoint",
    ]
    assert pool.mamba_cache.intermediate_ssm.shape == (2, 5, 2, 2, 4, 4)

    pool, calls = _build_pool(monkeypatch, state_ddr="0", draft_tokens=2)
    assert _labels(calls) == ["mamba_state", "mamba_state"]
    assert pool.mamba_cache.intermediate_ssm.shape == (2, 5, 2, 2, 4, 4)

    pool, calls = _build_pool(monkeypatch, checkpoint_hbw=True, draft_tokens=2)
    assert _labels(calls) == ["mamba_checkpoint", "mamba_checkpoint"]
    assert pool.mamba_cache.intermediate_ssm.shape == (2, 5, 2, 2, 4, 4)


def test_exhausted_hbw_pool_points_at_the_state_switch(monkeypatch):
    with pytest.raises(RuntimeError, match="to allocate the Mamba state pool in DDR"):
        _build_pool(monkeypatch, state_ddr="0", fail_label="mamba_state")


def test_exhausted_hbw_pool_points_at_the_checkpoint_switch(monkeypatch):
    """A failed checkpoint allocation names the switch that moves checkpoints."""
    with pytest.raises(RuntimeError, match="to allocate the MTP checkpoints in DDR"):
        _build_pool(
            monkeypatch,
            checkpoint_hbw=True,
            draft_tokens=2,
            fail_label="mamba_checkpoint",
        )


def test_unrelated_hbw_errors_are_not_rewritten(monkeypatch):
    with pytest.raises(RuntimeError, match="^device or resource busy$"):
        _build_pool(
            monkeypatch,
            state_ddr="0",
            fail_label="mamba_state",
            fail_message="device or resource busy",
        )
