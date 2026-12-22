# Copyright 2026 Huawei Technologies Co., Ltd.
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
"""Mamba state backing placement: default HBW pool vs SGLANG_KUNPENG_MAMBA_STATE_DDR."""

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


def _build_pool(monkeypatch, *, ddr: bool):
    if ddr:
        monkeypatch.setenv("SGLANG_KUNPENG_MAMBA_STATE_DDR", "1")
    else:
        monkeypatch.delenv("SGLANG_KUNPENG_MAMBA_STATE_DDR", raising=False)
    import sglang.srt.utils as srt_utils

    monkeypatch.setattr(srt_utils, "is_kunpeng_hbw_pool", lambda: True)

    calls = []

    class _FakeHbwPool:
        def alloc(self, size, dtype):
            calls.append((tuple(size), dtype))
            return torch.zeros(size=size, dtype=dtype)

    from sglang.srt.hardware_backend.cpu_kunpeng.allocator import (
        kunpeng_hbw_allocator as hbw,
    )

    monkeypatch.setattr(
        hbw.KunpengHBWPool,
        "get_instance",
        classmethod(lambda cls, *args, **kwargs: _FakeHbwPool()),
    )
    pool = mp.MambaPool(
        size=2,
        spec_state_size=4,
        cache_params=_cache_params(),
        mamba_layer_ids=[0, 1],
        device="cpu",
    )
    return pool, calls


def test_mamba_state_defaults_to_hbw(monkeypatch):
    pool, calls = _build_pool(monkeypatch, ddr=False)
    assert pool.state_in_hbw is True
    assert pool.state_backing == "hbw"
    assert calls
    assert pool.mamba_cache.temporal.shape == (2, 3, 2, 4, 4)


def test_mamba_state_ddr_switch_skips_hbw_pool(monkeypatch):
    pool, calls = _build_pool(monkeypatch, ddr=True)
    assert pool.state_in_hbw is False
    assert pool.state_backing == "cpu-ddr"
    assert calls == []
    assert pool.mamba_cache.temporal.shape == (2, 3, 2, 4, 4)
