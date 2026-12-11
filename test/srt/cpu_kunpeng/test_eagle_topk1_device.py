# eagle_worker topk=1 惰性分支的 device 显式化回归。
#
# bug 复述：GPU、topk=1、非空 accepted_indices
# 且启用 Mamba tracking 的路径上，torch.zeros/torch.arange 未显式给 device，
# 落在默认 device（cpu），与 hidden_states(GPU) 混 torch.cat 直接报错。
# 修复：_identity_draft_index 与 _organize_draft_results_topk1_chain 的全部
# 新建张量显式 device=输入张量 device（CPU 行为不变）。
#
# 本用例验证三件事：
#   1. 输出 device 严格跟随输入张量 device；
#   2. _IDENTITY_DRAFT_INDEX_CACHE 的键含 device（不同 device 不串用缓存）；
#   3. topk=1 链恒等装配的数值契约（parent_list 形状 / identity index /
#      draft_tokens 逐位等于 cat）。
# GPU 臂在无 CUDA 环境自动 skip（本机为纯 CPU 部署）。
#
# Run:
#   source 仓库 scripts/cpu_kunpeng/env.sh（或等效环境）
#   python -m pytest test_eagle_topk1_device.py -q

import pytest
import torch

from sglang.srt.speculative.eagle_worker import (
    _IDENTITY_DRAFT_INDEX_CACHE,
    _identity_draft_index,
    _organize_draft_results_topk1_chain,
)


@pytest.fixture(autouse=True)
def _clean_cache():
    _IDENTITY_DRAFT_INDEX_CACHE.clear()
    yield
    _IDENTITY_DRAFT_INDEX_CACHE.clear()


def test_identity_draft_index_follows_device_and_values():
    t = _identity_draft_index(2, 5, torch.device("cpu"))
    assert t.device == torch.device("cpu")
    assert t.dtype == torch.long
    assert t.is_contiguous()
    assert torch.equal(t, torch.arange(5).unsqueeze(0).expand(2, 5))


def test_identity_draft_index_cache_reuse_same_key():
    a = _identity_draft_index(2, 5, torch.device("cpu"))
    b = _identity_draft_index(2, 5, torch.device("cpu"))
    assert a is b  # 同 (batch, steps, device) 复用同一缓存对象


@pytest.mark.skipif(not torch.cuda.is_available(), reason="device-mixing regression is GPU-only")
def test_identity_draft_index_cache_keys_on_device():
    # 核心断言：device 进入缓存键，GPU/CPU 不串用。
    g = _identity_draft_index(2, 5, torch.device("cuda"))
    c = _identity_draft_index(2, 5, torch.device("cpu"))
    assert g.device.type == "cuda"
    assert c.device.type == "cpu"
    assert len(_IDENTITY_DRAFT_INDEX_CACHE) == 2


def test_organize_topk1_chain_single_parent():
    b, steps = 2, 4
    # 链上 draft_token_num == steps+1：topk1 恒等装配输出宽度=token 总数。
    tokens = [torch.randn(b, 1) for _ in range(steps + 1)]
    total = len(tokens)
    parents = [torch.zeros(b, 1, dtype=torch.long)]
    parent_list, top_scores_index, draft_tokens = _organize_draft_results_topk1_chain(
        parents, tokens
    )
    assert parent_list.shape == (b, 0)
    assert parent_list.device == parents[0].device  # 空分支也取输入 device
    assert top_scores_index.device == draft_tokens.device
    assert torch.equal(top_scores_index, torch.arange(total).unsqueeze(0).expand(b, total))
    assert draft_tokens.shape == (b, total)


def test_organize_topk1_chain_multi_parent_values():
    b, steps = 3, 4
    tokens = [torch.randint(0, 1000, (b, 1)) for _ in range(steps + 1)]
    total = len(tokens)
    parents = [torch.zeros(b, 1, dtype=torch.long) for _ in range(steps + 1)]
    parent_list, top_scores_index, draft_tokens = _organize_draft_results_topk1_chain(
        parents, tokens
    )
    assert parent_list.shape == (b, steps)  # cat(parents[:-1]) = steps 列
    assert parent_list.device == parents[0].device
    assert torch.equal(parent_list, torch.zeros(b, steps, dtype=torch.long))
    assert torch.equal(top_scores_index, torch.arange(total).unsqueeze(0).expand(b, total))
    assert torch.equal(draft_tokens, torch.cat(tokens, dim=1))
    assert draft_tokens.device == tokens[0].device


@pytest.mark.skipif(not torch.cuda.is_available(), reason="device-mixing regression is GPU-only")
def test_organize_topk1_chain_gpu_inputs_stay_on_gpu():
    b, steps = 2, 4
    tokens = [torch.randn(b, 1, device="cuda") for _ in range(steps + 1)]
    parents = [torch.zeros(b, 1, dtype=torch.long, device="cuda")]
    parent_list, top_scores_index, draft_tokens = _organize_draft_results_topk1_chain(
        parents, tokens
    )
    assert parent_list.device.type == "cuda"
    assert top_scores_index.device.type == "cuda"
    assert draft_tokens.device.type == "cuda"
