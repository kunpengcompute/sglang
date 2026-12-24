"""Typed QSA K/V views over the existing shared-DDR allocator.

No new allocator or NUMA policy: one existing KV segment contains separate
contiguous K and V banks. Its role/header/owner/ready/cleanup remain unchanged.
"""

from types import SimpleNamespace

import torch
from sglang.srt.hardware_backend.cpu_kunpeng.shared_kv_pool import (
    open_shared_kv_storage,
    shared_pool_requests,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, move_kv_cache_native


class Qwen4SharedMHAPool(MHATokenToKVPool):
    def __init__(self, *args, shared_request, **kwargs):
        self._shared_request = shared_request
        self._qwen4_shared_storage = None
        # The generic MHA copy warmup launches a Triton GPU kernel. Qwen4's
        # CPU maintenance copies use the existing native Tensor copy helper.
        kwargs["enable_kv_cache_copy"] = False
        super().__init__(*args, **kwargs)

    def _create_buffers(self):
        if self.head_num != 1 or self.head_dim != 256 or self.v_head_dim != 256:
            raise ValueError("Qwen4 shared KV requires one local 256-wide logical KV head")
        # TP16/KV2 gives eight consecutive ranks per KV head. A group
        # may split this span, but must never cross a head boundary.
        if self._shared_request.group_size not in (4, 8):
            raise ValueError("Qwen4 TP16/KV2 requires four or eight ranks per shared KV group")
        geometry = SimpleNamespace(
            size=self.size,
            page_size=self.page_size,
            layer_num=self.layer_num * 2,
            kv_cache_dim=self.head_dim,
            store_dtype=self.store_dtype,
            index_head_dim=128,
            index_k_dtype=torch.bfloat16,
            skip_topk_layers=[False] * (self.layer_num * 2),
            device=self.device,
        )
        storage = open_shared_kv_storage(self._shared_request, geometry)
        self._qwen4_shared_storage = storage
        self.k_buffer = list(storage.kv_views[0::2])
        self.v_buffer = list(storage.kv_views[1::2])
        # _create_buffers replaces allocation, but must also provide the
        # ordinary MHA pointer/stride metadata consumed by transfer APIs.
        self.k_data_ptrs = torch.tensor(
            [x.data_ptr() for x in self.k_buffer], dtype=torch.uint64, device=self.device
        )
        self.v_data_ptrs = torch.tensor(
            [x.data_ptr() for x in self.v_buffer], dtype=torch.uint64, device=self.device
        )
        self.data_ptrs = torch.cat([self.k_data_ptrs, self.v_data_ptrs])
        self.data_strides = torch.tensor(
            [x.shape[1] * x.shape[2] * x.element_size() for x in self.k_buffer + self.v_buffer],
            device=self.device,
        )

    def move_kv_cache(self, tgt_loc, src_loc):
        move_kv_cache_native(self.k_buffer, self.v_buffer, tgt_loc, src_loc)


def shared_mha_factory(model_runner):
    from functools import partial

    requests = shared_pool_requests(model_runner)
    if requests is None:
        return None, None
    bind = (
        partial(bind_shared_index, model_runner, requests.indexer)
        if requests.indexer is not None
        else None
    )
    if requests.kv is None:
        return None, bind
    text = model_runner.model_config.hf_text_config
    if int(getattr(text, "original_total_num_kv_heads", 2)) != 2 or model_runner.tp_size != 16:
        raise ValueError("Shared QSA KV head identity does not match TP16/KV2")
    return partial(Qwen4SharedMHAPool, shared_request=requests.kv), bind


def bind_shared_index(model_runner, request):
    if request is None:
        return
    # Attached Target model also contains Draft. Each role owns one segment;
    # Target's binding covers only its own ten layers, Draft binds separately.
    layers = getattr(getattr(model_runner.model, "model", None), "layers", ())
    modules = [m.self_attn for m in layers if hasattr(m, "self_attn")]
    if not modules:
        raise ValueError("Shared QSA index requested without QSA attention layers")
    shape = tuple(modules[0].compressed_cache.shape)
    if any(tuple(m.compressed_cache.shape) != shape for m in modules):
        raise ValueError("Shared index requires identical per-layer capacity")
    pages, page, dim = shape
    geometry = SimpleNamespace(
        size=pages * page - page,
        page_size=page,
        layer_num=len(modules),
        kv_cache_dim=256,
        store_dtype=torch.bfloat16,
        index_head_dim=dim,
        index_k_dtype=torch.bfloat16,
        skip_topk_layers=[False] * len(modules),
        device="cpu",
    )
    storage = open_shared_kv_storage(request, geometry)
    for module, view in zip(modules, storage.index_k_views):
        module.compressed_cache = view.view(shape)
    model_runner.model._qwen4_shared_index_storage = storage
