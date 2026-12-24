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
# ==============================================================================

from __future__ import annotations

import torch
import logging

from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator
from sglang.srt.utils import get_bool_env_var, get_num_new_pages, is_cpu_920f

logger = logging.getLogger(__name__)

_kv_pool_debug = get_bool_env_var("SGLANG_DEBUG_KV_POOL")


_local_page_count = get_bool_env_var("SGLANG_KUNPENG_QWEN4") and get_bool_env_var("SGLANG_KUNPENG_QWEN4_CPU_META")


def _count_extend_pages(prefix_lens, seq_lens, page_size):
    # For short metadata arrays avoid temporary tensors and dispatcher calls.
    # Exclude broadcasting, noninteger metadata and arithmetic near dtype overflow.
    if (
        _local_page_count and 0 < page_size < (1 << 30)
        and seq_lens.device.type == prefix_lens.device.type == "cpu"
        and seq_lens.ndim == 1 and seq_lens.numel() <= 128
        and seq_lens.shape == prefix_lens.shape
        and seq_lens.dtype == prefix_lens.dtype
        and seq_lens.dtype in (torch.int32, torch.int64)
        and seq_lens.layout == prefix_lens.layout == torch.strided
    ):
        starts, ends = prefix_lens.tolist(), seq_lens.tolist()
        if all(0 <= a <= b < (1 << 30) for a, b in zip(starts, ends)):
            return sum((b + page_size - 1) // page_size - (a + page_size - 1) // page_size
                       for a, b in zip(starts, ends))
    return (
        (seq_lens + page_size - 1) // page_size
        - (prefix_lens + page_size - 1) // page_size
    ).sum().item()


def alloc_extend_kernel_kunpeng(
    prefix_lens,
    seq_lens,
    last_loc,
    free_pages,
    out_indices,
    page_size,
    device,
):
    if is_cpu_920f():
        # C++ kernel: single batch-parallel pass over the three segments,
        # avoiding the per-element `.item()` synchronizations of the Python
        # loop below when torch runs single-threaded.
        torch.ops.sgl_kernel.alloc_extend_kernel_kunpeng(
            prefix_lens,
            seq_lens,
            last_loc,
            free_pages,
            out_indices,
            page_size,
        )
        return
    extend_lens = seq_lens - prefix_lens
    end_pos = torch.cumsum(extend_lens, 0)
    start_pos = end_pos - extend_lens
    num_new_pages = (seq_lens + page_size - 1) // page_size - (
        prefix_lens + page_size - 1
    ) // page_size
    num_full_new_pages = (seq_lens) // page_size - (
        prefix_lens + page_size - 1
    ) // page_size
    need_page = num_new_pages - num_full_new_pages
    end_new_pages = torch.cumsum(num_new_pages, 0)
    start_new_pages = end_new_pages - num_new_pages
    pos_in_page = torch.arange(page_size, device=device, dtype=torch.int64)
    for i in range(len(prefix_lens)):
        num1 = (
            min(
                seq_lens[i],
                (prefix_lens[i] + page_size - 1) // page_size * page_size,
            )
            - prefix_lens[i]
        )
        if num1:
            out_indices[start_pos[i] : start_pos[i] + num1] = (
                last_loc[i] + 1 + pos_in_page[:num1].view(-1)
            )

        num2 = (
            max(
                0,
                seq_lens[i] // page_size
                - (prefix_lens[i] + page_size - 1) // page_size,
            )
            * page_size
        )
        if num2:
            pages = (
                free_pages[start_new_pages[i] : end_new_pages[i] - need_page[i]]
                * page_size
            )
            out_indices[start_pos[i] + num1 : start_pos[i] + num1 + num2] = (
                pages.view(-1, 1) + pos_in_page.view(1, -1)
            ).view(-1)

        num3 = max(
            0,
            seq_lens[i]
            - max(
                seq_lens[i] // page_size, (prefix_lens[i] + page_size - 1) // page_size
            )
            * page_size,
        )
        if num3:
            out_indices[end_pos[i] - num3 : end_pos[i]] = (
                free_pages[end_new_pages[i] - 1] * page_size + pos_in_page[:num3]
            ).view(-1)


class KunpengPagedTokenToKVPoolAllocator(PagedTokenToKVPoolAllocator):
    """
    An allocator managing the indices to kv cache data for KunpengCPU.

    This class has the same interface as `TokenToKVPoolAllocator` but the output
    of one request is always page-aligned.

    """

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
    ):
        if self.debug_mode:
            if not ((last_loc + 1) % self.page_size == prefix_lens % self.page_size):
                raise RuntimeError(
                    f"Page alignment failed: last_loc={last_loc}, "
                    f"prefix_lens={prefix_lens}, page_size={self.page_size}"
                )
        num_new_pages = _count_extend_pages(prefix_lens, seq_lens, self.page_size)
        if self.need_sort and num_new_pages > len(self.free_pages):
            self.merge_and_sort_free()

        if num_new_pages > len(self.free_pages):
            return None

        out_indices = torch.empty(
            (extend_num_tokens,), dtype=torch.int64, device=self.device
        )

        alloc_extend_kernel_kunpeng(
            prefix_lens,
            seq_lens,
            last_loc,
            self.free_pages,
            out_indices,
            self.page_size,
            self.device,
        )

        if self.debug_mode:
            if len(torch.unique(out_indices)) != len(out_indices):
                raise RuntimeError(
                    f"Duplicate indices detected! "
                    f"Unique count: {len(torch.unique(out_indices))}, "
                    f"Total count: {len(out_indices)}"
                )

        if _kv_pool_debug:
            logger.info(
                f"[KV_POOL] alloc_extend need_pages={num_new_pages} "
                f"extend_tokens={extend_num_tokens} "
                f"free_before={len(self.free_pages)} "
                f"free_after={len(self.free_pages) - num_new_pages}"
            )

        self.free_pages = self.free_pages[num_new_pages:]
        return out_indices

    def alloc_decode(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
    ):
        if self.debug_mode:
            if not torch.all(
                (last_loc + 2) % self.page_size == seq_lens % self.page_size
            ):
                raise RuntimeError(
                    f"Page alignment check failed: "
                    f"(last_loc+2)%page_size={(last_loc + 2) % self.page_size}, "
                    f"seq_lens%page_size={seq_lens % self.page_size}, "
                    f"last_loc={last_loc}, seq_lens={seq_lens}, page_size={self.page_size}"
                )

        need_new_pages = (seq_lens % self.page_size == 1).int()
        num_new_pages = need_new_pages.sum().item()

        if num_new_pages > len(self.free_pages):
            self.merge_and_sort_free()

        if num_new_pages > len(self.free_pages):
            return None

        out_indices = last_loc + 1
        if num_new_pages:
            # Only rows crossing a page boundary read free_pages. Other rows
            # may follow the last new-page row, so their prefix-sum index would
            # be one past the end when the final free page is consumed.
            out_indices[need_new_pages.bool()] = (
                self.free_pages[:num_new_pages] * self.page_size
            ).to(out_indices.dtype)

        if self.debug_mode:
            if len(torch.unique(out_indices)) != len(out_indices):
                raise RuntimeError(
                    f"Duplicate indices detected in out_indices: "
                    f"unique_count={len(torch.unique(out_indices))}, "
                    f"total_count={len(out_indices)}"
                )

        if _kv_pool_debug:
            logger.info(
                f"[KV_POOL] alloc_decode need_pages={num_new_pages} "
                f"seq_lens={seq_lens.tolist()} "
                f"free_before={len(self.free_pages)} "
                f"free_after={len(self.free_pages) - num_new_pages}"
            )

        self.free_pages = self.free_pages[num_new_pages:]
        return out_indices.int()
