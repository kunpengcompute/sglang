from __future__ import annotations

import atexit
import heapq
import json
import logging
import os
import threading
import time
from queue import Empty
from typing import TYPE_CHECKING, Dict, List, Optional

import torch

from sglang.srt.disaggregation.kv_events import StorageMedium
from sglang.srt.managers.cache_controller import (
    HiCacheController,
    PrefetchOperation,
    _hicache_debug,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    DecLockRefParams,
    DecLockRefResult,
    EvictParams,
    EvictResult,
    IncLockRefResult,
    InitLoadBackParams,
    InsertParams,
    InsertResult,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
    attach_hybrid_nsa_pool_to_hiradix_cache,
)
from sglang.srt.mem_cache.memory_pool import (
    MHATokenToKVPool,
    MLATokenToKVPool,
    NSATokenToKVPool,
)
from sglang.srt.mem_cache.memory_pool_host import (
    MHATokenToKVPoolHost,
    MLATokenToKVPoolHost,
)
from sglang.srt.environ import envs
from sglang.srt.mem_cache.radix_cache import (
    RadixCache,
    RadixKey,
    TreeNode,
    compute_node_hash_values,
    split_node_hash_value,
)
from sglang.srt.observability.metrics_collector import StorageMetricsCollector
from sglang.srt.utils import is_cpu_920f

if TYPE_CHECKING:
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


class HiRadixCache(RadixCache):

    def __init__(self, params: CacheInitParams, server_args: ServerArgs):
        self._enable_metrics_flag = params.enable_metrics

        self.page_size = params.page_size
        self.kv_cache = params.token_to_kv_pool_allocator.get_kvcache()

        # Two-tier mode (Kunpeng L1+L3): no L2 host pool is created at all, so
        # the tree only ever holds device-resident nodes plus "storage-only"
        # nodes (evicted from L1 but still present in L3). Off the Kunpeng path
        # the flag is forced False and every branch below is dead code.
        self.l1l3_only = is_cpu_920f() and (
            envs.SGLANG_KUNPENG_HICACHE_L1L3_ONLY.get()
        )

        if self.l1l3_only:
            self.token_to_kv_pool_host = None
        elif isinstance(self.kv_cache, MHATokenToKVPool):
            self.token_to_kv_pool_host = MHATokenToKVPoolHost(
                self.kv_cache,
                server_args.hicache_ratio,
                server_args.hicache_size,
                self.page_size,
                server_args.hicache_mem_layout,
                allocator_type=server_args.hicache_storage_backend,
            )
        elif isinstance(self.kv_cache, NSATokenToKVPool):
            # Filled by attach_hybrid_nsa_pool_to_hiradix_cache after storage extra_config is parsed.
            self.token_to_kv_pool_host = None
        elif isinstance(self.kv_cache, MLATokenToKVPool):
            self.token_to_kv_pool_host = MLATokenToKVPoolHost(
                self.kv_cache,
                server_args.hicache_ratio,
                server_args.hicache_size,
                self.page_size,
                server_args.hicache_mem_layout,
                allocator_type=server_args.hicache_storage_backend,
            )
        else:
            raise ValueError(
                "HiRadixCache only supports MHA, MLA, and NSA (DSA) models"
            )

        self.tp_group = params.tp_cache_group
        self.attn_cp_group = params.attn_cp_cache_group
        self.attn_tp_group = params.attn_tp_cache_group
        self.tp_world_size = torch.distributed.get_world_size(group=self.tp_group)
        self.pp_rank = params.pp_rank
        self.pp_size = params.pp_size
        self.enable_storage = server_args.hicache_storage_backend is not None
        self.enable_storage_metrics = self.enable_storage and params.enable_metrics
        self.extra_metric_labels = server_args.extra_metric_labels

        (
            extra_config,
            prefetch_threshold,
            prefetch_timeout_base,
            prefetch_timeout_per_ki_token,
            hicache_storage_pass_prefix_keys,
        ) = self._parse_storage_backend_extra_config(
            server_args.hicache_storage_backend_extra_config
        )
        # TODO: support more timeout check functions
        self.is_prefetch_timeout = self._prefetch_timeout_check_linear_func
        self.prefetch_stop_policy = server_args.hicache_storage_prefetch_policy

        self.load_cache_event = threading.Event()
        if isinstance(self.kv_cache, NSATokenToKVPool):
            attach_hybrid_nsa_pool_to_hiradix_cache(
                self,
                params,
                server_args,
                extra_config=extra_config,
                prefetch_threshold=prefetch_threshold,
                enable_storage_metrics=self.enable_storage_metrics,
                load_cache_event=self.load_cache_event,
                attn_cp_group=self.attn_cp_group,
                attn_tp_group=self.attn_tp_group,
                l1l3_only=self.l1l3_only,
            )
        else:
            self.cache_controller = HiCacheController(
                params.token_to_kv_pool_allocator,
                self.token_to_kv_pool_host,
                self.page_size,
                self.tp_group,
                load_cache_event=self.load_cache_event,
                attn_cp_group=self.attn_cp_group,
                attn_tp_group=self.attn_tp_group,
                write_policy=server_args.hicache_write_policy,
                io_backend=server_args.hicache_io_backend,
                storage_backend=server_args.hicache_storage_backend,
                prefetch_threshold=prefetch_threshold,
                model_name=server_args.served_model_name,
                storage_backend_extra_config=extra_config,
                pp_rank=self.pp_rank,
                pp_size=self.pp_size,
                enable_storage_metrics=self.enable_storage_metrics,
                l1l3_only=self.l1l3_only,
            )
        self._apply_storage_runtime_config(
            storage_backend=server_args.hicache_storage_backend,
            prefetch_threshold=prefetch_threshold,
            prefetch_timeout_base=prefetch_timeout_base,
            prefetch_timeout_per_ki_token=prefetch_timeout_per_ki_token,
            hicache_storage_pass_prefix_keys=hicache_storage_pass_prefix_keys,
            enable_storage=self.enable_storage,
            enable_storage_metrics=self.enable_storage_metrics,
            extra_metric_labels=self.extra_metric_labels,
        )

        # record the nodes with ongoing write through
        self.ongoing_write_through = {}
        # record the node segments with ongoing load back
        self.ongoing_load_back = {}
        # record the ongoing prefetch requests
        self.ongoing_prefetch = {}
        self.ongoing_backup = {}
        # track per-request tokens loaded from storage (L3 hits)
        # key: request_id, value: number of tokens actually loaded from storage
        self.prefetch_loaded_tokens_by_reqid: dict[str, int] = {}
        # Request ids whose L3 query already came back below the prefetch
        # threshold; re-querying them only costs a query + a device alloc.
        self.prefetch_no_hit: set[str] = set()
        # todo: dynamically adjust the threshold
        self.write_through_threshold = (
            1 if server_args.hicache_write_policy == "write_through" else 2
        )
        self.load_back_threshold = 10

        # Detach storage backend automatically on process shutdown
        atexit.register(self.shutdown)

        self.evictable_host_leaves = set()

        # Two-tier mode bookkeeping: nodes whose only remaining copy is in L3.
        # They cost no memory, so without a counter of their own the tree would
        # grow forever (keys + page hashes per node).
        self.evictable_storage_leaves = set()
        self.storage_only_tokens = 0
        self.storage_index_limit = (
            int(
                envs.SGLANG_KUNPENG_HICACHE_L3_INDEX_RATIO.get()
                * self.kv_cache.size
            )
            if self.l1l3_only
            else 0
        )

        super().__init__(params=params)

        if self.l1l3_only:
            logger.info(
                "[hicache] two-tier mode (L1+L3, no L2 pool): device_pool=%d token(s), "
                "page_size=%d, storage_index_limit=%d token(s)",
                self.kv_cache.size,
                self.page_size,
                self.storage_index_limit,
            )
            if not self.enable_storage:
                logger.warning(
                    "[hicache] two-tier mode is enabled but no L3 backend was "
                    "configured; the cache degenerates to L1 only. Set "
                    "--hicache-storage-backend (and its config) or drop "
                    "SGLANG_KUNPENG_HICACHE_L1L3_ONLY."
                )

    def _all_reduce_attn_groups(self, tensor: torch.Tensor, op):
        reduced = False
        for group in (self.attn_cp_group, self.attn_tp_group):
            if group is not None and torch.distributed.get_world_size(group=group) > 1:
                torch.distributed.all_reduce(tensor, op=op, group=group)
                reduced = True
        if not reduced and self.tp_world_size > 1:
            torch.distributed.all_reduce(tensor, op=op, group=self.tp_group)

    def _barrier_attn_groups(self):
        waited = False
        for group in (self.attn_cp_group, self.attn_tp_group):
            if group is not None and torch.distributed.get_world_size(group=group) > 1:
                torch.distributed.barrier(group=group)
                waited = True
        if not waited and self.tp_world_size > 1:
            torch.distributed.barrier(group=self.tp_group)

    def shutdown(self):
        """Best-effort auto-detach of storage backend on process shutdown.

        This keeps startup and runtime behavior consistent: if a backend was attached
        (either via CLI args or via admin API), we attempt to detach it on exit.
        """
        try:
            if self.enable_storage:
                self.detach_storage_backend()
        except Exception:
            logger.exception("Failed to detach storage backend on process shutdown.")

    def _apply_storage_runtime_config(
        self,
        *,
        storage_backend: Optional[str],
        prefetch_threshold: int,
        prefetch_timeout_base: float,
        prefetch_timeout_per_ki_token: float,
        hicache_storage_pass_prefix_keys: bool,
        enable_storage: bool,
        enable_storage_metrics: bool,
        extra_metric_labels: Optional[Dict[str, str]],
    ) -> None:
        prefetch_timeout_per_page = (
            self.page_size / 1024 * prefetch_timeout_per_ki_token
        )

        self.enable_storage = enable_storage
        self.prefetch_threshold = prefetch_threshold
        self.prefetch_timeout_base = prefetch_timeout_base
        self.prefetch_timeout_per_page = prefetch_timeout_per_page
        self.hicache_storage_pass_prefix_keys = hicache_storage_pass_prefix_keys
        self.enable_storage_metrics = enable_storage_metrics

        if self.enable_storage_metrics:
            attn_cp_rank, attn_cp_size = (
                self.cache_controller.get_attn_cp_rank_and_size()
            )
            labels = {
                "storage_backend": storage_backend,
                "tp_rank": self.cache_controller.tp_rank,
                "dp_rank": self.cache_controller.dp_rank,
                "pp_rank": self.cache_controller.pp_rank,
                "pp_size": self.cache_controller.pp_size,
                "attn_cp_rank": attn_cp_rank,
                "attn_cp_size": attn_cp_size,
            }
            if extra_metric_labels:
                labels.update(extra_metric_labels)
            existing_collector = getattr(self, "storage_metrics_collector", None)
            if existing_collector is None:
                self.storage_metrics_collector = StorageMetricsCollector(labels=labels)
            elif set(existing_collector.labels.keys()) == set(labels.keys()):
                existing_collector.labels = labels
            else:
                logger.warning(
                    "Storage metrics labels changed (%s -> %s). Keep existing labels to "
                    "avoid duplicate metric registration.",
                    sorted(existing_collector.labels.keys()),
                    sorted(labels.keys()),
                )

    def attach_storage_backend(
        self,
        storage_backend: str,
        storage_backend_extra_config_json: Optional[str] = None,
        served_model_name: Optional[str] = None,
        hicache_storage_prefetch_policy: Optional[str] = None,
        hicache_write_policy: Optional[str] = None,
    ) -> tuple[bool, str]:
        """Attach (enable) storage backend at runtime.

        This will start storage threads inside `HiCacheController` and enable
        prefetch/backup paths. Caller must ensure there are no running/queued
        requests to avoid races.
        """
        # Validate inputs first (no side effects).
        if hicache_storage_prefetch_policy is not None:
            allowed = ["best_effort", "wait_complete", "timeout"]
            if hicache_storage_prefetch_policy not in allowed:
                return (
                    False,
                    f"Invalid hicache_storage_prefetch_policy: {hicache_storage_prefetch_policy!r}. "
                    f"Expected one of {allowed}.",
                )

        if hicache_write_policy is not None:
            allowed = ["write_back", "write_through", "write_through_selective"]
            if hicache_write_policy not in allowed:
                return (
                    False,
                    f"Invalid hicache_write_policy: {hicache_write_policy!r}. "
                    f"Expected one of {allowed}.",
                )

        # If already enabled:
        # - backend unchanged: treat as success, update policies only.
        # - backend changed: treat as failure, do NOT update policies.
        if self.enable_storage:
            current_backend = self.cache_controller.storage_backend_type

            if current_backend == storage_backend:
                if hicache_storage_prefetch_policy is not None:
                    self.prefetch_stop_policy = hicache_storage_prefetch_policy
                    logger.info(
                        f"Set hicache_storage_prefetch_policy to {hicache_storage_prefetch_policy}"
                    )
                if hicache_write_policy is not None:
                    self.cache_controller.write_policy = hicache_write_policy
                    self.write_through_threshold = (
                        1 if hicache_write_policy == "write_through" else 2
                    )
                    logger.info(f"Set hicache_write_policy to {hicache_write_policy}")
                return (
                    True,
                    "HiCache storage backend already enabled with same backend; policies updated.",
                )

            return (
                False,
                f"HiCache storage backend is already enabled with backend '{current_backend}'. "
                f"Cannot attach different backend '{storage_backend}'. Detach first.",
            )

        # Not enabled: update policies before controller attach so storage threads observe new values.
        if hicache_storage_prefetch_policy is not None:
            self.prefetch_stop_policy = hicache_storage_prefetch_policy
            logger.info(
                f"Set hicache_storage_prefetch_policy to {hicache_storage_prefetch_policy}"
            )

        if hicache_write_policy is not None:
            self.cache_controller.write_policy = hicache_write_policy
            self.write_through_threshold = (
                1 if hicache_write_policy == "write_through" else 2
            )
            logger.info(f"Set hicache_write_policy to {hicache_write_policy}")

        logger.info(f"Attaching HiCache storage backend: {storage_backend}")
        try:
            (
                extra_config,
                prefetch_threshold,
                prefetch_timeout_base,
                prefetch_timeout_per_ki_token,
                hicache_storage_pass_prefix_keys,
            ) = self._parse_storage_backend_extra_config(
                storage_backend_extra_config_json
            )
        except Exception as e:
            logger.exception(f"Failed to parse storage_backend_extra_config_json: {e}")
            return (
                False,
                f"Failed to parse storage_backend_extra_config_json '{storage_backend_extra_config_json}': {e}",
            )

        try:
            self.cache_controller.attach_storage_backend(
                storage_backend=storage_backend,
                prefetch_threshold=prefetch_threshold,
                model_name=served_model_name,
                storage_backend_extra_config=extra_config,
                **self._get_hybrid_storage_attach_kwargs(),
            )
        except Exception as e:
            logger.exception(
                f"Failed to attach storage backend '{storage_backend}': {e}"
            )
            return False, f"Failed to attach storage backend '{storage_backend}': {e}"

        self._apply_storage_runtime_config(
            storage_backend=storage_backend,
            prefetch_threshold=prefetch_threshold,
            prefetch_timeout_base=prefetch_timeout_base,
            prefetch_timeout_per_ki_token=prefetch_timeout_per_ki_token,
            hicache_storage_pass_prefix_keys=hicache_storage_pass_prefix_keys,
            enable_storage=True,
            enable_storage_metrics=self._enable_metrics_flag,
            extra_metric_labels=self.extra_metric_labels,
        )
        return True, "Attached HiCache storage backend successfully."

    def detach_storage_backend(self) -> tuple[bool, str]:
        """Detach (disable) storage backend at runtime.

        Caller must ensure there are no running/queued requests to avoid races.
        """
        try:
            # Drain any pending control queues before tearing down storage threads/backend.
            # IMPORTANT: this must happen before we clear `ongoing_*`, otherwise acks/releases
            # cannot be matched to nodes and may leak host pages / locks.
            self._drain_storage_control_queues_local()
            # Idempotent detach: always ask controller to best-effort cleanup, even if
            # `self.enable_storage` is already False (may be leftover state from a
            # previous partial detach).
            self.cache_controller.detach_storage_backend()
        except Exception as e:
            logger.exception("Failed to detach storage backend.")
            # Do NOT crash the server for admin operations. Return failure with detail.
            return False, f"Failed to detach HiCache storage backend: {e}"

        # Best-effort cleanup of any leftover bookkeeping.
        self._drain_storage_control_queues_local()
        # After controller threads are fully stopped, it's safe to force-release any
        # leftover pending ops (e.g., async prefetch/backup that didn't get a revoke/ack).
        self._force_release_pending_storage_ops()

        self.enable_storage = False
        self.enable_storage_metrics = False
        return True, "Detached HiCache storage backend successfully."

    def _force_release_pending_storage_ops(self):
        """Force release any leftover pending prefetch/backup bookkeeping.

        This is a safety net for detach/shutdown paths. It assumes storage threads
        have been stopped already (via controller.detach), so no concurrent access
        to these structures should happen.
        """
        cc = self.cache_controller

        # Force release leftover prefetch ops: free pre-allocated host pages and
        # drop the host protection on the matched prefix node.
        try:
            for req_id, info in list(self.ongoing_prefetch.items()):
                try:
                    last_host_node, token_ids, host_indices, _operation = info
                except Exception:
                    # Unexpected shape; just drop it.
                    self.ongoing_prefetch.pop(req_id, None)
                    continue

                try:
                    if host_indices is not None:
                        if self.l1l3_only:
                            self.cache_controller.mem_pool_device_allocator.free(
                                host_indices
                            )
                        else:
                            cc.mem_pool_host.free(host_indices)
                except Exception:
                    logger.exception(
                        "Failed to free host indices for prefetch %s", req_id
                    )

                try:
                    last_host_node.release_host()
                except Exception:
                    logger.exception(
                        "Failed to release host protection for prefetch %s", req_id
                    )

                try:
                    cc.prefetch_tokens_occupied -= len(token_ids)
                    if cc.prefetch_tokens_occupied < 0:
                        cc.prefetch_tokens_occupied = 0
                except Exception:
                    pass

                self.ongoing_prefetch.pop(req_id, None)
        except Exception:
            logger.exception("Force release pending prefetch ops failed.")

        # Force release leftover backup ops: drop host protection on nodes.
        try:
            for ack_id, node in list(self.ongoing_backup.items()):
                try:
                    if self.l1l3_only:
                        # Two-tier: release the L1 slot pin instead.
                        self.dec_lock_ref(node)
                    else:
                        node.release_host()
                except Exception:
                    logger.exception(
                        "Failed to release host protection for backup op %s", ack_id
                    )
                self.ongoing_backup.pop(ack_id, None)
        except Exception:
            logger.exception("Force release pending backup ops failed.")

    def _drain_storage_control_queues_local(self):
        """Drain storage control queues without TP synchronization.

        This is intended for shutdown/detach paths where we want to make best-effort
        cleanup even if queue sizes temporarily differ across ranks.
        """
        self._drain_storage_control_queues_impl(
            n_revoke=None,
            n_backup=None,
            n_release=None,
            log_metrics=False,
        )

    def _drain_storage_control_queues_impl(
        self,
        n_revoke: Optional[int],
        n_backup: Optional[int],
        n_release: Optional[int],
        log_metrics: bool,
    ):
        cc = self.cache_controller

        def _drain_queue(q, limit: Optional[int]):
            drained = 0
            while limit is None or drained < limit:
                try:
                    item = q.get_nowait()
                except Empty:
                    break
                drained += 1
                yield item

        def _drain_revoke():
            for req_id in _drain_queue(cc.prefetch_revoke_queue, n_revoke):
                # L3 has too little: do not re-query this request per chunk.
                self.prefetch_no_hit.add(req_id)
                info = self.ongoing_prefetch.pop(req_id, None)
                if info is not None:
                    last_host_node, token_ids, _, _ = info
                    last_host_node.release_host()
                    cc.prefetch_tokens_occupied -= len(token_ids)
                    if cc.prefetch_tokens_occupied < 0:
                        cc.prefetch_tokens_occupied = 0

        def _drain_backup():
            for operation in _drain_queue(cc.ack_backup_queue, n_backup):
                ack_id = operation.id
                entry = self.ongoing_backup.pop(ack_id, None)
                if entry is not None:
                    if self.l1l3_only:
                        # Only now is the page actually in L3: a write can be
                        # dropped half way, so leave the flag unset and let
                        # _flush_l1l3_node retry it.
                        expected = len(operation.hash_value) * self.page_size
                        if operation.completed_tokens >= expected:
                            entry.storage_backed = True
                        # Two-tier: the L1 slots were pinned with a lock ref
                        # (there is no host_value protection to release).
                        self.dec_lock_ref(entry)
                    else:
                        entry.release_host()
                if log_metrics and self.enable_storage_metrics:
                    self.storage_metrics_collector.log_backuped_tokens(
                        operation.completed_tokens
                    )

        def _drain_release():
            host_indices_list = []
            for host_indices in _drain_queue(cc.host_mem_release_queue, n_release):
                host_indices_list.append(host_indices)
            if host_indices_list:
                host_indices = torch.cat(host_indices_list, dim=0)
                if self.l1l3_only:
                    # The released runs are L1 device slots in this mode.
                    cc.mem_pool_device_allocator.free(host_indices)
                else:
                    cc.mem_pool_host.free(host_indices)

        _drain_revoke()
        _drain_backup()
        _drain_release()

    def _parse_storage_backend_extra_config(
        self, storage_backend_extra_config: Optional[str]
    ):
        """
        Parse storage backend extra config JSON and extract specific parameters.

        Args:
            storage_backend_extra_config: JSON string containing extra configuration

        Returns:
            tuple: (extra_config_dict, prefetch_threshold, prefetch_timeout_base, prefetch_timeout_per_ki_token, hicache_storage_pass_prefix_keys)
        """
        # Parse extra config if provided. Extra config can be a JSON string or a json/toml/yaml file path prefixed with "@".
        extra_config = {}
        if storage_backend_extra_config:
            try:
                if storage_backend_extra_config.startswith("@"):
                    # Read config from a json/toml/yaml file
                    path = storage_backend_extra_config[1:]
                    ext = os.path.splitext(path)[1].lower()
                    with open(path, "rb" if ext == ".toml" else "r") as f:
                        if ext == ".json":
                            extra_config = json.load(f)
                        elif ext == ".toml":
                            import tomllib

                            extra_config = tomllib.load(f)
                        elif ext in (".yaml", ".yml"):
                            import yaml

                            extra_config = yaml.safe_load(f)
                        else:
                            raise ValueError(
                                f"Unsupported config file {path} (config format: {ext})"
                            )
                else:
                    # read config from JSON string
                    extra_config = json.loads(storage_backend_extra_config)
            except Exception as e:
                logger.error(f"Invalid backend extra config JSON: {e}")
                raise e

        prefetch_threshold = extra_config.pop("prefetch_threshold", 256)  # tokens
        prefetch_timeout_base = extra_config.pop("prefetch_timeout_base", 1)  # seconds
        prefetch_timeout_per_ki_token = extra_config.pop(
            "prefetch_timeout_per_ki_token", 0.25
        )  # seconds per 1024 tokens
        hicache_storage_pass_prefix_keys = extra_config.pop(
            "hicache_storage_pass_prefix_keys", False
        )

        if not isinstance(prefetch_threshold, int):
            raise ValueError(
                f"prefetch_threshold must be int, got {type(prefetch_threshold).__name__}"
            )
        if not isinstance(prefetch_timeout_base, (int, float)):
            raise ValueError(
                f"prefetch_timeout_base must be number, got {type(prefetch_timeout_base).__name__}"
            )
        if not isinstance(prefetch_timeout_per_ki_token, (int, float)):
            raise ValueError(
                f"prefetch_timeout_per_ki_token must be number, got {type(prefetch_timeout_per_ki_token).__name__}"
            )
        if not isinstance(hicache_storage_pass_prefix_keys, bool):
            raise ValueError(
                "hicache_storage_pass_prefix_keys must be bool, got "
                f"{type(hicache_storage_pass_prefix_keys).__name__}"
            )

        return (
            extra_config,
            prefetch_threshold,
            float(prefetch_timeout_base),
            float(prefetch_timeout_per_ki_token),
            hicache_storage_pass_prefix_keys,
        )

    def reset(self):
        TreeNode.counter = 0
        # controller.reset() clears the ack queue: drop in-flight bookkeeping
        # or those nodes stay pinned and never get retried.
        for node in self.ongoing_backup.values():
            self.dec_lock_ref(node)
        self.ongoing_backup.clear()
        self.cache_controller.reset()
        if not self.l1l3_only:
            self.token_to_kv_pool_host.clear()
        self.evictable_storage_leaves.clear()
        self.storage_only_tokens = 0
        # Clear per-request tracking dicts
        self.prefetch_loaded_tokens_by_reqid.clear()
        self.prefetch_no_hit.clear()
        self.evictable_host_leaves.clear()
        super().reset()
        if self.l1l3_only:
            # The empty prefix always "exists" in L3 (see TreeNode.storage_backed).
            self.root_node.storage_backed = True

    def get_height(self, node: TreeNode):
        height = 0
        while node != self.root_node:
            node = node.parent
            height += 1
        return height

    def _get_extra_pools(self) -> dict:
        if self.l1l3_only:
            return {}
        if not isinstance(self.cache_controller, HybridCacheController):
            return {}
        if isinstance(self.kv_cache, NSATokenToKVPool):
            pool = PoolTransfer(
                name=PoolName.INDEXER,
                hit_policy=PoolHitPolicy.ALL_PAGES,
            )
            return {"extra_pools": [pool]}
        else:
            return {}

    def _get_hybrid_storage_attach_kwargs(self) -> dict:
        """Extra kwargs for attach_storage_backend when controller is HybridCacheController."""
        if self.l1l3_only:
            return {}
        if isinstance(self.cache_controller, HybridCacheController):
            return {"host_pools": self.cache_controller.mem_pool_host.entries}
        return {}

    def clear_storage_backend(self) -> bool:
        if self.enable_storage:
            try:
                # Check if the storage backend has a clear method (for nixl backends)
                if hasattr(self.cache_controller.storage_backend, "clear"):
                    self.cache_controller.storage_backend.clear()
                    logger.info(
                        "Hierarchical cache storage backend cleared successfully!"
                    )
                    return True
                else:
                    logger.warning(
                        f"Storage backend {type(self.cache_controller.storage_backend).__name__} does not support clear operation."
                    )
                    return False
            except Exception as e:
                logger.error(f"Failed to clear hierarchical cache storage backend: {e}")
                return False
        else:
            logger.warning("Hierarchical cache storage backend is not enabled.")
            return False

    def write_backup(self, node: TreeNode, write_back=False, req_id=None) -> int:
        if self.l1l3_only:
            return self._write_backup_l1l3(node, write_back, req_id)
        # Backup invariant (for write-through mode): backed-up nodes must form a
        # contiguous prefix from root — no gaps.  Skip if parent isn't backed
        # up yet;
        if not write_back and (
            node.parent != self.root_node and not node.parent.backuped
        ):
            return 0

        host_indices = self.cache_controller.write(
            device_indices=node.value,
            node_id=node.id,
            **self._get_extra_pools(),
        )
        if host_indices is None:
            self.evict_host(len(node.value))
            host_indices = self.cache_controller.write(
                device_indices=node.value,
                node_id=node.id,
                **self._get_extra_pools(),
            )
        if host_indices is not None:
            node.host_value = host_indices.clone()
            assert len(node.host_value) > 0
            self.ongoing_write_through[node.id] = node
            if not write_back:
                # no need to lock nodes if write back
                self.inc_lock_ref(node)
            # Note: store(CPU) event is deferred to writing_check() after the
            # async DMA transfer is confirmed complete.
        else:
            return 0

        return len(host_indices)

    def _write_backup_l1l3(self, node: TreeNode, write_back: bool = False, req_id=None) -> int:
        """Queue an L1 -> L3 write for *node* (two-tier mode).

        Nothing is allocated and no data moves here: the backup thread gathers
        the node's L1 pages straight into the flat buffer and hands it to the
        backend. The node is pinned with a lock ref until the L3 ack, so its
        device slots cannot be freed and reused while the gather is in flight.
        """
        # Same prefix invariant as the pool path: only write a node once its
        # parent is in L3, since the backend resolves a prefix by chaining page
        # hashes. ``storage_backed`` is set when the parent's write is *queued*,
        # which keeps insertion order sufficient (a later hit re-tries anyway).
        if not write_back and (
            node.parent != self.root_node and not node.parent.storage_backed
        ):
            return 0
        if node.value is None or len(node.value) == 0:
            return 0
        if not self.enable_storage:
            # Without an L3 backend the two-tier mode degenerates to a plain L1
            # radix cache: nothing to write, nothing to index.
            return 0
        if any(n is node for n in self.ongoing_backup.values()):
            # Already queued (repeated chunks would queue it again).
            return 0

        prefix_keys = (
            node.get_prefix_hash_values(node.parent)
            if self.hicache_storage_pass_prefix_keys
            else None
        )
        operation_id = self.cache_controller.write_storage(
            node.value,
            node.key,
            node.hash_value,
            prefix_keys,
            **self._get_extra_pools(),
            req_id=req_id,
        )
        self.ongoing_backup[operation_id] = node
        # storage_backed is set on the ack, not here: a queued write can still
        # be dropped and must stay retryable.
        self.inc_lock_ref(node)
        return len(node.value)

    def write_backup_storage(self, node: TreeNode):
        prefix_keys = (
            node.get_prefix_hash_values(node.parent)
            if self.hicache_storage_pass_prefix_keys
            else None
        )

        operation_id = self.cache_controller.write_storage(
            node.host_value,
            node.key,
            node.hash_value,
            prefix_keys,
            **self._get_extra_pools(),
        )
        self.ongoing_backup[operation_id] = node
        node.protect_host()

    def _inc_hit_count(self, node: TreeNode, chunked=False, req_id=None):
        if self.cache_controller.write_policy == "write_back":
            return
        # Chunked inserts are skipped only in the generic path; the two-tier
        # path flushes them via _flush_l1l3_node.
        if chunked and not self.l1l3_only:
            return
        node.hit_count += 1

        # Two-tier mode has no host_value to test, so "already backed up" is the
        # L3 flag (set on the write ack).
        already_backed = node.storage_backed if self.l1l3_only else node.backuped
        if not already_backed:
            if node.hit_count >= self.write_through_threshold:
                # write to host if the node is not backuped
                self.write_backup(node, req_id=req_id)

    def _flush_l1l3_node(self, node: TreeNode, req_id=None) -> None:
        """Queue this node's L1 pages for L3 if they are not there yet.

        Fills the holes left by chunked prefills and by the prefix-continuity
        rule (an earlier skipped node would leave every later one unwritten).
        """
        if not self.l1l3_only or self.disable:
            return
        if node.evicted or node.storage_backed:
            return
        # write_backup() re-checks the value, the backend and the queue.
        self.write_backup(node, write_back=True, req_id=req_id)

    def writing_check(self, write_back=False):
        if self.l1l3_only:
            # Nothing to acknowledge: in the two-tier mode there is no L1 -> L2
            # copy and the write-through bookkeeping is the L3 ack queue, which
            # drain_storage_control_queues() handles with the usual MIN
            # agreement across ranks.
            return
        if write_back:
            # blocking till all write back complete
            while len(self.ongoing_write_through) > 0:
                for _, finish_event, ack_list in self.cache_controller.ack_write_queue:
                    finish_event.synchronize()
                    for ack_id in ack_list:
                        backuped_node = self.ongoing_write_through.pop(ack_id)
                        # DMA confirmed -- block is now on host.
                        self._record_store_event(
                            backuped_node, medium=StorageMedium.CPU
                        )
                        if self.enable_storage:
                            self.write_backup_storage(backuped_node)
                self.cache_controller.ack_write_queue.clear()
                assert len(self.ongoing_write_through) == 0
            return

        # NOTE: all ranks has the same ongoing_write_through, can skip sync if empty
        if len(self.ongoing_write_through) == 0:
            return

        finish_count = 0
        for _, finish_event, ack_list in self.cache_controller.ack_write_queue:
            if not finish_event.query():
                break
            finish_count += 1
        queue_size = torch.tensor(finish_count, dtype=torch.int, device="cpu")
        # Keep cache state transitions identical across CPxTP participants.
        self._all_reduce_attn_groups(queue_size, torch.distributed.ReduceOp.MIN)

        finish_count = int(queue_size.item())
        while finish_count > 0:
            _, finish_event, ack_list = self.cache_controller.ack_write_queue.pop(0)
            finish_event.synchronize()
            for ack_id in ack_list:
                backuped_node = self.ongoing_write_through.pop(ack_id)
                # DMA confirmed -- block is now on host.
                self._record_store_event(backuped_node, medium=StorageMedium.CPU)
                self.dec_lock_ref(backuped_node)
                if self.enable_storage:
                    self.write_backup_storage(backuped_node)
            finish_count -= 1

    def loading_check(self):
        if self.l1l3_only:
            # No L2 -> L1 load-back exists in the two-tier mode: prefetched data
            # is scattered into L1 by the storage thread before it is published.
            return
        finish_count = 0
        for _, finish_event, ack_list in self.cache_controller.ack_load_queue:
            if not finish_event.query():
                # the KV cache loading is still ongoing
                break
            finish_count += 1
            # no need to sync across TP workers as batch forwarding is synced
            for ack_id in ack_list:
                end_node = self.ongoing_load_back.pop(ack_id)
                self.dec_lock_ref(end_node)

        # ACK until all events are processed
        del self.cache_controller.ack_load_queue[:finish_count]

    def evictable_size(self):
        return self.evictable_size_

    def inc_lock_ref(self, node: TreeNode) -> IncLockRefResult:
        if self.disable:
            return IncLockRefResult(delta=0)

        delta = 0
        while node != self.root_node:
            if node.lock_ref == 0:
                self.evictable_size_ -= len(node.key)
                self.protected_size_ += len(node.key)
                delta -= len(node.key)
            node.lock_ref += 1
            self._update_leaf_status(node)
            self._update_host_leaf_status(node)
            node = node.parent
        return IncLockRefResult(delta=delta)

    def dec_lock_ref(
        self, node: TreeNode, params: Optional[DecLockRefParams] = None
    ) -> DecLockRefResult:
        if self.disable:
            return DecLockRefResult(delta=0)

        delta = 0
        while node != self.root_node:
            if node.lock_ref == 1:
                self.evictable_size_ += len(node.key)
                self.protected_size_ -= len(node.key)
                delta += len(node.key)
            node.lock_ref -= 1
            self._update_leaf_status(node)
            self._update_host_leaf_status(node)
            if node.parent is None:
                assert (
                    node is self.root_node
                ), f"This request holds the node from another tree"
            node = node.parent
        return DecLockRefResult(delta=delta)

    def _update_host_leaf_status(self, node: TreeNode):
        if self.l1l3_only:
            self._update_storage_leaf_status(node)
            return
        if not node.evicted or node.lock_ref > 0:
            if node in self.evictable_host_leaves:
                self.evictable_host_leaves.remove(node)
            return

        for child in node.children.values():
            if child.backuped:
                if node in self.evictable_host_leaves:
                    self.evictable_host_leaves.remove(node)
                return

        if node not in self.evictable_host_leaves:
            self.evictable_host_leaves.add(node)

    def _update_storage_leaf_status(self, node: TreeNode):
        """Two-tier mode: track the storage-only leaves that may be dropped.

        A node is droppable when it has no device value left (its KV is only in
        L3), is not locked, is not pinned by an in-flight prefetch, and has no
        children at all -- deleting a node that still has descendants would
        orphan them (they would stay unreachable from the root forever).
        """
        droppable = (
            node is not self.root_node
            and node.value is None
            and node.storage_backed
            and node.lock_ref == 0
            and node.host_ref_counter == 0
            and len(node.children) == 0
        )
        if droppable:
            self.evictable_storage_leaves.add(node)
        else:
            self.evictable_storage_leaves.discard(node)

    def evict(self, params: EvictParams) -> EvictResult:
        start_time = time.perf_counter()
        num_tokens = params.num_tokens
        leaves = list(self.evictable_leaves)
        eviction_heap = [
            (self.eviction_strategy.get_priority(node), node) for node in leaves
        ]
        heapq.heapify(eviction_heap)

        num_evicted = 0
        evicted_to_l3 = 0
        evicted_dropped = 0
        write_back_nodes = []
        while num_evicted < num_tokens and len(eviction_heap):
            _priority, x = heapq.heappop(eviction_heap)

            if x.lock_ref > 0:
                continue

            if self.l1l3_only:
                if x.value is None:
                    # Already dropped from L1: it is bounded by the storage-index
                    # budget (see _trim_storage_index), not by L1 eviction.
                    continue
                if x.storage_backed:
                    n = self._evict_storage_backed(x)
                    num_evicted += n
                    evicted_to_l3 += n
                else:
                    n = self._evict_regular(x)
                    num_evicted += n
                    evicted_dropped += n
            elif not x.backuped:
                if self.cache_controller.write_policy == "write_back":
                    # write to host if the node is not backuped
                    written = self.write_backup(x, write_back=True)
                    num_evicted += written
                    if written > 0:
                        write_back_nodes.append(x)
                else:
                    num_evicted += self._evict_regular(x)
            else:
                num_evicted += self._evict_backuped(x)

            for child in x.parent.children.values():
                if child in write_back_nodes:
                    continue
                if not child.evicted:
                    break
            else:
                # all children are evicted or no children
                new_priority = self.eviction_strategy.get_priority(x.parent)
                heapq.heappush(eviction_heap, (new_priority, x.parent))

        if self.cache_controller.write_policy == "write_back":
            self.writing_check(write_back=True)
            for node in write_back_nodes:
                assert node.backuped
                self._evict_backuped(node)

        if _hicache_debug() and self.l1l3_only and num_tokens > 0:
            if evicted_to_l3 or evicted_dropped:
                logger.info(
                    "[hicache] L1 evict summary: need=%d, evicted=%d "
                    "(l3_only=%d, dropped=%d), l3_index=%d, "
                    "evictable=%d, protected=%d",
                    num_tokens,
                    num_evicted,
                    evicted_to_l3,
                    evicted_dropped,
                    self.storage_only_tokens,
                    self.evictable_size(),
                    self.protected_size(),
                )

        self.update_eviction_metrics(num_evicted, start_time)
        return EvictResult(num_tokens_evicted=num_evicted)

    def _evict_backuped(self, node: TreeNode):
        # GPU -> CPU demotion: block moves from device to host.
        # Emit remove(GPU) so downstream indexers stop scoring it as device-local.
        # The matching store(CPU) was emitted when write_backup() copied to host.
        self._record_remove_event(node, medium=StorageMedium.GPU)
        num_evicted = self.cache_controller.evict_device(node.value)
        assert num_evicted > 0
        self.evictable_size_ -= num_evicted
        node.value = None
        self._update_leaf_status(node)
        self._update_host_leaf_status(node)
        # update leaf status for the parent because the node is evicted
        self._update_leaf_status(node.parent)
        return num_evicted

    def _evict_storage_backed(self, node: TreeNode) -> int:
        """Two-tier mode L1 eviction of a node that is already in L3.

        Only the device slots are released: the node stays in the tree as a
        storage-only node (key + page hashes) so a later request can prefetch it
        back from L3.
        """
        # The block stops being L1-local; it is still in L3.
        self._record_remove_event(node, medium=StorageMedium.GPU)
        num_evicted = self.cache_controller.evict_device(node.value)
        assert num_evicted > 0
        self.evictable_size_ -= num_evicted
        self.storage_only_tokens += num_evicted
        node.value = None
        self._update_leaf_status(node)
        self._update_host_leaf_status(node)
        # update leaf status for the parent because the node is evicted
        self._update_leaf_status(node.parent)
        return num_evicted

    def _evict_regular(self, node: TreeNode):
        # evict a node not initiated write to host -- emit BlockRemoved
        # HiCache keeps evicted (storage-only) children in the tree, and a
        # device node's L3 write may still be in flight (storage_backed is set
        # on ack) while its children have already been evicted to L3-only.
        # Such a node is in evictable_leaves with non-empty children whose
        # value is None. Unlinking it would orphan the storage-only subtree
        # (see _update_storage_leaf_status), so release only the device slots
        # and keep the node as the anchor of its subtree.
        assert all(c.evicted for c in node.children.values()), f"non-leaf, {node.id=}"

        self._record_remove_event(node)
        self.cache_controller.mem_pool_device_allocator.free(node.value)
        num_evicted = len(node.value)
        if node.children:
            node.value = None
            self.evictable_size_ -= num_evicted
            self._update_leaf_status(node)
            self._update_host_leaf_status(node)
            self._update_leaf_status(node.parent)
        else:
            self._delete_leaf(node)
        return num_evicted

    def evict_host(self, num_tokens: int):
        if self.l1l3_only:
            self._evict_storage_only(num_tokens)
            return
        leaves = list(self.evictable_host_leaves)
        eviction_heap = [
            (self.eviction_strategy.get_priority(node), node) for node in leaves
        ]
        heapq.heapify(eviction_heap)

        num_evicted = 0
        while num_evicted < num_tokens and len(eviction_heap):
            _priority, x = heapq.heappop(eviction_heap)
            if x == self.root_node:
                break
            # only evict the host value of evicted nodes
            if not x.evicted:
                continue

            if x.host_ref_counter > 0:
                continue

            # Block deleted entirely (GPU already evicted, now CPU freed) --
            # emit remove(CPU) so the router drops the host-tier entry.
            self._record_remove_event(x, medium=StorageMedium.CPU)
            num_evicted += self.cache_controller.evict_host(x.host_value)

            key = x.key.child_key(self.page_size)
            v = x.parent.children.pop(key, None)
            assert v == x, f"parent does not have child key, {key}"
            if x in self.evictable_host_leaves:
                self.evictable_host_leaves.remove(x)
            self._update_host_leaf_status(x.parent)

            if len(x.parent.children) == 0 and x.parent.evicted:
                new_priority = self.eviction_strategy.get_priority(x.parent)
                heapq.heappush(eviction_heap, (new_priority, x.parent))

    def _delete_storage_leaf(self, node: TreeNode):
        """Unlink a storage-only leaf from the tree.

        Unlike ``RadixCache._delete_leaf`` there is no memory to release and
        ``evictable_size_`` was already decremented when the node lost its
        device value, so only the parent link and the leaf sets change.
        """
        key = node.key.child_key(self.page_size)
        v = node.parent.children.pop(key, None)
        assert v == node, f"parent does not have child key, {key}"
        self.evictable_storage_leaves.discard(node)
        self._update_storage_leaf_status(node.parent)

    def _evict_storage_only(self, num_tokens: int) -> int:
        """Drop storage-only leaves until *num_tokens* tokens are unlinked.

        Only the in-process index entry goes away -- the L3 objects stay until
        the store evicts them -- which is what bounds the tree metadata of
        prefixes whose KV lives in L3 only.
        """
        leaves = list(self.evictable_storage_leaves)
        eviction_heap = [
            (self.eviction_strategy.get_priority(node), node) for node in leaves
        ]
        heapq.heapify(eviction_heap)

        num_evicted = 0
        while num_evicted < num_tokens and len(eviction_heap):
            _priority, x = heapq.heappop(eviction_heap)
            if x is self.root_node:
                break
            # Guard against state that changed while the node sat in the heap.
            if (
                x.value is not None
                or x.lock_ref > 0
                or x.host_ref_counter > 0
                or len(x.children) > 0
            ):
                continue

            self._record_remove_event(x, medium=StorageMedium.CPU)
            num_evicted += len(x.key)
            self.storage_only_tokens -= len(x.key)
            self._delete_storage_leaf(x)

            if len(x.parent.children) == 0 and x.parent.value is None:
                new_priority = self.eviction_strategy.get_priority(x.parent)
                heapq.heappush(eviction_heap, (new_priority, x.parent))
        return num_evicted

    def _trim_storage_index(self):
        """Bound the storage-only part of the tree (two-tier mode).

        Those nodes hold no KV memory but do hold the token key and the per-page
        hashes, so without a budget a long-running server would grow the tree
        without bound.
        """
        if not self.l1l3_only:
            return
        excess = self.storage_only_tokens - self.storage_index_limit
        if excess <= 0:
            return
        evicted = self._evict_storage_only(excess)
        if evicted > 0:
            logger.info(
                "[hicache] storage-only index trim: dropped %d token(s), "
                "now %d/%d token(s)",
                evicted,
                self.storage_only_tokens,
                self.storage_index_limit,
            )

    def load_back(
        self, node: TreeNode, mem_quota: Optional[int] = None
    ) -> Optional[torch.Tensor]:
        if self.l1l3_only:
            # Unreachable: match_prefix() reports host_hit_length == 0, so the
            # scheduler never asks for an L2 -> L1 promotion. Data comes back
            # only through a prefetch that lands straight in L1.
            raise AssertionError("load_back is not available in the two-tier mode")

        start_time = time.perf_counter()
        last_hit_node = node
        nodes_to_load = []
        while node.evicted:
            assert (
                node.backuped
            ), "No backup available on evicted nodes, should not happen"
            nodes_to_load.insert(0, node)
            node = node.parent
        else:
            ancester_node = node

        # protect the ancestor nodes from eviction
        result = self.inc_lock_ref(ancester_node)
        delta = result.delta

        # load it all or not at all
        host_indices = torch.cat([n.host_value for n in nodes_to_load])
        if len(host_indices) < self.load_back_threshold or (
            len(host_indices) > mem_quota + delta if mem_quota is not None else False
        ):
            # skip loading back if the total size is too small or exceeding the memory quota
            self.dec_lock_ref(ancester_node)
            return None

        device_indices = self.cache_controller.load(
            host_indices=host_indices,
            node_id=last_hit_node.id,
            **self._get_extra_pools(),
        )
        if device_indices is None:
            self.evict(EvictParams(num_tokens=len(host_indices)))
            device_indices = self.cache_controller.load(
                host_indices=host_indices,
                node_id=last_hit_node.id,
                **self._get_extra_pools(),
            )
        self.dec_lock_ref(ancester_node)
        if device_indices is None:
            # no sufficient GPU memory to load back KV caches
            logger.warning(
                "load_back: FAILED to load %d tokens for node %d "
                "even after eviction (evictable_size=%d)",
                len(host_indices),
                last_hit_node.id,
                self.evictable_size_,
            )
            return None

        self.ongoing_load_back[last_hit_node.id] = last_hit_node
        offset = 0
        for node in nodes_to_load:
            node.value = device_indices[offset : offset + len(node.host_value)].clone()
            offset += len(node.host_value)
            # Block promoted from host to GPU -- emit store(GPU) so downstream
            # indexers see it as device-local again.
            self._record_store_event(node, medium=StorageMedium.GPU)
        self.evictable_size_ += len(device_indices)
        self.inc_lock_ref(last_hit_node)

        if self.metrics_collector is not None:
            self.metrics_collector.observe_load_back_duration(
                time.perf_counter() - start_time
            )
            self.metrics_collector.increment_load_back_num_tokens(len(device_indices))

        return device_indices

    def init_load_back(
        self,
        params: InitLoadBackParams,
    ):
        last_node = params.last_host_node
        mem_quota = params.mem_quota
        if last_node.evicted:
            loading_values = self.load_back(last_node, mem_quota)
            if loading_values is not None:
                logger.debug(
                    f"loading back {len(loading_values)} tokens for node {last_node.id}"
                )
                return loading_values, last_node

            while last_node.evicted:
                last_node = last_node.parent

        return (
            torch.empty((0,), dtype=torch.int64, device=self.device),
            last_node,
        )

    def ready_to_load_host_cache(self) -> int:
        """
        Notify the cache controller to start the KV cache loading.
        Return the consumer index for the schedule batch manager to track.
        """
        return self.cache_controller.start_loading()

    def flush_write_through_acks(self) -> None:
        self.writing_check()

    def check_hicache_events(self):
        self.writing_check()
        self.loading_check()
        if self.enable_storage:
            if self.l1l3_only:
                # Two-tier: L1 slots for hit pages are taken here (scheduler
                # thread), after the async L3 hit query has returned.
                self._promote_pending_prefetch_allocs()
            self.drain_storage_control_queues()
            if self.l1l3_only:
                self._trim_storage_index()
        if self.enable_storage_metrics:
            self.storage_metrics_collector.log_storage_metrics(
                self.cache_controller.storage_backend.get_stats()
            )

    def drain_storage_control_queues(self):
        """
        Combine prefetch revoke, backup ack, and host mem release checks
        to minimize TP synchronization and Python overhead.
        """
        cc = self.cache_controller

        qsizes = torch.tensor(
            [
                cc.prefetch_revoke_queue.qsize(),
                cc.ack_backup_queue.qsize(),
                cc.host_mem_release_queue.qsize(),
            ],
            dtype=torch.int,
        )
        self._all_reduce_attn_groups(qsizes, torch.distributed.ReduceOp.MIN)

        n_revoke, n_backup, n_release = map(int, qsizes.tolist())
        self._drain_storage_control_queues_impl(
            n_revoke=n_revoke,
            n_backup=n_backup,
            n_release=n_release,
            log_metrics=True,
        )

    # Timeout is linearly increasing with the number of pages
    def _prefetch_timeout_check_linear_func(self, operation: PrefetchOperation):
        # hash_value is empty until the hit query returns; charge the query
        # phase by the request's own page count, not the bare base budget.
        pages = max(
            len(operation.hash_value),
            len(operation.token_ids) // self.page_size,
        )
        return (
            time.monotonic() - operation.start_time
            > self.prefetch_timeout_base + pages * self.prefetch_timeout_per_page
        )

    def can_terminate_prefetch(self, operation: PrefetchOperation):
        can_terminate = True

        if self.prefetch_stop_policy == "best_effort":
            return can_terminate

        if len(operation.hash_value) == 0:
            completed = False
        else:
            completed = (
                operation.completed_tokens == len(operation.hash_value) * self.page_size
            )

        if self.prefetch_stop_policy == "wait_complete":
            can_terminate = completed
        elif self.prefetch_stop_policy == "timeout":
            can_terminate = completed or self.is_prefetch_timeout(operation)
        else:
            # unknown prefetch stop policy, just return True
            return True

        operation_terminated = operation.is_terminated()
        states = torch.tensor(
            [1 - int(can_terminate), int(operation_terminated)],
            dtype=torch.int,
        )
        self._all_reduce_attn_groups(states, torch.distributed.ReduceOp.MAX)
        can_terminate = states[0].item() == 0
        operation_terminated = states[1].item() == 1
        # the operation should be terminated if it is already terminated on any TP worker
        # or it meets the termination condition on all TP workers
        can_terminate = can_terminate or operation_terminated
        return can_terminate

    def check_prefetch_progress(self, req_id: str) -> bool:
        if req_id not in self.ongoing_prefetch:
            # there is no ongoing prefetch for this request or it has been revoked
            return True

        # todo: more policies for prefetch progress such as timeout
        # the current policy is to prefetch with best effort and terminate when queuing is over
        last_host_node, prefetch_key, host_indices, operation = self.ongoing_prefetch[
            req_id
        ]

        if operation.host_indices is None:
            if self.l1l3_only and not operation.is_terminated():
                if getattr(operation, "need_l1_alloc", False):
                    # L3 query returned enough hits: allocate the L1 slots now
                    # (scheduler thread), then the read runs on the I/O thread.
                    if not self._alloc_l1_for_prefetch(req_id, operation):
                        return True
                else:
                    # Hit query is still running; report not-ready so the PP
                    # prefetch gate keeps waiting within its budget.
                    return False
            else:
                # Three-tier pre-allocated host slots, or a revoked operation.
                return True

        if not self.can_terminate_prefetch(operation):
            return False

        completed_tokens, hash_value = self.cache_controller.terminate_prefetch(
            operation
        )
        total_tokens = len(prefetch_key)
        elapsed = time.monotonic() - operation.start_time
        # terminate_prefetch() marks the operation terminated unconditionally, so
        # classify by how much actually landed instead.
        if completed_tokens >= total_tokens:
            stop_reason = "complete"
        elif not operation.hash_value:
            # Empty hash: the hit query never returned (a real 0-page hit is
            # revoked earlier).
            stop_reason = "query-timeout"
        elif self.prefetch_stop_policy == "timeout" and self.is_prefetch_timeout(
            operation
        ):
            stop_reason = "timeout"
        elif self.prefetch_stop_policy == "best_effort":
            stop_reason = "best_effort"
        elif completed_tokens == 0:
            stop_reason = "no-page"
        else:
            stop_reason = "partial"
        if _hicache_debug():
            emit = logger.info if stop_reason == "complete" else logger.warning
            read = ""
            if getattr(operation, "read_batches", 0):
                # Read-side phase totals, one line for the whole request.
                read = ", read=own %.3fs gather %.3fs wait %.3fs (%d batch)" % (
                    operation.read_own,
                    operation.read_gather,
                    operation.read_wait,
                    operation.read_batches,
                )
            emit(
                "[hicache] prefetch %s: req=%s, %d/%d token(s), %d/%d page(s), "
                "elapsed=%.3fs%s",
                stop_reason,
                req_id,
                completed_tokens,
                total_tokens,
                completed_tokens // self.page_size,
                total_tokens // self.page_size,
                elapsed,
                read,
            )

        min_completed_tokens = completed_tokens
        # Synchronize workers before mutating host cache tree state.
        completed_tokens_tensor = torch.tensor(min_completed_tokens, dtype=torch.int)
        self._all_reduce_attn_groups(
            completed_tokens_tensor, torch.distributed.ReduceOp.MIN
        )
        min_completed_tokens = completed_tokens_tensor.item()
        if self.l1l3_only:
            # Two-tier allocates L1 slots only after the hit query, so the
            # tuple snapshot is None; use the operation's allocated slots.
            host_indices = operation.host_indices
        if min_completed_tokens == 0:
            # No token prefix is common to every TP rank, so nothing can be
            # published and the scheduler will recompute the whole request
            # anyway. Release this rank's slots now instead of walking the
            # insert path with an empty prefix.
            self.cache_controller.append_host_mem_release(
                host_indices[:completed_tokens]
            )
            last_host_node.release_host()
            del self.ongoing_prefetch[req_id]
            self.cache_controller.prefetch_tokens_occupied -= len(prefetch_key)
            self.prefetch_loaded_tokens_by_reqid[req_id] = 0
            if _hicache_debug():
                logger.info(
                    "[hicache] prefetch discarded: req=%s, 0 token(s) reusable "
                    "across TP ranks (this rank completed %d/%d), all tokens "
                    "will be recomputed",
                    req_id,
                    completed_tokens,
                    total_tokens,
                )
            return True
        fetched_key = prefetch_key[:min_completed_tokens]
        written_indices = host_indices[:min_completed_tokens]
        if self.l1l3_only:
            # The prefetched pages already sit in L1 (the storage thread
            # scattered them there), so publishing them is just a device-value
            # insert; there is no host_value and no load_back afterwards.
            dup_ranges = self._insert_helper_device(
                last_host_node,
                fetched_key,
                written_indices,
                hash_value[: min_completed_tokens // self.page_size],
            )
            # Tokens that hit an already device-resident node keep their own
            # slots, so the copies fetched for them are released right away.
            matched_length = 0
            for start, end in dup_ranges:
                self.cache_controller.mem_pool_device_allocator.free(
                    host_indices[start:end]
                )
                matched_length += end - start
            self.cache_controller.append_host_mem_release(
                host_indices[min_completed_tokens:completed_tokens]
            )
        else:
            matched_length = self._insert_helper_host(
                last_host_node,
                fetched_key,
                written_indices,
                hash_value[: min_completed_tokens // self.page_size],
            )

            self.cache_controller.mem_pool_host.free(host_indices[:matched_length])
            self.cache_controller.append_host_mem_release(
                host_indices[min_completed_tokens:completed_tokens]
            )
        anchor_depth = self.prefix_depth(last_host_node)
        last_host_node.release_host()
        del self.ongoing_prefetch[req_id]
        self.cache_controller.prefetch_tokens_occupied -= len(prefetch_key)

        # Track tokens actually loaded from storage for this request (L3 hits)
        loaded_from_storage = min_completed_tokens - matched_length
        self.prefetch_loaded_tokens_by_reqid[req_id] = loaded_from_storage
        if _hicache_debug():
            logger.info(
                "[hicache] prefetch published: req=%s, anchor_depth=%d, "
                "%d/%d token(s) into L1 (%d already resident), "
                "%d token(s) will be recomputed",
                req_id,
                anchor_depth,
                loaded_from_storage,
                total_tokens,
                matched_length,
                total_tokens - min_completed_tokens,
            )

        if self.enable_storage_metrics:
            self.storage_metrics_collector.log_prefetched_tokens(loaded_from_storage)

        return True

    def terminate_prefetch(self, req_id: str):
        if req_id not in self.ongoing_prefetch:
            return

        _, _, _, operation = self.ongoing_prefetch[req_id]
        # Mark regardless of host_indices: two-tier deferred allocation keeps
        # host_indices None until the hit query returns, and the abort must
        # still stop a later alloc/read for this request.
        operation.mark_terminate()

    def pop_prefetch_loaded_tokens(self, req_id: str) -> int:
        """
        Pop and return the number of tokens loaded from storage for a request.
        Returns 0 if no prefetch was done or was revoked.
        This should be called after check_prefetch_progress() returns True.
        """
        return self.prefetch_loaded_tokens_by_reqid.pop(req_id, 0)

    def is_storage_indexed(self, node: TreeNode) -> bool:
        """True when *node*'s pages can be resolved from L3 (two-tier mode).

        Used by the scheduler as the prefetch trigger in place of ``backuped``:
        with no L2 pool there is no host copy to rely on, only the L3 write that
        was queued for the node.
        """
        return node.storage_backed

    def prefix_depth(self, node: TreeNode) -> int:
        """Token depth of *node* in the radix tree (root = 0).

        ``len(prefix_indices)`` cannot stand in for it: it skips L3-only nodes,
        so the prefetch offset would drift.
        """
        depth = 0
        while node is not None and node is not self.root_node:
            depth += len(node.key)
            node = node.parent
        return depth

    def match_prefix(self, params: MatchPrefixParams):
        empty_value = torch.empty((0,), dtype=torch.int64, device=self.device)

        def empty_match_result():
            return MatchResult(
                device_indices=empty_value,
                last_device_node=self.root_node,
                last_host_node=self.root_node,
                host_hit_length=0,
            )

        if self.disable:
            return empty_match_result()

        key = params.key
        key, _ = key.maybe_to_bigram_view(self.is_eagle)
        key = key.page_aligned(self.page_size)
        if len(key) == 0:
            return empty_match_result()

        value, last_node = self._match_prefix_helper(self.root_node, key)
        if value:
            value = torch.cat(value)
        else:
            value = empty_value

        host_hit_length = 0
        last_host_node = last_node
        if self.l1l3_only:
            # Two-tier: nothing to count as "host hit" (that tier is gone) and
            # the prefetch anchor is the deepest node whose pages are in L3.
            while last_node.evicted:
                last_node = last_node.parent
            while not last_host_node.storage_backed:
                last_host_node = last_host_node.parent
            return MatchResult(
                device_indices=value,
                last_device_node=last_node,
                last_host_node=last_host_node,
                host_hit_length=0,
            )

        while last_node.evicted:
            host_hit_length += len(last_node.host_value)
            last_node = last_node.parent
        while not last_host_node.backuped:
            last_host_node = last_host_node.parent

        return MatchResult(
            device_indices=value,
            last_device_node=last_node,
            last_host_node=last_host_node,
            host_hit_length=host_hit_length,
        )

    def prefetch_from_storage(
        self,
        req_id: str,
        last_host_node: TreeNode,
        new_input_tokens: List[int],
        last_hash: Optional[str] = None,
        prefix_keys: Optional[List[str]] = None,
    ):
        prefetch_key = RadixKey(
            new_input_tokens,
            extra_key=last_host_node.key.extra_key,
            is_bigram=self.is_eagle,
        )
        # align the number of fetching tokens to the page size
        prefetch_key = prefetch_key.page_aligned(self.page_size)
        prefetch_length = len(prefetch_key)
        if not self.enable_storage or prefetch_length < self.prefetch_threshold:
            return
        if self.cache_controller.prefetch_rate_limited():
            if _hicache_debug():
                logger.info(
                    "[hicache] prefetch skipped (rate limited): req=%s, need=%d, "
                    "in-flight=%d/%d token(s)",
                    req_id,
                    prefetch_length,
                    self.cache_controller.prefetch_tokens_occupied,
                    self.cache_controller.prefetch_capacity_limit,
                )
            return

        last_host_node.protect_host()
        if self.l1l3_only:
            # No L2 staging pool: prefetch lands in the L1 device pool, which is
            # shared with prefill. Allocating the whole prefix up front would
            # park up to 131k tokens there for the duration of the (slow) L3 hit
            # query and then evict/release it again on a 0-hit miss. Queue the
            # operation only; the slots are allocated after the query proves
            # enough hits (_alloc_l1_for_prefetch, scheduler thread).
            operation = self.cache_controller.prefetch(
                req_id,
                None,
                prefetch_key,
                last_hash,
                prefix_keys,
                **self._get_extra_pools(),
            )
            self.ongoing_prefetch[req_id] = (
                last_host_node,
                prefetch_key,
                None,
                operation,
            )
            self.cache_controller.prefetch_tokens_occupied += len(prefetch_key)
            if _hicache_debug():
                logger.info(
                    "[hicache] prefetch queued (L1 alloc deferred): req=%s, "
                    "need=%d, occupied=%d/%d",
                    req_id,
                    prefetch_length,
                    self.cache_controller.prefetch_tokens_occupied,
                    self.cache_controller.prefetch_capacity_limit,
                )
            return

        host_indices = self.cache_controller.mem_pool_host.alloc(prefetch_length)
        if host_indices is None:
            self.evict_host(prefetch_length)
            host_indices = self.cache_controller.mem_pool_host.alloc(prefetch_length)
        if host_indices is None:
            avaliable_size = self.cache_controller.mem_pool_host.available_size()
            prefetch_length = avaliable_size - (avaliable_size % self.page_size)
            if prefetch_length >= self.prefetch_threshold:
                new_input_tokens = new_input_tokens[:prefetch_length]
                host_indices = self.cache_controller.mem_pool_host.alloc(
                    prefetch_length
                )
            else:
                last_host_node.release_host()
                # no sufficient host memory for prefetch
                return
        operation = self.cache_controller.prefetch(
            req_id,
            host_indices,
            prefetch_key,
            last_hash,
            prefix_keys,
            **self._get_extra_pools(),
        )
        self.ongoing_prefetch[req_id] = (
            last_host_node,
            prefetch_key,
            host_indices,
            operation,
        )
        self.cache_controller.prefetch_tokens_occupied += len(prefetch_key)

    def _alloc_l1_for_prefetch(
        self, req_id: str, operation: PrefetchOperation
    ) -> bool:
        """Allocate a hit prefix in the shared L1 device pool (two-tier only).

        Called only after the L3 hit query proved ``hit >= prefetch_threshold``.
        Allocation/eviction touch the KV pool shared with prefill, so this runs
        on the scheduler thread — never on the storage threads.
        """
        n = len(operation.hash_value) * self.page_size
        if n <= 0:
            operation.need_l1_alloc = False
            operation.mark_terminate()
            self.cache_controller.prefetch_revoke_queue.put(req_id)
            return False

        host_indices = self.cache_controller.mem_pool_device_allocator.alloc(n)
        if host_indices is None:
            self.evict(EvictParams(num_tokens=n))
            host_indices = self.cache_controller.mem_pool_device_allocator.alloc(n)
        if host_indices is None:
            # Still short even after eviction: drop the prefetch and recompute.
            operation.need_l1_alloc = False
            operation.mark_terminate()
            self.cache_controller.prefetch_revoke_queue.put(req_id)
            return False

        operation.host_indices = host_indices
        operation.need_l1_alloc = False
        # The transfer starts now, not when the operation was queued: reset the
        # timeout budget so a slow (NFS) hit query does not expire the read.
        operation.mark_transfer_start()
        self.cache_controller.prefetch_buffer.put(operation)
        if _hicache_debug():
            logger.info(
                "[hicache] prefetch L1 alloc (deferred): req=%s, need=%d, got=%d, "
                "occupied=%d/%d",
                req_id,
                n,
                len(host_indices),
                self.cache_controller.prefetch_tokens_occupied,
                self.cache_controller.prefetch_capacity_limit,
            )
        return True

    def _promote_pending_prefetch_allocs(self):
        """Start reads for hit prefetches whose L1 slots are not allocated yet.

        Runs once per scheduler iteration so a hit request that is not the
        current queue head still gets its slots and begins reading.
        """
        for req_id, (_, _, host_indices, operation) in list(
            self.ongoing_prefetch.items()
        ):
            if (
                host_indices is None
                and operation.host_indices is None
                and getattr(operation, "need_l1_alloc", False)
                and not operation.is_terminated()
            ):
                self._alloc_l1_for_prefetch(req_id, operation)

    def _insert_helper_device(
        self, node: TreeNode, key: RadixKey, value, hash_value
    ):
        """Publish prefetched L3 pages as L1-resident nodes (two-tier mode).

        Modeled on :meth:`insert`, but the payload arrives from L3 instead of
        from a finished request:

        * an existing storage-only node covered by the run is *promoted* (it
          takes ownership of those L1 slots) instead of being duplicated;
        * a node that is already device-resident keeps its own slots, so the
          run's duplicates are returned in ``dup_ranges`` for the caller to free;
        * the tail that is new to the tree becomes new nodes.

        Returns ``dup_ranges``: ``(start, end)`` token offsets into *value* whose
        slots were not taken over and must be released by the caller.
        """
        node.last_access_time = time.monotonic()
        dup_ranges = []
        if len(key) == 0:
            return dup_ranges

        child_key = key.child_key(self.page_size)
        offset = 0
        while len(key) > 0 and child_key in node.children.keys():
            node = node.children[child_key]
            node.last_access_time = time.monotonic()
            prefix_len = node.key.match(key, page_size=self.page_size)

            if prefix_len < len(node.key):
                new_node = self._split_node(node.key, node, prefix_len)
                new_node.priority = node.priority
                if new_node.value is None:
                    self._promote_storage_node(
                        new_node, value[:prefix_len]
                    )
                else:
                    dup_ranges.append((offset, offset + prefix_len))
                node = new_node
            else:
                if node.value is None:
                    self._promote_storage_node(node, value[:prefix_len])
                else:
                    dup_ranges.append((offset, offset + prefix_len))

            key = key[prefix_len:]
            value = value[prefix_len:]
            hash_value = hash_value[prefix_len // self.page_size :]
            offset += prefix_len

            if len(key):
                child_key = key.child_key(self.page_size)

        if len(key):
            new_node = TreeNode(priority=node.priority)
            new_node.parent = node
            new_node.key = key
            new_node.value = value.clone()
            new_node.storage_backed = True
            new_node.hash_value = hash_value
            node.children[child_key] = new_node
            self.evictable_size_ += len(value)
            self._update_leaf_status(node)
            self._update_leaf_status(new_node)
            self._update_host_leaf_status(new_node)
            self._update_host_leaf_status(node)
            # Device-resident again: emit store(L1) for the router index.
            self._record_store_event(new_node)

        return dup_ranges

    def _promote_storage_node(self, node: TreeNode, value: torch.Tensor):
        """Give a storage-only node a device value again (prefetch landed)."""
        prefix_len = len(value)
        node.value = value.clone()
        self.evictable_size_ += prefix_len
        self.storage_only_tokens -= prefix_len
        self._update_leaf_status(node)
        self._update_host_leaf_status(node)
        self._update_leaf_status(node.parent)
        self._record_store_event(node)

    def _insert_helper_host(
        self, node: TreeNode, key: RadixKey, host_value, hash_value
    ):
        node.last_access_time = time.monotonic()
        if len(key) == 0:
            return 0

        child_key = key.child_key(self.page_size)

        matched_length = 0
        while len(key) > 0 and child_key in node.children.keys():
            node = node.children[child_key]
            node.last_access_time = time.monotonic()
            prefix_len = node.key.match(key, page_size=self.page_size)
            key = key[prefix_len:]
            host_value = host_value[prefix_len:]
            hash_value = hash_value[prefix_len // self.page_size :]
            matched_length += prefix_len

            if prefix_len < len(node.key):
                new_node = self._split_node(node.key, node, prefix_len)
                node = new_node

            if len(key):
                child_key = key.child_key(self.page_size)

        if len(key):
            new_node = TreeNode(priority=node.priority)
            new_node.parent = node
            new_node.key = key
            new_node.value = None
            new_node.host_value = host_value.clone()
            new_node.hash_value = hash_value
            node.children[child_key] = new_node
            self._update_host_leaf_status(new_node)
            self._update_leaf_status(node)
            self._update_host_leaf_status(node)
            # Publish the newly materialized host suffix immediately so downstream
            # cache indexers can resolve descendants that extend this L2-only prefix.
            self._record_store_event(new_node, medium=StorageMedium.CPU)

        return matched_length

    def _match_prefix_helper(self, node: TreeNode, key: RadixKey):
        node.last_access_time = time.monotonic()
        child_key = key.child_key(self.page_size)
        value = []

        while len(key) > 0 and child_key in node.children.keys():
            child = node.children[child_key]
            child.last_access_time = time.monotonic()
            prefix_len = child.key.match(key, page_size=self.page_size)
            if prefix_len < len(child.key):
                new_node = self._split_node(child.key, child, prefix_len)
                if not new_node.evicted:
                    value.append(new_node.value)
                node = new_node
                break
            else:
                if not child.evicted:
                    value.append(child.value)
                node = child
                key = key[prefix_len:]

                if len(key):
                    child_key = key.child_key(self.page_size)

        return value, node

    def _split_node(self, key: RadixKey, child: TreeNode, split_len: int):
        # child node split into new_node -> child
        new_node = TreeNode(priority=child.priority)
        new_node.children = {key[split_len:].child_key(self.page_size): child}
        new_node.parent = child.parent
        new_node.lock_ref = child.lock_ref
        new_node.key = child.key[:split_len]
        new_node.hit_count = child.hit_count

        # split value and host value if exists
        if child.evicted:
            new_node.value = None
        else:
            new_node.value = child.value[:split_len].clone()
            child.value = child.value[split_len:].clone()
        if child.backuped:
            new_node.host_value = child.host_value[:split_len].clone()
            child.host_value = child.host_value[split_len:].clone()
        # Both halves stay in L3 if the parent page range was written.
        new_node.storage_backed = child.storage_backed

        new_node.hash_value, child.hash_value = split_node_hash_value(
            child.hash_value, split_len, self.page_size
        )
        child.parent = new_node
        child.key = child.key[split_len:]
        new_node.parent.children[key.child_key(self.page_size)] = new_node

        return new_node

    def insert(self, params: InsertParams) -> InsertResult:
        key = params.key
        value = params.value
        chunked = params.chunked
        priority = params.priority
        req_id = params.req_id

        if priority is None:
            priority = 0

        key, value = key.maybe_to_bigram_view(self.is_eagle, value)
        key = key.page_aligned(self.page_size)
        if value is not None:
            value = value[: len(key)]

        if len(key) == 0:
            return InsertResult(prefix_len=0)

        node = self.root_node
        child_key = key.child_key(self.page_size)
        total_prefix_length = 0

        while len(key) > 0 and child_key in node.children.keys():
            node = node.children[child_key]
            node.last_access_time = time.monotonic()
            node.priority = max(node.priority, priority)
            prefix_len = node.key.match(key, page_size=self.page_size)

            if prefix_len == len(node.key):
                if node.evicted:
                    # change the reference if the node is evicted
                    # this often happens in the case of KV cache recomputation
                    node.value = value[:prefix_len].clone()
                    self.evictable_size_ += len(node.value)
                    if self.l1l3_only:
                        # Recompute brought the KV back into L1 (it stays in L3).
                        self.storage_only_tokens -= prefix_len
                    self._update_leaf_status(node)
                    self._update_host_leaf_status(node)
                    # update parent status as a new leaf is added into device
                    self._update_leaf_status(node.parent)
                else:
                    self._inc_hit_count(node, chunked, req_id)
                    total_prefix_length += prefix_len
                self._flush_l1l3_node(node, req_id)
            else:
                # partial match, split the node
                new_node = self._split_node(node.key, node, prefix_len)
                # shared-prefix node should also reflect max priority
                new_node.priority = max(new_node.priority, priority)
                if new_node.evicted:
                    new_node.value = value[:prefix_len].clone()
                    self.evictable_size_ += len(new_node.value)
                    if self.l1l3_only:
                        self.storage_only_tokens -= prefix_len
                    self._update_leaf_status(new_node)
                    self._update_host_leaf_status(new_node)
                    # update parent status as a new leaf is added into device
                    self._update_leaf_status(new_node.parent)
                else:
                    self._inc_hit_count(new_node, chunked, req_id)
                    total_prefix_length += prefix_len
                self._flush_l1l3_node(new_node, req_id)
                node = new_node

            key = key[prefix_len:]
            value = value[prefix_len:]

            if len(key):
                child_key = key.child_key(self.page_size)

        if len(key):
            new_node = TreeNode(priority=priority)
            new_node.parent = node
            new_node.key = key
            new_node.value = value.clone()
            node.children[child_key] = new_node
            self.evictable_size_ += len(value)
            self._update_leaf_status(node)
            self._update_leaf_status(new_node)

            # Compute hash_value if storage or kv events are enabled
            if self.enable_storage or self.enable_kv_cache_events:
                new_node.hash_value = compute_node_hash_values(new_node, self.page_size)

            # Emit BlockStored so the router indexes this block.
            self._record_store_event(new_node)

            if self.cache_controller.write_policy != "write_back":
                self._inc_hit_count(new_node, chunked, req_id)
            self._flush_l1l3_node(new_node, req_id)
        return InsertResult(prefix_len=total_prefix_length)

    def cache_finished_req(self, req, is_insert: bool = True):
        super().cache_finished_req(req, is_insert=is_insert)
        self.prefetch_no_hit.discard(req.rid)
        # All inserts of this request are done: emit its L1->L3 write summary
        # once the queued writes drain (see _flush_write_summary).
        seal = getattr(self.cache_controller, "seal_write_summary", None)
        if seal is not None:
            seal(req.rid)

    def release_aborted_request(self, rid: str):
        # Clean up storage hit tracking for aborted request
        self.prefetch_no_hit.discard(rid)
        seal = getattr(self.cache_controller, "seal_write_summary", None)
        if seal is not None:
            seal(rid)
        self.prefetch_loaded_tokens_by_reqid.pop(rid, None)

        if rid not in self.ongoing_prefetch:
            return

        last_host_node, prefetch_key, host_indices, operation = self.ongoing_prefetch[
            rid
        ]
        if operation.host_indices is None:
            # Two-tier deferred allocation: nothing was read for this request
            # (query pending or miss). Drop the entry, keeping the same TP
            # barrier as the normal path so ranks stay in lockstep.
            self.cache_controller.terminate_prefetch(operation)
            self._barrier_attn_groups()
            last_host_node.release_host()
            del self.ongoing_prefetch[rid]
            self.cache_controller.prefetch_tokens_occupied -= len(prefetch_key)
            return

        completed_tokens, _ = self.cache_controller.terminate_prefetch(operation)
        self._barrier_attn_groups()
        last_host_node.release_host()
        del self.ongoing_prefetch[rid]
        self.cache_controller.append_host_mem_release(host_indices[:completed_tokens])
        self.cache_controller.prefetch_tokens_occupied -= len(prefetch_key)
