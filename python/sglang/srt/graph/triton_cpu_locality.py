"""Place CPU AOT code/constant pages on the same NUMA node as the serving rank.

在基础实现之上加两层防御补丁：
  1) 源文件缺失/不可解析 → 原路径返回（让下游 dlopen 报真实错误）；
  2) 拷贝/校验失败（源目录只读、磁盘满等）→ 原路径返回并告警。
本地化是纯优化，任何失败不得阻断算子注册或服务启动。

使用方式：
  - DSO 路径：`select_library(path)` 返回 NUMA 本地副本路径；
  - gems_replay manifest：`localize_manifest(path)` 重写全部 so= 字段，
    返回 per-pid 重写版路径（调用方加载后删除）。

生效条件（全部满足才本地化，否则零行为变化）：
  SGLANG_TRITON_NUMA_LOCAL=1 且进程 affinity 精确落在 1 个 NUMA 节点。
"""

import hashlib
import logging
import os
from pathlib import Path
import shutil
import time

logger = logging.getLogger(__name__)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _local_node():
    # Return the single NUMA node this process is pinned to, or None.
    if os.environ.get("SGLANG_TRITON_NUMA_LOCAL", "0") != "1":
        return None
    try:
        affinity = os.sched_getaffinity(0)
        nodes = []
        for node_dir in Path("/sys/devices/system/node").glob("node[0-9]*"):
            listed = set()
            for item in (node_dir / "cpulist").read_text().strip().split(","):
                if not item:
                    continue
                ends = item.split("-")
                start, stop = int(ends[0]), int(ends[-1])
                listed.update(range(start, stop + 1))
            if affinity.intersection(listed):
                nodes.append(int(node_dir.name[4:]))
        # The unbound import probe must not populate a node-specific inode from a
        # random CPU. Only pinned serving ranks perform the first local write.
        if len(nodes) != 1:
            return None
        return nodes[0]
    except (OSError, ValueError):
        return None


def select_library(path):
    """Return a NUMA-local copy of `path` when the rank is pinned to one node.

    Defensive contract: any failure falls back to the original path.
    """
    try:
        source = Path(path).resolve(strict=True)
    except (OSError, RuntimeError):
        return str(path)
    node = _local_node()
    if node is None:
        return str(source)
    destination = source.with_name(f"{source.stem}.numa{node}{source.suffix}")
    digest = None
    try:
        digest = _digest(source)
        valid = (destination.is_file() and destination.stat().st_ino != source.stat().st_ino
                 and _digest(destination) == digest)
        if not valid:
            # A normal read/write copy gives each node a distinct page-cache inode.
            # The rank is already memory-bound by rank_entry.py before this import.
            # Keep all copies in the existing artifact directory, without new folders.
            staging = destination.with_name(
                f"{destination.name}.stage-{os.getpid()}-{time.monotonic_ns()}")
            try:
                with source.open("rb") as src, staging.open("xb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                    dst.flush()
                    os.fsync(dst.fileno())
                if _digest(staging) != digest:
                    raise RuntimeError(f"Incomplete NUMA library copy: {staging}")
                os.replace(staging, destination)
            finally:
                staging.unlink(missing_ok=True)
    except (OSError, RuntimeError) as exc:
        logger.warning(
            "NUMA-local library copy failed, falling back to source: %s", exc)
        return str(source)
    logger.info(
        "Triton CPU NUMA-local library: node=%d sha256=%s path=%s",
        node, digest[:12], destination,
    )
    return str(destination)


def localize_manifest(manifest_path):
    """Rewrite every `so=` path of a gems_replay manifest to its NUMA-local copy.

    Returns (path, cleanup): when nothing changed, (original path, None);
    otherwise a per-pid rewritten manifest that the caller must unlink after
    `gems_plans_load` returns (the C++ side dlopens the .so files during load,
    so the DSOs stay alive and the manifest itself is disposable).
    """
    source = Path(manifest_path)
    try:
        lines = source.read_text().splitlines(keepends=True)
    except OSError:
        return str(source), None
    if _local_node() is None:
        return str(source), None
    rewritten, changed = [], False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("ARTIFACT") and " so=" in line:
            head, _, tail = line.partition(" so=")
            so_path, _, rest = tail.partition(" ")
            so_path = so_path.strip()  # keepends line: drop trailing newline
            candidate = Path(so_path)
            if not candidate.is_absolute():
                candidate = source.parent / candidate
            localized = select_library(str(candidate))
            if localized != so_path:
                line = f"{head} so={localized} {rest}" if rest else f"{head} so={localized}\n"
                changed = True
        rewritten.append(line)
    if not changed:
        return str(source), None
    out = source.with_name(f"{source.name}.numa-local-{os.getpid()}")
    try:
        out.write_text("".join(rewritten))
    except OSError as exc:
        logger.warning("NUMA-local manifest rewrite failed: %s", exc)
        return str(source), None
    return str(out), out
