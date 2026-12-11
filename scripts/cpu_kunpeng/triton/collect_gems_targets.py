# SPDX-License-Identifier: Apache-2.0
"""Collect the real tensor_unary (SiLU) plan set from service evidence.

Reads the per-rank evidence files written by the /get_internal_state handler
(SGLANG_KUNPENG_STAGE_EVIDENCE_DIR=... rank{N}_latest.json), extracts the
gems_tensor_unary_targets captured for every cached graph, deduplicates by
(shape, strides, dtype) and writes a targets JSON consumable by
prepare_gems_replay.py bootstrap --targets-json.

用法：
    python collect_gems_targets.py /path/to/evidence_dir -o /tmp/gems_targets.json
    #    （可叠加多个 evidence 目录：多次服务运行合并收集）
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("evidence_dirs", nargs="+", type=Path)
    ap.add_argument("-o", "--output", type=Path,
                    default=Path("/tmp/gems_targets.json"))
    args = ap.parse_args()

    counter: Counter = Counter()
    files = 0
    for d in args.evidence_dirs:
        for f in sorted(d.glob("rank*_latest.json")):
            data = json.loads(f.read_text())
            files += 1
            memory = (data or {}).get("memory") or {}
            for plan in memory.get("graph_plans", []) or []:
                for t in (plan.get("gems_replay_targets") or
                          plan.get("gems_tensor_unary_targets") or []):
                    key = json.dumps(t, sort_keys=True)
                    counter[key] += 1
    if not counter:
        print(f"ERROR: no gems_tensor_unary_targets found in {files} evidence "
              f"file(s); check SGLANG_KUNPENG_STAGE_EVIDENCE_DIR was set and "
              f"the workload actually captured graphs")
        return 1

    targets = [json.loads(k) for k, _ in counter.most_common()]
    args.output.write_text(json.dumps(targets, indent=2) + "\n")
    print(f"[collect] {files} evidence file(s), "
          f"{sum(counter.values())} node occurrences -> "
          f"{len(targets)} distinct targets")
    for k, c in counter.most_common():
        t = json.loads(k)
        print(f"  x{c:<4} shape={t['shape']} strides={t['strides']} "
              f"dtype={t['dtype']} scalars={t['scalars']}")
    print(f"[collect] written {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
