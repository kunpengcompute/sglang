#!/usr/bin/env python3
"""miss 几何普查聚合：读 evidence 目录全部 rank*_latest.json 的
gems_miss_census，按节点聚合缺失几何，输出频次表 + dtype/numel 分布摘要。

用法：python analyze_miss_census.py <evidence_dir> [len_min]（len_min 起的
len_* 子目录才计入，默认全部）。
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

DTYPE = {0: "f16?", 1: "f32", 2: "f64?", 3: "i16?", 4: "i32", 5: "i64",
         6: "i8", 7: "u8", 8: "bool", 9: "bf16", 10: "fp16"}
# torch scalarType 编码：0 Byte(u8) 1 Char(i8) 2 Short 3 Int 4 Long 5 Half
# 6 Float 7 Double 8 Bool 9 BFloat16 10 ComplexHalf...
DTYPE = {0: "u8", 1: "i8", 2: "i16", 3: "i32", 4: "i64", 5: "fp16",
         6: "fp32", 7: "fp64", 8: "bool", 9: "bf16", 10: "chalf16"}


def numel(ndim, dims):
    n = 1
    for d in dims:
        n *= d
    return n


def main():
    root = Path(sys.argv[1])
    len_min = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    agg = defaultdict(lambda: defaultdict(int))
    files = sorted(root.glob("rank*_latest.json"))
    len_dirs = sorted(d for d in root.glob("len_*") if d.is_dir())
    srcs = []
    if files:
        srcs.append(root)
    for d in len_dirs:
        m = re.match(r"len_(\d+)", d.name)
        if m and int(m.group(1)) >= len_min and list(d.glob("rank*_latest.json")):
            srcs.append(d)
    if not srcs:
        print(f"无 evidence: {root}")
        return
    print(f"来源: {[s.name for s in srcs]}")

    for src in srcs:
        for f in src.glob("rank*_latest.json"):
            data = json.loads(f.read_text())
            census = data.get("gems_miss_census")
            if not census:
                continue
            for node, geoms in census.items():
                for key, cnt in geoms.items():
                    agg[node][key] += cnt

    for node, geoms in sorted(agg.items(), key=lambda kv: -sum(kv[1].values())):
        total = sum(geoms.values())
        print(f"\n===== {node}  总miss={total}  唯一几何={len(geoms)} =====")
        for key, cnt in sorted(geoms.items(), key=lambda kv: -kv[1])[:40]:
            print(f"  {cnt:>9}  {key}")
        if len(geoms) > 40:
            rest = sum(c for _, c in sorted(geoms.items(), key=lambda kv: -kv[1])[40:])
            print(f"  ... 其余 {len(geoms)-40} 种合计 {rest}")
        # dtype 分布
        dt_cnt = defaultdict(int)
        numel_cnt = defaultdict(int)
        for key, cnt in geoms.items():
            m = re.match(r"dt=([^|]+)\|", key)
            if m:
                dt_cnt[m.group(1)] += cnt
            m = re.search(r"\|x=(\d+)\[([0-9,]*)\]", key)
            if m:
                dims = [int(d) for d in m.group(2).split(",") if d] if m.group(2) else []
                n = numel(len(dims), dims)
                band = 1 if n == 0 else 1 << (n - 1).bit_length()
                numel_cnt[band] += cnt
        print("  dtype 分布:", dict(sorted(dt_cnt.items(), key=lambda kv: -kv[1])))
        print("  numel 2幂带分布(前10):", dict(sorted(numel_cnt.items(), key=lambda kv: -kv[1])[:10]))


if __name__ == "__main__":
    main()
