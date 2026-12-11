#!/usr/bin/env python3
"""增量编译：census → 剔除 manifest 已覆盖几何 → 只编译新增。

产物 PLAN 行追加进 gems_replay_phase5.plan（旧行保留，loader 按 key emplace
first-win，重复行无害），随后由 merge_census_plan.py 合并进主 manifest。
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_gems_replay_artifacts_ops as P  # noqa: E402

if len(sys.argv) > 1:
    V2 = Path(sys.argv[1])
elif os.environ.get("SGLANG_KUNPENG_GEMS_CENSUS_DIR"):
    V2 = Path(os.environ["SGLANG_KUNPENG_GEMS_CENSUS_DIR"])
else:
    print("用法: python incremental_compile_census.py <census_evidence_dir>")
    print("      （或 export SGLANG_KUNPENG_GEMS_CENSUS_DIR=<census_evidence_dir>）")
    print("未定位到 miss 普查 evidence 目录，退出。")
    sys.exit(1)
ARTIFACTS = Path(__file__).resolve().parents[3] / \
    "sgl-kernel/csrc/cpu/cpu_kunpeng/gems_replay/artifacts"
MANIFEST = ARTIFACTS / "gems_replay.manifest"
PLAN_FILE = ARTIFACTS / "gems_replay_phase5.plan"
STATE = Path("/tmp/gems_replay_incremental_state.json")


def parse_plan_line(line):
    toks = {}
    for t in line.split()[1:]:
        if "=" in t:
            k, v = t.split("=", 1)
            toks[k] = v
    return toks


def covered_rows():
    cov = set()
    for line in MANIFEST.read_text().splitlines():
        if line.startswith(("PLAN", "DYNAMIC_PLAN")):
            toks = parse_plan_line(line)
            cov.add((toks.get("node"), toks.get("dtype"), toks.get("shape", ""),
                     toks.get("strides", ""), toks.get("out_shape", ""),
                     toks.get("out_strides", ""), toks.get("out_dtype", ""),
                     toks.get("kind", ""), toks.get("block", "")))
    return cov


def target_row_sig(t):
    """目标 → 期望 PLAN 行签名（与 build_one 写行方式对齐）。"""
    node = t["node"]
    if node == "tensor_unary" and t.get("dynamic"):
        return ("tensor_unary", "bf16", "", "", "", "", "", "", "")
    fam = t.get("family")
    if node == "copy_kunpeng":
        sdt = P.ATEN_MAP[t["src_dtype"]]
        # out_dtype 槽必须用 dst_dtype（用 t["dtype"] 即源 dtype 会使跨 dtype
        # 目标与同 dtype 旧行碰撞被误判已覆盖，lookup 永不命中）。
        ddt = P.ATEN_MAP[t.get("dst_dtype", t["dtype"])]
        dims = tuple(t.get("shape") or [])
        strides = t.get("strides") or P._contig_strides(list(dims))
        sh = ",".join(map(str, dims))
        st = ",".join(map(str, strides))
        ost = ",".join(map(str, t.get("ostrides") or P._contig_strides(list(dims))))
        if fam == "dyn":
            # 动态行按 block 维度覆盖判定（manifest 行含 block 字段）
            return ("copy_kunpeng", sdt, sh, st, sh, ost, ddt, "", "1024")
        return ("copy_kunpeng", sdt, sh, st, sh, ost, ddt, "", "")
    if node == "contiguous_kunpeng":
        dt = P.ATEN_MAP[t["dtype"]]
        sh = ",".join(map(str, t["shape"]))
        st = ",".join(map(str, t["strides"]))
        ost = ",".join(map(str, P._contig_strides(t["shape"])))
        return ("contiguous_kunpeng", dt, sh, st, sh, ost, "", "", "")
    # 其余节点（cat simple 等）保守放行（旧行 first-win 兜底重复）
    return None


def main():
    P._require_toolchain()
    targets, report = P.census_targets(V2)
    cov = covered_rows()
    todo, skipped_cov = [], 0
    for t in targets:
        sig = target_row_sig(t)
        if sig is not None and sig in cov:
            skipped_cov += 1
            continue
        todo.append(t)
    print(f"[r2] census targets={len(targets)} covered_skip={skipped_cov} "
          f"todo={len(todo)}")
    sk = {}
    for s in report["skipped"]:
        sk[s[2]] = sk.get(s[2], 0) + 1
    print(f"[r2] census skipped: {sk}")

    rows, infos = [], []
    n_ok = 0
    for i, t in enumerate(todo):
        try:
            r = P.build_one(t, ARTIFACTS)
            rows.append(r["plan"])
            infos.append({"node": t["node"], "family": t.get("family", ""),
                          "so": str(r["so"]), "verify": r["verify"]})
            n_ok += 1
            print(f"[r2] {i+1}/{len(todo)} {t['node']}/{t.get('family','')} "
                  f"{t.get('shape')}: OK")
        except Exception as exc:  # noqa: BLE001
            infos.append({"node": t["node"], "family": t.get("family", ""),
                          "shape": t.get("shape"), "error": str(exc)[:300]})
            print(f"[r2] {i+1}/{len(todo)} {t['node']}/{t.get('family','')} "
                  f"{t.get('shape')}: FAILED {str(exc)[:160]}")
        STATE.write_text(json.dumps(
            {"done": n_ok, "total": len(todo), "infos": infos}, indent=1))

    old = PLAN_FILE.read_text().rstrip("\n") if PLAN_FILE.exists() else ""
    merged = (old + "\n\n" if old else "") + "\n\n".join(rows)
    PLAN_FILE.write_text(merged + "\n")
    print(f"[r2] compiled {n_ok}/{len(todo)}; plan rows appended -> {PLAN_FILE}")
    return 0 if n_ok == len(todo) else 1


if __name__ == "__main__":
    sys.exit(main())
