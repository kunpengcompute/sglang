#!/usr/bin/env python3
"""普查 PLAN 段合并：把 gems_replay_phase5.plan 追加进主 manifest。

幂等：按标记段替换（# === phase5 census-driven rows (SGLANG_GEMS_MISS_CENSUS) ===
... # === end phase5 ===），重复执行只更新段内容。
"""
import sys
from pathlib import Path

ARTIFACTS = Path(__file__).resolve().parents[3] / \
    "sgl-kernel/csrc/cpu/cpu_kunpeng/gems_replay/artifacts"

MARK_BEGIN = "# === phase5 census-driven rows (SGLANG_GEMS_MISS_CENSUS) ==="
MARK_END = "# === end phase5 ==="


def main() -> int:
    plan_file = ARTIFACTS / "gems_replay_phase5.plan"
    main_file = ARTIFACTS / "gems_replay.manifest"
    if not plan_file.exists():
        print(f"missing {plan_file}")
        return 1
    rows = plan_file.read_text().rstrip("\n")
    lines = main_file.read_text().splitlines()
    try:
        b = lines.index(MARK_BEGIN)
        e = lines.index(MARK_END)
        lines = lines[:b] + lines[e + 1:]
    except ValueError:
        pass
    while lines and lines[-1] == "":
        lines.pop()
    merged = "\n".join(lines) + "\n\n" + MARK_BEGIN + "\n" + rows + \
        "\n" + MARK_END + "\n"
    main_file.write_text(merged)
    n_rows = sum(1 for l in rows.splitlines()
                 if l.startswith(("PLAN", "DYNAMIC_PLAN", "ARTIFACT")))
    print(f"merged census section ({n_rows} lines) -> {main_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
