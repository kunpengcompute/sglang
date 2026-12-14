#!/usr/bin/env python3
"""align 标记：objdump 扫描各产物 kernel 符号，纯标量代码
（无向量 load/store）的 PLAN 行插入 align=2（元素对齐），其余保持 64B。

安全性：向量 load（NEON q 寄存器 / SVE z 寄存器 / 向量 ld1-st1）要求
16B+ 对齐；标量 ldr/str 与 NEON element 形式（ld1 {vN.h}[i]）无对齐要求。
判定只放宽、从不收紧（无标记 → 默认 64）。
"""
import re
import subprocess
import sys
from pathlib import Path

ARTIFACTS = Path(__file__).resolve().parents[3] / \
    "sgl-kernel/csrc/cpu/cpu_kunpeng/gems_replay/artifacts"

VEC_PAT = re.compile(
    r"\b(?:ldr|str)\s+q\d|\b(?:ldp|stp)\b.*q\d|"
    r"ld1\s+\{v\d+\.(?:16b|8b|8h|4h|4s|2s|2d)\}|"
    r"st1\s+\{v\d+\.(?:16b|8b|8h|4h|4s|2s|2d)\}|"
    r"ld[134wru][a-z]*\s+\{z\d|st[12w]\s+\{?z\d|ptrue")


def is_scalar_kernel(so: Path, symbol: str) -> bool:
    r = subprocess.run(["objdump", "-d", f"--disassemble={symbol}", str(so)],
                       capture_output=True, text=True)
    body = r.stdout
    if "<" + symbol + ">:" not in body:
        return False  # 符号缺失 → 保守视为向量
    return not VEC_PAT.search(body)


def main() -> int:
    plan_file = ARTIFACTS / "gems_replay_phase5.plan"
    lines = plan_file.read_text().splitlines()
    cur_sym, cur_so = None, None
    n_scalar = n_vec = 0
    for i, line in enumerate(lines):
        if line.startswith("ARTIFACT "):
            d = dict(kv.split("=", 1) for kv in line.split()[1:])
            cur_sym, cur_so = d["symbol"], Path(d["so"])
            continue
        if line.startswith("PLAN ") and "align=" not in line:
            if cur_sym is None or cur_so is None or not cur_so.exists():
                continue
            if is_scalar_kernel(cur_so, cur_sym):
                lines[i] = line + " align=2"
                n_scalar += 1
            else:
                n_vec += 1
    plan_file.write_text("\n".join(lines) + "\n")
    print(f"align=2 (scalar): {n_scalar}  align=64 (vector): {n_vec}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
