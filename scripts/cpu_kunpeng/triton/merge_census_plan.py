#!/usr/bin/env python3
"""Merge generated FlagGems replay plan sections into the main manifest.

Sections:
  census     gems_replay_phase5.plan -> census section (default)
  tiled      tiled transpose/cat plans -> manifest
  unary      tensor_unary sigmoid/exp rows from gems_replay_phase4.plan
  copy-flat  copy_kunpeng flat fp32->bf16 row from gems_replay_phase4.plan

Every section is idempotent: its marker block is replaced in place.
"""
import argparse
import sys
from pathlib import Path

ARTIFACTS = Path(__file__).resolve().parents[3] / \
    "sgl-kernel/csrc/cpu/cpu_kunpeng/gems_replay/artifacts"
MANIFEST = ARTIFACTS / "gems_replay.manifest"

CENSUS_BEGIN = "# === phase5 census-driven rows (SGLANG_GEMS_MISS_CENSUS) ==="
CENSUS_END = "# === end phase5 ==="
TILED_BEGIN = "# === p0_2 tiled transpose / cat rows ==="
TILED_END = "# === end p0_2 ==="
UNARY_MARKERS = ("# === p0_3 tensor_unary rows ===",
                 "# === p0_3 tensor_unary dynamic rows ===")
UNARY_END = "# === end p0_3 ==="
COPY_BEGIN = "# === p1_4 copy_kunpeng rows ==="
COPY_END = "# === end p1_4 ==="
COPY_ARTIFACT = "p5_copy_flat_fp32_bf16_1x640x4096"


def blocks(lines):
    out, cur = [], []
    for line in lines:
        if line.strip() == "":
            if cur:
                out.append(cur)
                cur = []
        else:
            cur.append(line)
    if cur:
        out.append(cur)
    return out


def write_section(lines, begin, end, rows):
    try:
        b = lines.index(begin)
        e = lines.index(end)
        lines = lines[:b] + lines[e + 1:]
    except ValueError:
        pass
    while lines and lines[-1] == "":
        lines.pop()
    return lines + [""] + begin.split("\n") + rows.splitlines() + [end]


def node_name(block):
    for line in block:
        if line.startswith("NODE "):
            return line.split()[1]
    return None


def artifact_ids(block):
    ids = []
    for line in block:
        if line.startswith("ARTIFACT "):
            ids.extend(tok[3:] for tok in line.split() if tok.startswith("id="))
    return ids


def is_old_tiled_target(block):
    node = node_name(block)
    ids = artifact_ids(block)
    if node == "cat_kunpeng":
        return any(aid.startswith(("p0_2_cat", "p0_2_catpair", "p4_cat", "p5_cat"))
                   for aid in ids)
    if node == "contiguous_kunpeng":
        return any(aid.startswith(prefix) for aid in ids for prefix in (
            "p4_cont_a1", "p4_cont_a2", "p4_cont_c",
            "p5_cont_a1", "p5_cont_a2", "p5_cont_c"))
    return False


def merge_census():
    plan_file = ARTIFACTS / "gems_replay_phase5.plan"
    if not plan_file.exists():
        print(f"missing {plan_file}")
        return 1
    rows = plan_file.read_text().rstrip("\n")
    lines = MANIFEST.read_text().splitlines()
    lines = write_section(lines, CENSUS_BEGIN, CENSUS_END, rows)
    MANIFEST.write_text("\n".join(lines) + "\n")
    n_rows = sum(1 for line in rows.splitlines()
                 if line.startswith(("PLAN", "DYNAMIC_PLAN", "ARTIFACT")))
    print(f"merged census section ({n_rows} lines) -> {MANIFEST}")
    return 0


def merge_tiled(plans):
    sources = [Path(p) for p in plans] or [
        ARTIFACTS / "gems_replay_p0_2_cat.plan",
        ARTIFACTS / "gems_replay_p0_2_cont.plan",
    ]
    new = []
    for path in sources:
        if not path.exists():
            print(f"missing {path}")
            return 1
        for block in blocks(path.read_text().splitlines()):
            node = node_name(block)
            if node == "cat_kunpeng" or (
                    node == "contiguous_kunpeng" and
                    any(aid.startswith("p0_2_t") for aid in artifact_ids(block))):
                new.append("\n".join(block))
    if not new:
        print("no tiled transpose/cat rows found")
        return 1

    lines = MANIFEST.read_text().splitlines()
    try:
        b = lines.index(TILED_BEGIN)
        e = lines.index(TILED_END)
        lines = lines[:b] + lines[e + 1:]
    except ValueError:
        pass
    kept = []
    for block in blocks(lines):
        if is_old_tiled_target(block):
            kept.extend(line for line in block if line.startswith("#"))
        else:
            kept.extend(block)
            kept.append("")
    while kept and kept[-1] == "":
        kept.pop()
    MANIFEST.write_text(
        "\n".join(kept) + "\n\n" + TILED_BEGIN + "\n" +
        "\n\n".join(new) + "\n" + TILED_END + "\n")
    print(f"merged {len(new)} tiled rows -> {MANIFEST}")
    return 0


def merge_unary():
    plan = ARTIFACTS / "gems_replay_phase4.plan"
    if not plan.exists():
        print(f"missing {plan}")
        return 1
    new = []
    for block in blocks(plan.read_text().splitlines()):
        text = "\n".join(block)
        sig = ("DYNAMIC_PLAN node=tensor_unary kind=4" in text and
               "p7_sig_dyn_bf16" in text)
        exp = ("PLAN node=tensor_unary kind=3" in text and
               "p4_exp_fp32" in text)
        if sig or exp:
            new.append(text)
    if not new:
        print("no tensor_unary rows in plan")
        return 1

    lines = MANIFEST.read_text().splitlines()
    for marker in UNARY_MARKERS:
        try:
            b = lines.index(marker)
            e = lines.index(UNARY_END)
            lines = lines[:b] + lines[e + 1:]
        except ValueError:
            pass
    kept = []
    for block in blocks(lines):
        if any("p7_sig_dyn_bf16" in line or "p4_exp_fp32" in line
               for line in block):
            continue
        kept.extend(block)
        kept.append("")
    while kept and kept[-1] == "":
        kept.pop()
    MANIFEST.write_text(
        "\n".join(kept) + "\n\n" + UNARY_MARKERS[0] + "\n" +
        "\n\n".join(new) + "\n" + UNARY_END + "\n")
    print(f"merged {len(new)} tensor_unary rows -> {MANIFEST}")
    return 0


def merge_copy_flat():
    plan = ARTIFACTS / "gems_replay_phase4.plan"
    if not plan.exists():
        print(f"missing {plan}")
        return 1
    new = []
    for block in blocks(plan.read_text().splitlines()):
        text = "\n".join(block)
        if "PLAN node=copy_kunpeng" in text and COPY_ARTIFACT in text:
            new.append(text)
    if not new:
        print("no copy_kunpeng flat row in plan")
        return 1

    lines = MANIFEST.read_text().splitlines()
    try:
        b = lines.index(COPY_BEGIN)
        e = lines.index(COPY_END)
        lines = lines[:b] + lines[e + 1:]
    except ValueError:
        pass
    kept = []
    for block in blocks(lines):
        if any(COPY_ARTIFACT in line for line in block):
            continue
        kept.extend(block)
        kept.append("")
    while kept and kept[-1] == "":
        kept.pop()
    MANIFEST.write_text(
        "\n".join(kept) + "\n\n" + COPY_BEGIN + "\n" +
        "\n\n".join(new) + "\n" + COPY_END + "\n")
    print(f"merged {len(new)} copy_kunpeng rows -> {MANIFEST}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", nargs="?", default="census",
                        choices=("census", "tiled", "unary", "copy-flat"))
    parser.add_argument("plans", nargs="*",
                        help="optional source plan files for the tiled section")
    args = parser.parse_args()
    if args.section == "census":
        return merge_census()
    if args.section == "tiled":
        return merge_tiled(args.plans)
    if args.section == "unary":
        return merge_unary()
    return merge_copy_flat()


if __name__ == "__main__":
    sys.exit(main())
