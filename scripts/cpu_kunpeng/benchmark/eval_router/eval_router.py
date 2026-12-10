#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Multi-suite stress/eval runner for the sglang router (OpenAI-compatible API).

Sends every request to the router (default http://10.36.173.2:30000,
POST /v1/chat/completions, stream=True), NOT to prefill/decode instances
directly (they assert in DataParallelController if bootstrap_room is missing).

Suites: gsm8k arc aime24 mmlu mmlu_pro hellaswag bbh lcb lbv2 gpqa
Per-suite dataset / num_questions / max_tokens / workers come from
config/suites.json (override path with --config). Precedence:
CLI flag > environment variable > suites.json > built-in default.
Features:
  * all suites run concurrently, each with its own worker pool
  * lcb is judged by executing the generated code against public test cases
  * live progress table (progress / accuracy / errors / bar / eta), refreshed every 5s
  * every run gets its own dir: results/, err/, run.log, progress.tsv
  * progress.tsv gets a snapshot every 10 min (override: --snapshot-secs)
  * per-suite error log under <run-dir>/err/<suite>.err.log

Examples:
  python eval_router.py --base http://10.36.173.2:30000 --model glm-5.3 \
      --run-dir /tmp/run
  python eval_router.py --suites gsm8k,arc --workers 8 --limit 100 --run-dir /tmp/run
  python eval_router.py --config config/suites.json --input-max-tokens 8192 ...
"""
import argparse
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

# scripts/cpu_kunpeng/benchmark/eval_router/eval_router.py -> repo root
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "..", ".."))

SUITES = ["gsm8k", "arc", "aime24", "mmlu", "mmlu_pro",
          "hellaswag", "bbh", "lcb", "lbv2", "gpqa"]

# Worker count / max_tokens follow the latest local Claude run.
DEFAULT_WORKERS = {
    "gsm8k": 32, "arc": 32, "aime24": 4, "mmlu": 32, "mmlu_pro": 32,
    "hellaswag": 32, "bbh": 32, "lcb": 8, "lbv2": 8, "gpqa": 8,
}
DEFAULT_MAX_TOKENS = {
    "gsm8k": 2048, "arc": 2048, "aime24": 65536, "mmlu": 2048,
    "mmlu_pro": 2048, "hellaswag": 2048, "bbh": 2048,
    "lcb": 24576, "lbv2": 32768, "gpqa": 32768,
}
MAX_RETRIES = 6
# Set on SIGTERM so queued tasks return immediately instead of firing new HTTP
# requests while the process is shutting down.
STOP = threading.Event()


# ---------------------------------------------------------------- HTTP client
def chat(base, key, model, prompt, max_tokens, temperature):
    """One streaming OpenAI chat completion. Returns (text, stop, err)."""
    headers = {"content-type": "application/json"}
    if key:
        headers["authorization"] = f"Bearer {key}"
    body = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "messages": [{"role": "user", "content": prompt}],
    }
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.post(
                f"{base}/v1/chat/completions", headers=headers, json=body,
                timeout=(30, 300), stream=True,
            )
            if r.status_code == 429 or r.status_code >= 500:
                last_err = f"HTTP {r.status_code}"
                r.close()
                time.sleep(min(30, 3 * (attempt + 1)))
                continue
            if r.status_code != 200:
                body_txt = r.text[:200]
                r.close()
                return "", "", f"HTTP {r.status_code}: {body_txt}"
            content, reasoning, stop = [], [], ""
            for line in r.iter_lines():
                if not line:
                    continue
                s = line.decode("utf-8", "replace")
                if not s.startswith("data: "):
                    continue
                payload = s[6:].strip()
                if payload == "[DONE]":
                    break
                try:
                    j = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                choices = j.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                if delta.get("content"):
                    content.append(delta["content"])
                if delta.get("reasoning_content"):
                    reasoning.append(delta["reasoning_content"])
                fr = choices[0].get("finish_reason")
                if fr:
                    stop = fr
            r.close()
            text = "".join(content)
            if not text:  # some reasoning models leave content empty
                text = "".join(reasoning)
            return text, stop, None
        except Exception as e:  # noqa: BLE001
            last_err = str(e)[:200]
            time.sleep(min(30, 3 * (attempt + 1)))
    return "", "", f"retries exhausted: {last_err}"


# ---------------------------------------------------------------- judges
def extract_number(text):
    m = re.findall(r"(?:Answer|answer|答案)\s*[:：]?\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m[-1].replace(",", "")
    m = re.findall(r"(-?[\d,]+(?:\.\d+)?)", text)
    return m[-1].replace(",", "") if m else None


def norm_num(s):
    try:
        return float(str(s).strip().replace(",", "").rstrip("."))
    except (ValueError, TypeError):
        return None


def judge_num(pred, gold):
    p, g = norm_num(pred), norm_num(gold)
    if p is None or g is None:
        return False
    return abs(p - g) < 1e-4


LETTERS = "ABCDEFGHIJ"


def judge_letter(pred, gold):
    if not pred:
        return False
    m = re.search(r"\b([A-J])\b", str(pred).strip().upper())
    return bool(m) and m.group(1) == str(gold).strip().upper()


# ---------------------------------------------------------------- LCB judging
def _extract_code(raw):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", raw, re.DOTALL)
    if blocks:
        return blocks[-1].strip()
    # truncated output: no closing fence, take the rest after the first opener
    m = re.search(r"```(?:python|py)?\s*\n(.*)", raw, re.DOTALL)
    return m.group(1).strip() if m else ""


def _norm_tag(v):
    """Canonical form for comparing JSON-ish values, falling back to text."""
    try:
        return json.dumps(json.loads(v), sort_keys=True)
    except (json.JSONDecodeError, TypeError, ValueError):
        return str(v).strip()


def _arg_variants(inp):
    """LCB functional inputs come in a few shapes; try the common conventions."""
    variants = []
    try:
        val = json.loads(inp)
        if isinstance(val, list):
            variants.append(tuple(val))   # fn(*args)
            variants.append((val,))       # fn(args)
        else:
            variants.append((val,))
    except json.JSONDecodeError:
        try:
            vals = [json.loads(line) for line in inp.strip().splitlines() if line.strip()]
            variants.append(tuple(vals))  # one arg per line
            if len(vals) == 1:
                variants.append((vals[0],))
        except json.JSONDecodeError:
            pass
    return variants


def _run_stdin_case(code, test, time_limit=10):
    inp = test.get("input", "")
    expected = (test.get("output") or "").strip()
    try:
        p = subprocess.run(
            [sys.executable, "-I", "-c", code],
            input=inp.encode("utf-8", "replace"),
            capture_output=True, timeout=time_limit,
        )
    except subprocess.TimeoutExpired:
        return False
    if p.returncode != 0:
        return False
    got = p.stdout.decode("utf-8", "replace").replace("\r\n", "\n").strip()
    return got == expected


def _run_functional_case(code, test, time_limit=10):
    expected = _norm_tag(test.get("output") or "")
    for args in _arg_variants(test.get("input", "")):
        driver = (
            "import json, sys\n"
            "sys.setrecursionlimit(100000)\n"
            f"code = {code!r}\n"
            f"args = {args!r}\n"
            "ns = {}\n"
            "exec(compile(code, 'solution', 'exec'), ns)\n"
            "Sol = ns.get('Solution')\n"
            "if Sol is None:\n"
            "    sys.exit(1)\n"
            "method = [k for k in dir(Sol) if not k.startswith('_')][0]\n"
            "fn = getattr(Sol(), method)\n"
            "print(json.dumps(fn(*args)))\n"
        )
        try:
            p = subprocess.run([sys.executable, "-I", "-c", driver],
                               capture_output=True, timeout=time_limit)
        except subprocess.TimeoutExpired:
            return False
        if p.returncode != 0:
            continue
        got = p.stdout.decode("utf-8", "replace").strip()
        if got and _norm_tag(got) == expected:
            return True
    return False


def judge_lcb(raw, tests):
    """Run the generated code against public tests (subprocess, 10s each)."""
    code = _extract_code(raw)
    if not code or not tests:
        return False
    for t in tests:
        if t.get("testtype") == "functional":
            if not _run_functional_case(code, t):
                return False
        elif not _run_stdin_case(code, t):
            return False
    return True


# ---------------------------------------------------------------- loaders
DATA = ""

# Dataset file names; overridable from config/suites.json ("dataset").
SUITE_FILES = {
    "gsm8k": "gsm8k_test.parquet",
    "arc": "arc_challenge_test.parquet",
    "aime24": "aime_2024.parquet",
    "mmlu": "mmlu_test.parquet",
    "mmlu_pro": "mmlu_pro_test.parquet",
    "hellaswag": "hellaswag_val.parquet",
    "bbh": "bbh_*.parquet",
    "lcb": "lcb_test.jsonl",
    "lbv2": "longbench_v2.json",
    "gpqa": "gpqa_diamond.csv",
}


def _file(suite):
    return SUITE_FILES.get(suite, "")


def _pq(name):
    import pandas as pd

    return pd.read_parquet(os.path.join(DATA, name))


def load_gsm8k(limit):
    df = _pq(_file("gsm8k"))
    items = []
    for i, row in df.iterrows():
        m = re.search(r"####\s*(.+)", row["answer"])
        gold = m.group(1).strip().replace(",", "") if m else None
        items.append({"qid": f"gsm8k_{i}", "question": row["question"], "gold": gold})
    return items[:limit] if limit else items


def load_arc(limit):
    df = _pq(_file("arc"))
    items = []
    for i, row in df.iterrows():
        ch = row["choices"]
        lines = "\n".join(f"{lab}. {t}" for lab, t in zip(ch["label"], ch["text"]))
        items.append({"qid": f"arc_{i}", "question": row["question"],
                      "options": lines, "gold": row["answerKey"]})
    return items[:limit] if limit else items


def load_aime24(limit):
    df = _pq(_file("aime24"))
    items = [{"qid": str(row["id"]), "question": row["problem"], "gold": str(row["answer"])}
             for _, row in df.iterrows()]
    return items[:limit] if limit else items


def load_mmlu(limit):
    df = _pq(_file("mmlu"))
    items = []
    for i, row in df.iterrows():
        opts = list(row["choices"])
        lines = "\n".join(f"{LETTERS[j]}. {o}" for j, o in enumerate(opts))
        items.append({"qid": f"mmlu_{i}", "question": row["question"],
                      "options": lines, "gold": LETTERS[row["answer"]]})
    return items[:limit] if limit else items


def load_mmlu_pro(limit):
    df = _pq(_file("mmlu_pro"))
    items = []
    for _, row in df.iterrows():
        opts = list(row["options"])
        lines = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts))
        items.append({"qid": str(row["question_id"]), "question": row["question"],
                      "options": lines, "gold": row["answer"]})
    return items[:limit] if limit else items


def load_hellaswag(limit):
    df = _pq(_file("hellaswag"))
    items = []
    for i, row in df.iterrows():
        endings = list(row["endings"])
        lines = "\n".join(f"{LETTERS[j]}. {e}" for j, e in enumerate(endings))
        items.append({"qid": f"hs_{i}", "question": row["ctx"],
                      "options": lines, "gold": LETTERS[int(row["label"])]})
    return items[:limit] if limit else items


def load_bbh(limit):
    import glob

    items = []
    for f in sorted(glob.glob(os.path.join(DATA, _file("bbh")))):
        task = os.path.basename(f)[4:-8]
        df = _pq(os.path.basename(f))
        for i, row in df.iterrows():
            items.append({"qid": f"bbh_{task}_{i}", "question": row["input"],
                          "gold": str(row["target"]).strip()})
    return items[:limit] if limit else items


def load_lcb(limit):
    rows = []
    with open(os.path.join(DATA, _file("lcb")), encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    items = [{"qid": r["question_id"], "content": r["question_content"],
              "starter": r["starter_code"],
              "tests": json.loads(r["public_test_cases"])} for r in rows]
    return items[:limit] if limit else items


LBV2_MAX_TOKENS = 256 * 1024   # user cap: context must stay under this many tokens
LBV2_TARGET = 100              # how many questions to draw when enough fit


def load_gpqa(limit):
    """GPQA-diamond (198 questions), same 0-shot CoT prompt as ais_bench."""
    import pandas as pd

    df = pd.read_csv(os.path.join(DATA, _file("gpqa")))
    rng = random.Random(0)
    items = []
    for i, row in df.iterrows():
        choices = [
            row["Correct Answer"],
            row["Incorrect Answer 1"],
            row["Incorrect Answer 2"],
            row["Incorrect Answer 3"],
        ]
        perm = rng.sample(range(4), 4)
        choices = [choices[j] for j in perm]
        gold = "ABCD"[choices.index(row["Correct Answer"])]
        items.append({
            "qid": f"gpqa_{i}",
            "question": row["Question"],
            "options": "\n".join(f"{c}) {t}" for c, t in zip("ABCD", choices)),
            "gold": gold,
        })
    return items[:limit] if limit else items


def load_lbv2(limit):
    d = json.load(open(os.path.join(DATA, _file("lbv2")), encoding="utf-8"))
    # Pre-computed tokenizer lengths (longbench_v2_token_len.json, keyed by _id)
    # so the context cap is exact. Without the index, fall back to a
    # conservative ~4 chars/token approximation.
    idx_path = os.path.join(DATA, "longbench_v2_token_len.json")
    toklen = {}
    if os.path.exists(idx_path):
        try:
            toklen = json.load(open(idx_path, encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            toklen = {}

    def fits(x):
        n = toklen.get(x["_id"])
        if n is None:
            return len(x["context"]) <= 1_000_000
        return n <= LBV2_MAX_TOKENS

    pool = [x for x in d if fits(x)]
    doms = sorted(set(x["domain"] for x in pool))
    # LBV2_TARGET <= 0 means "every question that fits the context cap"; a
    # positive value keeps the domain-balanced sampling of that many items.
    target = len(pool) if LBV2_TARGET <= 0 else min(LBV2_TARGET, len(pool))
    picked, picked_ids, i = [], set(), 0
    while len(picked) < target:
        progressed = False
        for dm in doms:
            if len(picked) >= target:
                break
            cand = [x for x in pool if x["domain"] == dm and x["_id"] not in picked_ids]
            if cand:
                x = cand[i % len(cand)]
                picked.append(x)
                picked_ids.add(x["_id"])
                progressed = True
        if not progressed:
            break
        i += 1
    items = [{"qid": x["_id"], "context": x["context"], "question": x["question"],
              "choices": f"A. {x['choice_A']}\nB. {x['choice_B']}\n"
                         f"C. {x['choice_C']}\nD. {x['choice_D']}",
              "gold": x["answer"]} for x in picked]
    return items[:limit] if limit else items


# ---------------------------------------------------------------- prompts
MCQ_PROMPT = """The following is a multiple choice question (with answers).

{q}
{options}

Think step by step, then output the letter of the correct option on the last line in the exact format:

Answer: <letter>"""

GSM8K_PROMPT = """Solve the grade school math problem. Think step by step, then give the final numeric answer on the last line in the exact format:

Answer: <number>

Problem: {q}"""

AIME_PROMPT = """Solve the following math problem. Think step by step. The final answer must be a single integer (0-999). Give the final answer on the last line in the exact format:

Answer: <integer>

Problem: {q}"""

HS_PROMPT = """Continue the following text with the most plausible ending. Choose the best option.

{q}
{options}

Output the letter of the best ending on the last line in the exact format:

Answer: <letter>"""

BBH_PROMPT = """Answer the following question. Think step by step, then give the final answer on the last line in the exact format:

Answer: <answer>

Q: {q}"""

LCB_PROMPT = """Solve the following competitive programming problem. Write a complete Python 3 solution.

{starter_note}

{content}

Output ONLY the Python code inside a single ```python code block. The code must read from stdin and write to stdout."""

LBV2_PROMPT = """Read the following context and answer the multiple choice question. Think step by step, then output the letter (A, B, C, or D) of the correct option on the last line in the format:

Answer: <letter>

# Context:
{ctx}

# Question:
{q}
{choices}"""

GPQA_PROMPT = """Answer the following multiple choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.

{q}

{options}"""


def build_prompt(suite, it):
    if suite == "gsm8k":
        return GSM8K_PROMPT.format(q=it["question"])
    if suite == "aime24":
        return AIME_PROMPT.format(q=it["question"])
    if suite in ("arc", "mmlu", "mmlu_pro"):
        return MCQ_PROMPT.format(q=it["question"], options=it["options"])
    if suite == "hellaswag":
        return HS_PROMPT.format(q=it["question"], options=it["options"])
    if suite == "bbh":
        return BBH_PROMPT.format(q=it["question"])
    if suite == "lcb":
        note = (f"Use this starter code:\n```python\n{it['starter']}\n```"
                if it["starter"].strip() else "No starter code is provided.")
        return LCB_PROMPT.format(starter_note=note, content=it["content"])
    if suite == "lbv2":
        return LBV2_PROMPT.format(ctx=it["context"], q=it["question"],
                                  choices=it["choices"])
    if suite == "gpqa":
        return GPQA_PROMPT.format(q=it["question"], options=it["options"])
    raise ValueError(suite)


def judge(suite, it, text):
    """Return True/False, or None when the suite is not auto-judged."""
    if suite == "gsm8k":
        return judge_num(extract_number(text), it["gold"])
    if suite == "aime24":
        return judge_num(extract_number(text), it["gold"])
    if suite in ("arc", "mmlu", "mmlu_pro"):
        m = re.findall(r"(?:Answer|answer)\s*[:：]?\s*\$?\s*([A-J])\b", text)
        return judge_letter(m[-1] if m else None, it["gold"])
    if suite == "hellaswag":
        m = re.findall(r"(?:Answer|answer)\s*[:：]?\s*\$?\s*([A-J])\b", text)
        return judge_letter(m[-1] if m else None, it["gold"])
    if suite == "lbv2":
        m = re.findall(r"(?:Answer|answer)\s*[:：]?\s*\$?\s*([A-D])\b", text)
        return bool(m) and m[-1] == it["gold"]
    if suite == "bbh":
        m = re.findall(r"(?:Answer|answer)\s*[:：]?\s*(.+)", text)
        pred = m[-1].strip() if m else None
        if pred is None:
            return False
        gold = it["gold"]
        gm = re.match(r"\(?([A-J])\)?$", gold)
        pm = re.match(r"\(?([A-J])\b", pred)
        if gm:
            return bool(pm) and pm.group(1) == gm.group(1)
        return pred.strip().strip("()").lower() == gold.strip().strip("()").lower()
    if suite == "lcb":
        return judge_lcb(text, it.get("tests") or [])
    if suite == "gpqa":
        m = re.findall(r"(?i)Answer\s*:\s*([A-D])", text)
        return bool(m) and m[-1] == it["gold"]
    return None


# ---------------------------------------------------------------- state/table
class SuiteState:
    def __init__(self, name, total):
        self.name = name
        self.total = total
        self.done = 0
        self.ok = 0
        self.judged = 0
        self.err = 0
        self.lock = threading.Lock()
        self.start = time.time()
        self.finished = False

    def snapshot(self):
        with self.lock:
            return (self.done, self.ok, self.judged, self.err, self.finished)


class RunFiles:
    """Per-run output dir: run.log (events), progress.tsv (periodic snapshots)."""

    def __init__(self, run_dir, snapshot_secs):
        self.dir = run_dir
        self.results = os.path.join(run_dir, "results")
        self.err = os.path.join(run_dir, "err")
        os.makedirs(self.results, exist_ok=True)
        os.makedirs(self.err, exist_ok=True)
        self.progress_path = os.path.join(run_dir, "progress.tsv")
        self.snapshot_secs = snapshot_secs
        self._lock = threading.Lock()
        with open(self.progress_path, "w", encoding="utf-8") as f:
            f.write("timestamp\tsuite\tdone\ttotal\tpct\tacc\tok\tjudged\terr\trate_per_s\n")
        self.log = open(os.path.join(run_dir, "run.log"), "a", encoding="utf-8",
                        buffering=1)

    def event(self, msg):
        # Events go to run.log only: printing them mid-run would break the
        # in-place table redraw (both in a terminal and via `tail -f`).
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        with self._lock:
            self.log.write(line + "\n")

    def snapshot(self, states, elapsed):
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        rows = []
        for s in states:
            done, ok, judged, err, fin = s.snapshot()
            pct = 100.0 * done / s.total if s.total else 0.0
            acc = f"{100.0 * ok / judged:.1f}" if judged else ""
            rate = done / elapsed if elapsed > 0 else 0.0
            rows.append(f"{ts}\t{s.name}\t{done}\t{s.total}\t{pct:.1f}\t{acc}\t"
                        f"{ok}\t{judged}\t{err}\t{rate:.2f}")
        with self._lock, open(self.progress_path, "a", encoding="utf-8") as f:
            f.write("\n".join(rows) + "\n")

    def close(self):
        with self._lock:
            self.log.close()


def fmt_secs(s):
    s = int(s)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def bar(frac, width=16):
    n = int(round(frac * width))
    return "[" + "#" * n + "-" * (width - n) + "]"


def render(states, args, start):
    elapsed = time.time() - start
    # Keep every line <= 78 cols: the table is redrawn in place by moving the
    # cursor up a fixed number of lines, so a wrapped line (long base/workers
    # or run_dir) would corrupt the redraw and duplicate the header.
    run_name = f"{os.path.basename(os.path.dirname(args.run_dir))}/" \
               f"{os.path.basename(args.run_dir)}"
    lines = [
        "=" * 78,
        f" stress eval  base={args.base}  model={args.model}",
        f" elapsed {fmt_secs(elapsed)}   run={run_name}",
        "-" * 78,
        f" {'#':>2}  {'suite':<10} {'progress':<17} {'acc':<6} {'err':>5} {'bar':<16} eta",
        "-" * 78,
    ]
    for idx, s in enumerate(states, 1):
        done, ok, judged, err, fin = s.snapshot()
        frac = done / s.total if s.total else 0.0
        prog = f"{done}/{s.total} ({frac * 100:.0f}%)"
        acc = f"{100.0 * ok / judged:.1f}%" if judged else "—"
        rate = done / elapsed if elapsed > 0 else 0
        eta = "—" if fin or rate <= 0 else fmt_secs((s.total - done) / rate)
        lines.append(f" {idx:>2}  {s.name:<10} {prog:<17} {acc:<6} {err:>5} "
                     f"{bar(frac):<16} {eta}")
    lines.append("-" * 78)
    return lines


def printer(states, args, start, stop_evt, runfiles):
    tty = sys.stdout.isatty() or os.environ.get("FORCE_TTY") == "1"
    # live = redraw the table in place (terminal, or `tail -f` following
    # console.log in background mode -> STRESS_LIVE_TABLE=1)
    live = tty or os.environ.get("STRESS_LIVE_TABLE") == "1"
    drawn = 0
    interval = args.refresh_secs if live else runfiles.snapshot_secs
    # Truncate to the terminal width: a wrapped line would break the
    # cursor-up redraw and leave duplicated headers on screen.
    cols = shutil.get_terminal_size((120, 24)).columns if tty else 0
    next_snap = time.time() + runfiles.snapshot_secs
    while not stop_evt.is_set():
        lines = render(states, args, start)
        if live:
            if cols:
                lines = [ln[:cols] for ln in lines]
            if drawn:
                sys.stdout.write(f"\033[{drawn}A")
            for ln in lines:
                sys.stdout.write("\033[2K" + ln + "\n")
            sys.stdout.flush()
            drawn = len(lines)
        else:
            # Plain periodic dump for non-interactive logs / CI.
            print(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] progress", flush=True)
            print("\n".join(lines), flush=True)
        if time.time() >= next_snap:
            runfiles.snapshot(states, time.time() - start)
            next_snap = time.time() + runfiles.snapshot_secs
        stop_evt.wait(interval)


# ---------------------------------------------------------------- suite runner
def load_done(path):
    done = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if not r.get("err"):
                        done[str(r["qid"])] = r
                except json.JSONDecodeError:
                    pass
    return done


def rewrite_ok(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                if not r.get("err"):
                    rows[str(r["qid"])] = r
            except json.JSONDecodeError:
                pass
    with open(path, "w", encoding="utf-8") as f:
        for r in rows.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_suite(suite, items, args, state, runfiles):
    out_path = os.path.join(runfiles.results, f"{suite}.jsonl")
    err_path = os.path.join(runfiles.err, f"{suite}.err.log")
    done = load_done(out_path)
    with state.lock:
        state.done = len(done)
        state.ok = sum(1 for r in done.values() if r.get("ok"))
        state.judged = sum(1 for r in done.values() if r.get("ok") is not None
                           and "ok" in r)
    todo = [it for it in items if str(it["qid"]) not in done]
    workers = args.workers.get(suite, DEFAULT_WORKERS[suite])
    max_tokens = args.max_tokens.get(suite, DEFAULT_MAX_TOKENS[suite])
    runfiles.event(f"[{suite}] start total={len(items)} todo={len(todo)} "
                   f"workers={workers} max_tokens={max_tokens}")

    if not todo:
        with state.lock:
            state.finished = True
        return

    def one(it):
        if STOP.is_set():
            return {"cancelled": True}
        prompt = build_prompt(suite, it)
        text, stop, err = chat(args.base, args.key, args.model, prompt,
                               max_tokens, args.temperature)
        ok = None if err else judge(suite, it, text)
        return {"qid": it["qid"], "question": it.get("question"),
                "gold": it.get("gold"), "raw": text, "stop": stop,
                "ok": ok, "err": err}

    lock = threading.Lock()
    first_err = [True]
    with open(out_path, "a", encoding="utf-8") as fout, \
            open(err_path, "a", encoding="utf-8") as ferr, \
            ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, it): it for it in todo}
        for fut in as_completed(futs):
            r = fut.result()
            if r.get("cancelled"):
                continue
            with lock:
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                fout.flush()
                if r.get("err"):
                    ferr.write(json.dumps(r, ensure_ascii=False) + "\n")
                    ferr.flush()
                    if first_err[0]:
                        first_err[0] = False
                        runfiles.event(f"[{suite}] first error: {r['err'][:160]}")
            with state.lock:
                state.done += 1
                if r.get("ok") is True:
                    state.ok += 1
                if r.get("ok") is not None:
                    state.judged += 1
                if r.get("err"):
                    state.err += 1
    rewrite_ok(out_path)
    with state.lock:
        state.finished = True
        done, ok, judged, err = state.done, state.ok, state.judged, state.err
    runfiles.event(f"[{suite}] finished {done}/{state.total} "
                   f"acc={ok}/{judged} errors={err}")


# ---------------------------------------------------------------- main
def load_items(suite, limit):
    return {
        "gsm8k": load_gsm8k, "arc": load_arc, "aime24": load_aime24,
        "mmlu": load_mmlu, "mmlu_pro": load_mmlu_pro,
        "hellaswag": load_hellaswag, "bbh": load_bbh,
        "lcb": load_lcb, "lbv2": load_lbv2, "gpqa": load_gpqa,
    }[suite](limit)


def main():
    global DATA, LBV2_MAX_TOKENS, LBV2_TARGET
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "config", "suites.json"),
        help="suite config (dataset / num_questions / max_tokens / workers)")
    ap.add_argument("--base", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default="glm-5.3")
    ap.add_argument("--key", default=os.environ.get("API_KEY", ""))
    ap.add_argument("--data-dir", default="",
                    help="dataset dir (default: data_dir from --config)")
    ap.add_argument("--run-dir", required=True,
                    help="this run's output dir (results/, err/, run.log, progress.tsv)")
    ap.add_argument("--snapshot-secs", type=int, default=600,
                    help="append a progress.tsv snapshot every N seconds (default 600 = 10min)")
    ap.add_argument("--refresh-secs", type=int, default=5,
                    help="on-screen table refresh interval in a terminal (default 5s)")
    ap.add_argument("--suites", default="",
                    help="comma list (default: every suite in --config)")
    ap.add_argument("--workers", type=int, default=0,
                    help="override every suite's worker count")
    ap.add_argument("--limit", type=int, default=0,
                    help="override every suite's num_questions (0 = config)")
    ap.add_argument("--input-max-tokens", type=int, default=-1,
                    help="drop questions whose prompt exceeds this many tokens "
                         "(-1 = config, 0 = no cap)")
    ap.add_argument("--start-epoch", type=float, default=0,
                    help="resume: original run start (epoch seconds) so the "
                         "elapsed column continues instead of restarting at 0")
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    # Config precedence: CLI > env > suites.json > built-in defaults.
    cfg = {}
    if args.config and os.path.isfile(args.config):
        with open(args.config, encoding="utf-8") as f:
            cfg = json.load(f)
        for name, sc in (cfg.get("suites") or {}).items():
            if isinstance(sc, dict) and sc.get("dataset"):
                SUITE_FILES[name] = sc["dataset"]
    else:
        cfg = {}
    cfg_suites = cfg.get("suites") or {}

    def cfg_num(suite, key, default):
        val = (cfg_suites.get(suite) or {}).get(key, default)
        return default if val is None else val

    if not args.data_dir:
        args.data_dir = os.environ.get("DATA_DIR") or cfg.get("data_dir") or ""
    if args.data_dir:
        # Support "$DATASET_PATH/..." and absolute paths from suites.json;
        # plain relative paths resolve next to this script.
        args.data_dir = os.path.expandvars(os.path.expanduser(args.data_dir))
        if not os.path.isabs(args.data_dir):
            args.data_dir = os.path.join(SCRIPT_DIR, args.data_dir)
    if not args.data_dir:
        sys.exit("eval_router.py: no dataset dir; set --data-dir, DATA_DIR or data_dir in --config")

    def _on_sigterm(signum, frame):
        STOP.set()
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _on_sigterm)

    DATA = args.data_dir
    runfiles = RunFiles(args.run_dir, args.snapshot_secs)

    args.suites = [s.strip() for s in args.suites.split(",") if s.strip()] \
        or [s for s in SUITES if s in cfg_suites] or list(SUITES)
    bad = [s for s in args.suites if s not in SUITES]
    if bad:
        sys.exit(f"unknown suites: {bad}; choose from {SUITES}")
    args.workers = {s: (args.workers or cfg_num(s, "workers", DEFAULT_WORKERS[s]))
                    for s in args.suites}
    args.max_tokens = {s: cfg_num(s, "max_tokens", DEFAULT_MAX_TOKENS[s])
                       for s in args.suites}
    args.num_questions = {s: (args.limit or cfg_num(s, "num_questions", 0))
                          for s in args.suites}
    input_cap = (args.input_max_tokens if args.input_max_tokens >= 0
                 else cfg.get("input_max_tokens", 0) or 0)
    args.workers_tag = ",".join(f"{s}:{args.workers[s]}" for s in args.suites)
    runfiles.event(f"run start base={args.base} model={args.model} "
                   f"suites={','.join(args.suites)} workers={args.workers_tag} "
                   f"data={args.data_dir} config={args.config}")

    # lbv2 samples num_questions items from a context-capped pool; 0 = all.
    LBV2_TARGET = args.num_questions.get("lbv2", LBV2_TARGET)
    lbv2_cap = cfg_num("lbv2", "context_max_tokens", LBV2_MAX_TOKENS)
    LBV2_MAX_TOKENS = int(lbv2_cap) if lbv2_cap else LBV2_MAX_TOKENS

    print(f"loading datasets from {args.data_dir} ...", flush=True)
    items = {}
    for s in args.suites:
        loaded = load_items(s, args.num_questions.get(s, 0))
        before = len(loaded)
        if input_cap and s != "lbv2":
            loaded = [it for it in loaded
                      if len(build_prompt(s, it)) // 4 <= input_cap]
            if len(loaded) != before:
                runfiles.event(f"[{s}] input cap {input_cap} tokens: dropped "
                               f"{before - len(loaded)}/{before} question(s)")
        items[s] = loaded
        print(f"  {s}: {len(items[s])} questions", flush=True)

    states = [SuiteState(s, len(items[s])) for s in args.suites]
    # A resume passes the original start epoch so the elapsed column (and the
    # rates/eta derived from it) continue the interrupted run instead of
    # restarting at 00:00:00.
    start = args.start_epoch or time.time()
    stop_evt = threading.Event()
    tty = sys.stdout.isatty() or os.environ.get("FORCE_TTY") == "1"
    live = tty or os.environ.get("STRESS_LIVE_TABLE") == "1"
    if live:
        sys.stdout.write("\033[?25l")  # hide cursor
        sys.stdout.flush()
    th_printer = threading.Thread(target=printer,
                                  args=(states, args, start, stop_evt, runfiles),
                                  daemon=True)
    th_printer.start()

    threads = []
    for st in states:
        t = threading.Thread(target=run_suite,
                             args=(st.name, items[st.name], args, st, runfiles),
                             daemon=True)
        t.start()
        threads.append(t)

    interrupted = False
    try:
        for t in threads:
            t.join()
    except KeyboardInterrupt:
        interrupted = True
        print("\ninterrupted, writing final snapshot ...", flush=True)
        runfiles.event("interrupted by user/signal")
    finally:
        stop_evt.set()
        th_printer.join(timeout=2)
        if live:
            sys.stdout.write("\033[?25h")  # restore cursor
            sys.stdout.flush()
        runfiles.snapshot(states, time.time() - start)
        print("\n" + "\n".join(render(states, args, start)), flush=True)
        if not interrupted:
            runfiles.event("all suites finished")

    total_err = sum(s.err for s in states)
    runfiles.event(f"run end elapsed={fmt_secs(time.time() - start)} "
                   f"errors={total_err}")
    runfiles.close()
    print(f"done in {fmt_secs(time.time() - start)}, total errors={total_err}",
          flush=True)
    sys.stdout.flush()
    # ThreadPoolExecutor workers are non-daemon and cannot be joined once the
    # run_suite threads are gone; os._exit avoids hanging on interpreter
    # shutdown (which used to leave the client alive and still hitting router).
    os._exit(0 if (total_err == 0 and not interrupted) else 1)


if __name__ == "__main__":
    main()
