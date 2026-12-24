import hashlib
import json
import os
import random
import string
import tempfile
import uuid
from argparse import Namespace
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from transformers import PreTrainedTokenizerBase

from sglang.benchmark.datasets.common import (
    SHAREGPT_FILENAME,
    SHAREGPT_REPO_ID,
    BaseDataset,
    DatasetRow,
    compute_random_lens,
)
from sglang.benchmark.utils import download_and_cache_hf_file, is_file_valid_json

# Prefix caching works on whole pages; keep the shared prefix page-aligned so
# the expected cached token count is `hits * page`.
PREFIX_CACHE_PAGE_TOKENS = 64

# Number of boundary tokens replaced on every prompt.  A fixed count lets the
# strict state compare positions one-for-one across runs.
MARKER_TOKEN_COUNT = 8
MARKER_STATE_VERSION = 1
DEFAULT_MARKER_STATE_FILE = os.path.join(
    tempfile.gettempdir(), "sglang_bench_prefix_cache_marker_state.json"
)


def _marker_state_path() -> str:
    return os.environ.get("SHAREGPT_CACHE_MISS_STATE") or DEFAULT_MARKER_STATE_FILE


def _load_marker_state(path: str) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    except FileNotFoundError:
        pass
    except Exception as exc:  # noqa: BLE001 - fall back to fresh state
        print(f"[cache-hit] WARNING: failed to read marker state {path}: {exc}")
    return {"version": MARKER_STATE_VERSION, "last_marker_ids": [], "history": []}


def _save_marker_state(path: str, data: dict) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp_path, path)


def _encode_single_token(tokenizer: PreTrainedTokenizerBase, text: str) -> Optional[int]:
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tokenizer.encode(text)
    if len(ids) != 1:
        return None
    tid = int(ids[0])
    vocab_size = int(getattr(tokenizer, "vocab_size", 0) or 0)
    if tid < 0 or (vocab_size > 0 and tid >= vocab_size):
        return None
    return tid


def _build_marker_token_pool(tokenizer: PreTrainedTokenizerBase) -> List[int]:
    """Build a pool of safe printable single-token token ids."""
    pool: List[int] = []
    seen = set()
    # Single printable ASCII chars are each one token for byte-level BPE.
    candidates = list(string.ascii_letters + string.digits + string.punctuation)
    # A few common word pieces as a fallback for tokenizers that merge chars.
    candidates += [" the", " and", "ing", "tion", " to", " of", " in", "er"]
    for text in candidates:
        tid = _encode_single_token(tokenizer, text)
        if tid is not None and tid not in seen:
            pool.append(tid)
            seen.add(tid)
    if len(pool) < MARKER_TOKEN_COUNT:
        raise RuntimeError(
            "[cache-hit] unable to build a safe marker token pool "
            f"(only {len(pool)} single-token candidates)"
        )
    return pool


def _choose_strict_marker_ids(
    tokenizer: PreTrainedTokenizerBase,
    nonce: Optional[str],
    boundary_tokens: set,
) -> tuple:
    """Choose marker token ids that are strictly new relative to history.

    Guarantees:
      - marker_ids[0] is not any prompt's canonical boundary token (so the
        prefix match stops exactly at the page-aligned boundary);
      - every replaced position differs from the previous run's marker at the
        same position;
      - the whole marker tuple was never used in any earlier run recorded in
        the marker state file (128-bit nonce seed, retry if needed).
    """
    pool = _build_marker_token_pool(tokenizer)
    allowed_first = [tid for tid in pool if tid not in boundary_tokens]
    if not allowed_first:
        raise RuntimeError(
            "[cache-hit] marker token pool has no token outside the prompt "
            f"boundary token set ({len(boundary_tokens)} distinct)"
        )

    path = _marker_state_path()
    state = _load_marker_state(path)
    raw_prev = state.get("last_marker_ids") or []
    prev_marker = (
        tuple(int(x) for x in raw_prev) if isinstance(raw_prev, list) else ()
    )
    raw_history = state.get("history") or []
    history = []
    history_set = set()
    for entry in raw_history:
        if isinstance(entry, list):
            t = tuple(int(x) for x in entry)
            if t not in history_set:
                history_set.add(t)
                history.append(t)
    if prev_marker and prev_marker not in history_set:
        history_set.add(prev_marker)
        history.append(prev_marker)

    base_nonce = nonce or uuid.uuid4().hex
    for attempt in range(10000):
        seed = hashlib.sha256(f"{base_nonce}:{attempt}".encode("utf-8")).digest()
        rng = random.Random(int.from_bytes(seed[:16], "big"))
        first = rng.choice(allowed_first)
        rest_pool = [tid for tid in pool if tid != first]
        rest = rng.sample(rest_pool, MARKER_TOKEN_COUNT - 1)
        candidate = [first] + rest

        # Strictly different from the previous run at every position.
        if prev_marker and len(prev_marker) == MARKER_TOKEN_COUNT:
            if any(a == b for a, b in zip(candidate, prev_marker)):
                continue
        elif prev_marker and candidate[0] == prev_marker[0]:
            # Legacy marker with a different length: at least avoid first token.
            continue

        candidate_tuple = tuple(candidate)
        if candidate_tuple in history_set:
            continue

        history.append(candidate_tuple)
        state["version"] = MARKER_STATE_VERSION
        state["last_marker_ids"] = candidate
        state["history"] = [list(h) for h in history]
        state["last_nonce"] = base_nonce
        _save_marker_state(path, state)
        return candidate, base_nonce, path

    raise RuntimeError(
        "[cache-hit] could not generate a fresh strict marker after 10000 attempts"
    )


def _prefix_length(total: int, hit_rate: float) -> int:
    if total <= 0:
        return 0
    rate = float(hit_rate)
    target = int(round(total * max(0.0, min(1.0, rate))))
    prefix = (target // PREFIX_CACHE_PAGE_TOKENS) * PREFIX_CACHE_PAGE_TOKENS
    if rate <= 0.0:
        prefix = 0
    if prefix >= total:
        prefix = max(0, total - 1)
    return min(max(prefix, 0), total)


def _replace_prefix_boundary(
    token_ids: List[int], prefix: int, marker_ids: List[int]
) -> List[int]:
    if not marker_ids or prefix >= len(token_ids):
        return token_ids
    mutated = list(token_ids)
    repl = min(len(marker_ids), len(mutated) - prefix)
    if repl > 0:
        mutated[prefix : prefix + repl] = marker_ids[:repl]
    return mutated


@dataclass
class RandomDataset(BaseDataset):
    input_len: int
    output_len: int
    num_requests: int
    range_ratio: float
    dataset_path: str
    return_text: bool
    random_sample: bool
    cache_hit_rate: Optional[float] = None
    cache_miss_nonce: Optional[str] = None

    @classmethod
    def from_args(cls, args: Namespace) -> "RandomDataset":
        return cls(
            input_len=args.random_input_len,
            output_len=args.random_output_len,
            num_requests=args.num_prompts,
            range_ratio=args.random_range_ratio,
            dataset_path=args.dataset_path,
            return_text=not getattr(args, "tokenize_prompt", False),
            random_sample=(args.dataset_name == "random"),
            cache_hit_rate=getattr(args, "cache_hit_rate", None),
            cache_miss_nonce=getattr(args, "_cache_miss_nonce", None),
        )

    def load(
        self, tokenizer: PreTrainedTokenizerBase, model_id=None
    ) -> List[DatasetRow]:
        return sample_random_requests(
            input_len=self.input_len,
            output_len=self.output_len,
            num_prompts=self.num_requests,
            range_ratio=self.range_ratio,
            tokenizer=tokenizer,
            dataset_path=self.dataset_path,
            random_sample=self.random_sample,
            return_text=self.return_text,
            cache_hit_rate=self.cache_hit_rate,
            cache_miss_nonce=self.cache_miss_nonce,
        )


def sample_random_requests(
    input_len: int,
    output_len: int,
    num_prompts: int,
    range_ratio: float,
    tokenizer: PreTrainedTokenizerBase,
    dataset_path: str,
    random_sample: bool = True,
    return_text: bool = True,
    cache_hit_rate: Optional[float] = None,
    cache_miss_nonce: Optional[str] = None,
) -> List[DatasetRow]:
    input_lens = compute_random_lens(
        full_len=input_len,
        range_ratio=range_ratio,
        num=num_prompts,
    )
    output_lens = compute_random_lens(
        full_len=output_len,
        range_ratio=range_ratio,
        num=num_prompts,
    )

    if return_text:
        # Need to truncate input_len as server encode will add special token.
        num_special_tokens = int(tokenizer.num_special_tokens_to_add())
        for i in range(num_prompts):
            input_lens[i] = max(1, input_lens[i] - num_special_tokens)

    raw_token_ids: List[List[int]] = []
    if random_sample:
        # Sample token ids from ShareGPT and repeat/truncate them to satisfy the input_lens

        # Download sharegpt if necessary
        if not is_file_valid_json(dataset_path):
            dataset_path = download_and_cache_hf_file(
                repo_id=SHAREGPT_REPO_ID,
                filename=SHAREGPT_FILENAME,
            )

        # Load the dataset.
        with open(dataset_path) as f:
            dataset = json.load(f)
        # Filter out the conversations with less than 2 turns.
        dataset = [
            data
            for data in dataset
            if len(data.get("conversations", data.get("conversation", []))) >= 2
        ]
        # Only keep the first two turns of each conversation.
        dataset = [
            (
                data.get("conversations", data.get("conversation", []))[0]["value"],
                data.get("conversations", data.get("conversation", []))[1]["value"],
            )
            for data in dataset
        ]
        # Shuffle the dataset.
        random.shuffle(dataset)

        # Filter out sequences that are too long or too short
        for data in dataset:
            i = len(raw_token_ids)
            if i == num_prompts:
                break

            # Tokenize the prompts and completions.
            prompt = data[0]
            prompt_token_ids = tokenizer.encode(prompt)
            prompt_len = len(prompt_token_ids)

            # Skip empty prompt
            if prompt_len == 0:
                continue

            if prompt_len > input_lens[i]:
                input_ids = prompt_token_ids[: input_lens[i]]
            else:
                ratio = (input_lens[i] + prompt_len - 1) // prompt_len
                input_ids = (prompt_token_ids * ratio)[: input_lens[i]]
            raw_token_ids.append(list(input_ids))
    else:
        # Sample token ids from random integers. This can cause some NaN issues.
        offsets = np.random.randint(0, tokenizer.vocab_size, size=num_prompts)
        for i in range(num_prompts):
            # Use int() to convert numpy.int64 to native Python int for JSON serialization
            input_ids = [
                int((offsets[i] + i + j) % tokenizer.vocab_size)
                for j in range(input_lens[i])
            ]
            raw_token_ids.append(input_ids)

    marker_ids: Optional[List[int]] = None
    prefixes: Optional[List[int]] = None
    used_nonce: Optional[str] = None
    used_state_path: Optional[str] = None
    rate = float(cache_hit_rate) if cache_hit_rate is not None else None
    if rate is not None:
        if rate < 0.0 or rate > 1.0:
            raise ValueError(f"cache_hit_rate must be in [0, 1], got {cache_hit_rate!r}")
        if rate < 1.0 and raw_token_ids:
            prefixes = [_prefix_length(len(ids), rate) for ids in raw_token_ids]
            boundary_tokens = {
                int(ids[p]) for ids, p in zip(raw_token_ids, prefixes) if p < len(ids)
            }
            marker_ids, used_nonce, used_state_path = _choose_strict_marker_ids(
                tokenizer, cache_miss_nonce, boundary_tokens
            )

    input_requests: List[DatasetRow] = []
    for ordinal, token_ids in enumerate(raw_token_ids):
        mutated_ids = token_ids
        if marker_ids is not None and prefixes is not None:
            mutated_ids = _replace_prefix_boundary(
                token_ids, prefixes[ordinal], marker_ids
            )
        input_content = mutated_ids
        if return_text:
            input_content = tokenizer.decode(input_content)
        input_requests.append(
            DatasetRow(
                prompt=input_content,
                prompt_len=input_lens[ordinal],
                output_len=output_lens[ordinal],
            )
        )

    if rate is not None:
        if rate >= 1.0 or not input_lens:
            print(
                f"[cache-hit] token-prefix mutation: hit_rate={rate:.3f} "
                "(canonical prompts unchanged)"
            )
        else:
            nominal = int(input_lens[0])
            prefix_tokens = prefixes[0] if prefixes else 0
            print(
                f"[cache-hit] token-prefix mutation: hit_rate={rate:.3f} "
                f"nonce={used_nonce} prefix_tokens~{prefix_tokens} "
                f"recompute_tokens~{nominal - prefix_tokens} "
                f"marker_ids={marker_ids} (strict marker state={used_state_path}, "
                f"page={PREFIX_CACHE_PAGE_TOKENS})"
            )

    print(f"#Input tokens: {np.sum(input_lens)}")
    print(f"#Output tokens: {np.sum(output_lens)}")
    return input_requests
