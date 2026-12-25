"""Prime single-request Target/Draft prefill buckets before advertising READY."""
import json
import os
import time
import urllib.request

if __package__:
    from .instances import write_json
else:
    from instances import write_json


def warmup(url, output, flush_urls=None):
    raw = os.environ.get("PREFILL_GRAPH_WARMUP_TOKENS", "")
    if not raw.strip():
        return
    buckets = [int(value) for value in raw.split(",")]
    qwen4 = os.environ.get("SGLANG_KUNPENG_QWEN4") == "1"
    exact = qwen4 and os.environ.get("SGLANG_KUNPENG_EXTEND_POWER_2_PADDING") == "0"
    if exact:
        # Prime the checkpoint tail and a full chunk at their true lengths.
        # Never turn on padding for the sake of warming a graph.
        if any(n < 1 or n > 4096 for n in buckets):
            raise ValueError("Exact prefill sizes must be within [1,4096]")
        expected = sorted({2048, 4096, *buckets})
    else:
        minimum = int(os.environ.get("SGLANG_KUNPENG_EXTEND_PAD_MIN_TOKENS", "64"))
        if minimum <= 0 or minimum & (minimum - 1):
            raise ValueError("EXTEND_PAD_MIN_TOKENS must be a positive power of two")
        expected = [1 << exponent for exponent in range(minimum.bit_length() - 1, 13)]
        if (os.environ.get("SGLANG_KUNPENG_EXTEND_POWER_2_PADDING") != "1"
                or int(os.environ.get("SGLANG_KUNPENG_EXTEND_PAD_STEP", "0")) != 0):
            raise ValueError("Prefill bucket warmup requires power-of-two padding")
    if buckets != sorted(set(buckets)) or not set(buckets).issubset(expected):
        raise ValueError(f"Expected increasing, distinct warmup sizes from {expected}")
    passes = 1 if qwen4 else 2
    output_tokens = 4 if qwen4 else 1
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    receipt = {"scope": "single request; Target and enabled Draft; no prefix cache retained",
               "buckets": buckets, "unprimed_buckets": [n for n in expected if n not in buckets],
               "passes": passes, "exact_lengths": exact, "requests": [], "complete": False}
    write_json(output, receipt)
    plan = [(n, i + 1, 0) for i in range(passes) for n in buckets]
    if qwen4 and os.environ.get("QWEN_PREFIX_CACHE") == "1" and {2048, 4096}.issubset(buckets):
        # Graph keys include prefix_len % chunk_size. Replay the synthetic
        # full chunk to exercise the midpoint checkpoint, not offset zero.
        plan.append((4096, 2, 2048))
    if qwen4 and not exact:
        # Real and padded layouts have distinct QSA and Draft signatures.
        plan.extend((n - 1, 1, 0) for n in buckets if n > 1)
        if os.environ.get("QWEN_PREFIX_CACHE") == "1" and 4096 in buckets:
            # Replaying 4095 exercises the padded suffix at offset 2048.
            plan.append((4095, 2, 2048))
            if 1024 in buckets:
                plan.extend([(3071, 1, 0), (3071, 2, 2048)])
    for tokens, pass_id, expected_hit in plan:
        # Distinct prefixes prevent a 2048 hit from turning 4096 into a
        # second 2048 computation. These IDs never come from a benchmark.
        ids = [32 + (tokens + i) % 8192 for i in range(tokens)] if qwen4 else [1] * tokens
        body = {"input_ids": ids, "stream": False,
                "sampling_params": {"temperature": 0, "max_new_tokens": output_tokens,
                                    "ignore_eos": True}}
        request = urllib.request.Request(url + "/generate", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        started = time.perf_counter()
        with client.open(request, timeout=600) as response:
            result = json.load(response)
        meta = result.get("meta_info", {})
        if (result.get("error") or meta.get("prompt_tokens") != tokens
                or meta.get("completion_tokens") != output_tokens
                or (qwen4 and meta.get("cached_tokens") != expected_hit)):
            raise RuntimeError("Prefill bucket warmup failed: " + str(result))
        receipt["requests"].append({"tokens": tokens, "pass": pass_id,
                                    "extend_tokens": tokens - expected_hit if qwen4 else None,
                                    "elapsed_s": time.perf_counter() - started,
                                    "cached_tokens": meta.get("cached_tokens")})
        write_json(output, receipt)
    # Requests are complete before flushing; keep captured graphs but release
    # warmup KV/prefix and recurrent request slots through the normal API.
    receipt["flush_responses"] = []
    for worker in flush_urls if flush_urls is not None else [url]:
        request = urllib.request.Request(worker + "/flush_cache?timeout=30", b"{}",
                                         {"Content-Type": "application/json"})
        with client.open(request, timeout=60) as response:
            message = response.read().decode()
            if qwen4 and not message.startswith("Cache flushed"):
                raise RuntimeError(f"Warmup cache flush failed for {worker}: {message}")
            receipt["flush_responses"].append({"url": worker, "response": message})
    receipt["complete"] = True
    write_json(output, receipt)
