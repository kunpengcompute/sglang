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
    minimum = int(os.environ.get("SGLANG_KUNPENG_EXTEND_PAD_MIN_TOKENS", "64"))
    if minimum <= 0 or minimum & (minimum - 1):
        raise ValueError("EXTEND_PAD_MIN_TOKENS must be a positive power of two")
    expected = [1 << exponent for exponent in range(minimum.bit_length() - 1, 13)]
    if (os.environ.get("SGLANG_KUNPENG_EXTEND_POWER_2_PADDING") != "1"
            or int(os.environ.get("SGLANG_KUNPENG_EXTEND_PAD_STEP", "0")) != 0
            or buckets != sorted(set(buckets)) or not set(buckets).issubset(expected)):
        raise ValueError("Prefill warmup requires increasing, distinct configured power-of-two buckets through 4096")
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    receipt = {"scope": "single request; Target and enabled Draft; no prefix cache retained",
               "buckets": buckets, "unprimed_buckets": [n for n in expected if n not in buckets],
               "passes": 2, "requests": [], "complete": False}
    write_json(output, receipt)
    for repeat in range(2):
        for tokens in buckets:
            # Token 1 is a valid Qwen vocabulary entry. Length is exact and no
            # tokenizer/chat-template work can change the bucket being primed.
            body = {"input_ids": [1] * tokens, "stream": False,
                    "sampling_params": {"temperature": 0, "max_new_tokens": 1,
                                        "ignore_eos": True}}
            request = urllib.request.Request(url + "/generate", json.dumps(body).encode(),
                                             {"Content-Type": "application/json"})
            started = time.perf_counter()
            with client.open(request, timeout=600) as response:
                result = json.load(response)
            meta = result.get("meta_info", {})
            if (result.get("error") or meta.get("prompt_tokens") != tokens
                    or meta.get("completion_tokens") != 1):
                raise RuntimeError("Prefill bucket warmup failed: " + str(result))
            receipt["requests"].append({"tokens": tokens, "pass": repeat + 1,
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
            receipt["flush_responses"].append({"url": worker, "response": response.read().decode()})
    receipt["complete"] = True
    write_json(output, receipt)
