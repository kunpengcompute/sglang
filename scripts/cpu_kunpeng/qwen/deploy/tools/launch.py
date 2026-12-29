#!/usr/bin/env python3
"""Launch the TP16 NUMA ranks of one pipeline stage."""

import argparse
import json
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from runtime_contract import mtp_settings
import runtime_logging

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True,
                        help="SGLang checkout containing python/sglang")
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--dist-port", type=int, default=29926)
    parser.add_argument("--tp-size", type=int, default=16)
    parser.add_argument("--pp-size", type=int, default=1)
    parser.add_argument("--nnodes", type=int, default=1)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--dist-init-addr", default="")
    parser.add_argument("--random-seed", type=int, default=77101)
    parser.add_argument("--disaggregation-mode", choices=["null", "prefill", "decode"], default="null")
    parser.add_argument("--disaggregation-bootstrap-port", type=int, default=9001)
    parser.add_argument("--disaggregation-ib-device", default="")
    parser.add_argument("--max-running-requests", type=int, default=32)
    parser.add_argument("--context-length", type=int, default=262146)
    parser.add_argument("--max-total-tokens", type=int, default=262208)
    parser.add_argument("--environment", type=Path, required=True)
    parser.add_argument("--tiling", type=Path, required=True)
    parser.add_argument("--chat-template", type=Path, required=True)
    args = parser.parse_args()
    repo = args.source_root.resolve()
    if not (repo / "python/sglang").is_dir():
        parser.error("--source-root must contain python/sglang")
    if not 1 <= args.port <= 65535 or not 1 <= args.dist_port <= 65535:
        parser.error("HTTP and distributed ports must be in 1..65535")
    if args.port > 55535 and not os.environ.get("SGLANG_GRPC_PORT"):
        parser.error(
            "Upstream derives gRPC port as HTTP+10000; use HTTP<=55535 or set SGLANG_GRPC_PORT"
        )
    if args.tp_size != 16 or args.pp_size != args.nnodes or not 0 <= args.node_rank < args.nnodes:
        parser.error("NUMA recipe requires TP16 and one PP stage per node")
    if args.nnodes > 1 and not args.dist_init_addr:
        parser.error("Multi-node PP requires a shared --dist-init-addr")
    images = json.loads((args.images / "images.json").read_text())
    if len(images["images"]) != 16:
        raise ValueError("Expected 16 rank-private images")
    args.run.mkdir(parents=True, exist_ok=False)
    run = args.run.resolve()
    args.log_dir.mkdir(parents=True, exist_ok=True)

    # AF_UNIX socket names are limited to about 107 bytes on Linux.
    # Keep IPC local and short even when the log/run directory is deeply nested.
    ipc_directory = tempfile.TemporaryDirectory(prefix="sglang-qwen-", dir="/tmp")

    def ipc():
        fd, name = tempfile.mkstemp(prefix="ipc-", dir=ipc_directory.name)
        os.close(fd)
        return "ipc://" + name

    ports = {
        key: ipc()
        for key in [
            "tokenizer_ipc_name",
            "scheduler_input_ipc_name",
            "detokenizer_ipc_name",
            "rpc_ipc_name",
            "metrics_ipc_name",
        ]
    }
    ports.update(nccl_port=args.dist_port, tokenizer_worker_ipc_name=None)
    manifest = run / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "run_dir": str(run),
                "port_args": ports,
                "ipc_directory": ipc_directory.name,
            },
            indent=2,
        )
        + "\n"
    )
    base_env = json.loads(args.environment.read_text())
    qwen4 = base_env.get("SGLANG_KUNPENG_QWEN4") == "1"
    cli = [
        "--model-path",
        str(args.model.resolve()),
        "--device",
        "cpu",
        "--dtype",
        "bfloat16",
        "--quantization",
        "modelslim",
        "--load-format",
        "safetensors",
        "--model-loader-extra-config",
        '{"enable_multithread_load":false}',
        "--attention-backend",
        os.environ.get("ATTENTION_BACKEND", "kunpeng_cpu"),
        "--trust-remote-code",
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--tp-size",
        str(args.tp_size),
        "--pp-size",
        str(args.pp_size),
        "--nnodes",
        str(args.nnodes),
        "--node-rank",
        str(args.node_rank),
        "--ep-size",
        base_env["EP_SIZE"] if qwen4 else "1",
        "--dist-init-addr",
        args.dist_init_addr or f"{args.host if args.disaggregation_mode != 'null' else '127.0.0.1'}:{args.dist_port}",
        "--nccl-port",
        str(args.dist_port),
        "--context-length",
        str(args.context_length),
        "--max-total-tokens",
        str(args.max_total_tokens),
        "--page-size",
        "64",
        "--max-running-requests",
        str(args.max_running_requests),
        "--random-seed",
        str(args.random_seed),
        "--max-prefill-tokens",
        "4096",
        "--chunked-prefill-size",
        "4096",
        "--mem-fraction-static",
        "0.80",
        "--dist-timeout",
        "600",
        "--watchdog-timeout",
        "2400",
        "--stream-interval",
        "1",
        "--scheduler-recv-interval",
        "1",
        "--skip-server-warmup",
        "--disable-custom-all-reduce",
        "--disable-radix-cache",
        "--disable-overlap-schedule",
        "--log-level",
        os.environ.get("LOG_LEVEL", "warning"),
        "--log-level-http",
        os.environ.get("LOG_LEVEL", "warning"),
    ]
    prefix_cache = base_env.get("QWEN_PREFIX_CACHE") == "1"
    if prefix_cache:
        # Qwen4 shares its index-K groups across 4 ranks. Qwen3.8 only needs the
        # single-node recipe; its Mamba state sits in DDR by default, so the HBW
        # pool keeps room for the graph arena.
        if args.disaggregation_mode != "null" or args.pp_size != 1 or args.tp_size != 16:
            parser.error("Prefix caching requires single-node TP16")
        if qwen4 and base_env.get("SGLANG_KUNPENG_INDEXER_SHARE_GROUP") != "4":
            parser.error("Qwen4 prefix caching requires 4-rank index groups")
        cli.remove("--disable-radix-cache")
        context = int(cli[cli.index("--context-length") + 1])
        # The Mamba state sits in DDR for every model, so the slot count is no
        # longer bounded by the HBW pool. 640 slots cover 2 x 128k/1k or 4 x
        # 64k/1k distinct requests with ~20% headroom. Below ~256k context a
        # 512-token stride keeps short shared prefixes cacheable; the 1M
        # configuration uses the coarse stride so one request (512 checkpoints)
        # fits in the same pool instead of needing 2048 slots.
        long_context = context > 270336
        cli += ["--max-mamba-cache-size", "640",
                "--mamba-checkpoint-stride-pages", "32" if long_context else "8"]
    # Each worker inherits this same validated profile. Do not mix fence
    # layouts across ranks or carry over the Qwen4 CPU mask on a restart.
    if not qwen4:
        base_env.pop("SGLANG_KUNPENG_ASYNC_CALLER_CPU", None)
        base_env.pop("KUTACC_EXECUTION_PROFILE", None)
    if qwen4:
        if base_env.get("KUTACC_EXECUTION_PROFILE") != "qwen4_tp16":
            parser.error("Qwen4 TP16 requires the matching deployment defaults")
        if base_env.get("KUTACC_ASYNC_LAUNCH") == "1":
            if base_env.get("KUPL_EXECUTOR_COUNT") != "33":
                parser.error("Async launch needs 33 executors including the submitter")
            if base_env.get("SGLANG_KUNPENG_ASYNC_CALLER_CPU") != "16":
                parser.error("Inconsistent Qwen4 asynchronous CPU layout")
        # ModelSlim reads the per-layer sidecar instead of the HF export marker.
        cli.extend([
            "--json-model-override-args", '{"quantization_config":null}',
            "--moe-a2a-backend", "none", "--speculative-moe-a2a-backend", "none",
            "--ep-num-redundant-experts", "0", "--mamba-scheduler-strategy", "extra_buffer" if prefix_cache else "no_buffer",
        ])
        template = args.model / "chat_template.jinja"
        if template.is_file():
            cli.extend(["--chat-template", str(template.resolve())])
        base_env.update(LOCAL_WORLD_SIZE=str(args.tp_size), MASTER_PORT=str(args.dist_port))
    else:
        cli.extend([
            "--chat-template", str(args.chat_template.resolve()),
            "--tool-call-parser", os.environ.get("TOOL_CALL_PARSER", "qwen3_coder"),
            "--reasoning-parser", "qwen3",
        ])
        if prefix_cache:
            # The Mamba radix cache keeps in-flight states in the extra buffers,
            # and --mamba-checkpoint-stride-pages requires this strategy.
            cli += ["--mamba-scheduler-strategy", "extra_buffer"]
    base_env.update(SGLANG_KUNPENG_PP_LAYOUT="node_block", PP_SIZE=str(args.pp_size))
    if args.pp_size > 1:
        base_env["WORLD_SIZE"] = str(args.tp_size * args.pp_size)
    if args.disaggregation_mode != "null":
        cli += ["--disaggregation-mode", args.disaggregation_mode,
                "--disaggregation-transfer-backend", "mooncake",
                "--disaggregation-bootstrap-port", str(args.disaggregation_bootstrap_port)]
        if args.disaggregation_ib_device:
            cli += ["--disaggregation-ib-device", args.disaggregation_ib_device]
        if args.disaggregation_mode == "prefill":
            cli += ["--prefill-max-requests", str(args.max_running_requests)]
    settings = mtp_settings(base_env)
    steps = settings['mtp_steps']
    if settings['mtp']:
        # NEXTN is normalized to EAGLE by ServerArgs; use the existing CPU chain path.
        cli += ["--speculative-algorithm", "NEXTN", "--speculative-num-steps", str(steps),
                "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", str(steps + 1)]
        if base_env.get("SPECULATIVE_DRAFT_MODEL_PATH"):
            cli += ["--speculative-draft-model-path", base_env["SPECULATIVE_DRAFT_MODEL_PATH"]]
    base_env["GEMM_TILING_PLAN_FILE"] = str(args.tiling.resolve())
    if qwen4 and base_env.get("SGLANG_KUNPENG_QWEN4_POLL") == "1":
        if args.nnodes != 1 or args.pp_size != 1 or not 1 < args.tp_size <= 32:
            parser.error("Qwen4 local polling requires one host, PP1 and 2..32 TP ranks")
        # One local, zero-filled page per launch. All ranks share this directory
        # until the launcher has reaped its children, including on restart.
        mailbox = Path(ipc_directory.name) / "qwen4.poll"
        with mailbox.open("xb") as stream:
            stream.truncate(4096)
        base_env["SGLANG_KUNPENG_QWEN4_POLL_FILE"] = str(mailbox)
    (run / "launch_config.json").write_text(json.dumps({"environment": base_env, "cli": cli,
        "topology": {"tp_size": args.tp_size, "pp_size": args.pp_size,
                     "nnodes": args.nnodes, "node_rank": args.node_rank},
        "mtp": settings['mtp'], "mtp_steps": steps,
        "effective_speculative_algorithm": "EAGLE" if steps else None}, indent=2) + "\n")
    children = []

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    try:
        for rank, name in enumerate(images["images"]):
            image = Path(name)
            env = dict(base_env)
            env.update(
                PYTHONHOME=images["python_prefix"],
                CONDA_PREFIX=images["python_prefix"],
                PYTHONDONTWRITEBYTECODE="1",
                PYTHONPATH=f"{repo}/python:{image}/packages",
                LD_PRELOAD=str(image / "lib/libkutacc.so"),
                LD_LIBRARY_PATH=f"{image}/lib:{image}/packages/torch/lib:{images['python_prefix']}/lib:{env.get('LD_LIBRARY_PATH', '')}",
                KUTACC_LIB=str(image / "lib"),
                KUPL_LIB=str(image / "lib"),
            )
            # Bind CPUs before Python/ELF faults. Native allocators select memory
            # placement; SLS must be able to reserve hugepages on HBW nodes.
            base = rank * 38
            cpus = f"{base}-{base + 15},{base + 21}-{base + 36}"
            if env.get("KUTACC_ASYNC_LAUNCH") == "1":
                worker = 17 if env.get("SGLANG_KUNPENG_ASYNC_CALLER_CPU") == "16" else 16
                cpus = f"{base}-{base + 15},{base + worker},{base + 21}-{base + 36}"
            cmd = [
                "taskset",
                "-c",
                cpus,
                "/usr/bin/env",
                *[f"{key}={value}" for key, value in env.items()],
                str(image / "bin/python"),
                str(HERE / "rank_entry.py"),
                "--manifest",
                str(manifest),
                "--rank",
                str(rank),
                *cli,
                "--tp-rank-in-node",
                str(rank),
            ]
            clean_env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("LD_PRELOAD", "LD_LIBRARY_PATH", "PYTHONPATH")
            }
            children.append(
                runtime_logging.spawn(
                    cmd, args.log_dir / f"rank{rank}.log",
                    env=clean_env,
                    start_new_session=True,
                )
            )
        (run / "parents.json").write_text(
            json.dumps(
                {
                    "launcher_pid": os.getpid(),
                    "rank_parents": [p.pid for p in children],
                },
                indent=2,
            )
            + "\n"
        )
        print(
            f"Logs: {args.log_dir}; wait for /health, then check loaded compute frequencies.",
            flush=True,
        )
        while True:
            for child in children:
                runtime_logging.check(child)
            dead = [
                (i, p.returncode)
                for i, p in enumerate(children)
                if p.poll() is not None
            ]
            if dead:
                raise RuntimeError(f"Rank exited; inspect its log: {dead}")
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for child in children:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 30
        for child in children:
            try:
                child.wait(timeout=max(0.01, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        for child in children:
            error = runtime_logging.finish(child)
            if error:
                print('日志收尾警告：' + error, flush=True)
        for endpoint in ports.values():
            if isinstance(endpoint, str) and endpoint.startswith("ipc://"):
                Path(endpoint[6:]).unlink(missing_ok=True)
        ipc_directory.cleanup()


if __name__ == "__main__":
    main()
