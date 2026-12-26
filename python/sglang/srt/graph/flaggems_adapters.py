# FlagGems-backed eager implementations for GraphOp small ops.
#
# 背景：
# - Qwen3.8-27B W8A8 的热路径主体全部是 kuTACC 融合 GraphOp，Python 类级 patch
#   （flag_gems.patches.patch_sglang_all）在 eager 与图捕获路径上均被旁路。
# - GraphOp 注册表（sglang/srt/graph/adapters.py::_setup_tensor_operations 等）
#   中仍有一批小算子的 eager_fn 是纯 torch 实现、没有 kuTACC C++ kernel：
#   tensor_unary / tensor_binary / tensor_scalar / tensor_mean_last /
#   tensor_softplus / tensor_where / tensor_select / last_tokens /
#   cat_kunpeng / contiguous_kunpeng。
#
# 集成策略（按算子级基准数据选定，见下 POLICY 表）：
# 8 核绑定、OMP_NUM_THREADS=8 的对比基准表明 FlagGems(triton-cpu) 并非全面占优，
# 而是强 op 相关 + 强 size 相关：
#   - gems 显著更快：softplus 24.9x（torch CPU softplus 未向量化）、silu 7.3x、
#     bf16 逐元素乘 2.6x、fp32 exp 1.25x（仅大张量）
#   - gems 更慢：square 0.15x、sigmoid 0.40x、cat 0.47x、add 0.78x、mean 0.85x
#   - 小张量（decode，numel < ~64K）：triton 启动链固定 ~130-150us，必输
#   - flag_gems 4.2.0 contiguous() 对非连续输入直接抛 TypeError（上游 bug）
# 因此本模块按 POLICY 表做 kind 级路由：只有实测胜出的 (op, kind[, bf16]) 组合、
# 且 numel 达到阈值时才走 gems，其余保持原 torch eager_fn，语义零变化。
#
# 边界与安全性：
# - 只替换 eager_fn；shape_infer / capture_scalar_args 原样保留 —— 图捕获/回放
#   的结构与 C++ kernel 路径完全不受影响。
# - 每个 gems eager_fn 带运行时回退：执行异常时打一次 warning 并走原实现。
# - 幂等：重复 apply 直接返回已应用集合；revert 可恢复全部原实现。
# - 开关：
#     SGLANG_ENABLE_FLAGGEMS=1            总开关（model_runner 挂载点）
#     SGLANG_FLAGGEMS_GRAPH_OPS=all|none|逗号列表   参与注册的算子集合
#     SGLANG_FLAGGEMS_GRAPH_POLICY=bench|all        bench=按 POLICY 路由（默认），
#                                                   all=忽略 POLICY，凡注册即 gems
#     SGLANG_FLAGGEMS_GRAPH_MIN_NUMEL=N             gems 路由的最小 numel（默认 65536）

import logging
import os

import torch

from sglang.srt.graph.ops import _registry, register_op

logger = logging.getLogger(__name__)

# 全部候选算子（kuTACC 未覆盖、无 C++ 融合 kernel 的小算子）。
# tensor_scatter 无调用点且为 in-place 图 op，不参与（见方案文档）。
FLAGGEMS_GRAPH_OPS = (
    "tensor_unary",
    "tensor_binary",
    "tensor_scalar",
    "tensor_mean_last",
    "tensor_softplus",
    "tensor_where",
    "tensor_select",
    "last_tokens",
    "cat_kunpeng",
    "contiguous_kunpeng",
)

# kind 级路由策略（"bench" 模式默认值，依据算子级基准数据）：
#   gems       —— 大张量下 gems 实测胜出，达阈值即路由
#   gems_bf16  —— 仅 bf16 输入胜出（torch bf16 逐元素路径未充分向量化）
#   torch      —— torch 实测胜出或 gems 不可用（含上游 bug 的 contiguous）
POLICY = {
    # 0 square / 1 sqrt / 2 reciprocal / 4 sigmoid: torch 向量化实现更快
    # 3 exp: fp32 大张量 1.25x；5 silu: 7.3x（GDN 门控主链路）
    "tensor_unary": {0: "torch", 1: "torch", 2: "torch", 3: "gems", 4: "torch", 5: "gems"},
    # Default replay bypass (gem_plan.cpp): tensor_binary and tensor_select
    # stay on torch for eager too, matching the replay default.
    "tensor_binary": {0: "torch", 1: "torch"},
    # 0 add / 2 gt: torch 胜出；1 mul: bf16 下 gems 2.6x
    "tensor_scalar": {0: "torch", 1: "gems_bf16", 2: "torch"},
    "tensor_mean_last": "torch",   # 0.85x，torch 胜出
    "tensor_softplus": "gems",     # 24.9x，torch CPU softplus 未向量化
    "tensor_where": "torch",
    "tensor_select": "torch",
    "last_tokens": "torch",        # decode 侧张量小，始终低于阈值
    "cat_kunpeng": "torch",        # 0.47x，torch 胜出
    # flag_gems 4.2.0 contiguous() 上游 bug：非连续输入抛 TypeError(copy out0=)
    "contiguous_kunpeng": "torch",
}

DEFAULT_MIN_NUMEL = 65536  # 64K 元素以下保持 torch（decode 小张量保护）

_applied_ops = {}  # name -> original (shape_infer, eager_fn)
_fallback_warned = set()  # names that already logged a runtime fallback
_min_numel = DEFAULT_MIN_NUMEL
_policy_mode = "bench"


def _selected_ops():
    raw = os.environ.get("SGLANG_FLAGGEMS_GRAPH_OPS", "all").strip()
    if raw.lower() in ("none", "0", "false", ""):
        return []
    if raw.lower() in ("all", "1", "true"):
        return list(FLAGGEMS_GRAPH_OPS)
    names = [n.strip() for n in raw.split(",") if n.strip()]
    unknown = [n for n in names if n not in FLAGGEMS_GRAPH_OPS]
    if unknown:
        raise ValueError(
            f"Unknown ops in SGLANG_FLAGGEMS_GRAPH_OPS: {unknown}; "
            f"supported: {FLAGGEMS_GRAPH_OPS}"
        )
    return names


def _route_to_gems(name, kind, x):
    """路由判定：POLICY（或 all 模式）+ dtype 条件 + numel 阈值。"""
    if x is None or not isinstance(x, torch.Tensor):
        return False
    if _policy_mode == "bench":
        policy = POLICY.get(name, "torch")
        mode = policy.get(kind, "torch") if isinstance(policy, dict) else policy
        if mode == "torch":
            return False
        if mode == "gems_bf16" and x.dtype != torch.bfloat16:
            return False
    return x.numel() >= _min_numel


# ---- FlagGems eager implementations（签名与 adapters.py eager_fn 一致）------


def _gems_tensor_unary(x, kind):
    import flag_gems as gems

    kind = int(kind)
    if kind == 0:  # torch.square
        return gems.mul(x, x)
    if kind == 1:  # torch.sqrt
        return gems.sqrt(x)
    if kind == 2:  # torch.reciprocal
        return gems.reciprocal(x)
    if kind == 3:  # torch.exp
        return gems.exp(x)
    if kind == 4:  # torch.sigmoid
        return gems.sigmoid(x)
    if kind == 5:  # F.silu
        return gems.silu(x)
    raise ValueError(f"Unknown tensor_unary kind {kind}")


def _gems_tensor_binary(x, y, kind):
    import flag_gems as gems

    if int(kind) == 0:
        return gems.add(x, y)
    return gems.mul(x, y)


def _gems_tensor_scalar(x, value, kind):
    import flag_gems as gems

    kind = int(kind)
    if kind == 0:
        return gems.add(x, value)
    if kind == 1:
        return gems.mul(x, value)
    if kind == 2:
        return gems.gt_scalar(x, value)  # bool output
    raise ValueError(f"Unknown tensor_scalar kind {kind}")


def _gems_tensor_mean_last(x):
    import flag_gems as gems

    return gems.mean_dim(x, dim=-1, keepdim=True)


def _gems_tensor_softplus(x, beta, threshold):
    import flag_gems as gems

    return gems.softplus(x, float(beta), float(threshold))


def _gems_tensor_where(condition, x, y):
    import flag_gems as gems

    return gems.where_self(condition, x, y)


def _gems_tensor_select(x, indices):
    import flag_gems as gems

    return gems.index_select(x, 0, indices)


def _gems_last_tokens(hidden_states, extend_seq_lens):
    import flag_gems as gems

    # hidden_states[last_index] == index_select(0, last_index) for 1-D index.
    last_index = gems.add(gems.cumsum(extend_seq_lens, 0), -1)
    return gems.index_select(hidden_states, 0, last_index)


def _gems_cat(a, b, dim):
    import flag_gems as gems

    return gems.cat([a, b], dim=int(dim))


def _gems_contiguous(x):
    import flag_gems as gems

    return gems.contiguous(x)


_GEMS_IMPLS = {
    "tensor_unary": _gems_tensor_unary,
    "tensor_binary": _gems_tensor_binary,
    "tensor_scalar": _gems_tensor_scalar,
    "tensor_mean_last": _gems_tensor_mean_last,
    "tensor_softplus": _gems_tensor_softplus,
    "tensor_where": _gems_tensor_where,
    "tensor_select": _gems_tensor_select,
    "last_tokens": _gems_last_tokens,
    "cat_kunpeng": _gems_cat,
    "contiguous_kunpeng": _gems_contiguous,
}

# gems 路由判定所需的 kind 参数位置（无 kind 的 op 记 None）
_KIND_ARG = {
    "tensor_unary": 1,
    "tensor_binary": 2,
    "tensor_scalar": 2,
}

# ---- 运行时路由观测（回答"算子是否真的走到了 FlagGems"）----------------------
# 计数始终维护（开销为一次 dict 自增，可忽略）；日志输出由
# SGLANG_FLAGGEMS_GRAPH_DEBUG 控制：
#   0（默认）—— 只计数不打印，可通过 get_flaggems_graph_stats() 查看
#   1 —— 每个 (op, kind) 首次 gems 命中打 INFO（含 shape/dtype），并每
#        _SUMMARY_EVERY 次 gems 调用打一次路由统计汇总
#   2 —— 在 1 的基础上额外打开 flag_gems 自身的 per-call DEBUG 日志
#        （各算子入口的 "GEMS XXX" 行，仅建议短时排障使用，非常嘈杂）
_DEBUG_MODE = 0
_SUMMARY_EVERY = 2000
_stats = {}  # name -> {"gems": n, "torch": n, "fallback": n}
_first_logged = set()  # (name, kind) already logged


def get_flaggems_graph_stats():
    """返回各算子的路由调用计数（进程内）。"""
    return {name: dict(st) for name, st in _stats.items()}


def _setup_debug_logging():
    global _DEBUG_MODE
    _DEBUG_MODE = int(os.environ.get("SGLANG_FLAGGEMS_GRAPH_DEBUG", "0") or 0)
    if _DEBUG_MODE >= 1:
        logger.info(
            "[FlagGems] route debug logging enabled (mode=%d, summary every %d)",
            _DEBUG_MODE,
            _SUMMARY_EVERY,
        )
    if _DEBUG_MODE >= 2:
        fg_logger = logging.getLogger("flag_gems")
        fg_logger.setLevel(logging.DEBUG)
        if not any(getattr(h, "_flaggems_route_debug", False)
                   for h in fg_logger.handlers):
            h = logging.StreamHandler()
            h.setFormatter(
                logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s")
            )
            h.setLevel(logging.DEBUG)
            h._flaggems_route_debug = True
            fg_logger.addHandler(h)
            fg_logger.propagate = False  # 避免经 root 重复输出


def _record(name, path):
    st = _stats.setdefault(name, {"gems": 0, "torch": 0, "fallback": 0})
    st[path] += 1


def _debug_hit(name, kind, lead):
    if (name, str(kind)) not in _first_logged:
        _first_logged.add((name, str(kind)))
        info = f"shape={tuple(lead.shape)} dtype={lead.dtype} numel={lead.numel()}" \
            if isinstance(lead, torch.Tensor) else f"lead={lead!r}"
        logger.info(
            "[FlagGems] gems route hit (first): op=%s kind=%s %s",
            name, kind, info,
        )
    total = sum(st["gems"] for st in _stats.values())
    if total and total % _SUMMARY_EVERY == 0:
        logger.info(
            "[FlagGems] route stats: %s",
            " | ".join(
                f"{n}: gems={st['gems']} torch={st['torch']} fallback={st['fallback']}"
                for n, st in sorted(_stats.items())
            ),
        )


def _gems_backed_eager(name, orig_eager_fn):
    """Policy-routed eager_fn：按 POLICY/阈值选 gems，异常回退原 torch 实现。"""

    def eager_fn(*args, **kwargs):
        kind_idx = _KIND_ARG.get(name)
        kind = args[kind_idx] if kind_idx is not None and len(args) > kind_idx else None
        lead = args[0] if args else None
        try:
            if _route_to_gems(name, kind, lead):
                result = _GEMS_IMPLS[name](*args, **kwargs)
                _record(name, "gems")
                if _DEBUG_MODE >= 1:
                    _debug_hit(name, kind, lead)
                return result
        except Exception as exc:  # runtime fallback, keep serving
            _record(name, "fallback")
            if name not in _fallback_warned:
                _fallback_warned.add(name)
                logger.warning(
                    "FlagGems GraphOp '%s' 执行失败（后续回退仅报一次），"
                    "改用原 torch 实现: %r",
                    name,
                    exc,
                )
        _record(name, "torch")
        return orig_eager_fn(*args, **kwargs)

    return eager_fn


def apply_flaggems_graph_adapters(verbose=True):
    """用 policy 路由的 FlagGems 实现覆盖 GraphOp 注册表中的小算子 eager_fn。

    返回成功注册的算子名列表；flag_gems 不可用或被开关禁用时返回 []。
    调用契约与 patch_sglang_all.apply_gems_patches_to_sglang 相同：
    GEMS_VENDOR 必须在 flag_gems 首次 import 前就位。
    """
    global _min_numel, _policy_mode
    if _applied_ops:
        return list(_applied_ops)

    names = _selected_ops()
    if not names:
        return []

    # Empty/whitespace-only value counts as unset (same `or` guard as
    # SGLANG_FLAGGEMS_GRAPH_DEBUG below).
    _min_numel = int(
        os.environ.get("SGLANG_FLAGGEMS_GRAPH_MIN_NUMEL", "").strip()
        or DEFAULT_MIN_NUMEL
    )
    _policy_mode = os.environ.get("SGLANG_FLAGGEMS_GRAPH_POLICY", "bench").strip().lower()
    _setup_debug_logging()

    # GEMS_VENDOR 时序兜底：必须在 flag_gems 首次 import 前就位
    # （DeviceDetector 是单例）。生产部署由 config.sh 显式设置，此处 setdefault
    # 仅覆盖裸用场景。
    os.environ.setdefault("GEMS_VENDOR", "kunpeng")

    try:
        import flag_gems  # noqa: F401  加载模块（注意：import 本身不注册任何
        #   aten 覆盖——flag_gems 4.2.0 的注册只发生在 enable()/use_gems() 上下文；
        #   本模块为直接函数调用，不依赖 dispatcher）
    except Exception as exc:
        logger.warning("flag_gems import 失败，GraphOp adapters 未应用: %r", exc)
        return []

    applied = []
    for name in names:
        op = _registry.get(name)
        if op is None:
            logger.warning("GraphOp '%s' 未注册，跳过 FlagGems 适配", name)
            continue
        orig = (op.shape_infer, op.eager_fn)
        gems_eager = _gems_backed_eager(name, orig[1])
        register_op(name, op.shape_infer, gems_eager, op.shm_fn,
                    capture_scalar_args=op.capture_scalar_args)
        _applied_ops[name] = orig
        applied.append(name)

    if verbose and applied:
        adopted = sorted(
            n for n in applied
            if (_policy_mode != "bench"
                or (isinstance(POLICY.get(n), dict)
                    and any(m != "torch" for m in POLICY[n].values()))
                or (isinstance(POLICY.get(n), str) and POLICY[n] != "torch"))
        )
        print(
            f"[FlagGems] GraphOp adapters active for {len(applied)} ops "
            f"(min_numel={_min_numel}, policy={_policy_mode}); "
            f"gems-routed kinds: {', '.join(adopted) or 'none'}",
            flush=True,
        )
    return applied


def revert_flaggems_graph_adapters(verbose=True):
    """恢复全部原始 torch eager_fn（重新注册原实现）。"""
    global _min_numel, _policy_mode
    if not _applied_ops:
        return []
    reverted = []
    for name, (shape_infer, eager_fn) in _applied_ops.items():
        op = _registry.get(name)
        if op is not None:
            register_op(name, shape_infer, eager_fn, op.shm_fn,
                        capture_scalar_args=op.capture_scalar_args)
        reverted.append(name)
    _applied_ops.clear()
    _fallback_warned.clear()
    _min_numel = DEFAULT_MIN_NUMEL
    _policy_mode = "bench"
    if verbose and reverted:
        print(f"[FlagGems] GraphOp adapters reverted: {', '.join(reverted)}",
              flush=True)
    return reverted
