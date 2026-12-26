import inspect
import os

import torch

from sglang.srt.graph._capture import (
    is_capturing,
    lookup_or_register,
    record_op,
    register_output,
    suppress_adapter_dispatch,
    upgrade_storage_memory_type,
)

# TEMP: unified debug print switch for eager/capture (here) and graph replay
# (C++ graph_debug_print_enabled). Non-empty and not "0" enables; remove after
# diagnosis.
_DEBUG = os.environ.get("SGLANG_GRAPH_DEBUG_PRINT", "0") not in ("", "0")
_IDLE = False


class idle_forward_mode:
    """Mark the current forward as IDLE to suppress op debug prints."""

    def __enter__(self):
        global _IDLE
        _IDLE = True

    def __exit__(self, *exc):
        global _IDLE
        _IDLE = False


class GraphOp:
    def __init__(
        self, name, shape_infer, eager_fn=None, shm_fn=None, *, capture_scalar_args=None
    ):
        self.name = name
        self.shape_infer = shape_infer
        self.eager_fn = eager_fn
        self.shm_fn = shm_fn
        self.capture_scalar_args = capture_scalar_args

    def __call__(self, *args, **kwargs):
        profile_name = kwargs.pop("profile_name", "")
        if is_capturing():
            if _DEBUG and not _IDLE:
                print(f"[capture] {self.name}", flush=True)
            # Explicit registered ops already declare their full computation.
            # Do not record placeholder allocations inside their shape adapter.
            if suppress_adapter_dispatch():
                with torch._C._DisableTorchDispatch():
                    return self._capture(args, kwargs, profile_name)
            return self._capture(args, kwargs, profile_name)
        if self.eager_fn:
            if _DEBUG and not _IDLE:
                print(f"[eager] {self.name}", flush=True)
            return self.eager_fn(*args, **kwargs)
        raise RuntimeError("Op not available outside capture graph")

    def _capture(self, args, kwargs, profile_name):
        tensor_args = [a for a in args if isinstance(a, torch.Tensor) or a is None]
        non_tensor_args = [a for a in args if not isinstance(a, torch.Tensor) and a is not None]

        inputs = [
            lookup_or_register(t, idx=i, where=self.name)
            for i, t in enumerate(tensor_args)
        ]

        out_infos = self.shape_infer(*args, **kwargs)
        if not isinstance(out_infos, list):
            out_infos = [out_infos]

        output_tensors = []
        for info in out_infos:
            if isinstance(info, tuple):
                if len(info) == 3:
                    shape, dtype, _ = info
                else:
                    shape, dtype = info
            else:
                shape, dtype = info, tensor_args[0].dtype
            if any(s == 0 for s in shape):
                out = torch.empty(1, dtype=dtype)[:0].view(shape)
            else:
                out = torch.empty(shape, dtype=dtype)
            output_tensors.append(out)

        # shm_fn receives the kernel-expanded args:
        # input tensors, then output tensors, then scalar args.
        shm_ids = set()
        if self.shm_fn is not None:
            shm_tensors = self.shm_fn(
                *tensor_args, *output_tensors, *non_tensor_args, **kwargs) or []
            for t in shm_tensors:
                # A shm_fn written in the op's signature order binds scalars to
                # tensor parameters and returns them here; nothing is upgraded
                # then and the replay dies in the collective's eager fallback
                # ("Not enough shared memory"). Fail at capture instead.
                if t is not None and not isinstance(t, torch.Tensor):
                    raise TypeError(
                        f"{self.name}: shm_fn must return tensors, got "
                        f"{type(t).__name__}. It is called with (tensor args, "
                        f"output tensors, scalar args), not in the op's "
                        f"signature order."
                    )
            shm_ids = {id(t) for t in shm_tensors if t is not None}

        outputs = []
        for out, info in zip(output_tensors, out_infos):
            memory_type = 'shm' if id(out) in shm_ids else 'regular'
            alignment = info[2] if isinstance(info, tuple) and len(info) == 3 else 0
            vid, so = register_output(out, memory_type=memory_type, alignment=alignment)
            outputs.append((vid, so))

        for t in tensor_args:
            if t is not None and id(t) in shm_ids:
                upgrade_storage_memory_type(t)

        # Shape-only parameters and keyword/default values may not match the
        # native kernel's scalar signature. Let those adapters specify exactly
        # which scalars replay must receive, leaving shape inference unchanged.
        if self.capture_scalar_args is not None:
            scalar_args = self.capture_scalar_args(*args, **kwargs)
        else:
            # Positional scalars keep the legacy record-all-types semantics
            # and only cover what the call site actually passed: shape_infer
            # defaults (e.g. alloc_buffer's alignment=0) never reach the
            # kernel call, so injecting them would pollute the recorded
            # scalar_args and the plan key.
            scalar_args = non_tensor_args
            if kwargs:
                # Scalar args passed by keyword would otherwise be silently
                # dropped (non_tensor_args only sees positional args) and
                # replay would receive an empty/garbled scalar list. Bind the
                # call against the shape_infer signature so kwarg scalars are
                # recorded in the kernel's parameter order.
                # Only C++-supported scalar types are recorded (bool/int/
                # float/str); non-scalar kwargs (e.g. torch.dtype for
                # alloc_buffer) keep the legacy drop semantics.
                sig = inspect.signature(self.shape_infer)
                bound = sig.bind(*args, **kwargs)
                # No apply_defaults(): shape_infer defaults never reach the
                # kernel call (ops needing one declare capture_scalar_args).
                # Append only kwarg-provided scalars, in parameter order;
                # positional scalars keep the legacy all-types semantics.
                scalar_args = scalar_args + [
                    v for name, v in bound.arguments.items()
                    if name in kwargs
                    and isinstance(v, (bool, int, float, str))
                ]
        record_op(self.name, inputs, outputs, scalar_args, profile_name)

        if len(output_tensors) == 1:
            return output_tensors[0]
        return tuple(output_tensors)


def _alloc_aligned(shape, dtype, alignment):
    """Allocate a tensor whose data_ptr is ``alignment``-byte aligned.

    Eager path only (adapters.py eager_fn): in eager mode the tensor is the
    real execution buffer, so alignment must be done at allocation time.
    Never use during capture — see the note in GraphOp._capture.
    Over-allocates by ``alignment`` bytes and slices to the aligned offset,
    so it works on any allocator (plain torch.empty, caching allocator).
    The extra bytes are bounded by ``alignment`` per allocation.
    """
    numel = 1
    for s in shape:
        numel *= s
    nbytes = numel * torch.empty((), dtype=dtype).element_size()
    base = torch.empty(nbytes + alignment, dtype=torch.uint8)
    off = (alignment - (base.data_ptr() % alignment)) % alignment
    return base[off : off + nbytes].view(dtype).view(shape)


class _Ops:
    def __getattr__(self, name):
        op = _registry.get(name)
        if op is None:
            raise AttributeError(f"op '{name}' not registered")
        return op

    def allreduce(self, tensor, profile_name="shm_allreduce_kunpeng"):
        """Dispatch the TP allreduce between shm and RDMA entries.

        SGLANG_KUNPENG_RDMA_ALLREDUCE=1 selects the RDMA graph op while
        keeping the caller's @site tag, e.g.
        ``shm_allreduce_kunpeng@row_parallel_linear`` becomes
        ``shm_rdma_allreduce_kunpeng@row_parallel_linear`` in profiles.
        """
        rdma = os.environ.get("SGLANG_KUNPENG_RDMA_ALLREDUCE") == "1"
        shm_name = "shm_allreduce_kunpeng"
        rdma_name = "shm_rdma_allreduce_kunpeng"
        name = profile_name or shm_name
        if name.startswith(shm_name):
            name = (rdma_name if rdma else shm_name) + name[len(shm_name):]
        op = self.shm_rdma_allreduce_kunpeng if rdma else self.shm_allreduce_kunpeng
        op(tensor, profile_name=name)
        return tensor


_registry = {}


def register_op(
    name, shape_infer, eager_fn=None, shm_fn=None, *, capture_scalar_args=None
):
    op = GraphOp(
        name, shape_infer, eager_fn, shm_fn, capture_scalar_args=capture_scalar_args
    )
    _registry[name] = op


ops = _Ops()
