"""Qwen4 graph bindings for the rank's prebuilt NUMA image."""

import ctypes
import os
from functools import lru_cache


@lru_cache(None)
def native_path():
    """Bind the same rank-local module that owns the graph operators."""
    if os.getenv("SGLANG_KUNPENG_QWEN4") != "1":
        return None
    from sgl_kernel import common_ops

    return common_ops.__file__


@lru_cache(None)
def load_library(path):
    # Keep the CDLL alive for captured function pointers, including shared HC16/18.
    return ctypes.CDLL(path)


def register_dispatch(name, symbol):
    from sgl_kernel import graph_cpp

    info = graph_cpp.OpInfo()
    info.dispatch_fn = ctypes.cast(symbol, ctypes.c_void_p).value
    graph_cpp.GraphOpRegistry.instance().register_op(name, info)
