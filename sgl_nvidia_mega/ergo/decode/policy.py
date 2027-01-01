# SPDX-License-Identifier: Apache-2.0
"""Per-plan selection for native Ergo attention."""

from contextlib import contextmanager
from contextvars import ContextVar
from threading import RLock

planner = ContextVar("planner", default=None)
reducer = ContextVar("reducer", default=None)
_early = ContextVar("early", default=False)
_tag = ContextVar("tag", default="")
_LOCK = RLock()
_OPTIONS = {"planner": planner, "reducer": reducer, "early": _early, "tag": _tag}


def active():
    return _early.get()


@contextmanager
def plan_with(**options):
    from .launch import get_compiled_decode, resolve_decode_launch_spec

    with _LOCK:
        get_compiled_decode.cache_clear()
        resolve_decode_launch_spec.cache_clear()
        tokens = [(_OPTIONS[k], _OPTIONS[k].set(value)) for k, value in options.items()]
        try:
            yield
        finally:
            for var, token in reversed(tokens):
                var.reset(token)
            get_compiled_decode.cache_clear()
            resolve_decode_launch_spec.cache_clear()


def build_and_load_attention_kernel(
    family, kind, spec, options, compile_fn, *, extra=()
):
    from flashinfer.attention.prims_ts.compile_cache import (
        build_and_load_attention_kernel as build,
    )

    variant = ("ergo-1", active(), _tag.get() if kind == "reducer" else "")
    return build(family, kind, spec, options, compile_fn, extra=(*extra, variant))
