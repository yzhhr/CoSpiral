"""Opt-in CPU section timers of the learner's update loop (RL_LP_PROF=1; off: one global read per call site).

    t = lpprof.t0()
    ...
    lpprof.add("mb.opt", t)      # seconds since t into section "mb.opt" of the calling thread

:func:`take` returns and resets ``{thread name: {section: [seconds, count]}}``. Diagnostics only: nothing here
changes what the learner computes.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Any

ON = os.environ.get("RL_LP_PROF", "0") == "1"
_lock = threading.Lock()
_acc: dict[str, dict[str, list[float]]] = {}
_local = threading.local()


def t0() -> float:
    return time.perf_counter() if ON else 0.0


def _mine() -> dict[str, list[float]]:
    d = getattr(_local, "d", None)
    if d is None:
        d = {}
        with _lock:
            _acc[threading.current_thread().name] = d
        _local.d = d
    return d


def add(name: str, start: float) -> float:
    """Add ``now - start`` to section ``name``; returns now (chain sections without another clock read)."""
    if not ON:
        return 0.0
    now = time.perf_counter()
    e = _mine().setdefault(name, [0.0, 0])
    e[0] += now - start
    e[1] += 1
    return now


def take() -> dict[str, Any]:
    if not ON:
        return {}
    with _lock:
        out = {th: {k: [round(v[0], 4), v[1]] for k, v in sorted(d.items())} for th, d in _acc.items() if d}
        for d in _acc.values():
            d.clear()
    return out


SHAPES: list[tuple[int, int, int, int]] = []  # (device index, padded batch, tokens, real samples) per graph replay


def shape(dev: int, batch: int, tokens: int, real: int) -> None:
    if ON:
        SHAPES.append((dev, batch, tokens, real))


def take_shapes() -> list[tuple[int, int, int, int]]:
    out = SHAPES[:]
    SHAPES.clear()
    return out
