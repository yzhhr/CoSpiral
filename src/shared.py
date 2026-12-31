"""Split SpireNet forward into (a) a no-grad, weight-independent feature-extraction stage and (b) the learned
stage, so one batch's manual features are computed ONCE and fed to N students.

Reuses the repo's own split (spire.model.CompiledSpireNet._extract_all  ->  SpireNet._forward(batch, _pre=pre)),
but built eagerly (torch.compile replaced by identity), because inductor compilation of the macro_obs_v1
extractor fails on torch 2.11 ("sources must not be empty for symbol ...").

    ext = Extractor(any_student)              # holds no weights it uses; any student with the same switches works
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pre = ext(x)                          # stage (a), once per batch
    for net in students:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = forward_pre(net, x, pre)    # stage (b), with grad
"""
from __future__ import annotations
import contextlib
import torch
import spire.model as SM
from spire.model import FULL_FAST_FLAGS


@contextlib.contextmanager
def _no_compile():
    orig = torch.compile
    torch.compile = lambda fn=None, *a, **k: fn if fn is not None else (lambda f: f)
    try:
        yield
    finally:
        torch.compile = orig


@contextlib.contextmanager
def _safe_compile(log):
    """torch.compile each extractor piece (dynamic shapes); a piece whose compilation fails falls back to eager."""
    orig = torch.compile

    def tc(fn=None, *a, **k):
        if fn is None:
            return lambda f: tc(f, *a, **k)
        if isinstance(fn, torch.nn.Module):  # the learned core: never compiled here
            return fn
        cf = orig(fn, *a, **k)
        state = {"ok": True}

        def call(*args, **kw):
            if state["ok"]:
                try:
                    return cf(*args, **kw)
                except Exception as e:  # noqa: BLE001
                    state["ok"] = False
                    log.append((getattr(fn, "__name__", str(fn)), repr(e)[:200]))
            return fn(*args, **kw)
        return call
    torch.compile = tc
    try:
        yield
    finally:
        torch.compile = orig


class Extractor:
    def __init__(self, net: SM.SpireNet, compile: bool = False):
        self.compile_failures: list = []
        if compile:
            SM._configure_dynamo_no_duck()
        with (_safe_compile(self.compile_failures) if compile else _no_compile()):
            self.c = SM.CompiledSpireNet(net)

    @torch.no_grad()
    def __call__(self, batch, flags=FULL_FAST_FLAGS):
        return self.c._extract_all(batch, flags)


def forward_pre(net: SM.SpireNet, batch, pre, flags=FULL_FAST_FLAGS):
    return net._forward(batch, _pre=pre, flags=flags)[0]


def pre_nbytes(pre) -> int:
    n = 0
    def walk(v):
        nonlocal n
        if isinstance(v, torch.Tensor):
            n += v.numel() * v.element_size()
        elif isinstance(v, (list, tuple)):
            for u in v:
                walk(u)
        elif isinstance(v, dict):
            for u in v.values():
                walk(u)
    walk(pre)
    return n
