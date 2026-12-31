"""Is what the cards exchange intact?  Direct GPU-to-GPU copies can be corrupted silently while
host copies are fine: part of every gradient is then lost and nothing crashes. This module tests them in the learner process (before the model is built, right before a take-over, and
small copies while training).

:func:`check_cards` tests every ordered pair of cards against patterns made on the host. :func:`same_params` compares
the replicas' parameters with the learner's. :class:`Signs` reads the per-update metrics (host arithmetic, replayable
on a metrics.jsonl). A failure raises :class:`StateCorrupt`: the learner stops and saves nothing
(spire.train.learner_main).

Command: ``python integrity.py`` exits 0 (good) or 3."""
from __future__ import annotations

import contextlib
import math
import os
import socket
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Sequence

import torch

SIZES = (64, 4096, 1 << 20, 64 << 20)  # bytes


class StateCorrupt(RuntimeError):
    """The learner's state cannot be trusted: stop, save nothing."""


def bad_pairs(devices: Sequence[Any], sizes: Sequence[int] = SIZES, rounds: int = 3) -> list[dict[str, Any]]:
    """Copies that arrived wrong: each ordered pair alone, then all pairs at once (as a learner step does)."""
    dev = [torch.device(d) for d in devices]
    pairs = [(i, j) for i in range(len(dev)) for j in range(len(dev)) if i != j]
    bad: list[dict[str, Any]] = []
    gen = torch.Generator().manual_seed(time.time_ns() & 0x7FFFFFFF)
    fake = os.environ.get("RL_TEST_P2P_BAD") == "1"  # tests: a wrong word in every copy

    def look(o: torch.Tensor, want: torch.Tensor, src: str, dst: str, how: str) -> None:
        c = o.cpu()
        if fake and src != "host":
            c[0] ^= 1
        if not torch.equal(c, want):
            bad.append({"src": src, "dst": dst, "bytes": 4 * want.numel(), "how": how,
                        "wrong": round(float((c != want).float().mean()), 6)})

    def sync() -> None:
        for d in dev:
            if d.type == "cuda":
                torch.cuda.synchronize(d)

    for _ in range(rounds):
        for size in sizes:
            n = max(1, size // 4)
            host = [torch.randint(-2 ** 31, 2 ** 31 - 1, (n,), dtype=torch.int32, generator=gen) for _ in dev]
            src = [h.to(d) for h, d in zip(host, dev)]
            for i, s in enumerate(src):
                look(s, host[i], "host", str(dev[i]), "host round trip")
            for together in (False, True):
                out = {(i, j): torch.full((n,), 0x5A5A5A5A, dtype=torch.int32, device=dev[j]) for i, j in pairs}
                sync()
                for (i, j), o in out.items():
                    o.copy_(src[i], non_blocking=together)
                    if not together:
                        look(o, host[i], str(dev[i]), str(dev[j]), "alone")
                if together:
                    sync()
                    for (i, j), o in out.items():
                        look(o, host[i], str(dev[i]), str(dev[j]), "all at once")
    return bad


def on_bad_machine(run_dir: Path | None) -> None:
    """Hook for your own handling of a bad machine; does nothing here."""


def check_cards(devices: Sequence[Any], when: str, run_dir: Path | None = None, sizes: Sequence[int] = SIZES,
                rounds: int = 3, quiet: bool = False) -> None:
    devices = list(devices)
    if len(devices) < 2:
        return
    t = time.perf_counter()
    bad = bad_pairs(devices, sizes, rounds)
    host = socket.gethostname()
    if bad:
        why = f"node {host} corrupts GPU copies ({when}): {len(bad)} wrong, first {bad[0]}. Do not train on this machine"
        print("[integrity] P2PCHECK FAIL", why, flush=True)
        on_bad_machine(run_dir)
        raise StateCorrupt(why)
    if not quiet:
        print(f"[integrity] P2PCHECK PASS {host} {when}: {len(devices)} cards, {time.perf_counter() - t:.1f} s", flush=True)


@torch.no_grad()
def _checksum(ps: Sequence[torch.Tensor]) -> torch.Tensor:
    x = torch.cat([p.detach().reshape(-1) for p in ps]).view(torch.int32).long()
    return (x * (torch.arange(x.numel(), device=x.device) % 65521 + 1)).sum()  # wraps; depends on the position


def same_params(replica: Any) -> list[str]:
    """Replica cards whose parameters are not bit-identical to the learner's (sums compared on the host)."""
    a = _checksum(replica.params_a)
    bs = []
    for w in replica.workers:
        with torch.cuda.device(w.device) if w.device.type == "cuda" else contextlib.nullcontext():
            bs.append(_checksum(w.params_b))
    want = int(a.cpu())
    return [str(w.device) for w, b in zip(replica.workers, bs) if int(b.cpu()) != want]


class Signs:
    """Metrics that no healthy update shows. Checked on recorded metrics: no rule fires in clean updates, and
    ``more samples than the host sent`` alone finds nearly all corrupted ones."""

    KEEP, MIN = 300, 20
    IMPOSSIBLE = ("NONE", "CONFIRM", "TERMINAL")  # kinds that are never a trained decision
    LOSSES = {"loss_uniform_ce": 0.02, "loss_hp": 0.05}  # never fires below this value

    def __init__(self) -> None:
        self.rows: dict[str, deque[float]] = {k: deque(maxlen=self.KEEP) for k in self.LOSSES}

    def state(self) -> dict[str, list[float]]:
        return {k: list(v)[-60:] for k, v in self.rows.items()}

    def load(self, d: dict[str, Any] | None) -> None:
        for k, v in self.rows.items():
            v.clear()
            v.extend((d or {}).get(k, []))

    def check(self, m: dict[str, Any], epochs: int = 1, jump: float = 10.0) -> list[str]:
        why = []
        if (m.get("illegal_chosen") or 0) > 0:
            why.append(f"{m['illegal_chosen']} illegal chosen actions")
        dev = {k: v.get("samples") or 0 for k, v in (m.get("entropy_by_kind") or {}).items()}
        odd = [k for k in self.IMPOSSIBLE if k in dev]
        if odd:
            why.append(f"samples of impossible kinds {odd}")
        host = m.get("sample_counts_by_kind")
        if host:  # the cards cannot train more samples of a kind than the host gave them, whatever the mix is
            over = {k: [n, host.get(k, 0)] for k, n in dev.items() if k not in odd and n > epochs * host.get(k, 0) + 2}
            if over:
                why.append(f"more samples than the host sent [cards, host]: {over}")
        for k, floor in self.LOSSES.items():
            v = m.get(k)
            if v is None or not math.isfinite(v):
                continue
            r = sorted(self.rows[k])
            if len(r) >= self.MIN and v > max(floor, jump * r[len(r) // 2]):
                why.append(f"{k} {v:.4g}, usual {r[len(r) // 2]:.4g}")
        if not why:
            for k in self.LOSSES:
                if m.get(k) is not None and math.isfinite(m[k]):
                    self.rows[k].append(float(m[k]))
        return why


if __name__ == "__main__":
    try:
        check_cards([f"cuda:{i}" for i in range(torch.cuda.device_count())], "command")
    except StateCorrupt:
        sys.exit(3)
