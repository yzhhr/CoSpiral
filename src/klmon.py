"""Breakdown monitor and KL learning-rate rule (host arithmetic only)."""
from __future__ import annotations

import math
import time
from collections import deque
from typing import Any

import numpy as np

SIGNALS = ("approx_kl", "clipfrac", "explained_variance", "entropy_base_combat", "entropy_base", "grad_norm", "loss_v")


def _med(v: list[float]) -> float | None:
    v = [x for x in v if x is not None and math.isfinite(x)]
    return float(np.median(v)) if v else None


class Monitor:
    """Alarms from the per-update metrics. Host arithmetic only; no torch (replayable on a metrics.jsonl)."""

    RECENT, KEEP, MIN_REF, CLEAR = 10, 300, 50, 50

    def __init__(self) -> None:
        self.rows: deque[dict[str, Any]] = deque(maxlen=self.KEEP)
        self.active: dict[str, dict[str, Any]] = {}
        self.skips = 0
        self.grace = 0

    def reset(self, grace: int = 0) -> None:
        self.rows.clear()
        self.active.clear()
        self.skips = 0
        self.grace = grace

    def check(self, u: int, m: dict[str, Any], g: dict[str, Any]) -> list[dict[str, Any]]:
        """This update's *new* alarms. ``active[kind]`` holds the ones that are on: ``since``, ``last``, ``why`` and the
        reference they are judged by (kept from their start, so that a collapse does not become the new normal)."""
        r = {k: (None if m.get(k) is None else float(m[k])) for k in SIGNALS}
        if m.get("early_stop"):  # an early-stopped update: its KL is of few minibatches, but a spike all the same
            r["early"] = 1.0
        self.rows.append(r)
        self.skips = self.skips + 1 if (m.get("nonfinite_skipped") or 0) > 0 else 0
        rows = list(self.rows)
        on: dict[str, str] = {}
        if self.skips >= g["skip_updates"]:
            on["nonfinite_skips"] = f"{self.skips} updates in a row skipped non-finite steps"
        if (m.get("illegal_chosen") or 0) > 0:
            on["illegal_actions"] = f"{m['illegal_chosen']} illegal actions in the batch"
        if self.grace > 0:
            self.grace -= 1
        elif len(rows) >= self.MIN_REF + self.RECENT:
            ref = {k: _med([x[k] for x in rows[:-self.RECENT]]) for k in SIGNALS}

            def rf(kind: str, k: str) -> float | None:
                return self.active[kind]["ref"] if kind in self.active else ref[k]

            def last(k: str, n: int) -> float | None:
                return _med([x[k] for x in rows[-n:]])

            def mean(k: str) -> float | None:
                v = [x[k] for x in rows[-self.RECENT:] if x[k] is not None and math.isfinite(x[k])]
                return float(np.mean(v)) if v else None

            kl, kr = last("approx_kl", 3), rf("kl_spike", "approx_kl")
            if kl is not None and kr is not None and kl > max(g["kl_spike_x"] * kr, g["kl_spike_abs"]):
                on["kl_spike"] = f"approx_kl {kl:.4g} (usual {kr:.4g})"
            cf = last("clipfrac", 3)
            if cf is not None and cf > g["clipfrac_max"]:
                on["clipfrac"] = f"clipfrac {cf:.3f} > {g['clipfrac_max']:g}"
            ev, er = mean("explained_variance"), rf("ev_drop", "explained_variance")
            if ev is not None and er is not None and er - ev > g["ev_drop"]:
                on["ev_drop"] = f"explained_variance {er:.3f} -> {ev:.3f}"
            ek = "entropy_base_combat" if ref["entropy_base_combat"] is not None else "entropy_base"
            en, nr = mean(ek), rf("entropy", ek)
            if en is not None and nr is not None and abs(en - nr) > g["ent_rel"] * max(abs(nr), 1e-9):
                on["entropy"] = f"{ek} {nr:.3f} -> {en:.3f}"
            gn, gr = last("grad_norm", 5), rf("grad_norm", "grad_norm")
            if gn is not None and gr is not None and gn > g["grad_x"] * max(gr, 1e-9):
                on["grad_norm"] = f"grad_norm {gr:.3g} -> {gn:.3g}"
            lv, lr_ = last("loss_v", 5), rf("value_loss", "loss_v")
            if lv is not None and lr_ is not None and lv > g["loss_v_x"] * max(lr_, 1e-9):
                on["value_loss"] = f"loss_v {lr_:.3g} -> {lv:.3g}"
        new = []
        src = {"kl_spike": "approx_kl", "ev_drop": "explained_variance", "grad_norm": "grad_norm", "value_loss": "loss_v",
               "entropy": "entropy_base_combat" if any(x["entropy_base_combat"] is not None for x in rows) else "entropy_base"}
        for k, why in on.items():
            if k not in self.active:
                self.active[k] = {"since": u, "t": time.time(), "ref": _med([x[src[k]] for x in rows[:-self.RECENT]]) if k in src else None}
                new.append({"kind": k, "why": why})
            self.active[k].update(last=u, why=why)
        for k in [k for k, a in self.active.items() if u - a["last"] >= self.CLEAR]:
            del self.active[k]
        return new


class Controller:
    """Bidirectional KL rule (Schulman / rl_games) on the learning-rate multiplier, one decision per ``every`` updates.

    Signal: the window's mean approx_kl, the distance of the present policy from the one that acted, whose age is the
    data's staleness (about 10 updates), plus the EMA's memory of 1 / (1 - ema_decay) minibatches (the previous run: about 200
    updates) when actors act with the EMA. approx_kl answers a rate change only after that time, so it is corrected to
    the value it settles at under the present rate: KL ~ (rate / rate averaged over that age)^2 for an increase, ^1 for
    a decrease (each the cautious side). A window in which the per-minibatch brake was
    active is never a reason to increase: its low KL is the brake's work."""

    def __init__(self) -> None:
        self.win: list[tuple[float, float]] = []
        self.sig: list[tuple[Any, Any]] = []
        self.lag: float | None = None  # the effective rate averaged over the behaviour policy's age

    def reset(self) -> None:
        self.win, self.sig = [], []

    def add(self, m: dict[str, Any], lr: float, decay: float | None) -> None:
        """``decay``: ema_decay when actors act with the EMA weights, None when with the online weights."""
        kl = m.get("approx_kl")
        scale = float(m.get("kl_lr_scale_mean") if m.get("kl_lr_scale_mean") is not None else 1.0)
        n = max(1, int(m.get("minibatches") or 1))
        eff = lr * scale
        age = max(1.0, float(m.get("staleness_mean") or 0.0)) + (0.0 if decay is None else 1.0 / ((1.0 - decay) * n))
        self.lag = eff if self.lag is None else eff + (self.lag - eff) * math.exp(-1.0 / age)
        if kl is not None and math.isfinite(kl):
            self.win.append((float(kl), scale))
            self.sig.append((m.get("explained_variance"), m.get("entropy_base_combat")))

    def decide(self, s: dict[str, Any], lr: float, may_rise: bool) -> dict[str, Any] | None:
        if len(self.win) < s["every"]:
            return None
        kl = float(np.mean([x[0] for x in self.win]))
        brake = float(np.mean([x[1] for x in self.win]))
        ev, en = (_mean([x[i] for x in self.sig]) for i in (0, 1))
        self.reset()
        r = lr * brake / self.lag if self.lag else 1.0
        up, down = kl * max(r, 1.0) ** 2, kl * r
        t = s["kl_target"]
        if down > 2 * t:
            d = "down"
        elif up < t / 2:
            d = "up" if brake >= s["guard"]["brake_min"] else "hold_brake"
            if d == "up" and not may_rise:
                d = "hold_frozen"
        else:
            d = "hold"
        return {"decision": d, "window_kl": kl, "settled_kl": up if r >= 1 else down, "brake": brake, "window_ev": ev,
                "window_ent_combat": en}


def _mean(v: list[Any]) -> float | None:
    v = [x for x in v if x is not None and math.isfinite(x)]
    return float(np.mean(v)) if v else None
