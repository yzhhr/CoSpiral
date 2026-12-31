"""Actor-side feature extraction: the parameter-free features of the front end (``pre``) as packed nonzero rows.

The actor runs the same extractors for its own inference. With ``RL_ROWS_OUT=1`` it also packs the nonzero entries of
``pre`` per sample (inside its CUDA graph); they travel with the sample. With ``RL_ROWS_IN=1`` the learner rebuilds
``pre`` from them (one scatter per dtype) instead of extracting again. A micro-batch in which any sample has no rows
(older actor, other extractor version, over capacity) is extracted on the learner as before.

Entry: ``code`` uint32 = column id << 20 | row within the sample, ``val`` float32. Column ids number the columns of every
stored tensor of ``pre`` in the order of :data:`LEAVES`. Everything absent is 0. Tensors that only depend on the batch
layout (sample index of a row, padded raw table) are rebuilt on the learner (``derived``).

Row spaces: M entity rows, K kid rows, T tokens, A actions, G samples."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

OUT = os.environ.get("RL_ROWS_OUT", "0") == "1"
IN = os.environ.get("RL_ROWS_IN", "0") == "1"
VERSION = 1
ROW_BITS = 20
SINK = 256

_SPACE: dict[str, str] = {}
for _m, _s in (("relic.0", "MMMMM"), ("class.0", "MMMMMMMM"), ("tactical.0", "MMMMMMM"), ("cdm", "MMMMMMG"),
               ("fool", "MMG"), ("ct2", "MMMG"), ("pf1", "GM."), ("mo1", "MMMG"), ("cm1", "MAG"), ("cm2", "MAG"),
               ("ext_tok_kid", "...."), ("c5", "KKKKKKKKKKKK."), ("c6", "KKKKKK.kK"),
               ("oc1", "TT"), ("fc1", "TTTTTTTT"), ("dd1", "TTTTTT"), ("ic1", "TTTTTT"), ("ic2", "TTTTTTTT"),
               ("sc1", "TTTTTT"), ("sc2", "TTTT"), ("rc1", "TTTTTT"), ("nc1", "TTTTTT"), ("nc2", "TTTT")):
    for _i, _c in enumerate(_s):
        _SPACE[f"{_m}.{_i}"] = _c
for _m in ("relic.1", "class.1", "tactical.1"):
    _SPACE[_m] = "G"
# "." = derived from the batch layout; "k" = K rows whose value is a padded token index (stored as position + 1)
CRYSTAL = ("cm1", "cm2")


def flat(p: Any, pre: str = "") -> list[tuple[str, Tensor]]:
    if isinstance(p, Tensor):
        return [(pre, p)]
    it = p.items() if isinstance(p, dict) else enumerate(p)
    return [x for k, v in it if k != "fp" for x in flat(v, f"{pre}.{k}" if pre else str(k))]


def unflat(d: dict[str, Tensor]) -> dict[str, Any]:
    tree: dict[str, Any] = {}
    for k, v in d.items():
        t = tree
        *path, last = k.split(".")
        for q in path:
            t = t.setdefault(q, {})
        t[last] = v

    def fix(t: Any) -> Any:
        if not isinstance(t, dict):
            return t
        return tuple(fix(t[str(i)]) for i in range(len(t))) if "0" in t else {k: fix(v) for k, v in t.items()}
    return fix(tree)


class Spec:
    """The stored tensors: name, row space, width (0 = 1-D), dtype, first column id."""

    def __init__(self, pre: dict[str, Any]) -> None:
        leaves = flat(pre)
        bad = [n for n, _ in leaves if n not in _SPACE]
        if bad:
            raise RuntimeError(f"featrows: unknown feature tensors {bad}")
        self.names = [n for n, _ in leaves]
        self.leaves = [(n, _SPACE[n], 0 if x.dim() == 1 else int(x.shape[1]), x.dtype) for n, x in leaves
                       if _SPACE[n] != "."]
        self.col0 = np.cumsum([0] + [max(1, w) for _, _, w, _ in self.leaves])
        assert self.col0[-1] < 1 << (32 - ROW_BITS)
        h = hashlib.sha1(repr((VERSION, [(n, s, w, str(d)) for n, s, w, d in self.leaves])).encode())
        here = Path(__file__).resolve().parent
        for f in sorted(here.glob("*_v[0-9].py")) + sorted(here.glob("*_mech*.py")) + sorted(here.glob("calc*_inputs*.py")):
            h.update(f.read_bytes())
        self.tag = h.hexdigest()[:12]


def _rows_of(space: str, B: int, T: int, A: int, Nk: int, M: int) -> int:
    return {"M": M, "K": Nk, "k": Nk, "T": B * T, "A": B * A, "G": B}[space]


def bases(batch: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
    """First row of every sample in the spaces M, K, T, A, G (5, B), and the sample index of every M / K row (0 on
    padding). Samples are contiguous; a sample's first entity row is its token 0."""
    dest = batch["dest"]
    B, T = batch["tok_mask"].shape
    A, Nk, M = batch["act_mask"].shape[1], batch["kid_mask"].shape[0], dest.shape[0]
    dev, BT = dest.device, B * T
    first = (dest < BT) & (dest % T == 0)
    s = (first.cumsum(0) - 1).clamp_min(0)
    N = BT + Nk + batch["var_mask"].shape[0] + B * A
    real = dest < N
    am = torch.arange(M, device=dev)
    row0 = torch.zeros(B + 1, dtype=torch.long, device=dev).scatter(0, torch.where(first, dest // T, B), am)[:B]
    kid = (dest >= BT) & (dest < BT + Nk)
    s_k = torch.zeros(Nk + 1, dtype=torch.long, device=dev).scatter(0, torch.where(kid, dest - BT, Nk), s)[:Nk]
    nk = torch.zeros(B, dtype=torch.long, device=dev).index_add(0, s, kid.long())
    ab = torch.arange(B, device=dev)
    return torch.stack([row0, nk.cumsum(0) - nk, ab * T, ab * A, ab]), torch.where(real, s, 0), s_k * batch["kid_mask"]


_SP = {"M": 0, "K": 1, "k": 1, "T": 2, "A": 3, "G": 4}


class Table:
    """Per-shape device constants (built outside a graph capture)."""

    def __init__(self, spec: Spec, B: int, T: int, A: int, Nk: int, M: int, device: Any) -> None:
        self.spec = spec
        start, off = [], {}
        p = 0
        cols: list[tuple[int, int, int, int]] = []  # per column id: space, width, offset in its dtype's buffer, dtype index
        self.dts = sorted({d for *_, d in spec.leaves}, key=str)
        self.at: dict[str, tuple[int, int]] = {}
        for n, s, w, d in spec.leaves:
            r, w1 = _rows_of(s, B, T, A, Nk, M), max(1, w)
            o = off.get(d, 0)
            start.append(p)
            p += r * w1
            self.at[n] = (o, r)
            cols += [(_SP[s], w1, o + c, self.dts.index(d)) for c in range(w1)]
            off[d] = o + r * w1
        self.size = {d: off[d] for d in self.dts}
        self.total = p
        t = lambda v: torch.tensor(v, dtype=torch.long, device=device)  # noqa: E731
        self.start = t(start + [p])
        self.width = t([max(1, w) for _, _, w, _ in spec.leaves])
        self.space = t([_SP[s] for _, s, _, _ in spec.leaves])
        self.is_tok = t([int(s == "k") for _, s, _, _ in spec.leaves])
        self.col0 = t(spec.col0[:-1].tolist())
        self.c_space, self.c_width, self.c_off, self.c_dt = (t([c[i] for c in cols]) for i in range(4))
        self.cols = [c for c in cols]
        k = [i for i, (n, s, w, d) in enumerate(spec.leaves) if s == "k"]
        self.div = t([1, 1, T, A, 1])
        # row-major blocks per space (encode_cuda): the leaves of the space, their column ids, constant row -> sample / place
        self.groups = [[i for i, l in enumerate(spec.leaves) if _SP[l[1]] == q] for q in range(5)]
        self.cid = [torch.tensor([int(spec.col0[i]) + c for i in g for c in range(max(1, spec.leaves[i][2]))],
                                 dtype=torch.int32, device=device) for g in self.groups]
        ar = lambda n: torch.arange(n, device=device)  # noqa: E731
        self.rs = torch.cat([ar(B * T) // T, ar(B * A) // A, ar(B)])
        self.loc = torch.cat([ar(B * T) % T, ar(B * A) % A, ar(B) * 0])
        self.rows = (M, Nk, B * T, B * A, B)
        self.k_cols = t([int(spec.col0[i]) for i in k] or [-1])


def cap_for(B: int, T: int) -> int:  # noqa: N803
    """Entries of the actor's output buffer (measured per sample: p50 580, p99 1760, max 2080 at 224 tokens)."""
    return B * (10 * T + 600)


def to_host(e: dict[str, Tensor]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Synchronous copy (code, val, n); None if the entries did not fit."""
    total = int(e["total"])
    if total > len(e["code"]):
        return None
    return e["code"][:total].cpu().numpy().view(np.uint32), e["val"][:total].cpu().numpy(), e["n"].cpu().numpy()


def split(code: np.ndarray, val: np.ndarray, n: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    end = np.cumsum(n).tolist()
    return [(code[a:b], val[a:b]) for a, b in zip([0, *end], end)]


class Tap:
    """Packs the features inside an actor's inference graph (``CompiledSpireNet.rows_tap``)."""

    def __init__(self, full_ext: Any) -> None:
        self.ext = full_ext  # uncompiled extraction of every feature: the spec, and batches with a crystal cell
        self.spec: Spec | None = None
        self.tabs: dict[Any, Table] = {}

    def __call__(self, batch: dict[str, Tensor], pre: dict[str, Any] | None) -> dict[str, Tensor]:
        if pre is None:
            pre = self.ext(batch)
        if self.spec is None:
            self.spec = Spec(self.ext(batch))
        B, T = batch["tok_mask"].shape
        key = (B, T, batch["act_mask"].shape[1], batch["kid_mask"].shape[0], batch["dest"].shape[0])
        tab = self.tabs.get(key)
        if tab is None:  # built in the warm-up runs, before the capture
            tab = self.tabs[key] = Table(self.spec, *key, batch["dest"].device)
        return (encode_cuda if batch["dest"].is_cuda else encode)(tab, batch, pre, cap_for(B, T))


@torch.no_grad()
def encode(tab: Table, batch: dict[str, Tensor], pre: dict[str, Any], cap: int) -> dict[str, Tensor]:
    """Nonzero entries of ``pre`` ordered by sample: code (cap,) int64->int32 bits, val (cap,), n (B,), total ."""
    B, T = batch["tok_mask"].shape
    dev = batch["dest"].device
    have = dict(flat(pre))
    base, s_m, s_k = bases(batch)
    parts = []
    for n, s, w, d in tab.spec.leaves:
        x = have.get(n)
        o, r = tab.at[n]
        if x is None:  # crystal features of a batch without a crystal cell
            assert n.split(".")[0] in CRYSTAL, n
            x = torch.zeros((), device=dev).expand(r * max(1, w))
        elif s == "k":
            x = torch.where(have["c6.8"], x % T + 1, 0)  # token position + 1
        parts.append(x.reshape(-1).float())
    v = torch.cat(parts)
    sel = v != 0
    rank = sel.cumsum(0)
    total = rank[-1]
    pos_all = torch.arange(v.shape[0], device=dev)
    slot = torch.where(sel & (rank <= cap), rank - 1, cap + (pos_all & (SINK - 1)))
    pos = torch.zeros(cap + SINK, dtype=torch.long, device=dev).scatter(0, slot, pos_all)[:cap]
    ok = torch.arange(cap, device=dev) < total
    leaf = (torch.searchsorted(tab.start, pos, right=True) - 1).clamp(0, len(tab.spec.leaves) - 1)
    q, w = pos - tab.start[leaf], tab.width[leaf]
    row, col = q // w, q % w
    sp = tab.space[leaf]
    div = tab.div[sp]
    smp = torch.where(sp == 0, s_m[row.clamp_max(s_m.shape[0] - 1)],
                      torch.where(sp == 1, s_k[row.clamp_max(s_k.shape[0] - 1)], row // div))
    smp = torch.where(ok, smp, B)
    code = ((tab.col0[leaf] + col) << ROW_BITS) | (row - base[sp, smp.clamp_max(B - 1)])
    order = torch.argsort(smp, stable=True)
    n = torch.zeros(B + 1, dtype=torch.long, device=dev).index_add(0, smp, torch.ones_like(smp))[:B]
    return {"code": code[order].to(torch.int32), "val": v[pos][order], "n": n.to(torch.int32),
            "total": total.to(torch.int32)[None]}


@torch.no_grad()
def encode_cuda(tab: Table, batch: dict[str, Tensor], pre: dict[str, Any], cap: int) -> dict[str, Tensor]:
    """:func:`encode` with a few Triton kernels (the entries of a sample come in another order)."""
    from . import featrows_triton as ft
    B, T = batch["tok_mask"].shape
    dev = batch["dest"].device
    have = dict(flat(pre))
    base, s_m, s_k = bases(batch)
    M, Nk = tab.rows[:2]
    rs = torch.cat([s_m, s_k, tab.rs])
    loc = torch.cat([torch.arange(M, device=dev) - base[0][s_m], torch.arange(Nk, device=dev) - base[1][s_k], tab.loc]).int()
    R = len(rs)
    cnt = torch.empty(R, dtype=torch.int32, device=dev)
    dense, r0 = [], 0
    for q, g in enumerate(tab.groups):
        d = torch.empty((tab.rows[q], len(tab.cid[q])), dtype=torch.float32, device=dev)
        ft.gather(d, cnt[r0:r0 + tab.rows[q]],
                  [(max(1, tab.spec.leaves[i][2]), have.get(tab.spec.leaves[i][0]),
                    have["c6.8"] if tab.spec.leaves[i][1] == "k" else None) for i in g], T)
        dense.append((d, r0))
        r0 += tab.rows[q]
    order = torch.argsort(rs, stable=True)
    c = cnt[order].long()
    cs = c.cumsum(0)
    off = torch.zeros(R, dtype=torch.long, device=dev).scatter(0, order, cs - c).int()
    n = torch.zeros(B, dtype=torch.int32, device=dev).index_add(0, rs, cnt)
    code = torch.zeros(cap, dtype=torch.int32, device=dev)
    val = torch.zeros(cap, dtype=torch.float32, device=dev)
    for q, (d, a) in enumerate(dense):
        z = a + tab.rows[q]
        ft.emit(d, cnt[a:z], off[a:z], loc[a:z], tab.cid[q], code, val)
    return {"code": code, "val": val, "n": n, "total": cs[-1:].int()}


@torch.no_grad()
def decode(tab: Table, batch: dict[str, Tensor], code: Tensor, val: Tensor, n0: Tensor) -> dict[str, Any]:
    """``pre`` from the packed entries: ``n0`` (B + 1,) first entry of every sample (the last: their number)."""
    dest, types, raw = batch["dest"], batch["types"], batch["raw"]
    B, T = batch["tok_mask"].shape
    Nk = batch["kid_mask"].shape[0]
    BT, dev = B * T, dest.device
    N = BT + Nk + batch["var_mask"].shape[0] + batch["act_mask"].numel()
    base, s_m, s_k = bases(batch)
    i = torch.arange(code.shape[0], device=dev)
    s = torch.searchsorted(n0[1:], i, right=True, out_int32=False).clamp_max(B - 1)
    ok = i < n0[B]
    c = torch.where(ok, code.long() & 0xFFFFFFFF, 0)
    col, row = c >> ROW_BITS, c & ((1 << ROW_BITS) - 1)
    dst = tab.c_off[col] + (base[tab.c_space[col], s] + row) * tab.c_width[col]
    v = torch.where((col[:, None] == tab.k_cols).any(1), s * T + val - 1, val)
    dt = tab.c_dt[col]
    bufs = {}
    for j, d in enumerate(tab.dts):
        size = tab.size[d]
        at = torch.where(ok & (dt == j), dst, size + (i & (SINK - 1)))
        bufs[d] = torch.zeros(size + SINK, dtype=d, device=dev).scatter(0, at, v.to(d))
    out: dict[str, Tensor] = {}
    for name, _, w, d in tab.spec.leaves:
        o, r = tab.at[name]
        x = bufs[d][o:o + r * max(1, w)]
        out[name] = x.view(r, w) if w else x
    ft = types.new_zeros(N + 2).index_copy(0, dest, types)
    fr = raw.new_zeros(N + 2, raw.shape[1]).index_copy(0, dest, raw)
    der = {"ext_tok_kid.0": ft[:BT], "ext_tok_kid.1": fr[:BT], "ext_tok_kid.2": ft[BT:BT + Nk],
           "ext_tok_kid.3": fr[BT:BT + Nk], "pf1.2": s_m, "c5.12": s_k, "c6.6": s_k}
    return unflat({k: out[k] if k in out else der[k] for k in tab.spec.names})
