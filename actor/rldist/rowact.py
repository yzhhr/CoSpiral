"""Policy from packed rows (step B of the main-run actor): the learner's flat forward (lean front end, fused trunk, no padding tokens) without
gradients, one CUDA graph per capacity class. Rows come from rowexp step A (or are merged per-seat records); same collate code as the learner."""
from __future__ import annotations

import json
import os
import time
from collections import OrderedDict
from dataclasses import astuple, dataclass
from typing import Any

import numpy as np
import torch
from spire.tokenize import BatchShape

LENS = (64, 128, 192, 384, 512)  # longest sample: only the masks and the packed attention's loop bound depend on it; longer: steps of 256
NTS = (512, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768)  # token rows
ROUND = (16, 1, 8, 256, 256, 512, 1, 1, 256, 4096, 4096, 1, 32, 256)
SKIP = ("f_f2p", "f_p2f")
DT = {np.int32: torch.int32, np.uint16: torch.int16, np.int16: torch.int16, np.bool_: torch.bool, np.float32: torch.float32}


@dataclass(frozen=True)
class FlatShape(BatchShape):  # as rowflat.FlatShape
    nt: int = 0
    na: int = 0
    nf: int = 0
    ni: int = 0
    ncap: int = 0
    nx: int = 0
    nu: int = 0


def up(x: Any, a: int) -> int:
    return -(-int(x) // a) * a


def len_cap(x: float) -> int:
    """Length class of a longest sample of x tokens. There is no upper limit: a long state may never stop the server."""
    return next((t for t in LENS if t >= x), None) or up(np.ceil(x), 256)


class Stage:
    __slots__ = ("buf", "arr", "out", "event", "n", "shape")


class RowPolicy:
    def __init__(self, net: Any, codec: Any, width: int, caps_file: str = "", head: float = 1.3, compiled: bool = True) -> None:
        import frontv2
        import trunk32
        self.net, self.codec, self.width, self.head, self.caps_file = net, codec, width, head, caps_file
        self.dev = next(net.parameters()).device
        if getattr(net, "fused", None) is None:
            frontv2.fuse(net, trunk32.trunk_cls(net))
        net.fused.skip_cast = True
        net.requires_grad_(False)
        H = ("h", "c", "P_act", "post_g", "act_rel", "off", "has", "t0", "asid", "a2f", "take")
        front = lambda x, pre: {q: v for q, v in frontv2.front_stage(net, x, _pre=pre).items() if q in H}  # noqa: E731
        head_ = lambda x, st, h: frontv2.head_stage(net, x, st, h)[0]  # noqa: E731
        if compiled:
            kw: dict[str, Any] = dict(dynamic=True, options={"triton.persistent_reductions": False})
            front, head_ = torch.compile(front, **kw), torch.compile(head_, **kw)

        def fwd(v: dict[str, Any]) -> Any:
            pre = {q: (v[q].view(torch.bfloat16) if q == "kval_f" else v[q]) for q in v if q[:2] in ("k_", "f_") or q[:4] in ("kadr", "kval")}
            st = front(v, pre)
            o = head_(v, st, frontv2.trunk_stage(net, v, st))
            return torch.cat([o["logits"].float(), o["value"].float()[:, None]], 1)
        self.fwd = fwd
        self.caps: dict[tuple[int, int], FlatShape] = {}
        self.graphs: OrderedDict[FlatShape, tuple[Any, Any, Any]] = OrderedDict()
        self.free: dict[FlatShape, list[Stage]] = {}
        self.pool = torch.cuda.graph_pool_handle()
        # own stream: the matmuls of this step overlap with step A's small kernels (separate graphs, buffers and memory pools)
        self.stream = torch.cuda.Stream(self.dev) if os.environ.get("RL_ACT_B_STREAM", "1") == "1" else None
        self.captures = 0
        self.fill_ns = 0
        if caps_file and os.path.exists(caps_file):
            for t in json.load(open(caps_file)):
                s = FlatShape(*t)
                if s.tokens == len_cap(s.tokens) and s.nt in NTS:
                    self.caps[(s.tokens, s.nt)] = s

    def adopted(self) -> None:
        """After new weights were copied in: refresh the trunk's bf16 mirrors (the graphs read those)."""
        self.net.fused.cast(True)

    # ---------------------------------------------------------------- shapes
    def shape(self, rb: Any, idx: np.ndarray, ban: np.ndarray | None) -> tuple[FlatShape, Any]:
        import lean
        n = rb.n[idx]
        s, m = n.sum(0), n.max(0)
        u = lean.uid(rb, idx)
        nb = 0 if ban is None else 2 * int((ban > 0).sum())
        nt = next((t for t in NTS if t > s[4]), None) or up(s[4] + 1, 8192)
        T = len_cap(max(int(m[4]), (nt - int(s[4])) / 120))  # spare rows are covered by at most 128 filler sequences of T
        nat = (len(idx) + 1, T, int(m[7]), int(s[5]), int(s[6]), int(s[8]), 0, nt, int(s[7]), int(s[0]), int(s[2]) + nb, nt, int(s[9]), int(u[1]))
        cur = self.caps.get((T, nt))
        if cur is not None and all(a >= b for a, b in zip(astuple(cur), nat)):
            return cur, u
        if os.environ.get("RL_SHAPE_FIT", "0") == "1":  # no capture while a captured class takes the batch
            ok = [c for c in self.graphs if all(a >= b for a, b in zip(astuple(c), nat)) and c.nt - s[4] <= 120 * c.tokens]
            if ok:
                return min(ok, key=lambda c: (c.nt, c.tokens)), u
        lo = (0, 0, 16, 64, 64, 64, 0, 0, 64, 0, 0, 0, 32, 64)
        h = [1 if i in (1, 2, 6, 7, 11) else self.head for i in range(14)]
        w = [max(up(x * f, a), b) for x, f, a, b in zip(nat, h, ROUND, lo)]
        w[2] = 1 << max(4, (w[2] - 1).bit_length())
        if cur is not None:  # only what does not fit grows
            w = [c if c >= x else max(c, y) for c, x, y in zip(astuple(cur), nat, w)]
            self.graphs.pop(cur, None)
            self.free.pop(cur, None)
        self.caps[(T, nt)] = sh = FlatShape(*w)
        return sh, u

    def save_caps(self) -> None:
        if self.caps_file:
            tmp = f"{self.caps_file}.{os.getpid()}"
            with open(tmp, "w") as f:
                json.dump([list(astuple(s)) for s in self.caps.values()], f)
            os.replace(tmp, self.caps_file)

    def layout(self, sh: FlatShape) -> tuple[dict[str, Any], int]:
        import lean
        import spire.model as SM
        base = SM.batch_field_shapes(sh, self.width, 0, random_ban_input=True)
        dts = dict(SM.BATCH_FIELDS)
        out: dict[str, Any] = {}
        off = 0
        spec = {k: (base[k], dts[k]) for k in ("cond", "history", "tok_mask", "act_mask", "kid_mask", "var_mask")}
        spec["ban_card_ids"] = (base["ban_card_ids"], torch.int16)
        for k, (shp, dt) in lean.spec(self.codec, sh, sh.nf, sh.ni, (sh.nt, sh.na), sh.nu).items():
            if k not in SKIP:
                spec[k] = (shp, DT[dt])
        for k, (shp, dt) in spec.items():
            out[k] = (off, tuple(shp), dt)
            off += up(int(np.prod(shp)) * torch.empty((), dtype=dt).element_size(), 64)
        return out, off

    # ---------------------------------------------------------------- one launch
    def fill(self, rb: Any, idx: np.ndarray, sh: FlatShape, u: Any, cond: np.ndarray, hist: np.ndarray, ban: np.ndarray | None, a: dict[str, np.ndarray]) -> None:
        import lean
        b = len(idx)
        c = np.zeros((sh.batch, 4), np.int64)
        c[:b] = rb.n[idx][:, 4:8]
        for k, v in (("cond", cond), ("history", hist), ("ban_card_ids", 0 if ban is None else ban)):
            a[k][:b] = v
            a[k][b:] = 0
        a["tok_mask"][:] = np.arange(sh.tokens) < c[:, :1]
        a["tok_mask"][b:, 0] = True
        a["act_mask"][:] = np.arange(sh.actions) < c[:, 3:]
        a["kid_mask"][:] = np.arange(sh.kids) < c[:, 1].sum()
        a["var_mask"][:] = np.arange(sh.vars) < c[:, 2].sum()
        k = {q: (a[q].view(np.uint16) if q == "kval_f" else a[q]) for q in a if q[:2] in ("k_", "f_") or q[:4] in ("kadr", "kval")}
        for q in SKIP:
            k[q] = np.zeros(sh.nt if q == "f_f2p" else sh.batch * sh.tokens, np.int32)

        class Blk:  # what lean.bans reads
            ban_cards = None
        if ban is not None:
            Blk.ban_cards = np.zeros((len(rb), ban.shape[1]), ban.dtype)
            Blk.ban_cards[idx] = ban
        lean.collate(self.codec, rb, idx, sh, k, (sh.nt, sh.na), sh.nu, u, Blk)

    def launch(self, *a: Any) -> Stage:
        with torch.cuda.stream(self.stream):  # None: no change
            return self._launch(*a)

    def _launch(self, rb: Any, idx: np.ndarray, cond: np.ndarray, hist: np.ndarray, ban: np.ndarray | None) -> Stage:
        """cond, hist, ban: rows of the samples idx. Returns a stage; out[:n] = logits | value after its event."""
        from spire.model import packed_views
        t0 = time.perf_counter_ns()
        idx = np.asarray(idx, np.int64)
        sh, u = self.shape(rb, idx, ban)
        fl = self.free.setdefault(sh, [])
        if fl:
            st = fl.pop()
        else:
            lay, size = self.layout(sh)
            st = Stage()
            st.shape, st.buf = sh, torch.empty(size, dtype=torch.uint8, pin_memory=True)
            st.arr = {k: v.numpy() for k, v in packed_views(st.buf, lay).items()}
            st.out, st.event = torch.empty((sh.batch, sh.actions + 1), pin_memory=True), torch.cuda.Event(blocking=True)
        self.fill(rb, idx, sh, u, cond, hist, ban, st.arr)
        self.fill_ns += time.perf_counter_ns() - t0
        st.n = len(idx)
        g = self.graphs.get(sh)
        if g is None:
            g = self._capture(sh, st.buf)
        else:
            self.graphs.move_to_end(sh)
            g[1].copy_(st.buf, non_blocking=True)
        g[0].replay()
        st.out.copy_(g[2], non_blocking=True)
        st.event.record()
        return st

    def warm(self, *a: Any) -> None:
        with torch.cuda.stream(self.stream):
            self._warm(*a)

    def _warm(self, rb: Any, cond: np.ndarray, hist: np.ndarray) -> None:
        """Capture every known capacity class now, from the shortest sample (a graph depends on the capacities only)."""
        import lean
        from spire.model import packed_views
        t0, ix = time.time(), np.array([int(np.argmin(rb.n[:, 4]))])
        u = lean.uid(rb, ix)
        for sh in sorted(self.caps.values(), key=lambda s: -s.nt):
            if sh in self.graphs or sh.tokens < rb.n[ix[0], 4] or sh.nt - rb.n[ix[0], 4] > 120 * sh.tokens:  # (at most EXTRA filler sequences cover spare rows)
                continue
            lay, size = self.layout(sh)
            buf = torch.empty(size, dtype=torch.uint8, pin_memory=True)
            self.fill(rb, ix, sh, u, cond[ix], hist[ix], None, {k: v.numpy() for k, v in packed_views(buf, lay).items()})
            self._capture(sh, buf)
        torch.cuda.synchronize()
        print(f"[rowact] warm-up: {len(self.graphs)} graphs in {time.time() - t0:.1f}s", flush=True)

    def release(self, st: Stage) -> None:
        if st.shape in self.graphs:
            self.free.setdefault(st.shape, []).append(st)

    @torch.no_grad()
    def _capture(self, sh: FlatShape, host: Any) -> tuple[Any, Any, Any]:
        from spire.model import CAPTURE_LOCK, packed_views
        with CAPTURE_LOCK:
            buf = host.to(self.dev)
            v = packed_views(buf, self.layout(sh)[0])
            amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)  # noqa: E731
            cur = torch.cuda.current_stream(self.dev)
            side = torch.cuda.Stream(self.dev)
            side.wait_stream(cur)
            with torch.cuda.stream(side), amp():
                for _ in range(2):
                    self.fwd(v)
            cur.wait_stream(side)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool, capture_error_mode="thread_local"), amp():
                out = self.fwd(v)
        self.graphs[sh] = r = (g, buf, out)
        self.captures += 1
        while len(self.graphs) > 160:
            self.free.pop(self.graphs.popitem(last=False)[0], None)
        return r
