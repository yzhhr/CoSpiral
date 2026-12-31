"""Main-run acting in two GPU steps (RL_ACT_FLAT=1, with rldist.inferd / rowexp):
  A  extract + pack every frame; a decision where several seats may act sends one frame per acting seat (the host's per-seat calc frames)
  -  CPU: split the records, merge the seat records of one decision (perseat.merge_c, the learner's code)
  B  policy from the rows with the learner's padding-free forward (rowact.RowPolicy)
The merged row record is what the policy acted on and what travels with the segment. Crystal frames keep the one-pass path."""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from typing import Any

import numpy as np

from . import rowexp

ON = rowexp.ROWS and os.environ.get("RL_ACT_FLAT", "0") == "1"
D_CAP = int(os.environ.get("RL_INFER_FRAMES", "128"))  # decisions per slot
CLR = 4  # DECISION rows per decision
ST: dict[str, float] = {"dec": 0, "merged": 0, "seat_recs": 0, "no_calc": 0, "ns_split": 0, "ns_merge": 0, "ns_fill": 0, "ns_write": 0, "b_launches": 0,
                        "b_rows": 0, "b_tokens": 0, "b_slots": 0, "ns_extra": 0, "not_covered": 0, "ns_wait_a": 0}
LEN: dict[int, np.ndarray] = {}  # players -> decisions by tokens of the policy's input (last entry: that long or longer)
TRACE: list[tuple[int, int, str, float]] = []  # (round, thread, point, ms), RL_ACT_TRACE=1
TR = os.environ.get("RL_ACT_TRACE") == "1"


TR_AFTER = float(os.environ.get("RL_ACT_TRACE_AFTER", "0"))  # seconds after the first mark
_T0: list[float] = []
_GT: dict[int, list[Any]] = {}  # round -> [(point, event before, event after, padded size)]
_BASE: list[Any] = []


def note_len(n: np.ndarray, players: np.ndarray) -> None:
    for p in np.unique(players).tolist():
        h = LEN.setdefault(int(p), np.zeros(2049, np.int64))
        h += np.bincount(np.minimum(n[players == p], 2048), minlength=2049)


def len_report() -> dict[str, list[int]]:
    """players -> [decisions, p50, p99, p99.9, longest, decisions over 384 tokens] since the server started"""
    r = {}
    for p, h in sorted(LEN.items()):
        c = np.cumsum(h)
        r[str(p)] = [int(c[-1]), *(int(np.searchsorted(c, q * c[-1])) for q in (0.5, 0.99, 0.999)), int(np.flatnonzero(h)[-1]), int(h[385:].sum())]
    return r


def mark(rid: int, what: str) -> None:
    if TR and len(TRACE) < 400000:
        t = time.perf_counter_ns() / 1e6
        if not _T0:
            _T0.append(t)
        if t - _T0[0] >= TR_AFTER * 1e3:
            TRACE.append((rid, threading.get_ident(), what, t))


class gpu_span:
    """GPU time of what is launched inside, on ``stream`` (RL_ACT_TRACE=1 only)."""

    def __init__(self, rid: int, what: str, stream: Any) -> None:
        self.rid, self.what, self.stream, self.size = rid, what, stream, 0

    def __enter__(self) -> "gpu_span":
        if TR:
            import torch
            self.s = self.stream or torch.cuda.current_stream()
            if not _BASE:
                _BASE.append(torch.cuda.Event(enable_timing=True))
                _BASE[0].record(self.s)
                _BASE[0].synchronize()
            self.e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            self.e[0].record(self.s)
        return self

    def __exit__(self, *a: Any) -> None:
        if TR:
            self.e[1].record(self.s)
            _GT.setdefault(self.rid, []).append((self.what, *self.e, self.size))


def gpu_read(rid: int) -> None:
    """All launches of the round are done: their GPU start and end (ms after the base event)."""
    for what, a, b, size in _GT.pop(rid, ()):
        if len(TRACE) and len(TRACE) < 400000:
            b.synchronize()
            TRACE.append((rid, size, f"g{what}0", _BASE[0].elapsed_time(a)))
            TRACE.append((rid, size, f"g{what}1", _BASE[0].elapsed_time(b)))


MERGE_THREADS = int(os.environ.get("RL_ACT_MERGE_THREADS", "2"))


def fields(hist: int, ban: int) -> list[tuple[str, Any, tuple[int, ...]]]:
    """slot arrays by decision; dfs: first A-frame of the decision (its seat frames follow), dn: how many"""
    return [("dcond", np.int16, (D_CAP, 6)), ("dhist", np.int16, (D_CAP, hist)), ("dban", np.int16, (D_CAP, ban)), ("dfs", np.int32, (D_CAP,)),
            ("dn", np.int32, (D_CAP,)), ("dclr", np.int32, (D_CAP, CLR)), ("fseat", np.int32, (D_CAP * 4, 2))]


# --------------------------------------------------------------------------- client
def keep_frames(tok_cls: Any) -> None:
    """Tokenizer.encode_batch remembers the frames of its last few batches: the policy needs their per-seat calc frames."""
    if hasattr(tok_cls, "last_frames"):
        return
    enc0, last = tok_cls.encode_batch, deque(maxlen=4)  # type: ignore[var-annotated]

    def encode_batch(self: Any, frames: Any, *, sort: bool = False) -> Any:
        e = enc0(self, frames, sort=sort)
        last.append((e, list(frames) if e.order is None else [frames[i] for i in e.order.tolist()]))
        return e

    def last_frames(self: Any, enc: Any) -> list[Any]:
        for e, f in last:
            if e is enc:
                return f
        raise KeyError("frames of this batch are gone")
    tok_cls.encode_batch, tok_cls.last_frames = encode_batch, last_frames



class Expand:
    """Frames of a request: every decision's own frame, or the calc frames of its acting seats."""

    def __init__(self, tok: Any) -> None:
        rowexp.path()
        from spire.proto import GLOBAL_OFFSET
        from spire.schema import G, Kind, SeatCol
        from spire.tokenize import Ent
        import seatrows
        lay = tok.layout
        self.tok, self.seats_of = tok, seatrows.seats_of
        self.seat, self.s_col, self.acts = int(Ent.SEAT), lay.slot(Ent.SEAT, SeatCol.SEAT), lay.slot(Ent.SEAT, "acts")
        self.kind, self.crystal = lay.slot(Ent.GLOBAL, G.KIND), int(Kind.CRYSTAL)
        self.dec, self.d_col, self.g_word = int(Ent.DECISION), lay.slot(Ent.DECISION, G.ACTING_SEAT), GLOBAL_OFFSET // 4 + int(G.ACTING_SEAT)

    def __call__(self, enc: Any, lo: int, hi: int, frames: list[Any]) -> tuple[Any, dict[str, np.ndarray]]:
        """-> (EncodedBatch of the seat frames or None, per-decision tables). frames: the parsed TEAM frames lo:hi."""
        from spire.proto import parse_frame
        t0 = time.perf_counter_ns()
        r0, r1 = int(enc.row0[lo]), int(enc.row0[hi])
        n, row0 = hi - lo, np.asarray(enc.row0[lo:hi + 1]) - r0
        ty, raw = enc.types[r0:r1], enc.raw[r0:r1]
        r = np.flatnonzero(ty == self.seat)
        sid = np.searchsorted(row0, r, side="right") - 1
        k = (r - row0[sid] < enc.counts[lo + sid, 0]) & ((raw[r, self.acts] & 1) != 0)
        r, sid = r[k], sid[k]
        na = np.bincount(sid, minlength=n)
        na[raw[row0[:-1], self.kind] == self.crystal] = 1  # Crystal: one pass on the TEAM frame, as the learner packs it
        dn = np.where(na > 1, na, 1).astype(np.int32)
        clr = np.full((n, CLR), -1, np.int32)
        seat: list[tuple[int, int]] = []
        out: list[Any] = []
        for i, m in enumerate(na.tolist()):
            calc = self.seats_of(frames[i])
            if m < 2:
                continue
            a = int(row0[i])
            d = np.flatnonzero(ty[a:a + int(enc.counts[lo + i, 0])] == self.dec)
            assert len(d) <= CLR
            clr[i, :len(d)] = d
            for q in r[sid == i].tolist():
                s = int(raw[q, self.s_col])
                if calc is None:
                    ST["no_calc"] += 1
                w = np.frombuffer(frames[i].payload if calc is None else calc[s], np.int32).copy()
                w[self.g_word] = s
                out.append(parse_frame(w.tobytes()))
                seat.append((s, q - a))
        x = None
        if out:
            x = self.tok.encode_batch(out, sort=False)
            q = np.flatnonzero(x.types == self.seat)  # perseat.isolate: only its own seat acts
            own = np.repeat(np.array([s for s, _ in seat]), np.diff(x.row0))[q]
            q = q[x.raw[q, self.s_col] != own]
            x.raw[q, self.acts] &= ~1
        ST["ns_extra"] += time.perf_counter_ns() - t0
        return x, dict(dn=dn, dclr=clr, fseat=np.array(seat, np.int32).reshape(-1, 2))


def send(cl: Any, enc: Any, lo: int, hi: int, x: Any, t: dict[str, np.ndarray], msg: Any, consts: Any) -> tuple[int, int]:
    """Client.send for two-step requests: single frames and seat frames in decision order."""
    F_CAP, ROWS, E_CAP, A_CAP = consts
    if not cl.free:
        raise RuntimeError("no free inference slot (actor.max_inflight > RL_INFER_SLOTS)")
    n, dn = hi - lo, t["dn"]
    j, src = 0, []  # (batch, first frame, last frame): runs
    for i, m in enumerate(dn.tolist()):
        if m > 1:
            src.append((x, j, j + m))
            j += m
        elif src and src[-1][0] is enc and src[-1][2] == lo + i:
            src[-1] = (enc, src[-1][1], lo + i + 1)
        else:
            src.append((enc, lo + i, lo + i + 1))
    F = int(dn.sum())
    nr = sum(int(b.row0[v] - b.row0[u]) for b, u, v in src)
    ne = sum(int(b.edge0[v] - b.edge0[u]) for b, u, v in src)
    if n > D_CAP or F > F_CAP or nr > ROWS or ne > E_CAP:
        raise ValueError(f"inference request too large: {n} decisions, {F} frames, {nr} rows, {ne} edges")
    i = cl.free.popleft()
    s = cl.shm.slot[i]
    h = s["h"]
    A = max(8, -(-int(enc.counts[lo:hi, 3].max()) // 8) * 8)
    assert A <= A_CAP, A
    f = r = e = 0
    for b, u, v in src:
        m, a, c, a2, c2 = v - u, int(b.row0[u]), int(b.edge0[u]), int(b.row0[v]), int(b.edge0[v])
        s["counts"][f:f + m] = b.counts[u:v]
        s["nrow"][f:f + m], s["nedge"][f:f + m] = np.diff(b.row0[u:v + 1]), np.diff(b.edge0[u:v + 1])
        s["cond"][f:f + m], s["history"][f:f + m] = b.cond[u:v], b.history[u:v]
        s["types"][r:r + a2 - a], s["rel"][r:r + a2 - a], s["raw"][r:r + a2 - a] = b.types[a:a2], b.rel[a:a2], b.raw[a:a2]
        s["edges"][e:e + c2 - c] = b.edges[c:c2]
        f, r, e = f + m, r + a2 - a, e + c2 - c
    s["dcond"][:n], s["dhist"][:n], s["dn"][:n], s["dclr"][:n] = enc.cond[lo:hi], enc.history[lo:hi], dn, t["dclr"]
    s["dfs"][:n] = np.cumsum(dn) - dn
    if len(t["fseat"]):
        s["fseat"][:len(t["fseat"])] = t["fseat"]
    ban = enc.ban_cards is not None
    if ban:
        s["dban"][:n] = enc.ban_cards[lo:hi]
    h[1], h[2], h[3], h[4], h[8] = F, r, e, A, 0  # H_N, H_ROWS, H_EDGES, H_A, H_BAN (bans only matter to the policy: dban)
    h[9], h[10], h[11] = 0, n, int(ban)
    h[6] = time.perf_counter_ns()
    h[0] = 1
    os.write(cl.wfd, msg.pack(cl.cid, i))
    return i, A


# --------------------------------------------------------------------------- server
_lib: Any = None


def merge_many(rb: Any, recs: np.ndarray, off: np.ndarray, cand: np.ndarray, seat: np.ndarray, clr: np.ndarray, tcol: np.ndarray, c_kid: int, threads: int = 2) -> tuple[Any, int]:
    """Records recs[off[k]:off[k + 1]] of rb -> record k of the result: a copy, or the per-seat merge (perseat.merge_c). -> (RowBatch, cells not placed)"""
    global _lib
    import ctypes

    from packrows import NX, PARTS, RowBatch
    if _lib is None:
        _lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libmergemany.so"))
    I, w = ctypes.c_int64, {"tok": 2, "kid": 4, "var": 4, "act": 3, "edge": 3}
    c64 = lambda a: np.ascontiguousarray(a, np.int64)  # noqa: E731
    p = lambda a: ctypes.c_void_p(a.ctypes.data)  # noqa: E731
    n, nd = c64(rb.n), len(off) - 1
    st, ow = np.cumsum(n, 0) - n, n[:, 4:8].sum(1)
    ost, recs, off = np.cumsum(ow) - ow, c64(recs), c64(off)
    m, first = np.diff(off), n[recs[off[:-1]]]
    kid = first[:, 5] * m + np.where(m > 1, 512 * m, 0)
    cap = [*n[recs, :4].sum(0).tolist(), int(first[:, 4].sum()), int(kid.sum()), *first[:, 6:9].sum(0).tolist()]
    src = [np.ascontiguousarray(rb.a[q]) for q in PARTS]
    out = [np.empty((c, w[q]) if q in w else c, x.dtype) for q, c, x in zip(PARTS, cap, src)]
    own, on, tot = np.empty(int(first[:, 4].sum() + kid.sum() + first[:, 6:8].sum()), np.int8), np.zeros((nd, NX + 1), np.int64), np.zeros(11, np.int64)
    P = lambda l: (ctypes.c_void_p * len(l))(*(a.ctypes.data for a in l))  # noqa: E731
    cl, cand, seat, rown = c64(np.where(clr >= 0, clr.astype(np.int64) << 4 | 9, -1)), c64(cand), c64(seat), np.ascontiguousarray(rb.own)
    ncl = c64((clr >= 0).sum(1))
    rc = _lib.merge_many(I(nd), p(off), p(recs), p(n), p(st), p(ost), P(src), p(rown), p(cand), p(seat), p(tcol), I(c_kid), p(cl), p(ncl),
                         P(out), p(own), p(on), p(tot), I(threads))
    if rc:
        raise RuntimeError(f"per-seat merge: error {rc}")
    t = tot.tolist()
    return RowBatch({q: a[:t[j]] for j, (q, a) in enumerate(zip(PARTS, out))}, on, np.ones(nd, bool), rb.version, own[:t[9]]), t[10]


class Flat:
    """Second half of the server: per round, records -> merge -> policy from rows -> answers."""

    def __init__(self, srv: Any) -> None:
        import torch

        from .rowact import RowPolicy
        rowexp.path()
        import frontv2
        import perseat
        self.torch, self.srv, self.perseat = torch, srv, perseat
        front = srv.codec.front
        self.front, tc = front, frontv2.seat_ref_cols(front)
        self.tcol = np.full(2048, -1, np.int32)
        self.tcol[list(tc)] = list(tc.values())
        self.net = rowexp.build(*srv.build_args).to(srv.dev).eval()
        self.rp = RowPolicy(self.net, srv.codec, srv.tok.width, os.environ.get("RL_ACT_FLAT_CAPS", ""))
        self.src = srv.pol.net
        self.lk = threading.Lock()  # weights of step B: a launch sees one version
        self.version = -1
        core = srv.pol.runner.net._c_core
        dev = srv.dev

        def c_core(batch: Any, pre: Any, crit: Any, multi: Any, crystal: bool, *a: Any) -> Any:
            if crystal:
                return core(batch, pre, crit, multi, crystal, *a)
            B, A = batch["act_mask"].shape
            return dict(logits=torch.zeros((B, A), device=dev), value=torch.zeros(B, device=dev))
        object.__setattr__(srv.pol.runner.net, "_c_core", c_core)
        self.qa: deque[Any] = deque()
        self.qb: deque[Any] = deque()
        self.qc: deque[Any] = deque()
        self.ca, self.cb, self.cc = threading.Condition(), threading.Condition(), threading.Condition()
        self.warmed = False
        for f in (self._merge_loop, self._policy_loop, self._answer_loop):
            threading.Thread(target=self._guard, args=(f,), daemon=True, name=f.__name__).start()

    def adopt(self) -> None:
        """Main thread, after pol.refresh(): the same weights for step B."""
        torch = self.torch
        own = self.rp.stream
        if own is not None:  # after the copies into step A's net
            for q in (torch.cuda.current_stream(self.srv.dev), getattr(self.srv.pol, "stream", None)):
                if q is not None:
                    own.wait_stream(q)
        with self.lk, torch.no_grad(), torch.cuda.stream(own):
            dst, src = self.net.state_dict(keep_vars=True), self.src.state_dict()
            assert set(dst) == set(src), sorted(set(dst) ^ set(src))[:5]
            for k, v in dst.items():
                v.data.copy_(src[k])
            self.rp.adopted()
            self.version = self.srv.pol.version

    def _guard(self, f: Any) -> None:
        try:
            self.torch.cuda.set_device(self.srv.dev)
            f()
        except BaseException as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            self.srv.err = e
            os.write(self.srv.wake, b"\x01")

    def push(self, launches: list[Any], reqs: list[Any], of: np.ndarray, fr: np.ndarray) -> None:
        mark(id(reqs), "a_launched")
        with self.ca:
            self.qa.append((launches, reqs, of, fr))
            self.ca.notify()

    def _merge_loop(self) -> None:
        while not self.srv.stop.is_set():
            with self.ca:
                if not self.qa:
                    self.ca.wait(0.5)
                    continue
                job = self.qa.popleft()
            self._merge(*job)

    def _merge(self, launches: list[Any], reqs: list[Any], of: np.ndarray, fr: np.ndarray) -> None:
        """launches: (handle, counts, nedge, crystal, lo, staging pool), covering all frames of the round in order"""
        from packrows import RowBatch
        parts, crys, back = [], [], []
        mark(id(reqs), "m_start")
        for h, counts, nedge, crystal, lo, pool in launches:
            t = time.perf_counter_ns()
            h.event.synchronize()
            ST["ns_wait_a"] += time.perf_counter_ns() - t
            t = time.perf_counter_ns()
            rb = self.srv.codec.split_c([h.rows[f"x{i}"].numpy() for i in range(6)], counts, nedge, h.shape)
            parts.append(rb)
            if crystal:
                crys.append((h, lo))
            elif not rb.has.all():
                raise RuntimeError(f"packed rows over capacity: {int((~rb.has).sum())} of {len(rb)} frames, shape {h.shape}")
            back.append((pool, h.staging))
            ST["ns_split"] += time.perf_counter_ns() - t
        mark(id(reqs), "m_split")
        t = time.perf_counter_ns()
        rb = parts[0] if len(parts) == 1 else RowBatch.concat(parts)
        # position in the round of every frame of every request
        nf = np.array([int(s["h"][1]) for _, _, s in reqs])
        base = np.cumsum(nf) - nf
        pos = np.empty(len(of), np.int64)
        pos[base[of] + fr] = np.arange(len(of))
        is_c = np.zeros(len(of), bool)
        for h, lo in crys:
            is_c[lo:] = True
        # decisions of the round: request, index, first frame, frames
        nd = np.array([int(s["h"][10]) for _, _, s in reqs])
        dq, dd = np.repeat(np.arange(len(reqs)), nd), np.concatenate([np.arange(k) for k in nd.tolist()])
        dn = np.concatenate([s["dn"][:k] for (_, _, s), k in zip(reqs, nd.tolist())]).astype(np.int64)
        df = np.concatenate([s["dfs"][:k] for (_, _, s), k in zip(reqs, nd.tolist())]) + base[dq]
        clr = np.concatenate([s["dclr"][:k] for (_, _, s), k in zip(reqs, nd.tolist())])
        cr = is_c[pos[df]]
        done = [(int(q), int(d), int(p)) for q, d, p in zip(dq[cr], dd[cr], pos[df[cr]])]
        k = np.flatnonzero(~cr)
        dec = list(zip(dq[k].tolist(), dd[k].tolist()))
        sel = None
        if dec:
            m = dn[k]
            off = np.concatenate(([0], np.cumsum(m)))
            fr_ = np.repeat(df[k] - off[:-1], m) + np.arange(off[-1])
            ss = np.zeros((off[-1], 2), np.int64)  # (seat, its SEAT token) of every seat record
            many = np.repeat(m, m) > 1
            if many.any():
                # the seat tables list the frames of the decisions with several acting seats, in order
                ss[many] = np.concatenate([s["fseat"][:int(x[x > 1].sum())] for _, _, s in reqs for x in [s["dn"][:int(s["h"][10])]]])
            sel, nc = merge_many(rb, pos[fr_], off, ss[:, 0], ss[:, 1], clr[k], self.tcol, self.front.c_kid0, MERGE_THREADS)
            ST["not_covered"] += nc
            ST["merged"] += int((m > 1).sum())
            ST["seat_recs"] += int(m[m > 1].sum())
        ST["ns_merge"] += time.perf_counter_ns() - t
        ST["dec"] += len(dec) + len(done)
        answers = [(q, d, h.out.numpy()[p - lo].copy()) for q, d, p in done for h, lo in crys]
        if done:  # crystal: the rows of the TEAM frame, as the learner packs it; without rows (over capacity) the learner makes them
            pc = np.array([p for _, _, p in done], np.int64)
            rowexp.write(rb.take(pc), rb.has[pc], [(reqs[q][2], d) for q, d, _ in done])
        mark(id(reqs), "m_end")
        for pool, stage in back:
            pool.append(stage)
        with self.cc:
            self.qc.append((sel, dec, answers, reqs))
            self.cc.notify()

    def _policy_loop(self) -> None:
        while not self.srv.stop.is_set():
            with self.cc:
                if not self.qc:
                    self.cc.wait(0.5)
                    continue
                job = self.qc.popleft()
            self._policy(*job)

    def _policy(self, sel: Any, dec: list[tuple[int, int]], answers: list[Any], reqs: list[Any]) -> None:
        mark(id(reqs), "p_start")
        S = [reqs[q][2] for q, _ in dec]
        st = None
        with self.lk:
            ver = self.version
            if dec:
                cond, hist = np.stack([s["dcond"][d] for s, (_, d) in zip(S, dec)]), np.stack([s["dhist"][d] for s, (_, d) in zip(S, dec)])
                ban = None
                if any(int(s["h"][11]) for s in S):
                    ban = np.stack([s["dban"][d] if int(s["h"][11]) else np.zeros_like(s["dban"][d]) for s, (_, d) in zip(S, dec)])
                f0 = self.rp.fill_ns
                if not self.warmed:
                    self.warmed = True
                    self.rp.warm(sel, cond, hist)
                with gpu_span(id(reqs), "B", self.rp.stream) as g:
                    st = self.rp.launch(sel, np.arange(len(dec)), cond, hist, ban)
                    g.size = st.shape.nt
                ST["ns_fill"] += self.rp.fill_ns - f0
                ST["b_launches"] += 1
                note_len(sel.n[:, 4], cond[:, 1])
                ST["b_rows"] += len(dec)
                ST["b_tokens"] += int(sel.n[:, 4].sum())
                ST["b_slots"] += st.shape.nt
        mark(id(reqs), "p_launched")
        with self.cb:
            self.qb.append((st, sel, dec, answers, reqs, ver))
            self.cb.notify()

    def _answer_loop(self) -> None:
        srv = self.srv
        while not srv.stop.is_set():
            with self.cb:
                if not self.qb:
                    self.cb.wait(0.5)
                    continue
                st, rb, dec, answers, reqs, ver = self.qb.popleft()
            if st is not None:
                st.event.synchronize()
                mark(id(reqs), "b_done")
                t = time.perf_counter_ns()
                lv = st.out.numpy()
                rowexp.write(rb, rb.has, [(reqs[q][2], d) for q, d in dec])
                for k, (q, d) in enumerate(dec):
                    self._put(reqs[q][2], d, lv[k])
                with self.lk:
                    self.rp.release(st)
                ST["ns_write"] += time.perf_counter_ns() - t
            for q, d, v in answers:  # crystal (rows: _merge)
                self._put(reqs[q][2], d, v)
            srv.answer(reqs, ver)
            mark(id(reqs), "answered")
            gpu_read(id(reqs))

    @staticmethod
    def _put(s: dict[str, np.ndarray], d: int, v: np.ndarray) -> None:
        A = int(s["h"][4])
        a = min(A, len(v) - 1)
        o = s["logits"][d * A:(d + 1) * A]
        o[:a] = v[:a]
        o[a:] = -np.inf
        s["value"][d] = v[-1]
