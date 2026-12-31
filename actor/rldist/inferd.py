"""One inference server per GPU for all actor processes of a node (RL_INFER_SERVER=1, default off).

Today every actor process owns a CUDA context and launches its own small batches (about 11 rows) next to the others
under MPS. Here the actor processes keep everything on the host side (game hosts, tokenizing, sampling, recording) and
hand their tokenized frames (spire.tokenize.EncodedBatch arrays) to one server process through shared memory. The
server merges whatever is waiting, groups it by token bucket at the least estimated GPU cost, launches the usual CUDA
graphs and writes logits | value back. No deadline is needed: while the GPU works on RL_INFER_DEPTH launches, requests pile up
and form the next batch.

Transport: one file in /dev/shm per client (SLOTS request slots) + FIFOs as doorbells (server.req; client<k>.rsp).
A decision's behaviour log-probability is computed by the actor from the returned logits exactly as before; the
version recorded with it is the version of the weights that produced these logits (returned per request).
"""
from __future__ import annotations

import dataclasses
import json
import mmap
import os
import select
import struct
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from . import rowexp, twostep

SLOTS = int(os.environ.get("RL_INFER_SLOTS", "8"))  # request slots per client
DEADLINE_NS = int(float(os.environ.get("RL_INFER_DEADLINE_MS", "0")) * 1e6)  # 0: launch as soon as DEPTH allows
TARGET_ROWS = int(os.environ.get("RL_INFER_TARGET", "192"))  # with a deadline: launch earlier once this many rows wait
DEPTH = int(os.environ.get("RL_INFER_DEPTH", "2"))  # launches queued on the GPU
ROWS = int(os.environ.get("RL_INFER_ROWS", "131072" if twostep.ON else "49152"))  # entity rows per slot
A_CAP = 1024
F_CAP = int(os.environ.get("RL_INFER_FRAMES", "128")) * (4 if twostep.ON else 1)  # frames per slot
E_CAP = 16384
N_CTL = 14  # actorctl.NK
MSG = struct.Struct("<HH")
HELLO = 0xFFFF
FREE, SENT, DONE = 0, 1, 2
H_STATE, H_N, H_ROWS, H_EDGES, H_A, H_VER, H_T0, H_T1, H_BAN = range(9)


def _fields(width: int, hist: int, ban: int) -> list[tuple[str, Any, tuple[int, ...]]]:
    return [("h", np.int64, (16,)), ("counts", np.int64, (F_CAP, 4)), ("nrow", np.int64, (F_CAP,)),
            ("nedge", np.int64, (F_CAP,)), ("cond", np.int16, (F_CAP, 6)), ("history", np.int16, (F_CAP, hist)),
            ("ban", np.int16, (F_CAP, ban)), ("types", np.int8, (ROWS,)), ("rel", np.int16, (ROWS, 3)),
            ("raw", np.int16, (ROWS, width)), ("edges", np.int16, (E_CAP, 3)), ("value", np.float32, (F_CAP,)),
            ("logits", np.float32, (F_CAP * A_CAP,)), ("xr", np.uint8, (rowexp.XCAP,)), ("xo", np.int64, (F_CAP, 2)),
            ("ctl", np.float64, (2 + N_CTL,)),  # live actor settings of the answering weights: known?, combat temperature, exploration by kind
            *(twostep.fields(hist, ban) if twostep.ON else [])]


def _slot_bytes(fl: list[tuple[str, Any, tuple[int, ...]]]) -> int:
    return sum((int(np.prod(s)) * np.dtype(d).itemsize + 63) // 64 * 64 for _, d, s in fl)


class Shm:
    """SLOTS request slots in one shared file; pages are only touched as far as requests fill them."""

    def __init__(self, path: Path, width: int, hist: int, ban: int, create: bool) -> None:
        fl = _fields(width, hist, ban)
        size = SLOTS * _slot_bytes(fl)
        fd = os.open(path, os.O_RDWR | (os.O_CREAT if create else 0), 0o600)
        if create:
            os.ftruncate(fd, size)
        self.mm = mmap.mmap(fd, size)
        os.close(fd)
        self.slot: list[dict[str, np.ndarray]] = []
        off = 0
        for _ in range(SLOTS):
            d = {}
            for name, dt, shape in fl:
                k = int(np.prod(shape))
                d[name] = np.frombuffer(self.mm, dt, k, off).reshape(shape)
                off += (k * np.dtype(dt).itemsize + 63) // 64 * 64
            self.slot.append(d)


# --------------------------------------------------------------------------- client (inside an actor process)
class _Ev:
    """Stands in for the CUDA event of a launch: the server's answer to one slot."""

    __slots__ = ("cl", "i", "h")

    def __init__(self, cl: "Client", i: int) -> None:
        self.cl, self.i, self.h = cl, i, cl.shm.slot[i]["h"]

    def query(self) -> bool:
        return int(self.h[H_STATE]) == DONE

    def synchronize(self) -> None:
        t0 = time.monotonic()
        while int(self.h[H_STATE]) != DONE:
            self.cl.wait(0.05)
            if time.monotonic() - t0 > 1.0:
                self.cl.check_server()
                if time.monotonic() - t0 > float(os.environ.get("RL_INFER_TIMEOUT", "900")):
                    raise RuntimeError("inference server: no answer")


class Client:
    def __init__(self, d: Path, cid: int, width: int, hist: int, ban: int) -> None:
        self.d, self.cid = d, cid
        end = time.monotonic() + 900
        while not (d / "server.json").exists():
            if time.monotonic() > end:
                raise RuntimeError("inference server did not start")
            time.sleep(0.2)
        self.server = json.loads((d / "server.json").read_text())
        name = f"/dev/shm/{os.environ.get('USER', 'u')}-inferd-{os.getpid()}-{cid}"
        self.shm = Shm(Path(name), width, hist, ban, create=True)
        rsp = d / f"client{cid}-{os.getpid()}.rsp"
        os.mkfifo(rsp)
        self.rfd = os.open(rsp, os.O_RDWR | os.O_NONBLOCK)
        self.wfd = os.open(d / "server.req", os.O_RDWR)
        tmp = d / f"client{cid}.tmp"
        tmp.write_text(json.dumps({"shm": name, "rsp": str(rsp), "width": width, "hist": hist, "ban": ban}))
        os.replace(tmp, d / f"client{cid}.json")
        os.write(self.wfd, MSG.pack(cid, HELLO))
        self.free = deque(range(SLOTS))
        self.po = select.poll()
        self.po.register(self.rfd, select.POLLIN)

    def drain(self) -> None:
        try:
            os.read(self.rfd, 4096)
        except BlockingIOError:
            pass

    def wait(self, timeout: float) -> None:
        if self.po.poll(int(timeout * 1000)):
            self.drain()

    def check_server(self) -> None:
        try:
            os.kill(int(self.server["pid"]), 0)
        except ProcessLookupError:
            raise RuntimeError("inference server died") from None

    def send(self, enc: Any, lo: int, hi: int) -> tuple[int, int]:
        """Copy frames lo:hi of ``enc`` into a free slot; returns (slot, action width)."""
        while not self.free:
            raise RuntimeError("no free inference slot (actor.max_inflight > RL_INFER_SLOTS)")
        n = hi - lo
        r0, r1, e0, e1 = int(enc.row0[lo]), int(enc.row0[hi]), int(enc.edge0[lo]), int(enc.edge0[hi])
        if n > F_CAP or r1 - r0 > ROWS or e1 - e0 > E_CAP:
            raise ValueError(f"inference request too large: {n} frames, {r1 - r0} rows, {e1 - e0} edges")
        i = self.free.popleft()
        s = self.shm.slot[i]
        h = s["h"]
        c = enc.counts[lo:hi]
        A = max(8, -(-int(c[:, 3].max()) // 8) * 8)
        assert A <= A_CAP, A
        s["counts"][:n] = c
        s["nrow"][:n] = np.diff(enc.row0[lo:hi + 1])
        s["nedge"][:n] = np.diff(enc.edge0[lo:hi + 1])
        s["cond"][:n] = enc.cond[lo:hi]
        s["history"][:n] = enc.history[lo:hi]
        if enc.ban_cards is not None:
            s["ban"][:n] = enc.ban_cards[lo:hi]
        s["types"][:r1 - r0] = enc.types[r0:r1]
        s["rel"][:r1 - r0] = enc.rel[r0:r1]
        s["raw"][:r1 - r0] = enc.raw[r0:r1]
        s["edges"][:e1 - e0] = enc.edges[e0:e1]
        h[H_N], h[H_ROWS], h[H_EDGES], h[H_A], h[H_BAN] = n, r1 - r0, e1 - e0, A, int(enc.ban_cards is not None)
        h[9] = 0  # rowexp: bytes of packed rows written so far
        h[H_T0] = time.perf_counter_ns()
        h[H_STATE] = SENT
        os.write(self.wfd, MSG.pack(self.cid, i))
        return i, A


def fits(enc: Any, lo: int, hi: int) -> bool:
    return (hi - lo <= F_CAP and int(enc.row0[hi] - enc.row0[lo]) <= ROWS and int(enc.edge0[hi] - enc.edge0[lo]) <= E_CAP)


CTL_CHECK = os.environ.get("AO_CTL_CHECK") == "1"
CK = {"rows": 0, "eps_odd": 0.0, "n_odd": 0, "eps_even": 0.0, "n_even": 0, "bad": 0, "worst": 0.0, "t": 0.0}


def check_ctl(h: Any, r: Any) -> None:
    """Bench: recover the exploration rate of every row from its logits and behaviour log-probs (P = (1 - e) softmax(z / T) + e / choices, summed
    per choice) and compare it with the rate its weight version carried (a test learner)."""
    if h.kinds is None or h.choice_keys is None or h.version % 3 == 0:  # (every third version: no exploration, for tests)
        return
    want, odd = (0.01, True) if h.version % 2 else (0.05, False)
    for i in range(len(r.logits)):
        if r.pot_active is not None and r.pot_active[i]:
            continue
        ok = np.flatnonzero(np.isfinite(r.logits[i]) & (h.choice_keys[i][:r.logits.shape[1]] != -2))
        z = r.logits[i].astype(np.float64)
        leg = np.isfinite(z)
        p = np.zeros(len(z))
        zz = z[leg] / float(r.beh_temp[i])
        p[leg] = np.exp(zz - zz.max()) / np.exp(zz - zz.max()).sum()
        _, g = np.unique(h.choice_keys[i][ok], return_inverse=True)
        k = int(g.max()) + 1 if len(ok) else 0
        if k < 2:
            continue
        a, b = np.bincount(g, p[ok], k), np.bincount(g, np.exp(r.logp_all[i][ok].astype(np.float64)), k)
        d = 1.0 / k - a
        e = float((d * (b - a)).sum() / (d * d).sum()) if (d * d).sum() > 1e-4 else None
        if e is None:
            continue
        CK["rows"] += 1
        CK["n_odd" if odd else "n_even"] += 1
        CK["eps_odd" if odd else "eps_even"] += e
        CK["bad"] += abs(e - want) > 1e-3
        CK["worst"] = max(CK["worst"], abs(e - want))
    if time.time() - CK["t"] > 30 and CK["rows"]:
        CK["t"] = time.time()
        print("[ctlcheck]", json.dumps(dict(CK, eps_odd=CK["eps_odd"] / max(1, CK["n_odd"]), eps_even=CK["eps_even"] / max(1, CK["n_even"]))), flush=True)


def install_client() -> None:
    """spire.actor.TorchPolicy -> a policy whose launches go to the server (no CUDA context in this process)."""
    import torch

    import spire.actor as SA
    import spire.train as ST
    from spire.tokenize import MAX_RANDOM_BAN_CARDS, history_width
    TP = SA.TorchPolicy
    if getattr(TP, "_rl_client", False):
        return

    class ClientPolicy(TP):  # type: ignore[misc, valid-type]
        _rl_client = True
        event_driven = True  # Actor.run blocks on hosts + answers instead of polling
        one_group = True  # the server groups by token bucket over all actors

        def __init__(self, net: Any, tokenizer: Any, **kw: Any) -> None:
            kw["use_graphs"] = False
            kw["weights"] = None  # the server owns the weights
            super().__init__(net, tokenizer, **kw)
            assert not self.critic and not self.include_pwin
            self.cl: Client | None = None
            self.n_wait = 0
            self.expand: Any = None
            if twostep.ON:
                twostep.keep_frames(type(self.tok))

        def _client(self) -> Client:
            if self.cl is None:
                self.cl = Client(Path(os.environ["RL_INFER_DIR"]), int(os.environ["RL_INFER_CID"]), self.tok.width,
                                 history_width(self.tok.width), MAX_RANDOM_BAN_CARDS)
            return self.cl

        def split(self, enc: Any, n: int) -> list[tuple[int, int]]:
            out, lo = [], 0
            while lo < n:
                hi = n
                while not fits(enc, lo, hi):
                    hi = lo + (hi - lo) // 2
                    assert hi > lo, "one frame exceeds an inference slot"
                out.append((lo, hi))
                lo = hi
            return out

        def attach(self, mux: Any) -> None:
            if mux is not None:
                mux._ep.register(self._client().rfd, mux._in)

        def drain(self) -> None:
            self._client().drain()

        def wait_for_weights(self, timeout: float) -> bool:
            self._client()
            return True

        def refresh(self) -> bool:
            return False

        def _launch_encoded(self, enc: Any, lo: int, hi: int, rng: Any = None, greedy_rows: Any = None,
                            crit: Any = None) -> Any:
            t0 = time.perf_counter_ns()
            n = hi - lo
            g0 = enc.row0[lo:hi]
            kinds = enc.raw[g0, self._kind_slot]
            inc = enc.raw[g0, self._in_combat_slot]
            expl = None if self._exploration is None or greedy_rows is not None else self._exploration[kinds]
            combat = SA.combat_steps(kinds, inc)
            pot_eps = None
            if self._potion_room_ids is not None and greedy_rows is None:
                room = enc.raw[g0, self._room_type_slot]
                elig = SA.potion_eligible_mask(kinds, inc, room, self._potion_room_ids)
                pot_eps = np.where(elig, np.float32(self.potion_exploration), np.float32(0.0)).astype(np.float32)
            cl = self._client()
            if twostep.ON:
                if self.expand is None:
                    self.expand = twostep.Expand(self.tok)
                    import thin
                    rowexp.SLOTS["thin"] = thin.slots(self.tok.layout)
                x, tab = self.expand(enc, lo, hi, self.tok.last_frames(enc)[lo:hi])
                i, A = twostep.send(cl, enc, lo, hi, x, tab, MSG, (F_CAP, ROWS, E_CAP, A_CAP))
            else:
                i, A = cl.send(enc, lo, hi)
            t1 = time.perf_counter_ns()
            choices = (SA.sample_choice_keys([enc.sample(k) for k in range(lo, hi)], self._verb_slot, A,
                                             exclude_discard_potion=self._exclude_discard_potion)
                       if self._choice_uniform else None)
            pot_mask = SA.encoded_potion_mask(enc, lo, hi, self._verb_slot, A) if pot_eps is not None else None
            h = SA._Launched(None, _Ev(cl, i), None, None, t1 - t0, time.perf_counter_ns() - t1, expl, choices, combat,  # type: ignore[arg-type]
                             rng, greedy_rows, pot_eps, pot_mask)
            h.slot = (i, n, A)
            h.kinds = None if expl is None else kinds.copy()
            if rowexp.ROWS:
                h.rows = True  # the actor then hands over the samples (finish: rowexp.take)
            return h

        def finish(self, handle: Any) -> Any:
            if handle.event is not None and handle.out is None:
                t0 = time.perf_counter_ns()
                handle.event.synchronize()
                i, n, A = handle.slot
                s = self.cl.shm.slot[i]  # type: ignore[union-attr]
                lv = np.empty((n, A + 1), np.float32)
                lv[:, :A] = s["logits"][:n * A].reshape(n, A)
                lv[:, A] = s["value"][:n]
                handle.version = int(s["h"][H_VER])
                if s["ctl"][0]:  # sample with the settings that belong to these weights
                    if self.mode == "sample" and self.combat_temperature != 1.0:
                        self.combat_temperature = float(s["ctl"][1])
                    if handle.kinds is not None:
                        handle.exploration = s["ctl"][2:].astype(self._exploration.dtype)[handle.kinds]
                if rowexp.ROWS:
                    if handle.samples is not None:
                        rowexp.take(s, handle.samples)
                    handle.rows = None
                self.version = max(self.version, handle.version)
                s["h"][H_STATE] = FREE
                self.cl.free.append(i)  # type: ignore[union-attr]
                handle.out, handle.event = lv, None
                w = time.perf_counter_ns() - t0
                r = super().finish(handle)
                r.wait_ns += w
                if CTL_CHECK:
                    check_ctl(handle, r)
                return r
            return super().finish(handle)
    ClientPolicy.__name__ = "TorchPolicy"
    SA.TorchPolicy = ClientPolicy
    ST.TorchPolicy = ClientPolicy


# --------------------------------------------------------------------------- server
def cost_params() -> tuple[float, float, float, float]:
    """(per launch, per padded row, per padded token, per padded token^2) in us; RL_INFER_COST overrides."""
    v = os.environ.get("RL_INFER_COST")
    return tuple(float(x) for x in v.split(",")) if v else (5000.0, 5.0, 0.45, 0.0006)  # type: ignore[return-value]


def groups_by_cost(buckets: np.ndarray, cap: Any, max_batch: int, C: tuple[float, float, float, float]
                   ) -> list[tuple[int, int]]:
    """Least-cost split of bucket-sorted frames into launches (runs of whole buckets, chunks of max_batch)."""
    b = buckets.tolist()
    n = len(b)
    cuts = [0] + [i for i in range(1, n) if b[i] != b[i - 1]] + [n]
    m = len(cuts) - 1
    best, arg = [0.0] + [float("inf")] * m, [0] * (m + 1)

    def cost(k: int, t: int) -> float:
        B = cap(k)
        return C[0] + B * (C[1] + t * (C[2] + C[3] * t))
    for j in range(1, m + 1):
        hi = cuts[j]
        t = b[hi - 1]
        for i in range(j):
            lo = cuts[i]
            q, r = divmod(hi - lo, max_batch)
            c = best[i] + q * cost(max_batch, t) + (cost(r, t) if r else 0.0)
            if c < best[j]:
                best[j], arg[j] = c, i
    out: list[tuple[int, int]] = []
    j = m
    while j > 0:
        i = arg[j]
        out[:0] = [(s, min(s + max_batch, cuts[j])) for s in range(cuts[i], cuts[j], max_batch)]
        j = i
    return out


class Merged:
    """Requests of several clients as one EncodedBatch-like object (frame order = by token bucket)."""


def merge(reqs: list[tuple[int, int, dict[str, np.ndarray]]], tok: Any, width: int) -> tuple[Any, np.ndarray, np.ndarray]:
    """-> (EncodedBatch sorted by (crystal, tokens), request index per frame, frame index inside its request)."""
    from spire.tokenize import EncodedBatch
    from spire.schema import G, Kind
    from spire.tokenize import Ent
    ns = [int(s["h"][H_N]) for _, _, s in reqs]
    cnt = np.concatenate([s["counts"][:n] for (_, _, s), n in zip(reqs, ns)])
    nrow = np.concatenate([s["nrow"][:n] for (_, _, s), n in zip(reqs, ns)])
    nedge = np.concatenate([s["nedge"][:n] for (_, _, s), n in zip(reqs, ns)])
    of = np.repeat(np.arange(len(reqs)), ns)
    fr = np.concatenate([np.arange(n) for n in ns])
    r_off = np.concatenate([np.concatenate(([0], np.cumsum(s["nrow"][:n])[:-1])) for (_, _, s), n in zip(reqs, ns)])
    e_off = np.concatenate([np.concatenate(([0], np.cumsum(s["nedge"][:n])[:-1])) for (_, _, s), n in zip(reqs, ns)])
    ks = tok.layout.slot(Ent.GLOBAL, G.KIND)
    crys = np.fromiter((int(reqs[q][2]["raw"][r, ks]) == int(Kind.CRYSTAL) for q, r in zip(of.tolist(), r_off.tolist())),
                       bool, len(of))
    order = np.lexsort((cnt[:, 0], crys))
    of, fr, cnt, nrow, nedge = of[order], fr[order], cnt[order], nrow[order], nedge[order]
    ro, eo = r_off[order].tolist(), e_off[order].tolist()
    S = [reqs[q][2] for q in of.tolist()]
    nr, ne = nrow.tolist(), nedge.tolist()
    types = np.concatenate([s["types"][a:a + k] for s, a, k in zip(S, ro, nr)])
    raw = np.concatenate([s["raw"][a:a + k] for s, a, k in zip(S, ro, nr)])
    rel = np.concatenate([s["rel"][a:a + k] for s, a, k in zip(S, ro, nr)])
    edges = np.concatenate([s["edges"][a:a + k] for s, a, k in zip(S, eo, ne)])
    F = fr.tolist()
    cond = np.stack([s["cond"][f] for s, f in zip(S, F)])
    z = np.zeros(1, np.int64)
    e = EncodedBatch(types, raw, rel, edges, cond, cnt, np.concatenate((z, np.cumsum(nrow))),
                     np.concatenate((z, np.cumsum(nedge))), None, None, None, None)  # type: ignore[arg-type]
    e.history[:] = np.stack([s["history"][f] for s, f in zip(S, F)])
    if any(int(s["h"][H_BAN]) for _, _, s in reqs):
        bc = e.ensure_ban_cards()
        for k, (s, f) in enumerate(zip(S, F)):
            if int(s["h"][H_BAN]):
                bc[k] = s["ban"][f]
    return e, of, fr


class Server:
    def __init__(self, cfg_d: dict[str, Any], opts: dict[str, Any], gpu: int, d: Path, stop: Any) -> None:
        import torch

        import spire.actor as SA
        import spire.train as T
        from spire.learner import FileWeightSource
        from spire.tokenize import Tokenizer
        self.torch, self.stop, self.d = torch, stop, d
        self.ctl: dict[int, np.ndarray] = {}  # weight version -> slot field "ctl"
        self.err: BaseException | None = None
        torch.set_num_threads(1)
        SA.EV_BLOCKING = True
        cfg = T.build(T.TrainConfig, cfg_d)
        vocab, catalog = T.load_vocab(cfg)
        self.card_table = catalog.hash
        self.tok = tok = Tokenizer(vocab, cfg.tokenizer)
        self.dev = torch.device(f"cuda:{gpu}")
        torch.cuda.set_device(self.dev)
        net = (rowexp.build(cfg, tok, catalog, opts.get("v2")) if rowexp.NET else T.build_net(cfg, tok, catalog)).to(self.dev)
        if rowexp.NET:
            rowexp.path()
            import actorctl

            import spire.learner as L
            actorctl.install_actor(L, SA)
        # sampling, exploration and temperatures are the clients' business: plain logits | value here
        self.pol = SA.TorchPolicy(net, tok, use_graphs=True, weights=FileWeightSource(cfg.run_dir / "weights"),
                                  poll_interval=cfg.actor.weight_poll_interval)
        self.codec = rowexp.install_server(self.pol, net) if rowexp.NET else None
        self.build_args = (cfg, tok, catalog, opts.get("v2"))
        self.shapes: dict[tuple[int, int], int] = {}  # launches of step A per (frames, tokens)
        self.wake = -1
        self.flat = twostep.Flat(self) if twostep.ON else None
        self.caps_file = os.environ.get("RL_INFER_CAPS", "")
        self._caps_seen: dict[Any, Any] = {}
        self._crys_keys: set[tuple[int, int]] = set()
        self._warmed = os.environ.get("RL_INFER_WARM", "0") != "1"
        self._load_caps()
        self._crys_now = False
        self.st_fit = 0
        if os.environ.get("RL_SHAPE_FIT", "0") == "1":  # no capture while a graph of another known shape takes the batch
            grow = self.pol._grow_shape

            def fit(need: Any) -> Any:
                caps = self.pol._caps
                own = caps.get((need.batch, need.tokens))
                if own is not None and own.fits(need) and (not self._crys_now or (need.batch, need.tokens) in self._crys_keys):
                    return own
                ok = [c for k, c in caps.items() if c.fits(need) and (not self._crys_now or k in self._crys_keys)]
                if not ok:
                    return grow(need)
                self.st_fit += 1
                return min(ok, key=lambda c: c.batch * c.tokens + c.rows)
            self.pol._grow_shape = fit
        self.shadow = None
        arch = os.environ.get("AO_SHADOW")
        if arch:  # bench only: also run a second net (random weights, outputs dropped) on every launch; clients wait for both
            import sys
            sys.path.insert(0, os.environ["AO_V2PATH"])
            import rlnet
            torch.manual_seed(0)
            n2 = rlnet.build(cfg, tok, catalog, rlnet.spec_of(arch)).to(self.dev).eval()
            self.shadow = SA.TorchPolicy(n2, tok, use_graphs=True)
            print(f"[inferd] shadow {arch}: {sum(p.numel() for p in n2.parameters()) / 1e6:.2f}M params", flush=True)
        fb = [int(x) for x in os.environ.get("RL_INFER_BATCHES", "").split(",") if x]
        if fb:  # finer batch capacities of step A: less padding, more graphs
            import spire.model as SM
            cap0 = SM.actor_batch_capacity
            SM.actor_batch_capacity = SA.actor_batch_capacity = lambda n: next((b for b in fb if b >= n), None) or cap0(n)
        self.cap = SA.actor_batch_capacity
        self.max_batch = int(os.environ.get("RL_INFER_MAX_BATCH", "256"))
        self.C = cost_params()
        self.clients: dict[int, tuple[Shm, int]] = {}
        self.pending: deque[tuple[int, int]] = deque()
        self.nfl = 0
        self.t_first = 0
        self.lk = threading.Lock()
        self.doneq: deque[Any] = deque()
        self.dcv = threading.Condition()
        self.st = dict(launches=0, rows=0, busy_ns=0, build_ns=0, wait_ns=0, lat_ns=0, reqs=0, crystal=0)
        self.dump_n = int(os.environ.get("RL_INFER_DUMP", "0"))
        self.log = open(d / "server.jsonl", "a", buffering=1)

    # learned shape limits (padding only) survive a restart: without them every (batch, tokens) key is captured again
    # each time a batch exceeds its limits, and a capture blocks all games
    def _load_caps(self) -> None:
        from spire.tokenize import BatchShape
        try:
            rows = json.loads(Path(self.caps_file).read_text()) if self.caps_file else []
        except (OSError, ValueError):
            return
        nf = len(BatchShape.__dataclass_fields__) if hasattr(BatchShape, "__dataclass_fields__") else len(BatchShape._fields)
        self._crys_keys = {(int(t[0]), int(t[1])) for t in rows if len(t) > nf and t[nf]}  # shapes also used by crystal batches
        for t in rows:
            c = BatchShape(*(int(x) for x in t[:nf]))
            self.pol._caps[(c.batch, c.tokens)] = c
            self.pol._staging.setdefault(c, [])
        self._caps_seen = dict(self.pol._caps)
        print(f"[inferd] {len(self._caps_seen)} shape limits from {self.caps_file}", flush=True)

    def _warm(self, enc: Any, n: int) -> None:
        """Capture a graph for every known shape now, from one real frame padded into it (a graph depends on the shape
        only): the capture stalls happen once, at start-up."""
        from spire.model import FULL_FAST_FLAGS, BatchFastFlags
        t0, pol, done = time.time(), self.pol, 0
        i = int(np.argmin(enc.counts[:n, 0]))
        nat = self.tok.shape_encoded(enc, i, i + 1)
        for key, cap in sorted(pol._caps.items(), key=lambda kv: -kv[0][0] * kv[0][1]):  # largest first: pool reuse
            real = all(a >= b for a, b in zip(cap.astuple(), nat.astuple()))
            for fl in [BatchFastFlags(True, False, True, True)] + ([FULL_FAST_FLAGS] if key in self._crys_keys else []):
                st = pol._new_stage(cap)
                if real:
                    self.tok.collate_encoded_into(enc, i, i + 1, cap, st["_np"], nat=nat)
                else:  # no frame this small yet: all zeros are valid indices, and the output is not used
                    st["_buf"].zero_()
                pol.runner.run_packed(st["_buf"], cap, 1, flags=fl)
                done += 1
        self.torch.cuda.synchronize()
        print(f"[inferd] warm-up: {done} graphs for {len(pol._caps)} shapes in {time.time() - t0:.1f}s", flush=True)

    def _save_caps(self) -> None:
        merged = dict(self.pol._caps)
        crys = {(k[0].batch, k[0].tokens) for k in self.pol.runner.graphs if k[1].has_crystal} | self._crys_keys
        if not self.caps_file or (self.pol._caps == self._caps_seen and crys == self._crys_keys):
            return
        self._crys_keys = crys
        try:  # several servers share the file: keep the larger limits
            nf = 7
            for t in json.loads(Path(self.caps_file).read_text()):
                k, c = (int(t[0]), int(t[1])), type(next(iter(self.pol._caps.values())))(*(int(x) for x in t[:nf]))
                merged.setdefault(k, c)
                merged[k] = type(c)(*(max(a, b) for a, b in zip(merged[k].astuple(), c.astuple())))
                if len(t) > nf and t[nf]:
                    crys = crys | {k}
        except (OSError, ValueError):
            pass
        self._caps_seen = dict(self.pol._caps)
        try:
            tmp = Path(f"{self.caps_file}.{os.getpid()}")
            tmp.write_text(json.dumps([[*(int(x) for x in c.astuple()), int(k in crys)] for k, c in merged.items()]))
            os.replace(tmp, self.caps_file)
        except OSError as e:
            print(f"[inferd] caps: {e!r}", flush=True)

    def _hello(self, cid: int) -> None:
        c = json.loads((self.d / f"client{cid}.json").read_text())
        old = self.clients.pop(cid, None)
        if old is not None:
            os.close(old[1])
            self.pending = deque(p for p in self.pending if p[0] != cid)
        sh = Shm(Path(c["shm"]), c["width"], c["hist"], c["ban"], create=False)
        os.unlink(c["shm"])  # both ends hold it mapped: nothing is left behind when they exit
        self.clients[cid] = (sh, os.open(c["rsp"], os.O_RDWR | os.O_NONBLOCK))
        print(f"[inferd] client {cid} joined", flush=True)

    def _complete(self) -> None:
        """Thread: wait for launches in order (blocking event), scatter the readback, ring the clients."""
        try:
            while not self.stop.is_set():
                with self.dcv:
                    if not self.doneq:
                        self.dcv.wait(0.5)
                        continue
                    lau, reqs, of, fr, left, ver, stage_free, extra = self.doneq.popleft()
                lau.event.synchronize()
                if extra is not None and self.shadow is not None:
                    extra[0].event.synchronize()
                    extra[1].append(extra[0].staging)
                if rowexp.ROWS:
                    rowexp.scatter(self.codec, lau, *extra, reqs, of, fr)
                lv = lau.out.numpy()
                Am = lv.shape[1] - 1
                ring: set[int] = set()
                for k, (q, f) in enumerate(zip(of.tolist(), fr.tolist())):
                    cid, i, s = reqs[q]
                    A = int(s["h"][H_A])
                    a = min(A, Am)
                    o = s["logits"][f * A:(f + 1) * A]
                    o[:a] = lv[k, :a]
                    o[a:] = -np.inf
                    s["value"][f] = lv[k, Am]
                    left[q] -= 1
                    if left[q] == 0:
                        h = s["h"]
                        h[H_VER] = ver
                        s["ctl"][:] = self.ctl[ver]
                        h[H_T1] = time.perf_counter_ns()
                        self.st["lat_ns"] += int(h[H_T1] - h[H_T0])
                        self.st["reqs"] += 1
                        h[H_STATE] = DONE
                        ring.add(cid)
                stage_free.append(lau.staging)
                with self.lk:
                    self.nfl -= 1
                for cid in ring:
                    c = self.clients.get(cid)
                    if c is not None:
                        try:
                            os.write(c[1], b"\x01")
                        except BlockingIOError:
                            pass
                os.write(self.wake, b"\x01")
        except BaseException as e:  # noqa: BLE001
            self.err = e
            os.write(self.wake, b"\x01")

    def note_ctl(self) -> None:
        """After an adoption: the settings that came with this version (rowexp nets only; none: the clients' own config)."""
        c = getattr(self.pol, "ctl", None)
        v = np.zeros(2 + N_CTL)
        if c is not None:
            v[0], v[1], v[2:] = 1, c["combat_temperature"], c["eps"]
        self.ctl[self.pol.version] = v
        for k in sorted(self.ctl)[:-16]:
            del self.ctl[k]

    def answer(self, reqs: list[Any], ver: int) -> None:
        """Two-step rounds: every request of the round is complete."""
        ring = set()
        for cid, _, s in reqs:
            h = s["h"]
            h[H_VER] = ver
            s["ctl"][:] = self.ctl[ver]
            h[H_T1] = time.perf_counter_ns()
            self.st["lat_ns"] += int(h[H_T1] - h[H_T0])
            self.st["reqs"] += 1
            h[H_STATE] = DONE
            ring.add(cid)
        with self.lk:
            self.nfl -= 1
        for cid in ring:
            c = self.clients.get(cid)
            if c is not None:
                try:
                    os.write(c[1], b"\x01")
                except BlockingIOError:
                    pass
        os.write(self.wake, b"\x01")

    def run(self) -> None:
        req = self.d / "server.req"
        os.mkfifo(req)
        rfd = os.open(req, os.O_RDWR | os.O_NONBLOCK)
        wr, self.wake = os.pipe()
        os.set_blocking(wr, False)
        assert self.pol.wait_for_weights(900.0), "no weights"
        self.note_ctl()
        if self.flat is not None:
            self.flat.adopt()
        tmp = self.d / "server.tmp"
        tmp.write_text(json.dumps({"pid": os.getpid(), "rows": self.codec.version if self.codec else "", "card_table": self.card_table}))
        os.replace(tmp, self.d / "server.json")
        threading.Thread(target=self._complete, daemon=True, name="complete").start()
        po = select.poll()
        po.register(rfd, select.POLLIN)
        po.register(wr, select.POLLIN)
        t_rep, buf = time.time(), b""
        while not self.stop.is_set():
            t0 = time.perf_counter_ns()
            tmo = 200.0
            if DEADLINE_NS and self.pending and self.nfl < DEPTH:
                tmo = max(0.0, (self.t_first + DEADLINE_NS - t0) / 1e6)
            ev = po.poll(tmo)
            self.st["wait_ns"] += time.perf_counter_ns() - t0
            for fd, _ in ev:
                if fd == wr:
                    os.read(wr, 4096)
                else:
                    buf += os.read(rfd, 65536)
                    k = len(buf) // MSG.size * MSG.size
                    for cid, i in MSG.iter_unpack(buf[:k]):
                        if i == HELLO:
                            self._hello(cid)
                        else:
                            if not self.pending:
                                self.t_first = time.perf_counter_ns()
                            self.pending.append((cid, i))
                    buf = buf[k:]
            if self.err is not None:
                raise self.err
            # start the next round while the last launch of the previous one still runs: the GPU never waits for it
            if self.pending and self.nfl < DEPTH and self._due():
                self._round()
            if time.time() - t_rep > 15:
                self._report(time.time() - t_rep)
                t_rep = time.time()

    def _due(self) -> bool:
        if not DEADLINE_NS or time.perf_counter_ns() - self.t_first >= DEADLINE_NS:
            return True
        return sum(int(self.clients[c][0].slot[i]["h"][H_N]) for c, i in self.pending if c in self.clients) >= TARGET_ROWS

    def _prof_step(self) -> None:
        """Bench (AO_PROF="seconds after the first round,rounds,output file"): GPU kernels of a few live rounds."""
        self.t_run = getattr(self, "t_run", time.time())
        v = os.environ.get("AO_PROF")
        if not v or getattr(self, "_pf_n", 0) < 0:
            return
        after, k, out = v.split(",")
        if not hasattr(self, "_pf"):
            if time.time() - self.t_run > float(after):
                from torch.profiler import ProfilerActivity, profile
                self._pf, self._pf_n = profile(activities=[ProfilerActivity.CUDA]), int(k)
                self._pf_s = (dict(twostep.ST), self.st["rows"], self.st["launches"], time.perf_counter())
                self._pf.__enter__()
            return
        self._pf_n -= 1
        if self._pf_n == 0:
            self._pf_n = -1
            dt = time.perf_counter() - self._pf_s[3]
            self._pf.__exit__(None, None, None)
            ev = [(e.start_ns(), e.duration_ns(), e.name()[:110], e.device_resource_id()) for e in self._pf.profiler.kineto_results.events()
                  if e.device_type() == self.torch.autograd.DeviceType.CUDA]
            Path(out).write_text(json.dumps(dict(dt=dt, dec=twostep.ST["dec"] - self._pf_s[0]["dec"], b_slots=twostep.ST["b_slots"] - self._pf_s[0]["b_slots"],
                                                 b=twostep.ST["b_launches"] - self._pf_s[0]["b_launches"], ev=ev,
                                                 caps=[list(c.astuple()) for c in self.pol._caps.values()], fcaps=[list(__import__('dataclasses').astuple(c)) for c in self.flat.rp.caps.values()] if self.flat else [])))

    def _round(self) -> None:
        t0 = time.perf_counter_ns()
        if self.pol.refresh():
            self.note_ctl()
            if self.flat is not None:
                self.flat.adopt()
            print(f"[inferd] adopt {self.pol.version} {time.time():.3f}", flush=True)
        reqs = [(c, i, self.clients[c][0].slot[i]) for c, i in self.pending if c in self.clients]
        self.pending.clear()
        if not reqs:
            return
        twostep.mark(id(reqs), "r_start")
        enc, of, fr = merge(reqs, self.tok, self.tok.width)
        twostep.mark(id(reqs), "r_merged")
        self._prof_step()
        if self.dump_n > 0 and self.pol.runner.captures > 0 and time.time() - self.t_run > float(os.environ.get("RL_INFER_DUMP_AFTER", "0")):  # bench: real frames for offline tests
            import pickle
            self.dump_n -= 1
            with open(self.d.parent / f"enc-{os.getpid()}.pkl", "ab") as fh:
                pickle.dump({k: getattr(enc, k) for k in ("types", "raw", "rel", "edges", "cond", "counts", "row0", "edge0",
                                                          "history", "ban_cards")}, fh)
        left = [int(s["h"][H_N]) for _, _, s in reqs]
        n = len(of)
        g0 = enc.row0[:-1]
        crys = enc.raw[g0, self.pol._kind_slot] == self._crystal
        nc = int(crys.sum())
        if not self._warmed and n > nc:
            self._warmed = True
            self._warm(enc, n - nc)
        # rare crystal frames run eagerly: on their own (sorted last)
        gr = groups_by_cost(self.tok.bucket_of(enc.n_tokens[:n - nc]), self.cap, self.max_batch, self.C) if n > nc else []
        if nc:
            gr.append((n - nc, n))
            self.st["crystal"] += nc
        ver = self.pol.version
        na = enc.counts[:, 3]
        multi = rowexp.multi_seat(enc, self.tok) if rowexp.ROWS else None
        if self.flat is not None:
            with self.lk:
                self.nfl += 1
            ls = []
            for lo, hi in gr:
                self._crys_now = lo >= n - nc
                with twostep.gpu_span(id(reqs), "A", self.pol.stream) as g_:
                    lau = self.pol.launch_encoded(enc, lo, hi, na[lo:hi])
                    g_.size = lau.shape.batch * lau.shape.tokens
                k_ = (lau.shape.batch, lau.shape.tokens)
                self.shapes[k_] = self.shapes.get(k_, 0) + 1
                ls.append((lau, enc.counts[lo:hi].copy(), np.diff(enc.edge0[lo:hi + 1]), lo >= n - nc, lo, self.pol._staging.setdefault(lau.shape, [])))
                self.st["launches"] += 1
                self.st["rows"] += hi - lo
            self.flat.push(ls, reqs, of, fr)
            self.st["build_ns"] += time.perf_counter_ns() - t0
            return
        for lo, hi in gr:
            with self.lk:
                self.nfl += 1
            lau = self.pol.launch_encoded(enc, lo, hi, na[lo:hi])
            free = self.pol._staging.setdefault(lau.shape, [])
            extra = None
            if rowexp.ROWS:
                extra = (enc.counts[lo:hi].copy(), np.diff(enc.edge0[lo:hi + 1]), multi[lo:hi])
            if self.shadow is not None:
                l2 = self.shadow.launch_encoded(enc, lo, hi, na[lo:hi])
                extra = (l2, self.shadow._staging.setdefault(l2.shape, []))
            with self.dcv:
                self.doneq.append((lau, reqs, of[lo:hi], fr[lo:hi], left, ver, free, extra))
                self.dcv.notify()
            self.st["launches"] += 1
            self.st["rows"] += hi - lo
        self.st["build_ns"] += time.perf_counter_ns() - t0

    @property
    def _crystal(self) -> int:
        from spire.schema import Kind
        return int(Kind.CRYSTAL)

    def _shadow_flops(self) -> float:
        now = self.shadow.infer_flops if self.shadow is not None else 0.0
        d, self._sf = now - getattr(self, "_sf", 0.0), now
        return d

    def _report(self, dt: float) -> None:
        p, s = self.pol, self.st
        cur = (p.infer_flops, p.infer_tokens_pad, p.infer_tokens_real)
        prev = getattr(self, "_prev", (0.0, 0, 0))
        self._prev = cur
        r = dict(t=round(time.time(), 1), rows_s=round(s["rows"] / dt, 1), launches_s=round(s["launches"] / dt, 1),
                 rows_per_launch=round(s["rows"] / max(1, s["launches"]), 1), tflops=round((cur[0] - prev[0]) / dt / 1e12, 2),
                 tok_pad=round((cur[1] - prev[1]) / max(1, s["rows"]), 1), tok_real=round((cur[2] - prev[2]) / max(1, s["rows"]), 1),
                 build_frac=round(s["build_ns"] / dt / 1e9, 3), wait_frac=round(s["wait_ns"] / dt / 1e9, 3),
                 lat_ms=round(s["lat_ns"] / max(1, s["reqs"]) / 1e6, 2), rows_per_req=round(s["rows"] / max(1, s["reqs"]), 1),
                 crystal=s["crystal"], graphs=len(p.runner.graphs), captures=p.runner.captures, version=p.version,
                 flops=cur[0] - prev[0], pad=cur[1] - prev[1], real=cur[2] - prev[2], dt=dt, shadow_flops=self._shadow_flops(),
                 mem_gb=round(self.torch.cuda.max_memory_reserved() / 2**30, 2))
        self._save_caps()
        if rowexp.ROWS:
            r["rowexp"] = dict(rowexp.ST)
        if self.flat is not None:
            r["a_shapes"] = sorted(((v, *k) for k, v in self.shapes.items()), reverse=True)[:12]
            self.shapes.clear()
            r["flat"] = {k: int(v) for k, v in twostep.ST.items()}
            r["len"] = twostep.len_report()
            r["flat"]["graphs"], r["flat"]["captures"] = len(self.flat.rp.graphs), self.flat.rp.captures
            self.flat.rp.save_caps()
        self.log.write(json.dumps(r) + "\n")
        if twostep.TR:
            Path(os.environ["RL_ACT_TRACE_OUT"]).write_text(json.dumps(twostep.TRACE[-20000:]))
        print("[inferd]", json.dumps(r), flush=True)
        for k in s:
            s[k] = 0


def server_entry(opts: dict[str, Any], cfg_d: dict[str, Any], gpu: int, d: str, stop: Any) -> None:
    import signal
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    os.environ.setdefault("RL_MEGA_ROLE", "actor")
    os.environ.pop("RL_INFER_CID", None)
    from . import patches
    patches.apply(opts)
    Server(cfg_d, opts, gpu, Path(d), stop).run()
    os._exit(0)
