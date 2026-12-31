"""Acting with a main-run net (front end v2) and exporting its packed input rows from the same GPU pass. Off unless RL_ACT_NET is set.

RL_ACT_NET   archs spec name (sw512l4_f2n);  RL_ACT_PATH  dir with archs / frontv2 / packrows / rowwire / rlnet (frozen copy)
RL_ACT_CKPT  initial weights ("state" / "ema" / plain state dict)
server: the inference graph packs once (front.pack) and uses the result twice: policy forward and PackCodec.encode
wire: one record per frame, back to back in the request's shared-memory slot: n (NX + 1 int32), has (int32), PARTS arrays, own
client: a finished frame keeps its record as bytes (Sample.x); a sealed segment encodes them once (rowwire) and carries them as "x_rows"
Decisions with several acting seats: rows of the TEAM frame, has = False (the learner makes the merged rows)."""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import numpy as np

NET = os.environ.get("RL_ACT_NET", "")
WHOLE = os.environ.get("RL_ACT_WHOLE", "0") == "1"
ROWS = bool(NET) and os.environ.get("RL_ACT_ROWS", "1") == "1"
XCAP = int(os.environ.get("RL_ACT_XCAP", str(4 << 20))) if ROWS else 64
PF, PI = float(os.environ.get("ROW_CAP", "34")), float(os.environ.get("ROW_ICAP", "20"))  # entries per padded token slot
SLOTS: dict[str, Any] = {}  # thin.slots of the run's token layout (client)
ST = {"frames": 0, "multi": 0, "over": 0, "split_ns": 0, "write_ns": 0, "bytes": 0}


def path() -> None:
    p = os.environ["RL_ACT_PATH"]
    if p not in sys.path:
        sys.path.insert(0, p)


def caps(sh: Any) -> tuple[int, int]:
    s = sh.batch * sh.tokens
    return -(-int(s * PF) // 4096) * 4096 + 4096, -(-int(s * PI) // 4096) * 4096 + 4096


# --------------------------------------------------------------------------- server
def build(cfg: Any, tok: Any, catalog: Any, v2: dict[str, Any] | None = None) -> Any:
    """v2: the run's rl.json "v2" block; its spec wins over RL_ACT_NET."""
    import torch
    path()
    import rlnet
    spec = v2["spec"] if v2 else rlnet.spec_of(NET)
    if "bf16_res" in spec["ext"].get("front", {}):  # the main run acts and trains with a float32 residual stream
        spec["ext"] = dict(spec["ext"], front=dict(spec["ext"]["front"], bf16_res=False))
    net = rlnet.build(cfg, tok, catalog, spec)
    if hasattr(net.front, "bf16_res"):
        net.front.bf16_res = False
    f = os.environ.get("RL_ACT_CKPT")
    if f:
        ck = torch.load(f, map_location="cpu", weights_only=False)
        for k in ("state", "ema"):
            if k in ck:
                ck = ck[k]
                break
        net.load_state_dict(ck)
    print(f"[rowexp] acting net {NET}: {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M params, "
          f"weights {f or 'random'}, rows {ROWS}, bf16_res {getattr(net.front, 'bf16_res', None)}", flush=True)
    return net


def install_server(pol: Any, net: Any) -> Any:
    """The runner's module packs once per batch; returns the codec."""
    from packrows import PackCodec
    c = pol.runner.net
    codec = PackCodec(net.front)
    ext, box = c._extract_all, {}

    def pack(batch: dict[str, Any], pre: dict[str, Any]) -> dict[str, Any]:
        return net.front.pack(net, batch, net.front.mech_from_pre(batch, pre))

    def enc(k: dict[str, Any], cap: int, icap: int) -> Any:
        return codec.encode(k, cap, icap)
    log: list[Any] = []
    if os.environ.get("RL_ACT_COMPILE", "0") == "1":  # fused kernels instead of ~1,200 small ones per launch
        import fk
        pack0 = pack
        pack, enc = fk._safe(pack, log), fk._safe(enc, log)
        if WHOLE:  # extractor modules and pack as one compiled unit: fusion across modules
            whole = fk._safe(lambda batch, flags: pack0(batch, ext(batch, flags)), log)
    c.rowexp_log = log

    def extract(batch: Any, flags: Any) -> dict[str, Any]:
        b = dict(batch.items())
        box["k"] = whole(b, flags) if WHOLE else pack(b, ext(batch, flags))
        box["n"] = batch["tok_mask"].numel()
        return {"K": box["k"]}

    def tap(batch: Any, pre: Any) -> dict[str, Any]:
        r = enc(box["k"], -(-int(box["n"] * PF) // 4096) * 4096 + 4096, -(-int(box["n"] * PI) // 4096) * 4096 + 4096)
        box.clear()
        return {f"x{i}": v for i, v in enumerate(r)}
    object.__setattr__(c, "_extract_all", extract)
    if ROWS:
        object.__setattr__(c, "rows_tap", tap)
    return codec


def multi_seat(enc: Any, tok: Any) -> np.ndarray:
    """Frames in which several seats may act (perseat.Packer.acting: SEAT rows whose "acts" bit is set)."""
    from spire.tokenize import Ent
    lo = np.asarray(enc.row0)[:-1]
    r = np.flatnonzero(enc.types == int(Ent.SEAT))
    sid = np.searchsorted(enc.row0, r, side="right") - 1
    k = (r - lo[sid] < enc.counts[sid, 0]) & ((enc.raw[r, tok.layout.slot(Ent.SEAT, "acts")] & 1) != 0)
    n = np.bincount(sid[k], minlength=len(lo))
    c = np.bincount(np.minimum(n, 4), minlength=5)
    coop = enc.cond[:, 1] > 1
    for i in range(5):
        ST[f"acting{i}"] = ST.get(f"acting{i}", 0) + int(c[i])
    ST["coop"] = ST.get("coop", 0) + int(coop.sum())
    seats, tk = enc.cond[:, 1].astype(np.int64), enc.counts[:, 0]
    for p in range(1, 5):  # by players: [frames, token rows, frames with several acting seats, acting seats of those]
        w = seats == p
        o = ST.setdefault(f"p{p}", [0, 0, 0, 0])
        for i, v in enumerate((w.sum(), tk[w].sum(), (n[w] > 1).sum(), n[w][n[w] > 1].sum())):
            o[i] += int(v)
    return n > 1


def scatter(codec: Any, lau: Any, counts: np.ndarray, nedge: np.ndarray, multi: np.ndarray, reqs: list[Any], of: np.ndarray, fr: np.ndarray) -> None:
    """Write the records of a finished launch into the slots of its requests (completion thread only)."""
    t0 = time.perf_counter_ns()
    rb = codec.split_c([lau.rows[f"x{i}"].numpy() for i in range(6)], counts, nedge, lau.shape)
    t1 = time.perf_counter_ns()
    has = rb.has & ~multi
    ST["over"] += int((~rb.has).sum())
    ST["multi"] += int(multi.sum())
    write(rb, has, [(reqs[q][2], f) for q, f in zip(of.tolist(), fr.tolist())])
    ST["frames"] += len(has)
    ST["split_ns"] += t1 - t0
    ST["write_ns"] += time.perf_counter_ns() - t1


def write(rb: Any, has: np.ndarray, to: list[tuple[dict[str, np.ndarray], int]]) -> None:
    """Record k of rb goes to entry to[k] = (slot arrays, index)."""
    from packrows import NX, PARTS
    n = np.asarray(rb.n)
    st, nl = (np.cumsum(n, 0) - n).tolist(), n.tolist()
    c = n[:, 4:8].sum(1)
    o0, cl = (np.cumsum(c) - c).tolist(), c.tolist()
    head = np.empty((len(n), NX + 2), np.int32)
    head[:, :NX + 1], head[:, NX + 1] = n, has
    arr = [rb.a[p] for p in PARTS]
    for k, (s, f) in enumerate(to):
        b = b"".join([head[k].tobytes(), *(a[i:i + m].tobytes() for a, i, m in zip(arr, st[k], nl[k])),
                      rb.own[o0[k]:o0[k] + cl[k]].tobytes()])
        at = int(s["h"][9])
        if at + len(b) > XCAP:
            s["xo"][f] = (0, 0)
            ST["over"] += 1
            continue
        s["xr"][at:at + len(b)] = np.frombuffer(b, np.uint8)
        s["xo"][f] = (at, len(b))
        s["h"][9] = at + len(b)
        ST["bytes"] += len(b)


# --------------------------------------------------------------------------- client
def take(s: dict[str, np.ndarray], samples: Any) -> None:
    """Finished request: every sample keeps the bytes of its record."""
    xr = s["xr"]
    for x, (a, n) in zip(samples, s["xo"][:len(samples)].tolist()):
        x.x = xr[a:a + n].tobytes() if n else None


def unpack(recs: list[Any], version: str) -> Any:
    """Per-frame records -> RowBatch."""
    from packrows import NX, PARTS, RowBatch
    dt = {"key": "<u4", "val": "<u2", "ikey": "<u4", "ival": "<u2"}
    w = {"tok": 2, "kid": 4, "var": 4, "act": 3, "edge": 3}
    sz = [np.dtype(dt.get(p, "<i2")).itemsize * w.get(p, 1) for p in PARTS]
    h = 4 * (NX + 2)
    recs = [bytes(h) if r is None else r for r in recs]
    H = np.frombuffer(b"".join([r[:h] for r in recs]), np.int32).reshape(len(recs), NX + 2)
    n = H[:, :NX + 1].astype(np.int64)
    end = np.cumsum(np.concatenate([np.full((len(n), 1), h), n[:, :len(PARTS)] * np.array(sz)], 1), 1).tolist()
    a = {}
    for j, p in enumerate(PARTS):
        v = np.frombuffer(b"".join([r[e[j]:e[j + 1]] for r, e in zip(recs, end)]), dt.get(p, "<i2"))
        a[p] = v.reshape(-1, w[p]) if p in w else v
    own = np.frombuffer(b"".join([r[e[-1]:] for r, e in zip(recs, end)]), np.int8)
    return RowBatch(a, n, H[:, NX + 1] != 0, version, own)


def install_client(v2: dict[str, Any] | None = None) -> None:
    """Sealed segments carry their rows: SampleBlock.from_samples keeps the records, ipc.encode_segment encodes them."""
    import json
    from pathlib import Path
    import spire.ipc as ipc
    from spire.tokenize import SampleBlock
    path()
    import rowwire
    import thin
    cut = {"on": bool((v2 or {}).get("thin")), "slots": None}
    how = os.environ.get("RL_ACT_ZIP", "zstd1")
    mk, enc = SampleBlock.from_samples.__func__, ipc.encode_segment  # type: ignore[attr-defined]
    st = {"seg": 0, "dec": 0, "none": 0, "row_bytes": 0, "blob_bytes": 0, "ns": 0, "thin": 0, "sent_bytes": 0, "cut_ns": 0}
    ver: list[str] = []
    tab: list[int] = []

    def stamp(h: Any) -> Any:
        """the card table of the inference server goes into every segment header; the learner refuses any other"""
        if not tab:
            tab.append(int(json.loads((Path(os.environ["RL_INFER_DIR"]) / "server.json").read_text())["card_table"]))
        (n,) = ipc._U32.unpack_from(h, 0)
        head = json.loads(bytes(h[4:4 + n]))
        head["card_table"] = tab[0]
        if os.environ.get("FC_PKG"):
            head["pkg"] = os.environ["FC_PKG"]
        hj = json.dumps(head, separators=(",", ":")).encode()
        h = ipc._U32.pack(len(hj)) + hj
        return h + b"\0" * (ipc._pad(len(h)) - len(h))

    def from_samples(cls: Any, samples: Any, *a: Any, **k: Any) -> Any:
        b = mk(cls, samples, *a, **k)
        if any(s.x is not None for s in samples):
            b.x = [s.x for s in samples]
        return b
    SampleBlock.from_samples = classmethod(from_samples)  # type: ignore[assignment, method-assign]

    def encode(seg: Any) -> Any:
        h, arr = enc(seg)
        h = stamp(h)
        ev = getattr(seg, "rw_comp", None)
        if ev is not None:  # what every decision brought: floors, elites, bosses, end (rewardw.py)
            (n,) = ipc._U32.unpack_from(h, 0)
            head = json.loads(bytes(h[4:4 + n]))
            ev = np.ascontiguousarray(ev)
            head["arrays"].append(["rw_comp", ev.dtype.str, list(ev.shape), sum(ipc._pad(y.nbytes) for y in arr)])
            head["rw"] = 1
            hj = json.dumps(head, separators=(",", ":")).encode()
            h = ipc._U32.pack(len(hj)) + hj
            h, arr = h + b"\0" * (ipc._pad(len(h)) - len(h)), [*arr, ev]
        recs = getattr(seg.samples, "x", None)
        if recs is None:
            return h, arr
        t = time.perf_counter_ns()
        if not ver:
            ver.append(json.loads((Path(os.environ["RL_INFER_DIR"]) / "server.json").read_text())["rows"])
            if cut["on"] and v2.get("row_version") != ver[0]:  # type: ignore[union-attr]
                cut["on"] = False
                print(f"[rowexp] ALARM row version {ver[0]}, the learner expects {v2.get('row_version')}: full segments are sent", flush=True)  # type: ignore[union-attr]
        rb = unpack(recs, ver[0])
        x = np.frombuffer(rowwire.encode(rb, how), np.uint8)
        st["ns"] += time.perf_counter_ns() - t
        (n,) = ipc._U32.unpack_from(h, 0)  # one more array at the end of the blob
        head = json.loads(bytes(h[4:4 + n]))
        head["arrays"].append(["x_rows", x.dtype.str, [len(x)], sum(ipc._pad(y.nbytes) for y in arr)])
        hj = json.dumps(head, separators=(",", ":")).encode()
        h = ipc._U32.pack(len(hj)) + hj
        st["seg"] += 1
        st["dec"] += len(recs)
        if seg.beh_max_prob is not None:
            p = np.exp(seg.logp.astype(np.float64))
            q = seg.beh_max_prob.astype(np.float64)
            st["mp_n"] = st.get("mp_n", 0) + len(q)
            st["mp_bad"] = st.get("mp_bad", 0) + int((~np.isfinite(q) | (q < p - 1e-5) | (q > 1 + 1e-5)).sum())
            st["mp_hi"] = st.get("mp_hi", 0) + int((q >= .9).sum())
            st["mp_taken_hi"] = st.get("mp_taken_hi", 0) + int((p >= .9).sum())
        st["none"] += sum(r is None for r in recs)
        st["row_bytes"] += len(x)
        st["blob_bytes"] += sum(y.nbytes for y in arr)
        h, arr = h + b"\0" * (ipc._pad(len(h)) - len(h)), [*arr, x]
        if cut["on"] and st["seg"] % thin.FULL_EVERY:  # only what the learner reads; one segment in FULL_EVERY stays full for checks
            t = time.perf_counter_ns()
            h, arr = thin.cut(h, arr, np.asarray(rb.has, bool), SLOTS["thin"])
            st["cut_ns"] += time.perf_counter_ns() - t
            st["thin"] += len(recs)
        st["sent_bytes"] += sum(y.nbytes for y in arr)
        if st["seg"] % 50 == 1:
            print(f"[rowexp] client {json.dumps(st)}", flush=True)
        return h, arr
    ipc.encode_segment = encode
