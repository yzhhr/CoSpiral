"""Thin segments: a segment travels with its packed rows and only the raw values the learner reads next to them. Off unless rl.json v2.thin = 1.
kept per decision  counts (4 x u16), cond, cycle-ban slots (the last CYCLE_BAN_SLOTS of history), ban_cards if any, GLOBAL kind / in_combat / room (potion exploration)
kept per action    verb (i8), rel (3 x i16): the exploration choice key (rowflat.fill_inputs)
kept whole         the raw sample of every decision WITHOUT packed rows (has = False): the learner makes its rows, nothing is lost
dropped            types, edges, every other raw / rel row, the rest of history, the bootstrap sample (read only with ppo.recompute_values; its value stays)
A segment stays full when the actor's row version is not the learner's (rl.json v2.row_version), and 1 in FULL_EVERY for checks."""
import json
import numpy as np
from spire.tokenize import SampleBlock, Sample, CYCLE_BAN_SLOTS as NB
FULL_EVERY = 200
BAD = -32768  # value of every raw column that was not sent


def slots(layout):
    from spire.tokenize import Ent
    from spire.schema import ActionCol, G
    return layout.slot(Ent.ACTION, ActionCol.VERB), [layout.slot(Ent.GLOBAL, c) for c in (G.KIND, G.IN_COMBAT, G.ROOM_TYPE)]


def _rows(lo, n):
    c = np.cumsum(n); return np.repeat(lo - (c - n), n) + np.arange(int(c[-1]) if len(c) else 0)


def cut(header, arrays, has, sl):
    """(header, arrays) of ipc.encode_segment, before or after add_rows -> thin (header, arrays); has: packed rows present, per decision"""
    from spire import ipc
    (n,) = ipc._U32.unpack_from(header, 0); h = json.loads(bytes(header[4:4 + n])); a = {m[0]: x.reshape(m[2]) for m, x in zip(h["arrays"], arrays)}; verb, dec = sl
    assert not h.get("n_sibrec", 0), "sibling samples (seat view) have no thin form"
    N = len(a["actions"]); has = np.asarray(has, bool); assert len(has) == N; c = a["s_counts"][:N].astype(np.int64); assert c.min() >= 0 and c.max() < 65536
    end = np.cumsum(c.sum(1)); lo = end - c.sum(1); r = _rows(end - c[:, 3], c[:, 3]); v = a["s_raw"][r, verb]; assert len(v) == 0 or (v.min() >= -128 and v.max() < 128)
    o = {"t_counts": c.astype(np.uint16), "t_verb": v.astype(np.int8), "t_rel": a["s_rel"][r], "t_dec": a["s_raw"][lo][:, dec], "t_cond": a["s_cond"][:N], "t_ban": a["s_history"][:N, -NB:], "t_dim": np.array([a["s_raw"].shape[1], a["s_history"].shape[1]], np.int32)}
    if "s_ban_cards" in a: o["t_ban_cards"] = a["s_ban_cards"][:N]
    m = np.flatnonzero(~has)
    if len(m):
        en = a["s_edges_n"][:N].astype(np.int64); q = _rows(lo[m], c[m].sum(1)); e = _rows((np.cumsum(en) - en)[m], en[m])
        o.update(m_idx=m.astype(np.int32), m_types=a["s_types"][q], m_raw=a["s_raw"][q], m_rel=a["s_rel"][q], m_edges=a["s_edges"][e], m_edges_n=en[m].astype(np.int32), m_history=a["s_history"][m])
    o.update({k: x for k, x in a.items() if k[:2] != "s_"}); man, off, out = [], 0, []
    for k, x in o.items(): x = np.ascontiguousarray(x); man.append([k, x.dtype.str, list(x.shape), off]); off += ipc._pad(x.nbytes); out.append(x)
    h.update(arrays=man, has_boot=False, thin=1, slots=sl); j = json.dumps(h, separators=(",", ":")).encode(); b = ipc._U32.pack(len(j)) + j
    return b + b"\0" * (ipc._pad(len(b)) - len(b)), out


class ThinBlock(SampleBlock):
    """The learner's view: row 0 of a decision = its GLOBAL row, then its action rows; every raw column that was not sent holds BAD. counts are the true ones.
    A whole sample exists only for decisions that came without packed rows or in a full segment; asking for another one is an error."""
    __slots__ = ("whole", "full")  # full: (first index, one past the last, block) of the parts that travelled full

    def __init__(self, counts, verb, rel, dec, cond, ban, dim, ban_cards, whole, sl, full=()):
        n = len(counts); self.counts = counts = np.asarray(counts, np.int64).reshape(-1, 4); na = counts[:, 3]; self.row0 = np.zeros(n + 1, np.int64); np.cumsum(1 + na, out=self.row0[1:]); R = int(self.row0[-1])
        r = _rows(self.row0[:-1] + 1, na); self.raw = np.full((R, dim[0]), BAD, np.int16); self.raw[r, sl[0]] = verb; self.raw[self.row0[:-1][:, None], sl[1]] = dec
        self.rel = np.full((R, 3), -1, np.int16); self.rel[r] = rel; self.types = np.full(R, -1, np.int8); self.edges = np.zeros((0, 3), np.int16); self.edge0 = np.zeros(n + 1, np.int64); self.cond = cond
        self.history = np.zeros((n, dim[1]), np.int16); self.history[:, -NB:] = ban; self.ban_cards = ban_cards; self.whole = whole; self.full = tuple(full); self._fast_flags = None; self._rows = self.row0.tolist(); self._cl = counts.tolist(); self._edges = self.edge0.tolist()

    def _item(self, i):
        i = int(i); s = self.whole.get(i)
        if s is None: s = next((b._item(i - lo) for lo, hi, b in self.full if lo <= i < hi), None)
        if s is None: raise LookupError(f"decision {i} travelled thin: only its packed rows exist")
        return s


def parts(blk, sl):
    """the thin fields of a full or thin block"""
    c = np.asarray(blk.counts, np.int64); na = c[:, 3]; r = _rows(blk.row0[1:] - na, na); g = blk.row0[:-1]
    return dict(counts=c, verb=blk.raw[r, sl[0]], rel=blk.rel[r], dec=blk.raw[g][:, sl[1]], cond=blk.cond, ban=blk.history[:, -NB:], dim=(blk.raw.shape[1], blk.history.shape[1]), ban_cards=blk.ban_cards, whole=dict(blk.whole) if isinstance(blk, ThinBlock) else {})


def concat(blocks, sl):
    """one ThinBlock of full and thin blocks in order; whole samples of thin parts keep their (shifted) index"""
    p = [parts(b, sl) for b in blocks]; o = np.cumsum([0] + [len(b) for b in blocks]); w = {int(o[k]) + i: s for k, q in enumerate(p) for i, s in q["whole"].items()}; assert len({q["dim"] for q in p}) == 1
    f = [y for k, b in enumerate(blocks) for y in ([(int(o[k]) + lo, int(o[k]) + hi, q) for lo, hi, q in b.full] if isinstance(b, ThinBlock) else [(int(o[k]), int(o[k + 1]), b)])]  # a full segment can hold decisions without rows (Crystal)
    bc = None if all(q["ban_cards"] is None for q in p) else np.concatenate([q["ban_cards"] if q["ban_cards"] is not None else np.zeros((len(b), next(x["ban_cards"].shape[1] for x in p if x["ban_cards"] is not None)), np.int16) for q, b in zip(p, blocks)])
    return ThinBlock(*(np.concatenate([q[k] for q in p]) for k in ("counts", "verb", "rel", "dec", "cond", "ban")), p[0]["dim"], bc, w, sl, f)


def is_thin(blob):
    mv = memoryview(blob); n = int.from_bytes(mv[:4], "little"); return bytes(mv[4:4 + n]).find(b'"thin":1') >= 0


def decode(blob):
    """thin blob -> Segment with a ThinBlock"""
    from spire import ipc
    from spire.rollout import Segment, SegmentEnd, EpisodeMeta
    mv = memoryview(blob); (n,) = ipc._U32.unpack_from(mv, 0); h = json.loads(bytes(mv[4:4 + n])); base = ipc._pad(4 + n); assert h["thin"] == 1; sl = h["slots"]
    a = {k: np.frombuffer(mv, np.dtype(d), int(np.prod(s)), base + o).reshape(s) for k, d, s, o in h["arrays"]}; w = {}
    if "m_idx" in a:
        c = a["t_counts"][a["m_idx"]].astype(np.int64); r = np.append(0, np.cumsum(c.sum(1))); e = np.append(0, np.cumsum(a["m_edges_n"], dtype=np.int64)); bc = a.get("t_ban_cards")
        for k, i in enumerate(a["m_idx"].tolist()): x, y = slice(r[k], r[k + 1]), slice(e[k], e[k + 1]); w[i] = Sample(a["m_types"][x], a["m_raw"][x], a["m_rel"][x], a["m_edges"][y], a["t_cond"][i], tuple(int(q) for q in c[k]), a["m_history"][k], None if bc is None else bc[i])
    blk = ThinBlock(a["t_counts"], a["t_verb"], a["t_rel"], a["t_dec"], a["t_cond"], a["t_ban"], a["t_dim"].tolist(), a.get("t_ban_cards"), w, sl); m = h["meta"]; t = h.get("t", (0.0, 0.0))
    seg = Segment(meta=EpisodeMeta(m[0], m[1], tuple(m[2]), m[3], m[4], int(m[5]) if len(m) > 5 else 0, int(m[6]) if len(m) > 6 else 0), start=h["start"], samples=blk, end=SegmentEnd(h["end"]), bootstrap_value=h["boot_value"], bootstrap_sample=None,
                  t_first=float(t[0]), t_last=float(t[1]), **{k: a[k] for k in ipc._STEP_ARRAYS})
    for k in a:
        if k[:2] not in ("t_", "m_") or k in ("t_keep", "t_add"):
            if k not in ipc._STEP_ARRAYS and k != "x_rows": setattr(seg, k, a[k])
    return seg
