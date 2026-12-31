"""Who may see what in a packed record (packrows.RowBatch): column manifest, and seat views made by DROPPING rows and column groups.

Rows carry their owner seat (RowBatch.own). Row rule, as rldist.seatview: a teammate's CARD tokens, the content of its OPTION tokens, its
actions, and every kid / var row below them are private; everything else (seat, creature, relic, potion, orb, power, enemy, map rows) is public.
Column rule, per segment and block of columns:
  row    describes the row itself: visible iff the row is
  hand   host calc from the row owner's hand (TURN / TURN_CALC6 / POT_CALC): private to the row's owner
  ref    made by an extractor or by the host for ONE seat, the reference seat = max(DECISION.ACTING_SEAT, 0), from its cards, orbs, energy, ...:
         private to the reference seat, whatever row it is written on
No column aggregates rows of two owners, so nothing has to be split. A dropped column group leaves its learned id
("not given", table rows reg["hidden"] + group) on the row, never bare zeros."""
import numpy as np
from spire.tokenize import Ent
from packrows import RowBatch, SEG

HAND_KIDS = {int(Ent.TURN): None, int(Ent.TURN_CALC6): "c6.3", int(Ent.POT_CALC): "c5.0"}
REF = {  # blocks of extractor columns that depend on the reference seat; the others of a segment describe the row (public_ok) or are unverified
    "tok": ("class.0", "relic.0", "tactical.0", "fool.", "cdm.", "ct2.", "mo1.", "cm1.", "cm2.", "pf1.", "oc1.", "fc1.", "dd1.", "ic1.", "ic2.", "sc1.", "sc2.", "rc1.", "nc1.", "nc2."),
    "kid": ("tactical.0", "cdm.", "c5.6", "c5.9", "c6.0", "prun", "pfoe"), "var": ("class.0",), "act": ("cm1.", "cm2."), "glb": ("",)}
NON_REF = {"class.0.5": (), }  # nothing exempted


def columns(front):
    """{seg: [(name, first column, width)]} in the packed order"""
    from frontv2 import N_INTENT_HOT
    out = {}
    for seg, dec in (("tok", front.dec_tok), ("kid", front.dec_kid), ("var", front.dec_var), ("act", front.dec_act), ("glb", None)):
        b = [("type", len(dec.types)), ("decoder", len(dec.cols))] if dec else []
        if seg == "kid": b.append(("multi", 4))
        b += list(front.plan[seg])
        if seg == "kid" and front.has_so: b += [("sr6", 6), ("fc_it", 17), ("fc_meta", 11), ("fc_grp", 4), ("fc_grpsum", 17 + N_INTENT_HOT)]
        if seg == "kid" and front.has_pv2: b += [("pcm", 25), ("prun", 19), ("pfoe", 19), ("pcx", 14), ("pmn", 14), ("ppm", 14)]
        if seg == "kid": b += ([("child_sr6", 6)] if front.has_so else []) + ([("child_pcm", 25)] if front.has_pv2 else [])
        if seg == "glb" and front.has_c5: b.append(("c5dom", 8))
        lo, o = 0, []
        for n, w in b: o.append((n, lo, w)); lo += w
        assert lo == front.c[seg], (seg, lo, front.c[seg]); out[seg] = o
    return out


def manifest(front, layout):
    """[{seg, group, name, lo, hi (in the grouped order), src (columns in the packed order), owner, visibility, hidden}]; per segment the
    groups row | hand | ref are contiguous. ``order[seg]``: grouped position -> packed column."""
    t = layout.decoder_tables(); from spire.schema import TurnCol
    hand_src = [int(c) for c in (TurnCol.END_BLOCK, TurnCol.END_DMG, TurnCol.END_LOSS, TurnCol.BLOCK_REACHABLE, TurnCol.HP_LOSS_MIN, TurnCol.FLAGS)]; e = int(Ent.TURN); sl = {layout.slot(Ent.TURN, c) for c in hand_src}
    n = len(layout.specs[Ent.TURN].nums); hc = {int(t["num_wcol"][e][j]) for j in range(n) if int(t["num_src"][e][j]) in sl or int(t["num_src2"][e][j]) in sl and layout.specs[Ent.TURN].nums[j].src2 is not None}
    fc = {int(t["num_wcol"][int(Ent.FOE)][j]) for j in range(len(layout.specs[Ent.FOE].nums))}; rows, order = [], {}
    for seg, blocks in columns(front).items():
        g = {"row": [], "hand": [], "ref": []}
        for nm, lo, w in blocks:
            if nm == "decoder" and seg == "kid":
                cs = np.array(front.dec_kid.cols); k = np.where(np.isin(cs, list(hc)), 1, np.where(np.isin(cs, list(fc)), 2, 0))
                for i, q in enumerate(("row", "hand", "ref")): g[q].append((("decoder", "decoder.TURN hand columns", "decoder.FOE")[i], (lo + np.flatnonzero(k == i)).tolist()))
            else:
                q = "hand" if nm in ("c6.3", "c5.0") else "ref" if any(nm.startswith(x) for x in REF[seg]) else "row"
                g[q].append((nm, list(range(lo, lo + w))))
        pos, o = 0, []
        for q in ("row", "hand", "ref"):
            for nm, src in g[q]:
                rows.append(dict(seg=seg, group=q, name=nm, lo=pos, hi=pos + len(src), src=src, owner={"row": "row owner (own seat / teammate), or public / enemy / run for unowned rows", "hand": "row owner", "ref": "reference seat"}[q],
                                 visibility={"row": "as the row", "hand": "private to owner", "ref": "private to reference seat"}[q], hidden=q != "row"))
                pos += len(src); o += src
        order[seg] = np.array(o, np.int64); assert sorted(o) == list(range(front.c[seg]))
    return rows, order


class SeatViews:
    def __init__(self, front, layout):
        self.m, self.order = manifest(front, layout); self.front = front; self.nt = {s: len(getattr(front, "dec_" + s).types) for s in SEG[:4]}
        self.types = {s: np.array(getattr(front, "dec_" + s).types) for s in SEG[:4]}; self.group = {}
        for seg in SEG:
            z = np.zeros(max(front.c[seg], 1), np.int8)
            for r in self.m:
                if r["seg"] == seg: z[r["src"]] = {"row": 0, "hand": 1, "ref": 2}[r["group"]]
            self.group[seg] = z

    def view(self, rb, i, seat, ref):
        """what ``seat`` may see of sample i: (visible (rows,), keep (scalar entries,), hidden groups per row (rows, 2)). ref = max(acting seat, 0).
        Rows are masked, not renumbered: links and sample layout stay valid."""
        q = rb.take([i]); c = q.n[0, 4:8]; cs = np.concatenate([[0], np.cumsum(c)]); own = q.own; r = (q.a["key"] >> 11).astype(np.int64); col = (q.a["key"] & 2047).astype(np.int64); seg = np.searchsorted(cs[1:], r, side="right")
        ty = np.zeros(cs[4], np.int64)
        for j, s in enumerate(SEG[:4]): h = (seg == j) & (col < self.nt[s]); ty[r[h]] = self.types[s][col[h]]
        mate = (own >= 0) & (own != seat); vis = np.ones(cs[4] + 1, bool); priv = np.isin(ty, (int(Ent.CARD), int(Ent.OPTION), int(Ent.ACTION))); vis[:-1] = ~(mate & priv)
        kt = q.a["kid"][:, 0:3]; par = kt[:, 2].astype(np.int64); k0 = cs[1]; a = np.flatnonzero(par >= 0); vis[k0 + a] &= vis[par[a]]
        d = q.a["var"][:, 2].astype(np.int64); a = np.flatnonzero(d >= 0); vis[cs[2] + a] &= vis[d[a]]
        gr = np.zeros(len(r), np.int8)
        for j, s in enumerate(SEG): h = seg == j; gr[h] = self.group[s][col[h]]
        m1 = np.append(mate, False); drop = (gr == 1) & m1[r] | (gr == 2) & (seat != ref); hid = np.zeros((cs[4] + 1, 2), bool); np.logical_or.at(hid, (r[drop], gr[drop] - 1), True)
        return vis, vis[r] & ~drop, hid
