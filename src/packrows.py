"""Actor-side export of the FULLY packed front end v2 input: the learner receives only sparse feature matrices, sparse id bags and ready
index arrays (FrontV2.k_from_coo) and runs no decode, no lookup and no layout work. Supersedes mechrows.py in the main run.

record of one sample, independent of padding and neighbours:
  scalars  key u32 = entity row << 11 | column, bf16 bits      ids  key u32 = entity row << 4 | slot, u16 table row
  links    i16, entity rows of the sample (tok | kid | var | act order), -1 = none:
           tok: link | flag acting seat;  kid: link, parent kid, target token, counts-for-globals flag;
           var: source link, target link, destination row, second destination;  edge: from, to, direction;  act: 3 references
RowBatch is a set of samples stored back to back; PackCodec.split makes it on the actor, collate writes the learner's pinned arrays."""
from __future__ import annotations
import ctypes
import hashlib
import os
from dataclasses import dataclass
import numpy as np
import torch
from frontv2 import SINK
from mechrows import _ranges

_so = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libpackrows.so")  # gcc -O3 -march=x86-64-v3 -fPIC -shared -o libpackrows.so libpackrows.c
_L = ctypes.CDLL(_so) if os.path.exists(_so) else None
_C, _CS = (_L.pack_collate, _L.pack_split) if _L else (None, None)
C_OUT = ("kadr_f", "kval_f", "kadr_i", "kval_i", "k_link", "k_var_dst", "k_var_tgt", "k_kid_parent", "k_kid_dst", "k_kid_glb", "k_edge_src", "k_edge_dst", "k_act_rel", "k_act_seat")
SEG = ("tok", "kid", "var", "act", "glb")
EXTRA = 128  # filler sequences that cover the spare token rows (fused trunk: offsets instead of a grid)
NX = 9  # column of RowBatch.n: extra per-decision rows, one per acting seat when several seats may act (perseat.py), else 0
PARTS = ("key", "val", "ikey", "ival", "tok", "kid", "var", "act", "edge")  # arrays; first axis = entries


@dataclass
class RowBatch:
    a: dict  # PARTS -> array
    n: np.ndarray  # (S, len(PARTS) + 1) entries of every sample, then NX
    has: np.ndarray  # (S,)
    version: str = ""
    own: np.ndarray | None = None  # i8 owner seat of every entity row (tok | kid | var | act order), -1 = nobody; visibility.py

    def __len__(self): return len(self.has)

    def nbytes(self): return sum(x.nbytes for x in self.a.values()) + 2 * self.n.shape[1] * len(self) + (0 if self.own is None else self.own.nbytes)

    def take(self, idx):
        idx = np.asarray(idx, np.int64); st = np.cumsum(self.n, 0) - self.n
        c = self.n[:, 4:8].sum(1)
        return RowBatch({p: self.a[p][_ranges(st[idx, j], self.n[idx, j])[0]] for j, p in enumerate(PARTS)}, self.n[idx], self.has[idx], self.version, None if self.own is None else self.own[_ranges((np.cumsum(c) - c)[idx], c[idx])[0]])

    @staticmethod
    def concat(bs):
        v = {b.version for b in bs if b.has.any()}; assert len(v) <= 1, "mixed feature versions"
        return RowBatch({p: np.concatenate([b.a[p] for b in bs]) for p in PARTS}, np.concatenate([b.n for b in bs]), np.concatenate([b.has for b in bs]), next(iter(v), bs[0].version), None if any(b.own is None for b in bs) else np.concatenate([b.own for b in bs]))


class PackCodec:
    def __init__(self, front, code_version="1"):
        self.front = front; self.w = [int(front.c[s]) for s in SEG]; self.wi = [front.k_tok, 5, front.dec_var.k_ids, front.k_act, 1]
        assert max(self.w) < 2048 and max(self.wi) <= 16
        self.version = hashlib.sha1(repr((code_version, self.w, self.wi, front.plan, sorted(front.reg.items()))).encode()).hexdigest()[:12]

    # ------------------------------------------------------------ actor GPU: static shapes, for the actor's CUDA graph
    @torch.no_grad()
    def encode(self, k, cap, icap):
        f = torch.cat([k["F_" + s].reshape(-1) for s in SEG]).to(torch.bfloat16); g = torch.cat([k["ids_" + s].reshape(-1) for s in SEG])
        nf, ni = f != 0, g != 0; a = torch.nonzero_static(nf, size=cap, fill_value=0)[:, 0]; b = torch.nonzero_static(ni, size=icap, fill_value=0)[:, 0]
        idx = torch.cat([torch.where(k["link_ok"], k["link"], -1), k["var_dst"], k["var_tgt"], k["kid_parent"], k["kid_dst"], k["kid_glb"], k["edge_src"], k["edge_dst"],
                         k["act_rel"].reshape(-1), k["act_seat"].long(), k["own"]]).to(torch.int32)
        return a.to(torch.int32), f[a].view(torch.int16), b.to(torch.int32), g[b].to(torch.int16), idx, torch.stack([nf.sum(), ni.sum()]).to(torch.int32)

    # ------------------------------------------------------------ actor CPU
    def split(self, enc, counts, edges, sh):
        """enc: host arrays of encode(); counts (n, 4), edges (n,): rows and edge entries of the batch's n real samples"""
        a, v, b, g, x, cnt = enc; c = np.asarray(counts, np.int64); e = np.asarray(edges, np.int64); S = len(c); nf, ni = int(cnt[0]), int(cnt[1])
        if nf > len(a) or ni > len(b):  # never cut: the learner makes these rows itself
            z = {"key": np.uint32, "val": np.uint16, "ikey": np.uint32, "ival": np.uint16}
            return RowBatch({p: np.zeros((0,) if p in z else (0, {"tok": 2, "kid": 4, "var": 4, "act": 3, "edge": 3}[p]), z.get(p, np.int16)) for p in PARTS}, np.zeros((S, NX + 1), np.int64), np.zeros(S, bool), self.version, np.zeros(0, np.int8))
        B, T, A, Nk, Nv, Ne = sh.batch, sh.tokens, sh.actions, sh.kids, sh.vars, sh.edges; BT, NA = B * T, B * A
        cs = np.concatenate([np.zeros((S, 1), np.int64), np.cumsum(c, 1)], 1); f0 = np.stack([np.cumsum(c[:, j]) - c[:, j] for j in range(4)], 1); e0 = np.cumsum(e) - e
        arr, n = {}, np.zeros((S, NX + 1), np.int64)
        rows = [BT, Nk, Nv, NA, B]
        for kk, vv, ad, va, w, sb, ty, m in (("key", "val", a[:nf], v[:nf], self.w, 11, np.uint16, 0), ("ikey", "ival", b[:ni], g[:ni], self.wi, 4, np.uint16, 2)):
            ad = ad.astype(np.int64); lim = np.cumsum([r * q for r, q in zip(rows, w)]); seg = np.searchsorted(lim, ad, side="right"); W = np.array(w)[seg]
            r, col = np.divmod(ad - np.concatenate([[0], lim[:-1]])[seg], W); s, l = np.zeros_like(r), np.zeros_like(r)
            for j, q in enumerate((T, None, None, A, 1)):
                z = seg == j
                if q is not None: s[z], l[z] = np.divmod(r[z], q)
                else: s[z] = np.searchsorted(f0[:, j] + c[:, j], r[z], side="right"); l[z] = r[z] - f0[np.minimum(s[z], S - 1), j]
            ok = s < S; s, l, col, seg, va = s[ok], l[ok], col[ok], seg[ok], va[ok]; o = np.argsort(s, kind="stable")
            arr[kk] = ((cs[s, seg] + l)[o] << sb | col[o]).astype(np.uint32); arr[vv] = va[o].view(ty); n[:, m] = n[:, m + 1] = np.bincount(s, minlength=S)
        p = np.split(x.astype(np.int64), np.cumsum([BT + Nk + 2 * Nv, Nv, Nv, Nk, Nk, Nk, Ne, Ne, 3 * NA, BT])); link, vd, vt, kp, kd, kg, es, ed, ar, seat, own = p
        tok = lambda r, s, ok: np.where(ok, r - s * T, -1)  # noqa: E731  flat token address -> token of the sample
        it, st = _ranges(np.arange(S) * T, c[:, 0]); arr["tok"] = np.stack([tok(link[it], st, link[it] >= 0), seat[it]], 1)
        ik, sk = _ranges(f0[:, 1], c[:, 1]); lk = link[BT + ik]
        arr["kid"] = np.stack([tok(lk, sk, lk >= 0), np.where(kp[ik] < Nk, kp[ik] - f0[sk, 1], -1), tok(kd[ik], sk, kd[ik] < BT), kg[ik] < B], 1)
        iv, sv = _ranges(f0[:, 2], c[:, 2]); l1, l2, d = link[BT + Nk + iv], link[BT + Nk + Nv + iv], vd[iv]
        dr = np.where(d < BT, d - sv * T, np.where(d < BT + Nk, d - BT - f0[sv, 1] + cs[sv, 1], np.where(d < BT + Nk + NA, d - BT - Nk - sv * A + cs[sv, 3], -1)))
        arr["var"] = np.stack([tok(l1, sv, l1 >= 0), tok(l2, sv, l2 >= 0), dr, tok(vt[iv], sv, vt[iv] < BT)], 1)
        ia, sa = _ranges(np.arange(S) * A, c[:, 3]); r3 = ar.reshape(NA, 3)[ia]; arr["act"] = np.where(r3 < BT, r3 - sa[:, None] * T, -1)
        ie, se = _ranges(e0, e); q = ed[ie]; ok = q < 2 * BT; arr["edge"] = np.stack([np.where(ok, q % BT - se * T, -1), np.where(ok, es[ie] - se * T, -1), np.where(ok, q // BT, 0)], 1)
        for j, q_ in ((4, c[:, 0]), (5, c[:, 1]), (6, c[:, 2]), (7, c[:, 3]), (8, e)): n[:, j] = q_
        for q_ in PARTS[4:]: arr[q_] = arr[q_].astype(np.int16)
        rows_ = np.concatenate([it, BT + ik, BT + Nk + iv, BT + Nk + Nv + ia]); o = np.argsort(np.concatenate([st, sk, sv, sa]), kind="stable")
        return RowBatch(arr, n, np.ones(S, bool), self.version, own[rows_][o].astype(np.int8))

    def split_c(self, enc, counts, edges, sh):
        """split() in C (GIL released); same records"""
        a, v, b, g, x, cnt = enc; nf, ni = int(cnt[0]), int(cnt[1])
        if nf > len(a) or ni > len(b): return self.split(enc, counts, edges, sh)
        c = np.ascontiguousarray(counts, np.int64); e = np.ascontiguousarray(edges, np.int64); S = len(c); t = c.sum(0); E = int(e.sum()); em = np.empty
        assert t[1] <= sh.kids and t[2] <= sh.vars and E <= sh.edges and S <= sh.batch and c[:, 0].max() <= sh.tokens and c[:, 3].max() <= sh.actions
        o = dict(key=em(nf, np.uint32), val=em(nf, np.uint16), ikey=em(ni, np.uint32), ival=em(ni, np.uint16), tok=em((t[0], 2), np.int16), kid=em((t[1], 4), np.int16), var=em((t[2], 4), np.int16), act=em((t[3], 3), np.int16), edge=em((E, 3), np.int16))
        own, n = em(int(t.sum()), np.int8), em((S, NX + 1), np.int64); I, p = ctypes.c_int64, lambda q: q.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
        d, w, wi = np.array([sh.batch, sh.tokens, sh.actions, sh.kids, sh.vars, sh.edges], np.int64), np.array(self.w, np.int64), np.array(self.wi, np.int64)
        a, v, b, g, x = (np.ascontiguousarray(q) for q in (a, v, b, g, x)); s5, s1 = em((S, 5), np.int64), em(S, np.int64)
        _CS(I(S), p(c), p(e), p(d), p(w), p(wi), I(nf), p(a), p(v), I(ni), p(b), p(g), p(x), *(p(o[q]) for q in PARTS), p(own), p(n), p(s5), p(s1))
        kf, ki = int(n[:, 0].sum()), int(n[:, 2].sum())
        o["key"], o["val"], o["ikey"], o["ival"] = o["key"][:kf], o["val"][:kf], o["ikey"][:ki], o["ival"][:ki]
        return RowBatch(o, n, np.ones(S, bool), self.version, own)

    # ------------------------------------------------------------ learner CPU
    def spec(self, sh, nf, ni, flat=None):
        """name -> (shape, dtype) of the learner's arrays for one padded batch shape and nonzero capacities. flat = (Nt, Na): token and
        action rows are flat lists of these capacities (real rows first, no grid), plus the trunk's index arrays (see flat_index)"""
        B, T, i4, nx = sh.batch, sh.tokens, np.int32, getattr(sh, "nx", 0); BT, NA = flat or (B * T, B * sh.actions)
        ix = dict(f_sid=((BT,), i4), f_p2f=((B * T,), i4), f_f2p=((BT,), i4), f_tok0=((B,), i4), f_asid=((NA,), i4), f_aslot=((NA,), i4), f_a2f=((B * sh.actions,), i4), f_off=((B + EXTRA + 1,), i4)) if flat else {}
        if nx: ix.update(k_xg_sid=((nx,), i4), k_xg_w=((nx,), np.float32), k_single=((B,), np.bool_), k_seat_row=((BT,), i4))
        return dict(kadr_f=((nf,), i4), kval_f=((nf,), np.uint16), kadr_i=((ni,), i4), kval_i=((ni,), np.int16), k_link=((BT + sh.kids + 2 * sh.vars,), i4), k_var_dst=((sh.vars,), i4),
                    k_var_tgt=((sh.vars,), i4), k_kid_parent=((sh.kids,), i4), k_kid_dst=((sh.kids,), i4), k_kid_glb=((sh.kids,), i4), k_edge_src=((sh.edges,), i4), k_edge_dst=((sh.edges,), i4),
                    k_act_rel=((NA, 3), i4), k_act_seat=((BT,), np.bool_), **ix)

    @staticmethod
    def sizes(rb, idx):
        up = lambda n, a: max(a, -(-int(n) // a) * a)  # noqa: E731
        return up(rb.n[idx, 0].sum(), 4096), up(rb.n[idx, 2].sum(), 4096)

    def collate(self, rb, idx, sh, out=None):
        assert rb.version == self.version and rb.has[idx].all(), "samples without rows: make them on the learner first"
        idx = np.asarray(idx, np.int64); q = rb.take(idx); a = q.a; S = len(idx); c = q.n[:, 4:8]
        B, T, A, Nk, Nv, Ne = sh.batch, sh.tokens, sh.actions, sh.kids, sh.vars, sh.edges; BT, NA = B * T, B * A; N = BT + Nk + Nv + NA
        nx = getattr(sh, "nx", 0); xs = q.n[:, NX]; x0 = np.cumsum(xs) - xs; assert xs.sum() <= nx, "extra per-decision rows need shape.nx"
        assert c[:, 1].sum() <= Nk and c[:, 2].sum() <= Nv and q.n[:, 8].sum() <= Ne and c[:, 0].max() <= T and c[:, 3].max() <= A, "padded shape too small"
        o = out if out is not None else {k: np.zeros(s, d) for k, (s, d) in self.spec(sh, *self.sizes(rb, idx)).items()}
        cs = np.concatenate([np.zeros((S, 1), np.int64), np.cumsum(c, 1)], 1); f0 = np.cumsum(c, 0) - c; b = np.arange(S); first = np.stack([b * T, f0[:, 1], f0[:, 2], b * A, b], 1); rows = np.array([BT, Nk, Nv, NA, B + nx])
        for kk, vv, j, w, sb, ka, kv in (("key", "val", 0, self.w, 11, "kadr_f", "kval_f"), ("ikey", "ival", 2, self.wi, 4, "kadr_i", "kval_i")):
            w = np.array(w); lo = np.cumsum(rows * w) - rows * w; add = lo + (first - cs) * w; s = np.repeat(b, q.n[:, j]); r = (a[kk] >> sb).astype(np.int64); seg = (r[:, None] >= cs[s, 1:]).sum(1); m = len(r)
            assert m <= len(o[ka]), "capacity comes from sizes()"
            r = r + np.where(r > cs[s, 4], B + x0[s] - 1 - s, 0)  # acting seats' rows follow the B ordinary ones
            o[ka][:m] = add[s, seg] + r * w[seg] + (a[kk] & ((1 << sb) - 1)); o[ka][m:] = (rows * w).sum(); o[kv][:m] = a[vv].view(o[kv].dtype); o[kv][m:] = 0
        sink = lambda n, base: base + (np.arange(n) & (SINK - 1))  # noqa: E731
        st, sk, sv, sa, se = (np.repeat(b, x) for x in (c[:, 0], c[:, 1], c[:, 2], c[:, 3], q.n[:, 8])); fl = lambda r, s: np.where(r >= 0, r + s * T, -1)  # noqa: E731
        nk, nv, ne = len(sk), len(sv), len(se); tk, kd, vr, ac, eg = (a[p].astype(np.int64) for p in ("tok", "kid", "var", "act", "edge")); it = _ranges(b * T, c[:, 0])[0]
        L = o["k_link"]; L[:] = -1; L[it] = fl(tk[:, 0], st); L[BT:BT + nk] = fl(kd[:, 0], sk); L[BT + Nk:BT + Nk + nv] = fl(vr[:, 0], sv); L[BT + Nk + Nv:BT + Nk + Nv + nv] = fl(vr[:, 1], sv)
        o["k_act_seat"][:] = False; o["k_act_seat"][it] = tk[:, 1] > 0
        if nx:
            z = np.arange(BT) % B; z[it] = np.where(tk[:, 1] > 1, B + x0[st] + tk[:, 1] - 2, st); o["k_seat_row"][:] = z; self.xg_index(xs, sh, o)
        for k, r, s, n, tot, base in (("k_kid_parent", np.where(kd[:, 1] >= 0, kd[:, 1] + f0[sk, 1], -1), sk, nk, Nk, Nk), ("k_kid_dst", fl(kd[:, 2], sk), sk, nk, Nk, BT),
                                      ("k_kid_glb", np.where(kd[:, 3] > 1, B + x0[sk] + kd[:, 3] - 2, np.where(kd[:, 3] > 0, sk, -1)), sk, nk, Nk, B + nx), ("k_var_tgt", fl(vr[:, 3], sv), sv, nv, Nv, N - Nv)):
            z = sink(tot, base); z[:n] = np.where(r >= 0, r, z[:n]); o[k][:] = z
        d = vr[:, 2]; z = sink(Nv, N - Nv); r = np.where(d < cs[sv, 1], d + sv * T, np.where(d < cs[sv, 2], d - cs[sv, 1] + f0[sv, 1] + BT, d - cs[sv, 3] + sv * A + BT + Nk)); z[:nv] = np.where(d >= 0, r, z[:nv]); o["k_var_dst"][:] = z
        z = sink(Ne, 2 * BT); ok = eg[:, 0] >= 0; z[:ne] = np.where(ok, eg[:, 0] + se * T + BT * eg[:, 2], z[:ne]); o["k_edge_dst"][:] = z; z = np.arange(Ne) % BT; z[:ne] = np.where(ok, eg[:, 1] + se * T, z[:ne]); o["k_edge_src"][:] = z
        R = o["k_act_rel"]; R[:] = N; R[_ranges(b * A, c[:, 3])[0]] = np.where(ac >= 0, ac + sa[:, None] * T, N)
        return o

    @staticmethod
    def xg_index(xs, sh, o):
        t = int(xs.sum()); o["k_xg_sid"][:] = np.arange(sh.nx) % sh.batch; o["k_xg_w"][:] = 0; o["k_single"][:] = True; o["k_single"][:len(xs)] = xs == 0
        s = np.repeat(np.arange(len(xs)), xs); o["k_xg_sid"][:t] = s; o["k_xg_w"][:t] = 1.0 / np.maximum(xs, 1)[s]

    @staticmethod
    def flat_index(c, sh, flat, o):
        """index arrays between the flat lists and the (B, T) / (B, A) grids; c = (S, 4) row counts of the batch's samples.
        Rows beyond the real ones: sample 0 for lookups, and grid slot B*T-1, which must be padding (masked as key, its query unused), so no
        gradient reaches them; token slots without a row read row 0, action slots without a row read spread-out rows (their backward adds
        atomically); both are masked by their users."""
        B, T, A = sh.batch, sh.tokens, sh.actions; Nt, Na = flat; S = len(c); b = np.arange(S); nt, na = int(c[:, 0].sum()), int(c[:, 3].sum())
        assert nt <= Nt and na <= Na and S <= B and c[:, 0].max() <= T and c[:, 3].max() <= A, "flat capacity"
        assert nt == Nt or S < B or c[-1, 0] < T, "one free grid slot is needed (put the longest sample first)"
        t0, a0 = np.cumsum(c[:, 0]) - c[:, 0], np.cumsum(c[:, 3]) - c[:, 3]; st, sa = np.repeat(b, c[:, 0]), np.repeat(b, c[:, 3]); it, ia = np.arange(nt), np.arange(na); slot, asl = it - t0[st], ia - a0[sa]
        o["f_sid"][:] = 0; o["f_sid"][:nt] = st; o["f_f2p"][:] = B * T - 1; o["f_f2p"][:nt] = st * T + slot; o["f_p2f"][:] = 0; o["f_p2f"][st * T + slot] = it; o["f_tok0"][:] = 0; o["f_tok0"][:S] = t0
        o["f_asid"][:] = 0; o["f_asid"][:na] = sa; o["f_aslot"][:] = 0; o["f_aslot"][:na] = asl; o["f_a2f"][:] = np.arange(B * A) % Na; o["f_a2f"][sa * A + asl] = ia
        off = o["f_off"]; off[:S] = t0; off[S:B + 1] = nt; e = nt + np.arange(1, EXTRA + 1) * T; assert e[-1] >= Nt, "too much spare capacity"; off[B + 1:] = np.minimum(e, Nt)
        return t0, a0

    def collate_c(self, rb, idx, sh, out, flat=None):
        """collate() in C, straight from the block's arrays into (pinned) ``out``; same bytes"""
        assert rb.version == self.version and rb.has[idx].all(), "samples without rows: make them on the learner first"
        if getattr(rb, "_st", None) is None or rb.n.dtype != np.int64:
            rb.n = np.ascontiguousarray(rb.n, np.int64); rb._st = np.ascontiguousarray(np.cumsum(rb.n, 0) - rb.n)
        ix = np.ascontiguousarray(idx, np.int64); d = np.array([sh.batch, sh.tokens, sh.actions, sh.kids, sh.vars, sh.edges, len(out["kadr_f"]), len(out["kadr_i"]), *(flat or (sh.batch * sh.tokens, sh.batch * sh.actions)), getattr(sh, "nx", 0)], np.int64)
        b = np.arange(len(ix)); tb, ab = self.flat_index(rb.n[ix, 4:8], sh, flat, out) if flat else (b * sh.tokens, b * sh.actions); tb, ab = np.ascontiguousarray(tb, np.int64), np.ascontiguousarray(ab, np.int64)
        p = lambda x: x.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
        w, wi = np.array(self.w, np.int64), np.array(self.wi, np.int64); a = rb.a
        for q in PARTS: assert a[q].flags.c_contiguous
        rc = _C(ctypes.c_int64(len(ix)), p(tb), p(ab), p(ix), p(rb._st), p(rb.n), p(d), p(w), p(wi), *(p(a[q]) for q in PARTS), *(p(out[q]) for q in C_OUT), p(out["k_seat_row"]) if "k_seat_row" in out else None)
        if "k_seat_row" in out: self.xg_index(rb.n[ix, NX], sh, out)
        assert rc == 0, f"capacity {rc} too small"
        return out

    @staticmethod
    def tensors(o):
        return {k: torch.from_numpy(v.view(np.int16)).view(torch.bfloat16) if k == "kval_f" else torch.from_numpy(v) for k, v in o.items()}

    @torch.no_grad()
    def rows(self, k, counts, edges, sh):
        n = [max(1, int(sum((k[p + s] != 0).sum() for s in SEG))) for p in ("F_", "ids_")]
        return (self.split_c if _CS else self.split)([x.cpu().numpy() for x in self.encode(k, *n)], counts, edges, sh)
