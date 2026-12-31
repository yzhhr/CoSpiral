"""Actor-side export of front end v2's parameter-free features ("mech rows") and the learner's collation of them.

record of one sample: (key u32, val bf16-bits u16) of every nonzero scalar and (ikey u32, ival i16) of every nonzero id.
    key = row << 11 | col     row: the sample's entity row (order of Sample.types: tok, kid, var, act); globals: row = n_rows
                              col: column of the row's segment (FrontV2.plan order); ids: 0..2 (I_COLS of tok / kid)
Independent of padding and batch neighbours, so an actor's rows can be collated into any learner batch.
RowCodec.encode   (GPU, static shapes, inside the actor's CUDA graph)  mech -> flat (address, value) + true counts
RowCodec.split    (CPU)  one readback -> RowBlock (one record per sample)
RowCodec.collate  (CPU)  RowBlock + sample index list + batch shape -> what FrontV2.from_coo reads
RowCodec.fill_missing    learner fallback: samples without (matching) rows get them from the learner's own extractor
Nothing is ever cut: an encode whose count exceeds its capacity is reported by split() as "missing" (fallback path).
"""
from __future__ import annotations
import hashlib
from dataclasses import dataclass
import numpy as np
import torch

COL_BITS = 11
SEG = ("tok", "kid", "var", "act", "glb")
I_TOK, I_KID = ("I_lose", "I_gain", "I_aseat"), ("I_pot", "I_potst", "I_seat")


def _ranges(start, n):
    """concatenate arange(start[i], start[i] + n[i]); also the index i of every element"""
    who = np.repeat(np.arange(len(n)), n)
    off = np.cumsum(n) - n
    return np.arange(int(n.sum())) - off[who] + start[who], who


@dataclass
class RowBlock:
    """records of len(self) samples back to back; has[i] False = no rows were recorded for sample i"""
    key: np.ndarray
    val: np.ndarray
    ikey: np.ndarray
    ival: np.ndarray
    n: np.ndarray  # (S,) scalars per sample
    ni: np.ndarray  # (S,) ids per sample
    has: np.ndarray  # (S,) bool
    version: str = ""

    def __len__(self):
        return len(self.n)

    def nbytes(self):
        return self.key.nbytes + self.val.nbytes + self.ikey.nbytes + self.ival.nbytes + 5 * len(self)

    def take(self, idx):
        a, _ = _ranges((np.cumsum(self.n) - self.n)[idx], self.n[idx])
        b, _ = _ranges((np.cumsum(self.ni) - self.ni)[idx], self.ni[idx])
        return RowBlock(self.key[a], self.val[a], self.ikey[b], self.ival[b], self.n[idx], self.ni[idx], self.has[idx], self.version)

    @staticmethod
    def concat(bs):
        assert len({b.version for b in bs if b.has.any()}) <= 1, "mixed feature versions"
        v = next((b.version for b in bs if b.has.any()), bs[0].version)
        return RowBlock(*[np.concatenate([getattr(b, k) for b in bs]) for k in ("key", "val", "ikey", "ival", "n", "ni", "has")], v)


class RowCodec:
    def __init__(self, front, code_version: str = "1"):
        self.front, self.w = front, {s: int(front.widths[s]) for s in SEG}
        assert max(self.w.values()) < 1 << COL_BITS
        # column plan + extractor code version: rows of another feature set are "missing", never misread
        self.version = hashlib.sha1(repr((code_version, front.plan)).encode()).hexdigest()[:12]

    # ---------------------------------------------------------------- actor GPU
    @torch.no_grad()
    def encode(self, mech, cap: int, icap: int):
        """-> (i32 adr[cap], bf16 val[cap], i32 iadr[icap], i16 ival[icap], i32 counts[2]); fixed shapes (CUDA graph)."""
        def flat(names):
            return torch.cat([mech[n].reshape(-1) for n in names])
        f = flat(["M_" + s for s in SEG]).to(torch.bfloat16)
        g = flat(I_TOK + I_KID)
        nf, ni = f != 0, g != 0
        a = torch.nonzero_static(nf, size=cap, fill_value=0)[:, 0]
        b = torch.nonzero_static(ni, size=icap, fill_value=0)[:, 0]
        return a.to(torch.int32), f[a], b.to(torch.int32), g[b].to(torch.int16), torch.stack([nf.sum(), ni.sum()]).to(torch.int32)

    # ---------------------------------------------------------------- actor CPU
    def split(self, enc, counts, shape) -> RowBlock:
        """enc: host numpy (adr, val as u16 bits, iadr, ival, counts); counts (n, 4) rows of the batch's n real samples."""
        adr, val, iadr, ival, cnt = enc
        c = np.asarray(counts, np.int64)
        S, B, T, A = len(c), shape.batch, shape.tokens, shape.actions
        nf, ni = int(cnt[0]), int(cnt[1])
        if nf > len(adr) or ni > len(iadr):
            z = np.zeros(S, np.int32)
            return RowBlock(np.zeros(0, np.uint32), np.zeros(0, np.uint16), np.zeros(0, np.uint32), np.zeros(0, np.int16), z, z,
                            np.zeros(S, bool), self.version)
        adr, val, iadr, ival = adr[:nf].astype(np.int64), val[:nf], iadr[:ni].astype(np.int64), ival[:ni]
        rows = dict(tok=B * T, kid=shape.kids, var=shape.vars, act=B * A, glb=B)
        s, r, col = self._locate(adr, [(rows[g], self.w[g], g) for g in SEG], c, T, A)
        k, v, n = self._group(s, r, col, val, S)
        s, r, col = self._locate(iadr, [(B * T, 1, "tok")] * 3 + [(shape.kids, 1, "kid")] * 3, c, T, A, ids=True)
        ik, iv, m = self._group(s, r, col, ival, S)
        return RowBlock(k, v, ik, iv, n, m, np.ones(S, bool), self.version)

    @staticmethod
    def _locate(adr, blocks, c, T, A, ids=False):
        """flat address -> (sample, row inside the sample, column); padding rows never carry a nonzero"""
        n = c.sum(1)
        first = {"kid": np.cumsum(c[:, 1]) - c[:, 1], "var": np.cumsum(c[:, 2]) - c[:, 2]}
        base = {"tok": 0 * n, "kid": c[:, 0], "var": c[:, 0] + c[:, 1], "act": c[:, :3].sum(1), "glb": n}
        smp, row, col = (np.zeros(len(adr), np.int64) for _ in range(3))
        lo = 0
        ends = np.searchsorted(adr, np.cumsum([r * w for r, w, _ in blocks]))  # adr ascending
        p = 0
        for i, ((nr, w, g), q) in enumerate(zip(blocks, ends)):
            a = adr[p:q] - lo
            rr = a // max(w, 1)
            if g in ("tok", "act"):
                s, r = np.divmod(rr, T if g == "tok" else A)
            elif g == "glb":
                s, r = rr, 0 * rr
            else:
                s = np.searchsorted(first[g] + c[:, 1 if g == "kid" else 2], rr, side="right")
                r = rr - first[g][np.minimum(s, len(c) - 1)]
            if len(s) and s.max() >= len(c):  # features of the padding samples (globals of an empty sample)
                ok = s < len(c)
                s = np.where(ok, s, len(c))
            smp[p:q], col[p:q] = s, (i % 3 if ids else a - rr * w)
            row[p:q] = r + np.append(base[g], 0)[s]
            p, lo = q, lo + nr * w
        return smp, row, col

    @staticmethod
    def _group(s, r, col, val, S):
        ok = s < S
        if not ok.all():
            s, r, col, val = s[ok], r[ok], col[ok], val[ok]
        o = np.argsort(s, kind="stable")
        return (r[o] << COL_BITS | col[o]).astype(np.uint32), val[o], np.bincount(s, minlength=S).astype(np.int32)

    # ---------------------------------------------------------------- learner CPU
    def collate(self, rb: RowBlock, counts, idx, shape, out=None):
        """COO input of FrontV2.from_coo for the samples ``idx`` (batch order) in a batch of ``shape``. counts: (S, 4) of rb's
        samples. ``out``: optional pinned arrays (capacities from :meth:`sizes`); the tail is filled with the sink address."""
        idx = np.asarray(idx, np.int64)
        assert rb.version == self.version and rb.has[idx].all(), "run fill_missing first"
        c = np.asarray(counts, np.int64)[idx]
        T, A, B = shape.tokens, shape.actions, shape.batch
        rows = dict(tok=B * T, kid=shape.kids, var=shape.vars, act=B * A, glb=B)
        lo, x = {}, 0
        for g in SEG:
            lo[g] = x
            x += rows[g] * self.w[g]
        sink = x
        # per (segment, sample): entity row r -> flat address  lo + (r - base + first) * w + col
        cs = np.concatenate([np.zeros((len(idx), 1), np.int64), np.cumsum(c, 1)], 1)  # (b, 5) segment starts; [4] = n_rows
        kid0, var0 = np.cumsum(c[:, 1]) - c[:, 1], np.cumsum(c[:, 2]) - c[:, 2]
        b = np.arange(len(idx))
        first = np.stack([b * T, kid0, var0, b * A, b], 1)  # (b, 5)
        W = np.array([self.w[g] for g in SEG])
        L = np.array([lo[g] for g in SEG])
        add = (L + (first - cs) * W)  # address = add[b, seg] + r * W[seg] + col
        a, who = _ranges((np.cumsum(rb.n) - rb.n)[idx], rb.n[idx])
        key = rb.key[a]
        r, col = (key >> COL_BITS).astype(np.int64), (key & ((1 << COL_BITS) - 1)).astype(np.int64)
        seg = (r[:, None] >= cs[who, 1:]).sum(1)
        adr = add[who, seg] + r * W[seg] + col
        ia, iw = _ranges((np.cumsum(rb.ni) - rb.ni)[idx], rb.ni[idx])
        ikey = rb.ikey[ia]
        r, col = (ikey >> COL_BITS).astype(np.int64), (ikey & 2047).astype(np.int64)
        kid = r >= c[iw, 0]
        iadr = np.where(kid, 3 * B * T + col * shape.kids + kid0[iw] + r - c[iw, 0], col * B * T + iw * T + r)
        isink = 3 * B * T + 3 * shape.kids
        out = out or self.alloc(len(adr), len(iadr))
        for k, v, s in (("adr_f", adr, sink), ("val_f", rb.val[a], 0), ("adr_i", iadr, isink), ("val_i", rb.ival[ia], 0)):
            assert len(v) <= len(out[k]), "capacity comes from sizes()"
            out[k][:len(v)] = v
            out[k][len(v):] = s
        return out

    @staticmethod
    def sizes(rb: RowBlock, idx, align=4096):
        """exact need of a batch, rounded up: a shape dimension of the learner's graph, like kids / vars / edges"""
        up = lambda n, a: max(a, -(-int(n) // a) * a)
        return up(rb.n[idx].sum(), align), up(rb.ni[idx].sum(), 256)

    @staticmethod
    def alloc(n, ni):
        return dict(adr_f=np.zeros(n, np.int32), val_f=np.zeros(n, np.uint16), adr_i=np.zeros(ni, np.int32), val_i=np.zeros(ni, np.int16))

    @staticmethod
    def tensors(out):
        """torch views (bf16 bits stay bits)"""
        return {k: (torch.from_numpy(v.view(np.int16)).view(torch.bfloat16) if k == "val_f" else torch.from_numpy(v)) for k, v in out.items()}

    # ---------------------------------------------------------------- learner fallback
    def fill_missing(self, rb: RowBlock, counts, rows_of) -> RowBlock:
        """rows_of(sample indices) -> RowBlock from the learner's own extractor (rows() over bucketed sub-batches)."""
        if rb.version != self.version:
            rb = RowBlock(rb.key[:0], rb.val[:0], rb.ikey[:0], rb.ival[:0], 0 * rb.n, 0 * rb.ni, np.zeros(len(rb), bool), self.version)
        miss = np.flatnonzero(~rb.has)
        if not len(miss):
            return rb
        new = rows_of(miss)
        assert new.has.all() and len(new) == len(miss)
        both = RowBlock.concat([rb, new])
        pos = np.arange(len(rb))
        pos[miss] = len(rb) + np.arange(len(miss))
        return both.take(pos)

    @torch.no_grad()
    def rows(self, batch, pre, counts, shape) -> RowBlock:
        """eager, exact-size encode of one extracted batch (learner fallback, tests)"""
        m = self.front.mech_from_pre(batch, pre)
        n = [int(sum((m[k] != 0).sum() for k in ks)) for ks in (["M_" + s for s in SEG], I_TOK + I_KID)]
        return self.split(host(self.encode(m, max(1, n[0]), max(1, n[1]))), counts, shape)


def host(enc):
    a, v, b, w, n = (x.cpu() for x in enc)
    return a.numpy(), v.view(torch.int16).numpy().view(np.uint16), b.numpy(), w.numpy(), n.numpy()
