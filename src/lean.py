"""Learner inputs of the lean front end (FrontV2.forward_lean): distinct var rows, and every gather / scatter as a pair of sorted lists (sumops.py).
collate(codec, rb, idx, sh, out, flat, nu): pack_collate into scratch arrays, then liblean.so; nu = capacity of distinct var rows (uid() counts them)."""
import ctypes, os, threading
import numpy as np
from packrows import EXTRA, NX, PARTS
_L = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "liblean.so")); _L.var_uid.restype = ctypes.c_int64
_p = lambda x: x.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
OUT = ("lp", "lo", "lbp", "lbo", "vp", "vo", "vbp", "vbo", "hp", "ho", "hbp", "hbo", "pp", "po", "pbp", "pbo", "ip", "io", "cp", "co", "cd", "fv", "fc", "fo", "gv", "gr", "go", "gd")
HEADS = ("tp", "to", "tbp", "tbo", "ap", "ao", "abp", "abo")  # reads of the heads: first tokens and action references; the action's sample
HOST = ("k_link", "k_var_dst", "k_var_tgt", "k_kid_parent", "k_kid_dst", "k_kid_glb", "k_edge_src", "k_edge_dst", "kadr_i", "kval_i", "kadr_f", "kval_f")  # stay on the host


class PerThread(threading.local):
    """dict of host buffers, one per thread: every card fills from a thread of its own and the C calls release the GIL"""
    def __init__(self): self.d = {}
    def get(self, k, v=None): return self.d.get(k, v)
    def setdefault(self, k, v): return self.d.setdefault(k, v)
    def __len__(self): return len(self.d)
    def clear(self): self.d.clear()


scratch = PerThread()


def uid(rb, idx):
    """(distinct row of every var row of samples idx, how many)"""
    if getattr(rb, "_vh", None) is None:
        rb.n = np.ascontiguousarray(rb.n, np.int64); rb._st = np.ascontiguousarray(np.cumsum(rb.n, 0) - rb.n); h = np.zeros(int(rb.n[:, 6].sum()) + 1, np.uint64); a = rb.a
        _L.var_hash(ctypes.c_int64(len(rb)), _p(rb._st), _p(rb.n), _p(a["key"]), _p(a["val"]), _p(a["ikey"]), _p(a["ival"]), _p(a["var"]), _p(h)); rb._vh = h
    ix = np.ascontiguousarray(idx, np.int64); u = np.empty(int(rb.n[ix, 6].sum()) + 1, np.int32); return u, int(_L.var_uid(ctypes.c_int64(len(ix)), _p(ix), _p(rb._st), _p(rb.n), _p(rb._vh), _p(u)))


def dims(codec, sh, nf, ni, flat, nu):
    BT, NA = flat; nx = getattr(sh, "nx", 0); nT = codec.front.n_table; G = sh.batch + nx
    return dict(BT=BT, Nk=sh.kids, Nv=sh.vars, NA=NA, G=G, Nu=nu, Ne=sh.edges, cf=nf, ci=ni, B=sh.batch, nx=nx, capK=2 * sh.kids + 64 * nx, nT=nT, capC=min(nT, ni) + ni // 128 + 1)


def spec(codec, sh, nf, ni, flat, nu):
    d = dims(codec, sh, nf, ni, flat, nu); s = {k: v for k, v in codec.spec(sh, nf, ni, flat=flat).items() if k not in HOST}; BT, Nk, G = d["BT"], d["Nk"], d["G"]; L, V, K = BT + Nk + 2 * nu + d["Ne"], 2 * d["Nv"], d["capK"]
    R = BT + Nk + nu + d["NA"] + G; P = sum(pcap(codec, nf)); H = sh.batch + 3 * d["NA"]
    n = dict(lp=L, lo=3 * BT + Nk + 2 * nu + 1, lbp=L, lbo=BT + 1, vp=V, vo=BT + Nk + d["NA"] + 1, vbp=V, vbo=nu + 1, hp=K, ho=BT + G + 1, hbp=K, hbo=Nk + 1, pp=Nk, po=Nk + 1, pbp=Nk, pbo=Nk + 1,
             ip=ni, io=R + sh.batch + 1, cp=ni, co=d["capC"] + 1, cd=d["capC"], fv=nf, fc=nf, fo=R + 1, gv=nf, gr=nf, go=P + 5, gd=P); assert tuple(n) == OUT
    n.update(tp=H, to=H + 1, tbp=H, tbo=BT + 1, ap=d["NA"], ao=d["NA"] + 1, abp=d["NA"], abo=sh.batch + 1)
    s.update({"k_s_" + k: ((v,), np.uint16 if k in ("fv", "gv") else np.int32) for k, v in n.items()}); return s


def pcap(codec, nf):
    """column pieces of every segment's backward (liblean.c: w + cf / 256 + 1)"""
    return [w + nf // 256 + 1 for w in codec.w]


def bans(codec, blk, idx):
    """(sample, table row) pairs of the banned cards of samples idx: the card and its static row"""
    b = None if blk is None else blk.ban_cards
    if b is None: return np.zeros((0, 2), np.int32)
    b = np.asarray(b)[np.asarray(idx, np.int64)]; s, j = np.nonzero(b > 0)
    if not len(s): return np.zeros((0, 2), np.int32)
    rows, off, lev, st = codec.front.ban_map; c = np.minimum(b[s, j].astype(np.int64), rows - 1); q = [np.stack([s, c + off], 1)] + ([np.stack([s, c * lev + st], 1)] if st > 0 else []); return np.concatenate(q).astype(np.int32)


def collate(codec, rb, idx, sh, out, flat, nu, u=None, blk=None):
    idx = np.asarray(idx, np.int64); u, m = uid(rb, idx) if u is None else u; nf, ni = len(out["k_s_fv"]), len(out["k_s_ip"]); full = dict(out)
    for k, (s, t) in codec.spec(sh, nf, ni, flat=flat).items():
        if k in HOST:
            q = scratch.get((k, s)); full[k] = q if q is not None else scratch.setdefault((k, s), np.zeros(s, t))
    if len(scratch) > 400: scratch.clear()
    codec.collate_c(rb, idx, sh, full, flat=flat); c = rb.n[idx].sum(0); d = dims(codec, sh, nf, ni, flat, nu)
    D = np.array([d["BT"], d["Nk"], d["Nv"], d["NA"], d["G"], nu, d["Ne"], nf, ni, c[5], c[6], c[8], m, d["B"], d["nx"], d["capK"], d["nT"], d["capC"]], np.int64); w, wi = np.array(codec.w, np.int64), np.array(codec.wi, np.int64); nxr = int(c[NX])
    xs = full["k_xg_sid"] if "k_xg_sid" in full else np.zeros(1, np.int32)
    ban = np.ascontiguousarray(bans(codec, blk, idx)); I = ctypes.c_int64
    _L.head_lists(I(sh.batch), I(len(idx)), I(d["NA"]), I(int(c[7])), I(d["BT"]), _p(full["f_tok0"]), _p(full["k_act_rel"]), _p(full["f_asid"]), *(_p(out["k_s_" + k]) for k in HEADS))
    rc = _L.lean(_p(D), _p(w), _p(wi), _p(u), _p(xs), ctypes.c_int64(nxr), *(_p(full[k]) for k in ("kadr_f", "kval_f", "kadr_i", "kval_i", "k_link", "k_var_dst", "k_var_tgt", "k_kid_parent", "k_kid_dst", "k_kid_glb", "k_edge_src", "k_edge_dst")), *(_p(out["k_s_" + k]) for k in OUT), _p(ban), ctypes.c_int64(len(ban)))
    assert rc == 0, f"lean capacity {rc} too small"; return out
