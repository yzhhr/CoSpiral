"""Lossless wire/storage form of packrows.RowBatch: structure-aware streams (per-row counts, in-row column deltas, byte planes), then a
general compressor over the samples of one segment (consecutive decisions repeat most rows). encode() on the actor CPU, decode() once at
learner ingest. System libraries through ctypes, GIL released."""
import ctypes, ctypes.util, os, struct
import numpy as np
from packrows import RowBatch, PARTS, NX

_z = ctypes.CDLL("libzstd.so.1"); _l = ctypes.CDLL("liblz4.so.1")
for f in ("ZSTD_compress", "ZSTD_decompress", "ZSTD_compressBound"): getattr(_z, f).restype = ctypes.c_size_t
_z.ZSTD_isError.argtypes = [ctypes.c_size_t]; P, N, I = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
_z.ZSTD_compress.argtypes = [P, N, P, N, I]; _z.ZSTD_decompress.argtypes = [P, N, P, N]; _z.ZSTD_compressBound.argtypes = [N]
_l.LZ4_compress_default.argtypes = [P, P, I, I]; _l.LZ4_decompress_safe.argtypes = [P, P, I, I]; _l.LZ4_compressBound.argtypes = [I]


def _comp(b, how):
    a = np.frombuffer(b, np.uint8); n = len(a)
    if how == "raw": return b
    if how == "lz4":
        out = np.empty(_l.LZ4_compressBound(n), np.uint8); m = _l.LZ4_compress_default(a.ctypes.data, out.ctypes.data, n, len(out)); assert m > 0
    else:
        out = np.empty(_z.ZSTD_compressBound(n), np.uint8); m = _z.ZSTD_compress(out.ctypes.data, len(out), a.ctypes.data, n, int(how[4:])); assert not _z.ZSTD_isError(m)
    return out[:m].tobytes()


def _decomp(b, n, how):
    if how == "raw": return np.frombuffer(b, np.uint8)
    a = np.frombuffer(b, np.uint8); out = np.empty(n, np.uint8)
    m = _l.LZ4_decompress_safe(a.ctypes.data, out.ctypes.data, len(a), n) if how == "lz4" else _z.ZSTD_decompress(out.ctypes.data, n, a.ctypes.data, len(a))
    assert m == n, "corrupt row block"
    return out


def _planes(x):  # u16 / i16 -> low bytes, high bytes
    v = np.ascontiguousarray(x).reshape(-1).view(np.uint8); return [v[0::2], v[1::2]]


HOW = ("raw", "lz4", "zstd1", "zstd3")


_so = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libwire.so"); _w = ctypes.CDLL(_so) if os.path.exists(_so) else None
LINKS = (("tok", 2), ("kid", 4), ("var", 4), ("act", 3), ("edge", 3)); _a = lambda x: ctypes.c_void_p(x.ctypes.data); _i = ctypes.c_int64  # noqa: E731
if _w: _w.dec_keys.restype = _i


def encode(rb, how="zstd1"):
    """keys must be sorted inside a sample (PackCodec.split produces them so); C, same bytes as encode_np"""
    if _w is None: return encode_np(rb, how)
    n = np.ascontiguousarray(rb.n, np.int64); S = len(rb); R = int(n[:, 4:8].sum() + S + n[:, NX].sum()); mf, mi = int(n[:, 0].sum()), int(n[:, 2].sum()); L = [int(n[:, 4 + q].sum()) for q in range(5)]
    own = np.ascontiguousarray(rb.own); nb = 4 * S * (NX + 1) + S + 2 * R + 4 * mf + 3 * mi + sum(2 * m * w for m, (_, w) in zip(L, LINKS)) + own.nbytes; x = np.empty(nb, np.uint8); p = 0

    def put(m):
        nonlocal p
        y = x[p:p + m]; p += m; return y
    put(4 * S * (NX + 1))[:] = n.astype(np.int32).reshape(-1).view(np.uint8); put(S)[:] = rb.has.view(np.uint8)
    for kk, vv, j, sb, m in (("key", "val", 0, 11, mf), ("ikey", "ival", 2, 4, mi)):
        k, c, lo = np.ascontiguousarray(rb.a[kk], np.uint32), put(R), put(m); assert len(k) == m; hi = put(m) if sb == 11 else None
        rc = _w.enc_keys(_i(S), _a(n), _i(j), sb, _a(k), _a(c), _a(lo), _a(hi) if hi is not None else None); assert rc == 0, ("", "keys not sorted", "more than 255 entries in a row")[rc]
        v = np.ascontiguousarray(rb.a[vv]); assert len(v) == m and v.itemsize == 2; _w.split16(_i(m), _i(1), _a(v), _a(put(2 * m)))
    for (nm, w), m in zip(LINKS, L): v = np.ascontiguousarray(rb.a[nm], np.int16); assert v.shape == (m, w); _w.split16(_i(m), _i(w), _a(v), _a(put(2 * m * w)))
    put(own.nbytes)[:] = own.view(np.uint8); assert p == nb; v = rb.version.encode(); return struct.pack("<IIBB", S, nb, HOW.index(how), len(v)) + v + _comp(x.tobytes(), how)


def encode_np(rb, how="zstd1"):
    """keys must be sorted inside a sample (PackCodec.split produces them so)"""
    n = rb.n; c = n[:, 4:8]; rows = c.sum(1) + 1 + n[:, NX]; r0 = np.cumsum(rows) - rows; R = int(rows.sum()); st = []
    for kk, vv, j, sb in (("key", "val", 0, 11), ("ikey", "ival", 2, 4)):
        k = rb.a[kk]; r = (k >> sb).astype(np.int64) + np.repeat(r0, n[:, j]); col = (k & ((1 << sb) - 1)).astype(np.int32); cnt = np.bincount(r, minlength=R); assert cnt.max(initial=0) < 256
        d = np.diff(col, prepend=0); new = np.diff(r, prepend=-1) != 0; d[new] = col[new]; assert d.min(initial=0) >= 0, "keys not sorted"
        st += [cnt.astype(np.uint8), *([d.astype(np.uint8)] if sb == 4 else _planes(d.astype(np.uint16))), *_planes(rb.a[vv])]
    for p, w in (("tok", 2), ("kid", 4), ("var", 4), ("act", 3), ("edge", 3)):
        for q in range(w): st += _planes(rb.a[p][:, q])
    body = b"".join(x.tobytes() for x in (n.astype(np.int32), rb.has.astype(np.uint8), *st, rb.own))
    v = rb.version.encode(); return struct.pack("<IIBB", len(rb), len(body), HOW.index(how), len(v)) + v + _comp(body, how)


def decode(b):
    if _w is None: return decode_np(b)
    S, nb, h, lv = struct.unpack_from("<IIBB", b); o = 10 + lv; ver = bytes(b[10:o]).decode(); x = _decomp(memoryview(b)[o:], nb, HOW[h]); p = 0

    def get(m):
        nonlocal p
        assert p + m <= nb, "corrupt row block"; y = x[p:p + m]; p += m; return y
    n = np.ascontiguousarray(np.frombuffer(get(4 * S * (NX + 1)).tobytes(), np.int32).reshape(S, NX + 1), np.int64); assert (n >= 0).all(); has = get(S).astype(bool); R = int(n[:, 4:8].sum() + S + n[:, NX].sum()); a = {}
    for kk, vv, j, sb in (("key", "val", 0, 11), ("ikey", "ival", 2, 4)):
        m = int(n[:, j].sum()); c, lo = get(R), get(m); hi = get(m) if sb == 11 else None; assert int(c.sum(dtype=np.int64)) == m, "corrupt row block"; k, v = np.empty(m, np.uint32), np.empty(m, np.uint16)
        _w.dec_keys(_i(S), _a(n), sb, _a(c), _a(lo), _a(hi) if hi is not None else None, _a(k)); _w.join16(_i(m), _i(1), _a(get(2 * m)), _a(v)); a[kk], a[vv] = k, v
    for q, (nm, w) in enumerate(LINKS): m = int(n[:, 4 + q].sum()); v = np.empty((m, w), np.int16); _w.join16(_i(m), _i(w), _a(get(2 * m * w)), _a(v)); a[nm] = v
    own = get(int(n[:, 4:8].sum())).view(np.int8).copy(); assert p == nb; return RowBatch(a, n, has, ver, own)


def decode_np(b):
    S, nb, h, lv = struct.unpack_from("<IIBB", b); o = 10 + lv; ver = bytes(b[10:o]).decode(); x = _decomp(memoryview(b)[o:], nb, HOW[h]); p = 0

    def get(m):
        nonlocal p
        y = x[p:p + m]; p += m; return y
    n = get(4 * S * (NX + 1)).view(np.int32).reshape(S, NX + 1).astype(np.int64) if S else np.zeros((0, NX + 1), np.int64); has = get(S).astype(bool); rows = n[:, 4:8].sum(1) + 1 + n[:, NX]; R = int(rows.sum()); a = {}

    def u16(m):
        y = np.empty(2 * m, np.uint8); y[0::2] = get(m); y[1::2] = get(m); return y.view(np.uint16)
    loc = np.arange(R) - np.repeat(np.cumsum(rows) - rows, rows)
    for kk, vv, j, sb in (("key", "val", 0, 11), ("ikey", "ival", 2, 4)):
        m = int(n[:, j].sum()); cnt = get(R).astype(np.int64); d = (get(m) if sb == 4 else u16(m)).astype(np.int64); cs = np.cumsum(d); s0 = np.cumsum(cnt) - cnt; ne = cnt > 0
        base = np.zeros(R, np.int64); base[ne] = cs[s0[ne]] - d[s0[ne]]; a[kk] = (np.repeat(loc, cnt) << sb | (cs - np.repeat(base, cnt))).astype(np.uint32); a[vv] = u16(m)
    for q, (nm, w) in enumerate((("tok", 2), ("kid", 4), ("var", 4), ("act", 3), ("edge", 3))):
        m = int(n[:, 4 + q].sum()); a[nm] = np.stack([u16(m).view(np.int16) for _ in range(w)], 1)
    own = get(int(n[:, 4:8].sum())).view(np.int8)
    assert p == nb
    return RowBatch(a, n, has, ver, own)


def head(b):
    """(samples, body bytes, compressor, version, offset of the body) without decoding"""
    S, nb, h, lv = struct.unpack_from("<IIBB", b); return S, nb, h, bytes(b[10:10 + lv]).decode(), 10 + lv


def decode_many(bs, threads=8):
    """RowBatch.concat([decode(b) for b in bs]) with three C calls in total: per-block Python work would wait for the interpreter lock again and again in a busy learner"""
    if _w is None or not bs: return RowBatch.concat([decode(b) for b in bs])
    H = [head(b) for b in bs]; assert len({h[3] for h in H}) == 1, "rows of several versions"; N = len(bs); V = [np.frombuffer(b, np.uint8) for b in bs]; I = lambda x: np.array(x, np.int64)  # noqa: E731
    nb = I([h[1] for h in H]); off = np.cumsum((nb + 63) // 64 * 64) - (nb + 63) // 64 * 64; body = np.empty(int(off[-1] + nb[-1]), np.uint8); how = np.array([h[2] for h in H], np.int32); ln = I([len(v) - h[4] for v, h in zip(V, H)])
    src = (ctypes.c_void_p * N)(*(v.ctypes.data + h[4] for v, h in zip(V, H))); _w.unpack_many.restype = _w.decode_many.restype = _i
    bad = _w.unpack_many(_i(N), src, _a(ln), _a(how), _a(body), _a(off), _a(nb), threads); assert bad == 0, f"corrupt row block {bad - 1}"
    S = I([h[0] for h in H]); s0 = np.concatenate([[0], np.cumsum(S)]).astype(np.int64); assert (41 * S <= nb).all(), "corrupt row block"
    n = np.concatenate([body[o:o + 40 * s].view(np.int32) for o, s in zip(off, S)]).reshape(-1, NX + 1).astype(np.int64); has = np.concatenate([body[o + 40 * s:o + 41 * s] for o, s in zip(off, S)]).astype(bool); assert (n >= 0).all() and (n[:, 0] < 1 << 24).all(), "corrupt row block"
    cs = np.concatenate([np.zeros((1, NX + 1), np.int64), np.cumsum(n, 0)]); at = np.ascontiguousarray(cs[s0[:-1]]); t = cs[-1]; e = lambda m, w, d: np.empty((int(m), w) if w else int(m), d)  # noqa: E731
    a = dict(key=e(t[0], 0, np.uint32), val=e(t[0], 0, np.uint16), ikey=e(t[2], 0, np.uint32), ival=e(t[2], 0, np.uint16)); a.update({nm: e(t[4 + q], w, np.int16) for q, (nm, w) in enumerate(LINKS)}); own = e(t[4:8].sum(), 0, np.int8)
    bad = _w.decode_many(_i(N), _a(body), _a(off), _a(nb), _a(s0), _a(n), _a(at), *(_a(a[k]) for k in ("key", "val", "ikey", "ival", "tok", "kid", "var", "act", "edge")), _a(own), threads); assert bad == 0, f"corrupt row block {bad - 1}"
    return RowBatch(a, n, has, H[0][3], own)
