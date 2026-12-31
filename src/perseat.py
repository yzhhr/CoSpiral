"""Per-seat acting features for co-op decisions where several seats may act (switch; a decision with one candidate seat is returned unchanged).
Input: one packed record per candidate seat s, made from s's OWN frame: the host's per-seat calc frame, ACTING_SEAT = s, and the SEAT 'acts' bit kept
only for s (isolate(): relic / class / tactical / fool features describe the LOWEST seat with that bit, not ACTING_SEAT). Same rows in every frame.
Output: ONE record; no cell mixes two candidates:
  rows owned by candidate s: from s's record (its hand, orbs, potions, creature, seat token)
  the per-decision vector (glb): a whole row per candidate, same columns and weights as single-player; s's seat token reads row s, the
                                         sample's conditioning is the mean of what the rows give (tok flag / kid flag v >= 2 names row v - 2)
  TURN / TURN_CALC6 (follow the seat): a copy per candidate, reporting to its own seat token and per-decision row
  enemy / run calc rows that differ: a copy per candidate, linked to its SEAT token, counted in its own per-decision row
  enemy TOKEN cells that differ: only the cells that differ: an extra kid row per candidate with columns of their own (frontv2.SEAT_REF: every group an enemy token can have), reporting to that token
  everything else: equal in all frames; a difference is counted in STATS ("not covered"), never hidden"""
import collections, ctypes, os
import numpy as np
from packrows import RowBatch, NX
STATS = collections.Counter()
SH, VAL = {"key": 11, "ikey": 4}, {"key": "val", "ikey": "ival"}
NEW, GLB = 1 << 20, 1 << 21  # row numbers of rows that are being added: kid rows, per-decision rows


def isolate(sample, s, slots):
    """make the sample's frame seat s's own; slots = (Ent.SEAT, seat column, acts column) of the raw rows"""
    r = np.asarray(sample.raw).copy(); m = np.asarray(sample.types)[:len(r)] == slots[0]
    r[m & (r[:, slots[1]] != s), slots[2]] &= ~1; sample.raw = r; return sample


def merge(recs, seat_tok, tok_cols, c_kid, clear=()):
    """recs {seat: one-sample RowBatch}; seat_tok {seat: its SEAT token row}; tok_cols {packed column: SEAT_REF column}; c_kid: first SEAT_REF column;
    clear: (token row, id slot) that name the one acting seat (dropped: several act)"""
    cand = sorted(recs); b = recs[cand[0]]
    if len(cand) == 1: return b
    c0, c1, c2, c3 = map(int, b.n[0, 4:8]); cut, glb = c0 + c1, c0 + c1 + c2 + c3; R = glb + 1; rows = np.arange(R); own = np.append(b.own, -1); mv = None
    for s in cand[1:]:
        r = recs[s]; assert np.array_equal(r.n[0, 4:], b.n[0, 4:]), "frames of one decision differ in rows"
        d = np.flatnonzero(r.own != b.own); mv = d if mv is None else mv
        assert np.array_equal(d, mv) and ((d >= c0) & (d < cut)).all() and (b.own[d] == cand[0]).all() and (r.own[d] == s).all(), "a row changes owner in an unknown way"
        assert all(np.array_equal(r.a[p], b.a[p]) for p in ("var", "act", "edge")) and np.array_equal(r.a["tok"][:, 0], b.a["tok"][:, 0]), "links differ"
    follow = np.zeros(R, bool); follow[mv] = True; cells = {}
    for q in SH:
        for s in cand: k = recs[s].a[q].astype(np.int64); cells[q, s] = (k >> SH[q], k, recs[s].a[VAL[q]])
    # seat-dependent cells of rows that belong to no candidate
    shared = ~np.isin(own, cand) & ~follow; shared[glb] = False; tc = np.array(sorted(tok_cols), np.int64); clear = np.array([r << 4 | k for r, k in clear], np.int64); dep = {}; dup = follow.copy()
    for q in SH:
        u, m = np.unique(np.concatenate([(k << 16 | v.astype(np.int64))[shared[r]] for r, k, v in (cells[q, s] for s in cand)]), return_counts=True)
        dep[q] = np.unique(u[m < len(cand)] >> 16); r = dep[q] >> SH[q]; dup[r[(r >= c0) & (r < cut)]] = True
        r, k = dep[q] >> SH[q], dep[q] & ((1 << SH[q]) - 1); ok = dup[r] | ((r < c0) & np.isin(k, tc) if q == "key" else np.isin(dep[q], clear))
        for z, y in zip(r[~ok], k[~ok]): STATS[("not covered", q, "tok" if z < c0 else "var/act", int(y))] += 1
    D = np.flatnonzero(dup); assert (b.a["kid"][D[~follow[D]] - c0, 0] < 0).all(), "a seat-dependent row already has a link"
    kid, tok = b.a["kid"].copy(), b.a["tok"].copy(); tok[:, 1] = 0; out = {q: ([], [], []) for q in SH}; nk, no = [], []

    def put(q, r, k, v):
        for l, x in zip(out[q], (r, k & ((1 << SH[q]) - 1), v)): l.append(x)
    for j, s in enumerate(cand):
        a = recs[s].a; m = own[c0:cut] == s; m &= ~follow[c0:cut]; kid[m] = a["kid"][m]
        f = a["tok"][:, 1] > 0; assert (own[:c0][f] == s).all(), "acting flag on another seat's row"; tok[f, 1] = 2 + j
        L = a["kid"][D - c0].copy(); L[~follow[D], 0] = seat_tok[s]; L[:, 3] = np.where(L[:, 3] > 0, 2 + j, 0); to = rows.copy(); to[glb] = GLB + j
        if j == 0: kid[D - c0] = L
        else: to[D] = NEW + len(no) + np.arange(len(D)); nk.append(L); no += [s] * len(D)
        for q in SH:
            r, k, v = cells[q, s]; keep = dup[r] | (r == glb) | ((own[r] == s) & ~follow[r])
            if j == 0: keep |= shared[r]
            if q == "key": ref = shared[r] & (r < c0) & np.isin(k, dep[q]) & np.isin(k & 2047, tc); keep &= ~ref; e = r[ref], k[ref] & 2047, v[ref]
            else: keep &= ~np.isin(k, clear)
            put(q, to[r[keep]], k[keep], v[keep])
        for t in np.unique(e[0]):
            m = e[0] == t; put("key", np.full(m.sum(), NEW + len(no)), c_kid + np.array([tok_cols[int(x)] for x in e[1][m]], np.int64), e[2][m]); nk.append(np.array([[seat_tok[s], -1, t, 0]], np.int16)); no.append(s)
    X, a = len(no), {}
    for q in SH:
        r, k, v = (np.concatenate(z) for z in out[q]); r = np.where(r >= GLB, r - GLB + glb + X + 1, np.where(r >= NEW, r - NEW + cut, np.where(r >= cut, r + X, r)))
        o = np.lexsort((k, r)); a[q] = (r[o] << SH[q] | k[o]).astype(np.uint32); a[VAL[q]] = v[o]
    var = b.a["var"].copy(); var[:, 2] = np.where(var[:, 2] >= cut, var[:, 2] + X, var[:, 2])
    a.update(tok=tok, kid=np.concatenate([kid, *nk]).astype(np.int16), var=var, act=b.a["act"], edge=b.a["edge"]); n = b.n.copy()
    n[0, :2], n[0, 2:4], n[0, NX] = len(a["key"]), len(a["ikey"]), len(cand); n[0, 5] += X
    STATS["decisions"] += 1; STATS[f"decisions, {len(cand)} seats"] += 1; STATS[f"kid rows added, {len(cand)} seats"] += X
    return RowBatch(a, n, b.has.copy(), b.version, np.concatenate([b.own[:cut], np.array(no, np.int8), b.own[cut:]]))


_so = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libmerge.so"); _M = ctypes.CDLL(_so) if os.path.exists(_so) else None
ERR = {1: "frames of one decision differ in rows", 2: "links differ", 3: "a row changes owner in an unknown way", 4: "a seat-dependent row already has a link", 5: "acting flag on another seat's row"}


def merge_c(q, j0, cand, seat_tok, tcol, c_kid, clear, cap=3):
    """merge() of the samples j0 .. j0 + len(cand) of the RowBatch q (candidates in seat order), in C"""
    nc = len(cand); st = q._st if getattr(q, "_st", None) is not None else None
    if st is None: q.n = np.ascontiguousarray(q.n, np.int64); st = q._st = np.cumsum(q.n, 0) - q.n; q._own0 = np.cumsum(q.n[:, 4:8].sum(1)) - q.n[:, 4:8].sum(1)
    n = np.ascontiguousarray(q.n[j0:j0 + nc]); P = lambda name, col, w: (ctypes.c_void_p * nc)(*(q.a[name].ctypes.data + int(st[j0 + j, col]) * w for j in range(nc)))  # noqa: E731
    I, V = ctypes.c_int64, lambda x: ctypes.c_void_p(x.ctypes.data)  # noqa: E731
    capf, capi, capk = int(n[:, 0].sum()), int(n[:, 2].sum()), int(n[0, 5]) * nc + 64 * nc * cap; on, unc, nu = np.zeros(10, np.int64), np.zeros((256, 2), np.int64), I(0)
    k, v, ik, iv = np.empty(capf, np.uint32), np.empty(capf, np.uint16), np.empty(capi, np.uint32), np.empty(capi, np.uint16); tok, kid, var = np.empty((n[0, 4], 2), np.int16), np.empty((capk, 4), np.int16), np.empty((n[0, 6], 4), np.int16); own = np.empty(int(n[0, 4:8].sum()) + capk, np.int8)
    cd, sk, cl = np.array(cand, np.int64), np.array([seat_tok[s] for s in cand], np.int64), np.array([r << 4 | z for r, z in clear] or [-1], np.int64)
    rc = _M.merge(I(nc), V(n), P("key", 0, 4), P("val", 0, 2), P("ikey", 2, 4), P("ival", 2, 2), P("tok", 4, 4), P("kid", 5, 8), P("var", 6, 8), P("act", 7, 6), P("edge", 8, 6), (ctypes.c_void_p * nc)(*(q.own.ctypes.data + int(q._own0[j0 + j]) for j in range(nc))),
                  V(cd), V(sk), V(tcol), I(c_kid), V(cl), I(len(clear)), V(k), V(v), I(capf), V(ik), V(iv), I(capi), V(tok), V(kid), I(capk), V(var), V(own), V(on), V(unc), I(256), ctypes.byref(nu))
    if rc in (10, 11, 12) and cap < 100: return merge_c(q, j0, cand, seat_tok, tcol, c_kid, clear, cap * 8)
    assert rc == 0, ERR.get(rc, f"capacity {rc}"); X = int(on[5] - n[0, 5]); a = {}
    for z, c in unc[:min(nu.value, 256)]: STATS[("not covered", "ikey" if z & 2 else "key", "var/act" if z & 1 else "tok", int(c))] += 1
    s = lambda name, col: q.a[name][int(st[j0, col]):int(st[j0, col] + n[0, col])]  # noqa: E731
    a.update(key=k[:on[0]], val=v[:on[0]].view(q.a["val"].dtype), ikey=ik[:on[2]], ival=iv[:on[2]].view(q.a["ival"].dtype), tok=tok, kid=kid[:on[5]], var=var, act=s("act", 7), edge=s("edge", 8))
    STATS["decisions"] += 1; STATS[f"decisions, {nc} seats"] += 1; STATS[f"kid rows added, {nc} seats"] += X
    return RowBatch(a, on[None], q.has[j0:j0 + 1].copy(), q.version, own[:int(on[4:8].sum())])


class Packer:
    """SampleBlock + the host's per-seat calc frames -> merged packed rows (actor segments, teacher shards, learner fallback without frames)"""
    def __init__(self, net, tok, codec, ext, bucket_of=None):
        import frontv2
        from spire.schema import G, Kind, SeatCol
        from spire.tokenize import Ent
        L = tok.layout; self.net, self.tok, self.codec, self.ext, self.bucket_of = net, tok, codec, ext, bucket_of or tok.bucket_of
        assert net.front.seat_ref, "build the net with front.seat_ref=True"
        self.slots = (int(Ent.SEAT), L.slot(Ent.SEAT, SeatCol.SEAT), L.slot(Ent.SEAT, "acts")); self.kind, self.crystal = L.slot(Ent.GLOBAL, G.KIND), int(Kind.CRYSTAL); self.dec, self.aseat = int(Ent.DECISION), L.slot(Ent.DECISION, G.ACTING_SEAT); self.g_aseat = int(G.ACTING_SEAT)
        self.tc, self.c_kid = frontv2.seat_ref_cols(net.front), net.front.c_kid0; self.tcol = np.full(2048, -1, np.int32); self.tcol[list(self.tc)] = list(self.tc.values())

    def acting(self, blk):
        """seats that may act, per sample: [(seat, token row), ...]; same as the owners of the action rows"""
        n = len(blk); c = np.asarray(blk.counts); lo = np.asarray(blk.row0)[:n]; out = [[] for _ in range(n)]; ty = np.asarray(blk.types); r = np.flatnonzero(ty[:len(blk.raw)] == self.slots[0]); sid = np.searchsorted(np.asarray(blk.row0), r, side="right") - 1
        k = (r - lo[sid] < c[sid, 0]) & ((blk.raw[r, self.slots[2]] & 1) != 0)
        for q, i in zip(r[k], sid[k]): out[i].append((int(blk.raw[q, self.slots[1]]), int(q - lo[i])))
        return out

    def seat_frame(self, payload, s):
        """seat s's own calc frame as a tokenized sample; payload = {seat: frame bytes}"""
        from spire.proto import parse_frame, GLOBAL_OFFSET
        w = np.frombuffer(payload[s], np.int32).copy(); w[GLOBAL_OFFSET // 4 + self.g_aseat] = s; return self.tok.encode(parse_frame(w.tobytes()))

    def rows(self, blk, frames=None):
        """frames: per sample {seat: per-seat calc frame bytes} or None (no calc frame: the TEAM frame seen from each seat, counted)"""
        import rowstep
        from spire.tokenize import SampleBlock
        pack = lambda b: rowstep.rows_of(self.net, self.tok, self.bucket_of, self.codec, self.ext, b)  # noqa: E731
        # Crystal: TEAM frame, never merged, as the actor scores it
        act = self.acting(blk); kd = blk.raw[blk.row0[:-1], self.kind]; multi = [i for i, a in enumerate(act) if len(a) > 1 and kd[i] != self.crystal]; one = np.setdiff1d(np.arange(len(blk)), multi); parts, order = [], []
        if len(one): parts.append(pack(blk if len(one) == len(blk) else SampleBlock.from_samples([blk[int(i)] for i in one]))); order.append(one)
        S = []
        for i in multi:
            f = frames[i] if frames is not None else None
            for s, _ in act[i]:
                if f and s in f: x = self.seat_frame(f, s)
                else:
                    x = blk[int(i)]; r = np.asarray(x.raw).copy(); r[np.asarray(x.types)[:len(r)] == self.dec, self.aseat] = s; x.raw = r; STATS["seats without a calc frame"] += 1
                S.append(isolate(x, s, self.slots))
        if S:
            q = pack(SampleBlock.from_samples(S)); j = 0; m = []
            for i in multi:
                x = blk[int(i)]; ty = np.asarray(x.types)[:int(x.counts[0])]; cl = [(int(t), 9) for t in np.flatnonzero(ty == self.dec)]
                cd = [z for z, _ in act[i]]
                if _M is not None and cd == sorted(cd): m.append(merge_c(q, j, cd, dict(act[i]), self.tcol, self.c_kid, cl))
                else: m.append(merge({s: q.take(np.array([j + a])) for a, (s, _) in enumerate(act[i])}, dict(act[i]), self.tc, self.c_kid, cl))
                j += len(act[i])
            parts.append(RowBatch.concat(m)); order.append(np.array(multi))
        inv = np.empty(len(blk), np.int64); inv[np.concatenate(order)] = np.arange(len(blk)); STATS["samples"] += len(blk); return RowBatch.concat(parts).take(inv)
