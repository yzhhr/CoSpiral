"""The critic's own value target. The policy's advantages stay macro/micro GAE; only the target of the value loss changes.
G_t = r_t + (1 - lam) V_{t+1} + lam G_{t+1}, one trace straight through fight ends and joined cuts; at the end of a chain of joined segments G = r + V(first state after it), or r where the game ended.
lam 1: the return really played as far as the batch knows it, then the critic. A game's end in the batch thus gives the played return; unfinished games stay in, so short games are not over-represented.
Live setting critic_lam: 1.0 (default), 0.95-1.0, or 0 = the target of the policy's GAE as before."""
import threading
import numpy as np
CUR = threading.local()


def critic_returns(segments, lam, rewards=None, joins=None):
    """float32 targets, flat in segment order. gamma is 1."""
    from spire.rollout import SegmentEnd, seat_trace_decay, stitch_joins
    ln = np.fromiter((len(s) for s in segments), np.int64, len(segments)); end = np.cumsum(ln); st = end - ln
    r = np.concatenate([s.rewards for s in segments]).astype(np.float64) if rewards is None else np.asarray(rewards, np.float64); v = np.concatenate([s.values for s in segments]).astype(np.float64)
    joins = stitch_joins(segments) if joins is None else joins; out = np.empty(len(r)); G = V1 = 0.0
    for i in range(len(segments) - 1, -1, -1):
        s, a, b = segments[i], int(st[i]), int(end[i])
        if not joins[i]: G = V1 = 0.0 if s.end == SegmentEnd.TERMINAL else float(s.bootstrap_value)  # joined: G and V1 are those of the next segment's first step
        if b == a: continue
        if lam >= 1.0: out[a:b] = np.cumsum(r[a:b][::-1])[::-1] + G
        else:
            l = seat_trace_decay(lam, len(s.meta.characters)); rs, vs = r[a:b].tolist(), v[a:b].tolist(); o = [0.0] * (b - a); g, w = G, V1
            for t in range(b - a - 1, -1, -1): g = rs[t] + (1 - l) * w + l * g; w = vs[t]; o[t] = g
            out[a:b] = o
        G, V1 = float(out[a]), float(v[a])
    return out.astype(np.float32)


def reach(segments, joins=None):
    """per player count: [share of rows whose chain of joined segments reaches the game's end, mean number of steps from a row to the end of its chain]. The rest of the targets still ends in the critic's own value"""
    from spire.rollout import SegmentEnd, stitch_joins
    joins = stitch_joins(segments) if joins is None else joins; d = {}; end, after = False, 0
    for i in range(len(segments) - 1, -1, -1):
        s = segments[i]; n = len(s)
        if not joins[i]: end, after = s.end == SegmentEnd.TERMINAL, 0
        q = d.setdefault(len(s.meta.characters), [0, 0, 0]); q[0] += n; q[1] += n * end; q[2] += n * after + n * (n + 1) // 2; after += n
    return {str(k): [round(b / max(1, a), 3), round(c / max(1, a), 1)] for k, (a, b, c) in sorted(d.items())}


def lam_of(learner):
    h = learner.__dict__.get("hot"); return float((getattr(h, "now", None) or {}).get("critic_lam", 1.0))


def install(L):
    prep, build = L.Learner.prepare, L.build_batch

    def build_batch(segments, cfg, version, values=None, bootstrap=None, **k):
        rb = build(segments, cfg, version, values, bootstrap, **k); lam = getattr(CUR, "lam", 0.0)
        if lam:
            assert cfg.gamma == 1.0 and values is None and rb.ret_c is None, "critic_lam: gamma 1, stored values, no critic tower"
            t = critic_returns(segments, lam, k.get("rewards")); CUR.stat = dict(lam=lam, reach=reach(segments), minus_gae=round(float((t - rb.returns).mean(dtype=np.float64)), 5), spread=round(float((t - rb.values).std()), 4), spread_gae=round(float((rb.returns - rb.values).std()), 4)); rb.returns = t
        return rb
    L.build_batch = build_batch

    def prepare(self, segments, *a, **k):
        CUR.lam, CUR.stat = lam_of(self), dict(lam=0.0)
        try: p = prep(self, segments, *a, **k); p.critic_target = CUR.stat; return p
        finally: CUR.lam = 0.0
    L.Learner.prepare = prepare
