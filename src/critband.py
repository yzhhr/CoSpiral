"""Critic offsets on PLAYED returns: mean(value the actor stored - return actually played to the end); gate of the value warm-up.
Single player: a cell (character, floor band). Co-op: a cell ("coop", number of players) over the whole game, with its own tolerance.
Games are judged by when they STARTED: the first games to finish are the short, lost ones, and on them every value looks too high. The learner sees a game only when it ends (or after a
full segment), so a game counts once it began at least `wait` seconds ago (by player count; about the 95th percentile of game length), and a group
(character, or player count) counts only while >= `ended` of the games it knows of from that time have ended. Games that lost a segment or went silent are left out.
A cell is good with >= min_games games and |offset| <= tol + one standard error (over games). The gate needs every band of every character seen in single player and every player count in coop."""
import collections, time
import numpy as np
BANDS = (("f1", 0, 1), ("f2-16", 2, 16), ("f17-33", 17, 33), ("f34+", 34, 999))
COL = {"0622f048cb8d": 13}  # packed-row version -> column of TOTAL_FLOOR / 50 in the global row (floorcol.py)


def floors(rb):
    """floor of every sample, from its packed rows (None: unknown row version)"""
    import torch
    c = COL.get(rb.version)
    if c is None: return None
    n = rb.n[:, 0].astype(np.int64); q = np.flatnonzero(rb.a["key"] == c); own = np.searchsorted(np.cumsum(n), q, side="right"); x = np.zeros(len(rb), np.float32)
    x[own] = torch.from_numpy(rb.a["val"].view(np.int16)[q].copy()).view(torch.bfloat16).float().numpy(); return np.rint(x * 50).astype(np.int64)


class Game:
    __slots__ = ("start", "t", "t0", "seg", "cells")

    def __init__(self, start, t): self.start, self.t, self.t0, self.seg, self.cells = start, t, float("inf"), {}, None


class Band:
    def __init__(self, tol=.05, min_games=100, keep=600, coop=(2, 3, 4), coop_tol=.10, ended=.95, wait=(480, 900, 1300, 1500), silent_s=2700.0, names=None):
        self.wait, self.names, self.clock = tuple(wait), names or {}, 0.0
        self.tol, self.min, self.keep, self.coop, self.coop_tol, self.ended, self.silent = tol, min_games, keep, tuple(int(n) for n in coop), coop_tol, ended, silent_s
        self.open, self.g, self.n, self.lost, self.games, self._t = {}, collections.defaultdict(list), 0, 0, 0, None  # key -> (group, Game); group -> games by start

    def add(self, segments, fl, now=None):
        """segments in batch order, fl: floor of every step of the batch"""
        p = 0; self.n += 1; now = time.monotonic() if now is None else now; self._t = None
        for s in segments:
            n = len(s); f = fl[p:p + n]; p += n; ch = [int(c) for c in s.meta.characters if c]
            if len(ch) != 1 and len(ch) not in self.coop: continue
            k = (s.meta.env_id, s.meta.episode_uid, s.meta.seed_id); q = self.open.get(k)
            if q is None: group = self.names.get(ch[0], f"role{ch[0]}") if len(ch) == 1 else ("coop", len(ch)); q = self.open[k] = (group, Game(self.n, now)); self.g[group].append(q[1])
            g = q[1]; g.t = now; g.t0 = min(g.t0, float(s.t_first)); self.clock = max(self.clock, float(s.t_last)); g.seg[int(s.start)] = (np.asarray(s.rewards, np.float64), np.asarray(s.values, np.float64), f, s.end.name)
            at, c = 0, []
            while at in g.seg: c.append(g.seg[at]); at += len(g.seg[at][0])
            if c and len(c) == len(g.seg) and c[-1][3] == "TERMINAL": del self.open[k]; self._done(q[0], g, c)
        if self.n % 10 == 0:  # no first segment, a gap after the end, or silent: never complete
            for k, (group, g) in list(self.open.items()):
                if now - g.t > self.silent or (self.n - g.start >= 10 and (0 not in g.seg or any(x[3] == "TERMINAL" for x in g.seg.values()))): del self.open[k]; self.lost += 1; self.g[group] = [x for x in self.g[group] if x is not g]
        if self.n % 10 == 0:  # only games old enough to count are dropped, the oldest first; younger ones are the next to count (trimming by number alone left none in co-op)
            for group, q in self.g.items():
                w = self.clock - self.wait[(group[1] if isinstance(group, tuple) else 1) - 1]; old = sorted(g.t0 for g in q if g.t0 <= w)
                if len(old) > 4 * self.keep: cut = old[len(old) - 4 * self.keep]; q[:] = [g for g in q if g.t0 >= cut]

    def _done(self, group, g, ch):
        r, v, f = (np.concatenate([c[i] for c in ch]) for i in range(3)); R = np.cumsum(r[::-1])[::-1]; ok = np.isfinite(v); self.games += 1; g.seg = None; g.cells = {}
        for b, lo, hi in ((group[1], 0, 9999),) if isinstance(group, tuple) else BANDS:
            m = ok & (f >= lo) & (f <= hi)
            if m.any(): g.cells[b] = (float((v - R)[m].sum()), int(m.sum()))

    def cohort(self, group):
        """(ended games that count, [ended, known] of the games that began long enough ago, games known in all)"""
        q = self.g[group]; w = self.wait[(group[1] if isinstance(group, tuple) else 1) - 1]; old = [g for g in q if g.t0 <= self.clock - w]; end = [g for g in old if g.cells is not None]
        return (sorted(end, key=lambda g: g.t0)[-self.keep:] if len(end) >= self.ended * len(old) else []), [len(end), len(old), len(q)]

    def table(self):
        """{(character, band) or ("coop", players): (offset, standard error, games)}: mean over decisions, error clustered by game"""
        if self._t is not None: return self._t
        out = {}
        for group in list(self.g):
            by = collections.defaultdict(list)
            for g in self.cohort(group)[0]:
                for b, x in g.cells.items(): by[b].append(x)
            for b, x in by.items():
                a = np.array(x); N = a[:, 1].sum(); m = a[:, 0].sum() / N; out[group if isinstance(group, tuple) else (group, b)] = (float(m), float(np.sqrt(((a[:, 0] - m * a[:, 1]) ** 2).sum() * len(a) / max(1, len(a) - 1)) / N), len(a))
        self._t = out; return out

    def good(self, t=None):
        """(gate open, [cells that keep it shut])"""
        t = self.table() if t is None else t; roles = sorted(k for k, q in self.g.items() if q and not isinstance(k, tuple))
        def shut(k, tol): return k not in t or t[k][2] < self.min or abs(t[k][0]) > tol + t[k][1]
        bad = [(r, b) for r in roles for b, *_ in BANDS if shut((r, b), self.tol)] + [("coop", n) for n in self.coop if shut(("coop", n), self.coop_tol)]
        return bool(roles) and not bad, bad

    def verdict(self, t=None):
        """one line: what keeps the gate shut, and whether it is only missing games"""
        t = self.table() if t is None else t; ok, bad = self.good(t); nm = lambda k: f"{k[1]} players" if k[0] == "coop" else f"{k[0]}/{k[1]}"  # noqa: E731
        few = [k for k in bad if k not in t or t[k][2] < self.min]; off = [k for k in bad if k not in few]; solo = [k for k in bad if k[0] != "coop"]; seen = any(k[0] != "coop" for k in t)
        s = "gate open" if ok else "SINGLE PLAYER HAS PASSED" if seen and not solo else f"single player has not passed ({len(solo)} cells)"
        if not ok and seen and not solo: s += "; ONLY GAMES ARE MISSING, no co-op offset is too large" if not off else "; co-op offset too large"
        if off: s += "; offset too large: " + ", ".join(f"{nm(k)} {t[k][0]:+.3f} +- {t[k][1]:.3f} ({t[k][2]} games)" for k in off[:12])
        if few: s += f"; fewer than {self.min} games: " + ", ".join(f"{nm(k)} {t[k][2] if k in t else 0}" + (f" (offset {t[k][0]:+.3f} +- {t[k][1]:.3f})" if k in t else "") for k in few[:12])
        return s

    def metrics(self):
        t = self.table(); ok, bad = self.good(t); nm = lambda k: f"{k[0]}/{k[1]}" if isinstance(k, tuple) else k  # noqa: E731
        return dict(games=self.games, open_games=len(self.open), lost_games=self.lost, ok=ok, bad=len(bad), ended={nm(k): self.cohort(k)[1] for k in sorted(self.g, key=str)}, off={nm(k): [round(o, 3), round(e, 3), n] for k, (o, e, n) in sorted(t.items(), key=str)})


class Clock:
    """when to report a gate that is still shut: `first` minutes after the first update at full rate (< full_s seconds after the one before; at the latest `ramp` minutes after the first update), then every `again` minutes"""

    def __init__(self, first=30.0, again=10.0, full_s=15.0, ramp=5.0): self.first, self.again, self.full, self.ramp, self.t1, self.prev, self.t0, self.next = first * 60, again * 60, full_s, ramp * 60, None, None, None, None

    def tick(self, now):
        """minutes since the first full-rate update if a report is due, else None"""
        self.t1 = now if self.t1 is None else self.t1
        if self.t0 is None and self.prev is not None and (now - self.prev < self.full or now - self.t1 >= self.ramp): self.t0, self.next = now, now + self.first
        self.prev = now
        if self.next is None or now < self.next: return None
        self.next = now + self.again; return (now - self.t0) / 60
