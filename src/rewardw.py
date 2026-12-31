"""Live weight of every reward part, applied in the learner: rw_floor, rw_elite, rw_boss1, rw_boss2, rw_boss3, rw_death, rw_win (1 = as the run was configured), rw_fade = updates of the linear way to new values.
Actors send, per decision, what happened in it (array rw_comp, int8 x 4): floors gained, elites won, bosses won as bits (1: first boss of the game, 2: second, 4: third or later), end (1 win, -1 death).
The learner forms  reward + sum (weight - 1) * coefficient * event  before anything else reads the segment; shaping_scale then acts on the changed progress part, so both can be used together.
Every step uses the weights of the policy version that collected it (as shaping.py), so rewards agree with the values stored next to them. RUN/rewardw.jsonl keeps the schedule for a resume.
Segments without rw_comp are trained unchanged while every weight of their version is 1; otherwise they are left out and counted (they come from an actor package the gateway refuses at that time)."""
import copy, json, os
import numpy as np
NAMES = ("rw_floor", "rw_elite", "rw_boss1", "rw_boss2", "rw_boss3", "rw_death", "rw_win")
STAT = dict(checked=0, bad=0, left_out=0, lacking=0, segments=0)


def events(c, cfg, outcome_end):
    """components64 of a whole game so far -> int8 (steps, 4)"""
    k = lambda n, w: np.rint(c[n] / w).astype(np.int64) if w else np.zeros(len(c[n]), np.int64)  # noqa: E731
    fl, el, bo = k("floor", cfg.floor), k("elite", cfg.elite), k("boss", cfg.boss); after = np.cumsum(bo); bits = np.zeros(len(bo), np.int64)
    for i in np.flatnonzero(bo): bits[i] = sum({1 << min(j, 2) for j in range(int(after[i] - bo[i]), int(after[i]))})
    return np.stack([np.clip(fl, 0, 127), np.clip(el, 0, 127), bits, outcome_end], 1).astype(np.int8)


def install_actor(rollout):
    """after shaping.install_actor"""
    from spire.rewards import Outcome
    S, R = rollout.Segment, rollout.RolloutStore
    if getattr(R, "_rw", False): return
    init, fill, cfg, last = R.__init__, S._fill, {}, [None, None]

    def init2(self, *a, **k): init(self, *a, **k); cfg["c"] = self.reward_cfg

    def fill2(self, t, **k):
        fill(self, t, **k)
        if last[0] is not t:  # one call per released segment, all of one game share t
            e = np.zeros(len(t.components64["terminal"]), np.int64); nz = np.flatnonzero(t.components64["terminal"])
            if len(nz): e[nz] = 1 if t.outcome == Outcome.WIN else -1
            last[:] = [t, events(t.components64, cfg["c"], e)]
        self.rw_comp = last[1][self.start:self.start + len(self)].copy()
    R.__init__, S._fill, R._rw = init2, fill2, True


class History:
    """the weights of every policy version"""

    def __init__(self, run_dir, version):
        self.path = os.path.join(run_dir, "rewardw.jsonl"); one = [1.] * len(NAMES); self.e = [(-1, one, one, 1)]
        if os.path.exists(self.path):
            for l in open(self.path):
                try: d = json.loads(l)
                except ValueError: continue  # a cut line
                self.e = [x for x in self.e if x[0] < d["version"]] + [(d["version"], d["from"], d["to"], d["updates"])]  # a run that went back wrote later versions again
            self.e = [x for x in self.e if x[0] < version or x[0] == -1]
        self.want = (tuple(self.e[-1][2]), self.e[-1][3])

    def at(self, v):
        """(..., 7) weights of versions v"""
        v = np.asarray(v, np.int64); e = self.e; i = np.maximum(np.searchsorted([x[0] for x in e], v, side="right") - 1, 0)
        s, n = np.array([x[0] for x in e], np.float64)[i], np.array([x[3] for x in e], np.float64)[i]; a, b = np.array([x[1] for x in e], np.float64)[i], np.array([x[2] for x in e], np.float64)[i]
        return a + (b - a) * np.clip((v - s) / n, 0., 1.)[..., None]

    def set(self, target, fade, version):
        w = (tuple(float(x) for x in target), max(1, int(fade)))
        if w[0] == self.want[0]: return  # a new fade length alone does not start a fade again
        x = (int(version), [float(q) for q in self.at(version)], list(w[0]), w[1])
        with open(self.path, "a") as h: h.write(json.dumps(dict(zip(("version", "from", "to", "updates"), x), names=NAMES)) + "\n"); h.flush(); os.fsync(h.fileno())
        self.e = [y for y in self.e if y[0] < x[0]] + [x]; self.want = w  # a new list: the preparing thread may read the old one

    def plain(self): return all(w == 1. for x in self.e[-1:] for w in x[2]) and all(w == 1. for w in self.e[-1][1])


BITS = np.array([bin(i).count("1") for i in range(8)])


def apply(segments, h, cfg):
    """segments with the wanted rewards; the ones given are not changed. All rows of the batch at once"""
    STAT["lacking"], STAT["segments"] = sum(getattr(s, "rw_comp", None) is None for s in segments), len(segments)
    ver = np.concatenate([s.policy_version for s in segments]); u, inv = np.unique(ver, return_inverse=True); W = h.at(u); plain_v = (W == 1.).all(1); ends = np.cumsum([len(s) for s in segments]); starts = ends - [len(s) for s in segments]
    plain = np.logical_and.reduceat(plain_v[inv], starts); have = np.array([getattr(s, "rw_comp", None) is not None and s.rewards_prog is not None for s in segments])
    zero = np.zeros((int(max(ends - starts)), 4), np.int8); c = np.concatenate([s.rw_comp if ok else zero[:len(s)] for s, ok in zip(segments, have)]); prog = np.concatenate([s.rewards_prog if ok else zero[:len(s), 0] for s, ok in zip(segments, have)])
    e = cfg.floor * c[:, 0] + cfg.elite * c[:, 1] + cfg.boss * BITS[c[:, 2] & 7]; good = have & (np.maximum.reduceat(np.abs(e - prog), starts) < 1e-5)  # the events must add up to the progress reward the actor itself computed
    STAT["checked"] += int(have.sum()); STAT["bad"] += int((have & ~good).sum()); out = []
    if not plain.all():
        r = np.flatnonzero((c != 0).any(1)); w = W[inv[r]] - 1.; x = c[r]; b = x[:, 2]; dp = np.zeros(len(c)); da = np.zeros(len(c))  # nearly all rows have no event
        dp[r] = w[:, 0] * cfg.floor * x[:, 0] + w[:, 1] * cfg.elite * x[:, 1] + cfg.boss * (w[:, 2] * (b & 1) + w[:, 3] * (b >> 1 & 1) + w[:, 4] * (b >> 2 & 1)); da[r] = dp[r] + w[:, 5] * cfg.death * (x[:, 3] < 0) + w[:, 6] * cfg.win * (x[:, 3] > 0)
    for s, i, j, p, g in zip(segments, starts, ends, plain, good):
        if p: out.append(s); continue
        if not g: STAT["left_out"] += 1; continue
        s = copy.copy(s); s.__dict__["rewards"] = (s.rewards.astype(np.float64) + da[i:j]).astype(np.float32); s.__dict__["rewards_prog"] = (s.rewards_prog.astype(np.float64) + dp[i:j]).astype(np.float32); out.append(s)
    return out
