"""Live scale of the progress rewards (floors, elites, bosses; win / death / hp are untouched), as SpireNet v2.2's fade 1 -> .25.
Actors ship the full reward and its progress part; the learner forms  r = reward - (1 - scale) * progress  when it prepares a batch: network, graphs and actors do not change.
Every step uses the scale of the policy version that collected it, so rewards agree with the values stored next to them; a change reaches the updates as the older data runs out.
hot.json: shaping_scale (target), shaping_fade (updates of the linear way there, 0 = at once). RUN/shaping.jsonl keeps the schedule for a resume.
Metrics "critic": explained variance ignores a constant offset, and a scale change IS mostly an offset: bias = mean(return - value), r2 = 1 - mse / var(return)."""
import copy, json, os
import numpy as np


class History:
    def __init__(self, run_dir, version, start=1.0):
        self.path = os.path.join(run_dir, "shaping.jsonl"); self.e = [(-1, float(start), float(start), 1)]  # (version, from, to, updates)
        if os.path.exists(self.path):
            for l in open(self.path):
                d = json.loads(l); keep = [x for x in self.e if x[0] < d["version"]]  # a run that went back wrote later versions again
                self.e = keep + [(d["version"], d["from"], d["to"], d["updates"])]
            self.e = [x for x in self.e if x[0] < version or x[0] == -1]
        self.want = (self.e[-1][2], self.e[-1][3])

    def at(self, v):
        v = np.asarray(v, np.int64); e = self.e; i = np.maximum(np.searchsorted([x[0] for x in e], v, side="right") - 1, 0); a = np.array(e, np.float64)[i]
        return (a[..., 1] + (a[..., 2] - a[..., 1]) * np.clip((v - a[..., 0]) / a[..., 3], 0., 1.)).astype(np.float32)

    def set(self, target, fade, version):
        """from the scale of `version` (weights already out: its data keep the old scale) to target over `fade` updates"""
        w = (float(target), max(1, int(fade)))
        if w == self.want: return
        x = (int(version), float(self.at(version)), *w)
        with open(self.path, "a") as h: h.write(json.dumps(dict(zip(("version", "from", "to", "updates"), x))) + "\n"); h.flush(); os.fsync(h.fileno())
        self.e = [y for y in self.e if y[0] < x[0]] + [x]; self.want = w  # a new list: the preparing thread may be reading the old one


def rescale(segments, h):
    out = []
    for s in segments:
        k = h.at(s.policy_version)
        if (k != 1.).any():
            if s.rewards_prog is None: raise ValueError("shaping scale != 1 needs segments with rewards_prog (actors of this version)")
            s = copy.copy(s); s.__dict__["rewards"] = (s.rewards.astype(np.float64) - (1. - k.astype(np.float64)) * s.rewards_prog).astype(np.float32)
        out.append(s)
    return out


def critic(values, returns):
    v, r = np.asarray(values, np.float64), np.asarray(returns, np.float64); ok = np.isfinite(v) & np.isfinite(r); v, r = v[ok], r[ok]; var = max(1e-9, r.var())
    return dict(ev=round(float(1 - (r - v).var() / var), 4), r2=round(float(1 - ((r - v) ** 2).mean() / var), 4), bias=round(float((r - v).mean()), 4), ret=round(float(r.mean()), 4)) if len(r) > 1 else {}


def install_actor(rollout):
    """every segment carries the progress part of its rewards"""
    i = rollout.RolloutStore.__init__
    def init(self, *a, **k): i(self, *a, **{**k, "record_prog": True})
    rollout.RolloutStore.__init__ = init


def install_learner(L):
    """before hotctl.install"""
    C = L.Learner; prep, upd = C.prepare, C.update_prepared; C._shaping = True

    def prepare(self, segments, *a, **k):
        assert not self._shaping_active, "ppo.shaping_fade_updates and the live scale exclude each other"
        h = self.__dict__.get("shape_hist"); return prep(self, segments if h is None else rescale(segments, h), *a, **k)

    def update_prepared(self, prepared):
        rb = prepared.rb; c = critic(rb.values, rb.returns); h = self.__dict__.get("shape_hist")
        if h is not None: c.update(scale=round(float(h.at(self.version)), 4), scale_data=round(float(np.concatenate([h.at(s.policy_version) for s in prepared.segments]).mean()), 4), scale_target=h.want[0])
        self._critic_now = c; m = upd(self, prepared); m["critic"] = c
        if isinstance(m.get("stepper"), dict): m["stepper"] = dict(m["stepper"], critic=c)  # spire.train writes only names it knows
        return m
    C.prepare, C.update_prepared = prepare, update_prepared
