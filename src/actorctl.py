"""Live actor settings that travel INSIDE the published weights (one int64 tensor KEY), so version, weights and settings change at the same moment on every
actor. The learner keeps which settings each version carried and gives every row the exploration it was really sampled with (training column t_keep, which only
taste / plan commit read; both off in the main run, asserted). Combat temperature needs no history: every step records its own (beh_temp).
History: RUN/actor_ctl.jsonl, so a resumed learner still knows the settings of segments under way."""
import json, os, threading
import numpy as np, torch
KEY, FMT, NK = "_actor_ctl", 1, 14
NAMES = ("combat_temperature", "exploration_by_kind")


def pack(seq, temp, eps): return torch.tensor([FMT, int(seq), round(temp * 1e6), *(round(float(e) * 1e9) for e in eps)], dtype=torch.int64)  # integers: the publisher rounds floats


def unpack(t):
    v = t.tolist(); assert v[0] == FMT and len(v) == 3 + NK, "actor settings of another format"
    return dict(seq=v[1], combat_temperature=v[2] / 1e6, eps=np.array(v[3:], np.float64) / 1e9)


class History:
    """settings by the first version that carries them"""

    def __init__(self, run_dir, seq, temp, eps, version):
        self.path = os.path.join(run_dir, "actor_ctl.jsonl"); self.v, self.tab = [-1], [np.asarray(eps, np.float32)]; self.cur = (int(seq), float(temp), tuple(map(float, eps)))
        self.base = self.cur
        if os.path.exists(self.path):
            for l in open(self.path):
                d = json.loads(l)
                while self.v[-1] >= d["version"]: self.v.pop(); self.tab.pop()  # a run that went back to an older checkpoint wrote these versions again
                if d["version"] <= version: self.v.append(d["version"]); self.tab.append(np.asarray(d["eps"], np.float32)); self.cur = (d["seq"], d["temp"], tuple(d["eps"]))
        self.want = self.cur

    def set(self, seq, temp, eps): self.want = (int(seq), float(temp), tuple(map(float, eps)))

    def publish(self, version):
        """the tensor for this version; a change is on disk before any actor can have it"""
        if self.want != self.cur:
            s, t, e = self.want
            with open(self.path, "a") as h: h.write(json.dumps(dict(version=int(version), seq=s, temp=t, eps=e)) + "\n"); h.flush(); os.fsync(h.fileno())
            while self.v[-1] >= version: self.v.pop(); self.tab.pop()
            self.v.append(int(version)); self.tab.append(np.asarray(e, np.float32)); self.cur = self.want
        return pack(*self.cur)

    def eps(self, versions, kinds):
        i = np.searchsorted(np.asarray(self.v), np.asarray(versions), side="right") - 1; return np.stack(self.tab)[np.maximum(i, 0), kinds]


def install_learner(L):
    """after asyncpub / stalestats: publish() adds the tensor, _columns gives every row its exploration"""
    C = L.Learner
    if getattr(C, "_actorctl", False): return
    import spire.trainstep as TS
    pub, cols, prep, upd = C.publish, C._columns, C.prepare, C.update_prepared; tl = threading.local()  # batches are prepared on another thread than the one that trains

    def publish(self):
        h = self.__dict__.get("actor_hist")
        if h is None or self.publisher is None: return pub(self)
        inner, t = self.publisher.publish, h.publish(self.version)
        self.publisher.publish = lambda sd, v: inner({**sd, KEY: t}, v)
        try: return pub(self)
        finally: del self.publisher.publish

    def prepare(self, segments, consume_version, *a, **k): tl.cv = consume_version; return prep(self, segments, consume_version, *a, **k)

    def update_prepared(self, prepared, *a, **k): tl.cv = prepared.consume_version; return upd(self, prepared, *a, **k)

    def columns(self, rb, *a, **k):
        pf, pi, m = cols(self, rb, *a, **k)
        h = self.__dict__.get("actor_hist")
        if h is not None and self._exploration is not None: pf[:, TS.C_TKEEP] = h.eps(tl.cv - rb.staleness, np.asarray(rb.kinds, np.int64))
        return pf, pi, m
    C.publish, C._columns, C.prepare, C.update_prepared, C._actorctl = publish, columns, prepare, update_prepared, True


def install_actor(L, A):
    """FileWeightSource.poll takes the tensor out of the weights; the policy adopts it together with them. policy.ctl = the values; policy.on_ctl(values), if set, is called on a change"""
    if getattr(A.TorchPolicy, "_actorctl", False): return
    poll, refresh, once = L.FileWeightSource.poll, A.TorchPolicy.refresh, A.TorchPolicy._poll_once

    def poll2(self, have):
        got = poll(self, have)
        if got is None or KEY not in got[1]: return got
        sd = dict(got[1]); self.ctl = {**getattr(self, "ctl", {}), got[0]: unpack(sd.pop(KEY))}
        for v in sorted(self.ctl)[:-8]: self.ctl.pop(v, None)
        return got[0], sd

    def refresh2(self):
        if not refresh(self): return False
        c = getattr(self._source, "ctl", {}).get(self.version)
        if c is not None and (getattr(self, "ctl", None) is None or c["seq"] != self.ctl["seq"]):
            self.ctl = c
            if self.mode == "sample" and self.combat_temperature != 1.0: self.combat_temperature = c["combat_temperature"]
            if self._exploration is not None: self._exploration = c["eps"].astype(self._exploration.dtype)
            print(f"[actorctl] version {self.version} seq {c['seq']} combat temperature {self.combat_temperature} exploration {None if self._exploration is None else [round(float(x), 5) for x in self._exploration]}", flush=True)
            if getattr(self, "on_ctl", None) is not None: self.on_ctl(c)
        return True
    L.FileWeightSource.poll, A.TorchPolicy.refresh, A.TorchPolicy._actorctl = poll2, refresh2, True
