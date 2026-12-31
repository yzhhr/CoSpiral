"""Learner side of the fast channel: hooks around Learner.prepare / _kept_rows / update_prepared and the live settings of hotctl. Installed by rlv2 after hotctl and before r2guard."""
import json, os, time
import numpy as np
import fastctl, plug, rewardw
from hotctl import last_good, merge  # noqa: F401  (they live there: the tools load hotctl alone)
RECENT = []  # segments without reward events in each of the last batches


def actor_file(run, seq, new, plain):
    """what the gateway passes on to the actors (local disk: replacing is safe)"""
    p = os.path.join(run, "fc_actor.json"); t = p + ".tmp"
    with open(t, "w") as h: json.dump(dict(seq=seq, segment_len=new.get("act_segment_len"), max_pending=new.get("act_max_pending"), need_comp=not plain), h)
    os.replace(t, p)


def ages(segments):
    """means over samples, in seconds: "collect" = last - first decision of the segment, "rest" = now - last decision (held by the actor, sent, queued, prepared)"""
    s = [x for x in segments if x.t_first > 0]; n = np.array([len(x) for x in s], np.float64)
    if not s: return None
    t = np.array([(x.t_first, x.t_last) for x in s]); return dict(collect=round(float(((t[:, 1] - t[:, 0]) * n).sum() / n.sum()), 2), rest=round(float(((time.time() - t[:, 1]) * n).sum() / n.sum()), 2))


def install(L):
    C = L.Learner; prep, kept, upd = C.prepare, C._kept_rows, C.update_prepared; from spire import ipc; dec = ipc.decode_segment

    def decode(blob):
        s = dec(blob); n = int.from_bytes(bytes(memoryview(blob)[:4]), "little"); h = json.loads(bytes(memoryview(blob)[4:4 + n])); s.__dict__["fc_pkg"] = h.get("pkg") or "none"
        if getattr(s, "rw_comp", None) is None:  # full segments (1 in 200): ipc.decode_segment skips arrays it does not know
            import maxprob
            s.__dict__["rw_comp"] = maxprob.field(blob, "rw_comp")
        return s
    ipc.decode_segment = decode

    def prepare(self, segments, *a, **k):
        h = self.__dict__.get("hot"); st = {}
        if h is not None and h.rw is not None:
            segments = rewardw.apply(segments, h.rw, h.rw_cfg); RECENT.append(rewardw.STAT["lacking"]); del RECENT[:-3]; assert segments, "every segment of the batch lacks its reward events"
        if h is not None and "reward" in h.plugs.on:
            import copy, types
            r = plug.rows_of(segments); comp = [getattr(s, "rw_comp", None) for s in segments]; out = h.plugs.call("reward", types.SimpleNamespace(update=self.updates, rows=r, comp=None if any(c is None for c in comp) else np.concatenate(comp)), len(r.kinds))
            if out is not None:
                o = 0; new = []
                for s in segments: s = copy.copy(s); s.__dict__["rewards"] = out[o:o + len(s)].copy(); o += len(s); new.append(s)
                segments = new
        p = prep(self, segments, *a, **k); n = {}
        for s in p.segments: q = s.__dict__.get("fc_pkg", "none"); n[q] = n.get(q, 0) + len(s)
        p.rb.fc_rows = n
        if h is not None and "row_filter" in h.plugs.on:  # fixed here, once per batch: rows are chosen twice (prefill and training) and must agree
            import types
            p.rb.fc_keep = h.plugs.call("row_filter", types.SimpleNamespace(update=self.updates, rows=plug.rows_of(p.segments, p.rb), comp=None), len(p.rb))
        return p

    def _kept_rows(self, rb):
        r, c = kept(self, rb); m = getattr(rb, "fc_keep", None)
        if m is None: return r, c
        q = r[m[r]]; return (q if len(q) else r), c

    def update_prepared(self, prepared, *a, **k):
        import types
        age = ages(prepared.segments); m = upd(self, prepared, *a, **k); rb = prepared.rb; h = self.__dict__.get("hot"); f = dict(rows_by_pkg=getattr(rb, "fc_rows", None)); m["lag_s"] = {**m["lag_s"], **age} if m.get("lag_s") and age else m.get("lag_s")
        try:
            v = np.asarray(rb.returns); f["target_out"] = round(float(((v < -.5) | (v > 2.5)).mean()), 6)  # share of value targets outside the 51 bins (-0.5 .. 2.5): reward weights could push them there
            if h is not None:
                if h.rw is not None: f["reward"] = dict(rewardw.STAT, now=[round(float(x), 4) for x in h.rw.at(self.version)], to=list(h.rw.want[0]))
                if getattr(rb, "fc_keep", None) is not None: f["filtered"] = int((~rb.fc_keep).sum())
                f["plugs"] = h.plugs.state(); f["alarm"] = h.alarm
                if "metrics" in h.plugs.on: f["metrics"] = h.plugs.call("metrics", types.SimpleNamespace(update=self.updates, rows=plug.rows_of(prepared.segments, rb), comp=None), len(rb))
        except Exception as x: f["error"] = f"{type(x).__name__}: {x}"[:200]  # a measurement never ends the learner
        m["fc"] = f
        if isinstance(m.get("stepper"), dict): m["stepper"] = dict(m["stepper"], fc=f)
        return m
    C.prepare, C._kept_rows, C.update_prepared = prepare, _kept_rows, update_prepared
