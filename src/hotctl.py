"""Live settings of the main-run learner: RUN/hot.json, read at the start of every update, no restart and no new graph.
  {"seq": 7, "set": {"clip": 0.15, "ent_coef_by_kind": {"5": 0.01}}, "by": "...", "why": "..."}
"set" is a change: a name that is missing keeps its value, null takes it back to the run's own config. seq must grow; a file with one bad entry is refused as a
whole: the last good values stay, also at a start (from hot_log.jsonl), and an alarm stands in every metrics row until a good file comes. Values that captured graphs read are 0-dim GPU tensors written in place (HotCfg); the others are read by Python.
Before a change a checkpoint is kept (ckpt/hot-SEQ.pt, last KEEP). After it a guard compares WATCH updates with the ones before and puts the old values back
on an alarm. Every event: RUN/hot_log.jsonl and the metrics row ("hot"). Write files with:  python hotctl.py RUN name=value ... [--why TEXT] [--reset]"""
import collections, dataclasses, json, math, os, sys, threading, time
from pathlib import Path
KEEP, WATCH, BASE, MINREF = 5, 50, 50, 30
R = lambda lo, hi, t=float: (t, lo, hi)  # noqa: E731
KIND, PLUG = "kind", "plug"
SPEC = {  # name: (type, lowest, highest), where it is read
    "clip": (R(.02, .5), "graph"), "vf_coef": (R(0., 5.), "graph"), "aux_win": (R(0., 2.), "graph"), "aux_floors": (R(0., 2.), "graph"), "aux_hp": (R(0., 2.), "graph"),
    "exploration_by_kind": ((KIND, 0., .2), "actor"), "combat_temperature": (R(.3, 1.5), "actor"), "uniform_kl_by_kind": ((KIND, 0., .1), "table"), "ent_coef_by_kind": ((KIND, 0., .2), "cfg"), "ent_coef": (R(0., .2), "cfg"),
    "lr": (R(1e-7, 1e-3), "cfg"), "kl_lr_target": (R(1e-4, .1), "cfg"), "target_kl": (R(1e-3, .5), "cfg"), "grad_clip": (R(.05, 100.), "cfg"), "ema_decay": (R(.9, .99999), "cfg"),
    "weight_decay": (R(0., .1), "cfg"), "epochs": (R(1, 4, int), "cfg"), "minibatch": (R(1024, 32768, int), "cfg"), "lam": (R(.8, 1.), "gae"), "lam_macro": (R(.8, 1.), "gae"), "lam_micro": (R(.8, 1.), "gae"),
    "confident_keep": (R(.01, .99), "learner"), "confident_tau": (R(.5, 1.), "learner"), "iteration_samples": (R(8192, 1 << 18, int), "pipe"), "max_staleness": (R(1, 1000, int), "pipe"),
    "shaping_scale": (R(0., 1.), "shaping"), "shaping_fade": (R(0, 100000, int), "shaping"),  # shaping.py: progress-reward scale, updates of the linear way there
    "anchor_coef": (R(0., 10.), "anchor"), "anchor_fade_samples": (R(1e6, 1e10), "anchor"), "anchor_every": (R(1, 64, int), "anchor"),  # anchor.py: KL to the frozen distilled net, single player
    "sort_games": (R(0, 1, int), "prep"),  # 1 (default): segments of a batch sorted by game before the advantages (more joined cuts); 0: arrival order. Changes training
    "adv_norm_by_players": (R(0, 1, int), "prep"),  # advnorm.py: 1: advantages normalised separately for every player count; 0 (default): all policy rows together
    "adv_norm_floor": (R(0., 1.), "prep"),  # advnorm.py, only with adv_norm_by_players 1: a player count is divided by max(its std, floor x the std of all policy rows); 0 (default): its own std
    "adv_clip": (R(0., 100.), "prep"),  # advnorm.py: normalised advantages limited to +-adv_clip, after adv_norm_by_players; 0 (default): off; otherwise 1 to 100
    "adv_clip_soft": (R(0, 1, int), "prep"),  # advnorm.py: 0 (default): cut; 1: adv_clip * tanh(a / adv_clip)
    "fight_adv": (R(.1, 2.), "prep"),  # advnorm.py: factor on the normalised advantage of the rows inside a fight (combat_id >= 0: the micro stream; the others are the map rows of lam_macro), policy loss only. Absent: 1
    "confident_state_only": (R(0, 1, int), "prep"),  # maxprob.py: 1: a row is confident by the probability of the most probable action; 0 (default): of the taken one
    "critic_lam": (R(0., 1.), "prep"),  # criticlam.py: the critic's own target, one trace through fights and joined cuts. 1 (default), .95-1, or 0 = the policy's GAE target
    "rw_floor": (R(0., 2.), "rw"), "rw_elite": (R(0., 2.), "rw"), "rw_boss1": (R(0., 2.), "rw"), "rw_boss2": (R(0., 2.), "rw"), "rw_boss3": (R(0., 2.), "rw"), "rw_death": (R(0., 3.), "rw"), "rw_win": (R(.5, 1.5), "rw"), "rw_fade": (R(0, 100000, int), "rw"),  # rewardw.py
    "act_segment_len": (R(64, 512, int), "agent"), "act_max_pending": (R(256, 4096, int), "agent"),  # sent to the actors by the gateway, each confirms
    "plug": ((PLUG, 0, 0), "plug"),  # plug.py: {kind: sha256 of RUN/plug.d/kind-<12>.py}
    "value_trunk": (R(0., 1.), "trunk"), "aux_trunk": (R(0., 1.), "trunk"),  # frontv2.py: share of the value / auxiliary (hp, win, floors) loss's gradient that reaches the shared net. 1 (default): all, 0: only the heads learn from it
    "muon_lr": (R(0., 1e-3), "muon"), "muon_kl_stop": (R(1e-4, 1.), "muon"),  # muon.py: Muon on the trunk matrices with this lr, Adam elsewhere; 0 or absent: Adam everywhere. It turns itself off above muon_kl_stop
    "warm_release": (R(0, 1, int), "warm"),  # 1: end the critic warm-up now, whatever the offsets say
    "backlog_high": (R(.25, 8.), "backlog"), "backlog_low": (R(0., 8.), "backlog")}  # in iterations: actors stop at high, go on at low
TRUNK = ("value_trunk", "aux_trunk")
GRAPH = tuple(k for k, (_, w) in SPEC.items() if w == "graph")



class Backlog:
    """The learner's side of the actors' brake. Actors compare the backlog they are sent with two marks fixed at THEIR start; the learner sends its backlog rescaled so that these marks
    mean the live ones. Without it, a live iteration_samples above the actors' stop mark would wait forever for data the actors may not send."""

    def __init__(self, shared, high, low): self.shared, self.marks0, self.raw, self.lock = shared, (high, low), 0, threading.Lock(); self.marks = self.marks0

    def map(self, b):
        (h0, l0), (h, l) = self.marks0, self.marks
        if b >= h: return h0 + (b - h)
        if b > l: return min(h0 - 1, l0 + 1 + (b - l - 1) * max(0, h0 - l0 - 1) // max(1, h - l - 1)) if h0 - 1 > l0 else l0 + (h0 > l0)
        return b * l0 // l if l else 0

    def set(self, high, low):
        with self.lock: self.marks = (int(high), int(low)); self.shared.value = self.map(self.raw)

    value = property(lambda self: self.raw)

    @value.setter
    def value(self, b):
        with self.lock: self.raw = int(b); self.shared.value = self.map(self.raw)


RUN = None  # run directory of this learner process
BACKLOG = None  # this learner process's Backlog, with .cfg = (high, low in iterations, iteration size, ring capacity) at the start

DROP_ALERT = float(os.environ.get("RL_DROP_ALERT", "0.01"))  # share of the collected samples dropped in one update

class HotCfg:
    """the stepper's config: the graph's scalars are GPU tensors, everything else comes from the current PPOConfig"""
    def __init__(self, cfg, device):
        import torch
        self.__dict__["base"] = cfg; self.__dict__["t"] = {k: torch.tensor(float(getattr(cfg, k)), dtype=torch.float32, device=device) for k in GRAPH}

    def __getattr__(self, k):
        d = self.__dict__; return d["t"][k] if k in d["t"] else getattr(d["base"], k)

    def update(self, cfg):
        self.__dict__["base"] = cfg
        for k, x in self.t.items(): x.fill_(float(getattr(cfg, k)))


def check(name, v):
    """the value in its own type, or ValueError"""
    if name not in SPEC: raise ValueError(f"unknown setting {name!r}")
    (t, lo, hi), _ = SPEC[name]
    def num(x, t=float):
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or (t is int and x != int(x)): raise ValueError(f"{name}: {x!r} is not a finite {t.__name__}")
        if not lo <= x <= hi: raise ValueError(f"{name}: {x!r} is outside [{lo}, {hi}]")
        return t(x)
    if t == PLUG:
        import plug
        if not isinstance(v, dict) or not all(k in plug.KINDS and (s is None or isinstance(s, str) and len(s) == 64 and set(s) <= set("0123456789abcdef")) for k, s in v.items()): raise ValueError(f"plug: expected {{{'|'.join(plug.KINDS)}: sha256 or null}}")
        return dict(v)
    if t == KIND:
        if not isinstance(v, dict): raise ValueError(f"{name}: expected {{kind: value}}")
        for k in v:
            if not str(k).isdigit() or int(k) > 13: raise ValueError(f"{name}: kind {k!r}")  # 14 kind slots
        return {int(k): num(x) for k, x in v.items()}
    return num(v, t)


def refused(run, seq):
    r = False
    try:
        for l in open(os.path.join(run, "hot_log.jsonl"), errors="replace"):
            try: e = json.loads(l)
            except ValueError: continue
            if isinstance(e, dict) and e.get("what") == "refused" and e.get("file_seq") == seq: r = True
            elif isinstance(e, dict) and e.get("what") == "applied" and e.get("seq") == seq: r = False
    except OSError: pass
    return r


def undone(run, seq):
    """the values the guard went back to if it undid version seq, else None"""
    u = None
    try:
        for l in open(os.path.join(run, "hot_log.jsonl"), errors="replace"):
            try: e = json.loads(l)
            except ValueError: continue  # a cut line
            if isinstance(e, dict) and e.get("seq") == seq and e.get("what") == "guard: previous values restored" and isinstance(e.get("set"), dict): u = e["set"]
    except OSError: pass
    return u


def last_good(run):
    """(values that ran last, their seq) from hot_log.jsonl, or None. Also right after the guard went back"""
    g = None
    try:
        for l in open(os.path.join(run, "hot_log.jsonl"), errors="replace"):
            try: e = json.loads(l)
            except ValueError: continue  # a cut line
            if isinstance(e, dict) and e.get("what") in ("applied", "guard: previous values restored") and isinstance(e.get("set"), dict): g = (e["set"], e.get("seq", 0))
    except OSError: pass
    return g


def merge(now, change):
    """settings are cumulative: a missing name keeps its value, null takes it back to the run's configuration"""
    n = dict(now)
    for k, v in change.items():
        if v is None: n.pop(k, None)
        elif k == "plug" and isinstance(v, dict):
            q = {a: b for a, b in {**n.get("plug", {}), **v}.items() if b is not None}; n.pop("plug", None)
            if q: n["plug"] = q
        else: n[k] = v
    return n


def bad(k): raise ValueError(f"unknown setting {k!r}")


class Hot:
    def __init__(self, learner, run_dir, log=print):
        import numpy as np
        self.L, self.dir, self.path, self.log = learner, run_dir, os.path.join(run_dir, "hot.json"), log
        self.base, self.seq, self.now, self.bad, self.mt, self.pipe, self.pipe0 = learner.cfg, 0, {}, None, None, None, None
        self.keep0 = (learner.confident_keep, learner.confident_tau); self.ent0 = np.array(learner._ent_by_kind); self.hist, self.events = collections.deque(maxlen=BASE), []; self.watch = None; self.seen = 0; self.sgd = collections.deque(maxlen=32); self.drop0, self.drop_on = None, False
        for s in self.steppers(): s.cfg = HotCfg(s.cfg, s.device)
        self.shape = None
        if getattr(type(learner), "_shaping", False):
            import shaping
            self.shape = learner.shape_hist = shaping.History(run_dir, learner.version, float(os.environ.get("RL_SHAPING_SCALE", "1"))); self.shape0 = float(os.environ.get("RL_SHAPING_SCALE", "1"))
        self.hist_a, self.akey, self.aseq_ = None, (None, "None"), 0
        import plug, rewardw, spire.rewards
        self.plugs, self.rw, self.rw_cfg, self.alarm = plug.Plugs(run_dir, self.event), None, None, None
        c = json.load(open(os.path.join(run_dir, "rl_config.json"))) if os.path.exists(os.path.join(run_dir, "rl_config.json")) else {}; c = c.get("train", c).get("rewards")
        if c is not None and self.shape is not None: self.rw_cfg = spire.rewards.RewardConfig(**{k: v for k, v in c.items() if k in spire.rewards.RewardConfig.__dataclass_fields__}); self.rw = rewardw.History(run_dir, learner.version)
        if getattr(type(learner), "_actorctl", False):
            import actorctl
            from spire.distributions import exploration_table
            b = self.base; self.hist_a = learner.actor_hist = actorctl.History(run_dir, 0, b.combat_temperature, exploration_table(b.exploration_by_kind), learner.version)

    def aseq(self, new):
        """a number that changes when the actors' values change (a guard restore keeps the file's seq)"""
        k = (new.get("combat_temperature"), str(new.get("exploration_by_kind")))
        if k != self.akey: self.akey = k; self.aseq_ = max(self.aseq_, self.hist_a.cur[0], self.hist_a.want[0]) + 1
        return self.aseq_

    def steppers(self): return [x for x in [self.L.stepper] + ([w.stepper for w in self.L.replica.workers] if self.L.replica is not None else []) if x is not None]

    def bind_pipe(self, pipe): self.pipe, self.pipe0 = pipe, (pipe.iteration_samples, pipe.max_staleness); self._apply(self.now)

    def event(self, what, **k):
        e = dict(what=what, t=round(time.time(), 1), update=self.L.updates, seq=self.seq, **k); self.events.append(e); self.log("[hot] " + json.dumps(e), flush=True)
        try:
            with open(os.path.join(self.dir, "hot_log.jsonl"), "a") as h: h.write(json.dumps(e) + "\n")
        except OSError as x: self.log(f"[hot] log not written: {x!r}", flush=True)

    # ---- one update: poll() before, after() with its metrics
    def poll(self, first=False):
        try: q = os.stat(self.path); mt = (q.st_mtime_ns, q.st_ino)  # two writes in one clock tick share the time, not the inode
        except OSError:
            if first: self._start(); self._apply(self.now)
            return
        if mt == self.mt: return
        self.mt = mt; q = None; import fclearn
        if first: self._start()
        try:
            d = json.load(open(self.path)); seq = q = d["seq"]
            if set(d) - {"seq", "set", "by", "why"} or not isinstance(d.get("set"), dict) or isinstance(seq, bool) or not isinstance(seq, int): raise ValueError("expected seq (int), set (object), by, why")
            if seq == self.seq and not first:
                if any(fclearn.merge(self.now, {k: None if v is None else check(k, v)}) != self.now for k, v in d["set"].items()) and undone(self.dir, seq) is None: raise ValueError(f"seq {seq} was used before with other values")
                return
            if seq < self.seq: raise ValueError(f"seq {seq} is not above {self.seq}")
            back = undone(self.dir, seq) if first else None; new = fclearn.merge(self.now if back is None else {}, {k: None if v is None else check(k, v) for k, v in (d["set"] if back is None else back).items() if v is not None or k in SPEC or bad(k)}); self._cfg(new); self._can(new)
            if not self.plugs.ready(new.get("plug", {}), wait=first): self.mt = None; return  # its test runs beside the training; asked again at the next update
        except (OSError, ValueError, KeyError, TypeError, AssertionError) as x:
            self.alarm = f"live settings refused, the last good ones run: {type(x).__name__}: {x}"[:400]; self.event("refused", error=f"{type(x).__name__}: {x}"[:300], file_seq=q, kept=self.now)
            if first: self._apply(self.now)
            return
        old = self.now; again = self._unfinished(seq) if first and back is None else None
        if not first and new != old: self._checkpoint(seq)
        try: self._apply(new)
        except Exception as x:  # never the learner's end: back to the values that ran until now
            self._apply(old); self.alarm = f"live settings {seq} could not be applied, the last good ones run: {type(x).__name__}: {x}"[:400]; self.event("refused", error=f"could not be applied, previous values restored: {type(x).__name__}: {x}"[:300], file_seq=seq, kept=old); return
        gap = [x for x in range(self.seq + 1, seq) if not refused(self.dir, x)]
        if not first and gap and self.seq: self.event("alarm: versions of the live settings were never seen", missing=gap[:10])
        ref = self._ref(); self.seq = seq; self.alarm = None; fclearn.actor_file(self.dir, seq, new, self.rw is None or self.rw.plain()); self.event("applied", set=new, before=old, unchanged=sorted(set(new) - set(d["set"])), by=d.get("by"), why=d.get("why"), **({} if first else dict(ref=ref, refn=len(self.hist))), **({} if back is None else dict(undone=d["set"])))
        if not first and new != old: self.watch = dict(old=old, left=WATCH, ref=ref if len(self.hist) >= MINREF else {}, n=0, sums=collections.Counter())
        if again: self.watch = dict(again, n=0, sums=collections.Counter()); self.event("guard goes on after the restart", left=again["left"], old=again["old"])

    def _start(self):
        """before the first file is read: the values that ran last. One that this package cannot run is left out alone, with an alarm"""
        import fclearn
        g = fclearn.last_good(self.dir); w = self.shape.want if self.shape is not None else None
        if w is not None and w[0] != self.shape0 and (g is None or "shaping_scale" not in g[0]):  # a reward fade was running: its own schedule file outlives a lost settings log, the scale never jumps back to 1
            g = ({**(g[0] if g else {}), "shaping_scale": w[0], "shaping_fade": w[1]}, g[1] if g else 0); self.event("ALARM reward fade taken from shaping.jsonl, it is missing in the settings log", scale=w[0], fade=w[1])
        if g is None: return
        todo, err = dict(g[0]), {}
        def fits(n): self._cfg(n); self._can(n); self.plugs.ready(n.get("plug", {}), wait=True); return n
        try: self.now = fits({k: check(k, v) for k, v in todo.items()}); todo = {}
        except (ValueError, TypeError, AssertionError): pass
        more = True
        while todo and more:  # one by one, again as long as something fits: some values need each other
            more = False
            for k in list(todo):
                try: self.now = fits({**self.now, k: check(k, todo[k])}); del todo[k]; more = True
                except (ValueError, TypeError, AssertionError) as x: err[k] = str(x)[:200]
        for k, v in todo.items(): self.event("ALARM last good value not possible, left out", name=k, value=v, error=err.get(k))
        self.seq = int(g[1]); self.event("start from the last good settings", set=self.now)

    def _unfinished(self, seq):
        """the watch of this version if the learner ended before it was over: {old, left, ref}"""
        a = None
        try:
            for l in open(os.path.join(self.dir, "hot_log.jsonl"), errors="replace"):
                try: e = json.loads(l)
                except ValueError: continue  # a cut line
                if not isinstance(e, dict) or e.get("seq") != seq: continue
                if e.get("what") == "applied" and "ref" in e: a = e
                elif str(e.get("what")).startswith(("guard passed", "guard: previous")): a = None
            if a is None or a["before"] == a["set"]: return None
            left = min(WATCH, WATCH - (int(self.L.updates) - int(a["update"]))); return dict(old={k: check(k, v) for k, v in a["before"].items()}, left=left, ref=a["ref"] if a.get("refn", 0) >= MINREF else {}) if left > 0 else None
        except (OSError, ValueError, KeyError, TypeError) as x: self.log(f"[hot] unfinished watch not read: {x!r}", flush=True); return None

    def _cfg(self, new):
        """PPOConfig with the overrides; its own checks run here"""
        k = {q: v for q, v in new.items() if SPEC[q][1] in ("cfg", "graph", "table", "actor")}; b = self.base
        for q in ("exploration_by_kind", "uniform_kl_by_kind", "ent_coef_by_kind"):
            if q in k: k[q] = type(getattr(b, q))((int(a), v) for a, v in sorted({**{int(a): v for a, v in getattr(b, q)}, **k[q]}.items()))
        g = {q: v for q, v in new.items() if SPEC[q][1] == "gae"}
        if g or "fight_adv" in new: k["gae"] = dataclasses.replace(b.gae, **g); object.__setattr__(k["gae"], "fight_adv", float(new.get("fight_adv", 1.)))  # travels with the lambdas: a batch prepared while the settings change has both of them old or both new
        return dataclasses.replace(b, **k)

    def _can(self, new):
        """settings whose code path was not built at start cannot be switched on live"""
        s = self.steppers()[0]
        for q in ("exploration_by_kind", "combat_temperature"):
            if q in new and self.hist_a is None: raise ValueError(f"{q}: actorctl is not installed, the actors would not follow")
        if any(q.startswith("anchor_") for q in new) and not getattr(sys.modules.get("anchor"), "A", {}).get("installed"): raise ValueError("no anchor was installed at start (rl.json v2.anchor)")
        if 0 < new.get("adv_clip", 0) < 1: raise ValueError("adv_clip: 0 (off) or 1 to 100")
        if any(q in new for q in TRUNK) and any(getattr(x.model, "trunk_scale", None) is None for x in self.steppers()): raise ValueError("value_trunk / aux_trunk: the net was built without the scale")
        if new.get("muon_lr", 0) > 0 and self.L.__dict__.get("muon") is None: raise ValueError("muon_lr: muon.py is not installed")
        if 0 < new.get("critic_lam", 1) < .95: raise ValueError("critic_lam: 0 (off) or .95 to 1")
        if any(q.startswith("rw_") for q in new):
            import fclearn
            if self.rw is None: raise ValueError("rw_*: no reward configuration or no progress rewards in this run")
            if any(new.get(q, 1.) != 1. for q in SPEC if SPEC[q][1] == "rw" and q != "rw_fade") and self.rw.plain() and any(fclearn.RECENT): raise ValueError(f"rw_*: {fclearn.RECENT[-1]} segments of the last batch come from actors that do not send reward events")
        if new.get("act_max_pending", 1 << 30) < new.get("act_segment_len", 0): raise ValueError("act_max_pending below act_segment_len")
        if "shaping_scale" in new and self.shape is None: raise ValueError("shaping_scale: shaping.py is not installed")
        if "shaping_fade" in new and "shaping_scale" not in new: raise ValueError("shaping_fade without shaping_scale")
        if "exploration_by_kind" in new and s._exploration is None: raise ValueError("exploration was off at start")
        if "combat_temperature" in new and (self.base.combat_temperature == 1.0 or new["combat_temperature"] == 1.0): raise ValueError("combat_temperature 1 is another code path: not live")
        if "uniform_kl_by_kind" in new and s._uniform_kl is None: raise ValueError("uniform_kl was off at start")
        for q in ("kl_lr_target", "target_kl"):
            if q in new and getattr(self.base, q) is None: raise ValueError(f"{q} was off at start")
        if "confident_keep" in new and self.keep0[0] == 1.0: raise ValueError("confident_keep was off at start")
        if BACKLOG is not None:
            hi, lo, it, cap = BACKLOG.cfg; it = new.get("iteration_samples", it); hi, lo = new.get("backlog_high", hi), new.get("backlog_low", lo)
            if lo > hi: raise ValueError(f"backlog_low {lo} above backlog_high {hi}")
            if hi < 1: raise ValueError(f"backlog_high {hi}: the actors would stop before one iteration is complete")
            if hi * it > cap: raise ValueError(f"backlog mark {hi * it:.0f} above the ring capacity {cap}")
        if self.pipe is not None and new.get("iteration_samples", 0) > int(os.environ.get("RL_HOT_MAX_ITER", 2 * self.pipe0[0])): raise ValueError("iteration_samples above the prepared capacity")

    def _apply(self, new):
        import torch
        from spire.distributions import exploration_table, kind_coefficients
        L, c = self.L, self._cfg(new); L.cfg = c; self.now = new
        if self.hist_a is not None: self.hist_a.set(self.aseq(new), c.combat_temperature, exploration_table(c.exploration_by_kind))  # goes out with the next published weights
        import fclearn, rewardw
        if self.rw is not None: self.rw.set([new.get(q, 1.) for q in rewardw.NAMES], new.get("rw_fade", 0), L.version)
        self.plugs.set(new.get("plug", {})); fclearn.actor_file(self.dir, self.seq, new, self.rw is None or self.rw.plain())
        if self.shape is not None: self.shape.set(new.get("shaping_scale", self.shape0), new.get("shaping_fade", 0), L.version)
        for s in self.steppers():
            with torch.no_grad():
                s.cfg.update(c)
                if s._uniform_kl is not None: s._uniform_kl.copy_(torch.as_tensor(kind_coefficients(c.uniform_kl_by_kind)))
                x = getattr(s.model, "trunk_scale", None)
                if x is not None: x.copy_(torch.tensor([float(new.get(q, 1.)) for q in TRUNK]))
        for o in (L,):  # the generic path's own tables
            if o._exploration is not None: o._exploration.copy_(torch.as_tensor(exploration_table(c.exploration_by_kind)))
            if o._uniform_kl is not None: o._uniform_kl.copy_(torch.as_tensor(kind_coefficients(c.uniform_kl_by_kind)))
        e = self.ent0.copy()
        if "ent_coef" in new or "ent_coef_by_kind" in new:
            e[:] = c.ent_coef
            for k, v in c.ent_coef_by_kind: e[int(k)] = v
        L._ent_by_kind = e
        for g in L.opt.param_groups:
            if g.get("weight_decay", 0) or g.get("_hot_wd"): g["_hot_wd"] = True; g["weight_decay"] = c.weight_decay
        L.confident_keep, L.confident_tau = new.get("confident_keep", self.keep0[0]), new.get("confident_tau", self.keep0[1])
        if BACKLOG is not None: hi, lo, it, _ = BACKLOG.cfg; it = new.get("iteration_samples", it); BACKLOG.set(new.get("backlog_high", hi) * it, new.get("backlog_low", lo) * it)
        if self.pipe is not None: self.pipe.iteration_samples, self.pipe.max_staleness = new.get("iteration_samples", self.pipe0[0]), new.get("max_staleness", self.pipe0[1])

    def _checkpoint(self, seq):
        d = os.path.join(self.dir, "ckpt"); os.makedirs(d, exist_ok=True); t = time.time(); self.L.save(os.path.join(d, f"hot-{seq:06d}.pt")); self.event("kept checkpoint", file=f"ckpt/hot-{seq:06d}.pt", seconds=round(time.time() - t, 2))
        for f in sorted(x for x in os.listdir(d) if x.startswith("hot-") and x.endswith(".pt"))[:-KEEP]: os.unlink(os.path.join(d, f))

    def _ctl_bad(self):
        """mirror.py: the newest file in the shared directory cannot be read as JSON"""
        try: return json.load(open(os.path.join(self.dir, "ctl_bad.json"))).get("hot")
        except (OSError, ValueError): return None

    @staticmethod
    def _pick(m): return {k: float(v) for k, v in (("ev", m.get("explained_variance")), ("entropy", m.get("entropy")), ("kl", m.get("approx_kl")), ("clipfrac", m.get("clipfrac", m.get("clip_frac")))) if v is not None}

    def _ref(self):
        n = len(self.hist); return {k: sum(h[k] for h in self.hist) / n for k in (self.hist[0] if n else ()) if all(k in h for h in self.hist)}

    def after(self, m):
        x = self._pick(m); why = None; w = self.watch; self.seen += 1
        if any(not math.isfinite(v) for v in x.values()): why = f"non-finite metrics {x}"
        elif w and self.seen > MINREF:  # the first updates after a start are not typical: neither judged nor counted
            w["n"] += 1; w["left"] -= 1; w["sums"].update(x)
            if w["n"] >= 5:
                a, r = {k: v / w["n"] for k, v in w["sums"].items()}, w["ref"]
                if "ev" in a and "ev" in r and a["ev"] < r["ev"] - .15: why = f"explained variance {r['ev']:.3f} -> {a['ev']:.3f}"
                elif "entropy" in a and r.get("entropy", 0) > 0 and abs(a["entropy"] / r["entropy"] - 1) > .3: why = f"entropy {r['entropy']:.4f} -> {a['entropy']:.4f}"
                elif a.get("clipfrac", 0) > .3: why = f"clip fraction {a['clipfrac']:.3f}"
        if why and w: self.event("guard: previous values restored", why=why, dropped=self.now, set=w["old"]); self._apply(w["old"]); self.watch = None
        elif why: self.event("alarm, no recent change to undo", why=why)
        elif w and w["left"] <= 0: self.event("guard passed", updates=w["n"]); self.watch = None
        if not why: self.hist.append(x)
        n = max(1, int(m.get("minibatches") or round((m.get("kept") or m.get("samples") or 0) * float(m.get("epochs_done") or 1) / self.L.cfg.minibatch))); self.sgd.append(n); per = sum(self.sgd) / len(self.sgd)
        z = m.get("segment_staleness_hist")
        if z:  # age of the data when it was trained on; per segment: its oldest step
            v = sorted((int(k), c) for k, c in z.items()); tot, acc, p90 = sum(c for _, c in v), 0, v[-1][0]
            for k, c in v:
                acc += c
                if acc >= .9 * tot: p90 = k; break
            m["staleness"] = dict(updates_mean=round(float(m.get("staleness_mean", 0)), 2), updates_p90_segment=p90, updates_max=v[-1][0], sgd_mean=round(float(m.get("staleness_mean", 0)) * per, 1), sgd_p90_segment=round(p90 * per), sgd_max=round(v[-1][0] * per), sgd_per_update=round(per, 2))
        ring = getattr(self.pipe, "ring", None)
        if ring is not None:  # collected but thrown away: too old, or the ring was full
            c = [int(getattr(ring.stats, k, 0)) for k in ("stale_dropped_samples", "evicted_samples")]; o, self.drop0 = self.drop0 or c, c; g = max(1, int(m.get("samples") or 0)); d = [x - y for x, y in zip(c, o)]; sh = sum(d) / (sum(d) + g)
            m.setdefault("staleness", {}).update(dropped_too_old=d[0], dropped_ring_full=d[1], dropped_share=round(sh, 4))
            if sh > DROP_ALERT and not self.drop_on: self.event("alarm: collected data dropped", share=round(sh, 4), too_old=d[0], ring_full=d[1], max_staleness=self.pipe.max_staleness)
            self.drop_on = sh > DROP_ALERT
            z = {n: dict(v) for n, v in sorted(dict(ring.__dict__.get("by_players", {})).items())}; o, self.players0 = self.__dict__.get("players0") or {}, z  # this update, by number of players: [samples dropped, put, share since the start]
            if z: m["staleness"]["by_players"] = {str(n): [v["dropped"] - o.get(n, v)["dropped"], v["put"] - o.get(n, v)["put"], round(v["dropped"] / max(1, v["put"]), 4)] for n, v in z.items()}
        m["hot"] = dict(seq=self.seq, set=self.now, alarm=self.alarm or self._ctl_bad(), watching=self.watch is not None, **({"events": self.events} if self.events else {})); self.events = []
        z = [getattr(x.model, "trunk_scale", None) for x in self.steppers()]  # read back from every card: [[value_trunk, aux_trunk], ...]
        if isinstance(m.get("stepper"), dict) and z and all(x is not None for x in z): m["stepper"] = dict(m["stepper"], trunk_scale=[[round(q, 6) for q in x.tolist()] for x in z])
        if isinstance(m.get("stepper"), dict): m["stepper"] = dict(m["stepper"], hot=m["hot"], staleness=m.get("staleness"), stale_buckets=m.get("stale_buckets"))  # spire.train writes only names it knows
        return m


def ensure(learner):
    """the Hot of a learner whose run dir is known (spire.train sets lr_control_path before the first batch)"""
    h, p = learner.__dict__.get("hot"), getattr(learner, "lr_control_path", None)
    if h is None and p is not None and learner.stepper is not None: h = learner.hot = Hot(learner, str(os.path.dirname(p))); h.poll(first=True)
    return h


def count_drops(R):
    """SegmentRing: samples and segments put in and dropped as too old, by the number of players. Costs nothing when nothing is dropped."""
    put, old = R.put, R._evict_stale; tab = lambda s: s.__dict__.setdefault("by_players", {})  # noqa: E731
    def add(self, name, seg):
        r = tab(self).setdefault(sum(1 for c in seg.meta.characters if c), dict(put=0, dropped=0, put_segments=0, dropped_segments=0)); r[name] += len(seg); r[name + "_segments"] += 1

    def evict(self, min_version):
        q = self._q; old(self, min_version)
        if self._q is not q: [add(self, "dropped", s) for s in q if s.version_min < min_version]

    def put2(self, seg):
        add(self, "put", seg); return put(self, seg)
    R.put, R._evict_stale = put2, evict


aside_count = {}


def install(L, T=None):
    """hooks of the learner process: Learner.update_prepared, and the Preparer of spire.train (iteration size, staleness limit)"""
    up = L.Learner.update_prepared

    def update_prepared(self, prepared):
        h = ensure(self)
        if h is None: return up(self, prepared)
        h.poll(); segs, v = prepared.segments, prepared.consume_version; m = h.after(up(self, prepared)); n = getattr(prepared, "joins_arrival", None)
        try: m.setdefault("staleness", {}).update(by_slot=aside.slots(segs, v), sort_games=int(n is not None), joins_arrival=n, critic=getattr(prepared, "critic_target", None))  # joined cuts are gae_joined_cuts of gae_cut_segments; joins_arrival: what they would be without the sort
        except Exception as x: print(f"[hot] per-slot and sort numbers not logged: {type(x).__name__}: {x}", flush=True)
        if isinstance(m.get("stepper"), dict) and "staleness" in m: m["stepper"] = dict(m["stepper"], staleness=m["staleness"])
        return m
    L.Learner.update_prepared = update_prepared; import aside, criticlam, gamesort; criticlam.install(L); gamesort.install(L); prep = L.Learner.prepare  # too long decisions out, then sorted, then the target

    def prepare(self, segments, *a, **k): return prep(self, aside.checked(segments, aside_count), *a, **k)
    L.Learner.prepare = prepare
    if T is not None:
        import spire.rollout
        count_drops(spire.rollout.SegmentRing); loop = T._learner_loop

        def loop2(cfg_d, channels, msg_q, stop, resume, backlog, beat, state):
            global BACKLOG, RUN
            c = T.build(T.TrainConfig, cfg_d); ls, RUN = c.learner, str(c.run_dir)
            if backlog is not None and ls.backpressure == "throttle": hi, lo = int(ls.backlog_high_iterations * ls.iteration_samples), int(ls.backlog_low_iterations * ls.iteration_samples); BACKLOG = backlog = Backlog(backlog, hi, min(hi, lo)); backlog.cfg = (ls.backlog_high_iterations, ls.backlog_low_iterations, ls.iteration_samples, ls.ring_capacity_samples)
            return loop(cfg_d, channels, msg_q, stop, resume, backlog, beat, state)
        T._learner_loop = loop2
        init = T.Preparer.__init__

        def init2(self, learner, *a, **k):
            # an older spire/train.py does not set lr_control_path; hotctl and r2guard find the run directory through it, and were silently off without it
            if RUN and getattr(learner, "lr_control_path", None) is None: learner.lr_control_path = Path(RUN) / "lr_control.json"
            if not hasattr(learner, "lr_safe_mult"): learner.lr_safe_mult = learner.lr_mult
            h = ensure(learner); print(f"[hot] {'on: ' + h.path if h is not None else 'ALARM: OFF, no live settings'}", flush=True); init(self, learner, *a, **k)
            if h is not None: h.bind_pipe(self)
        T.Preparer.__init__ = init2


def write(run, sets, by="", why="", reset=False):
    """a new version (RUN/ctl.d/hot-NNNNNNNNN.json, mirror.py; never a replaced file: readers may still hold it): read the current one, change names, seq + 1; every value is checked first"""
    import mirror
    for _ in range(5):
        f, b = mirror.newest(run, "hot"); d = json.loads(b) if b else dict(seq=0, set={}); g = last_good(run); back = undone(run, d["seq"]); top = mirror.highest(run, "hot")
        cur = dict(g[0]) if g and (back is not None or refused(run, d["seq"])) else {k: v for k, v in merge(g[0] if g and g[1] < d["seq"] else {}, d["set"]).items()}  # start from what really runs, never from a refused file
        s = merge({} if reset else cur, {k: None if v is None else check(k, v) for k, v in sets.items() if v is not None or k in SPEC or bad(k)}); s.update({k: None for k in cur if k not in s})
        n = dict(seq=max(d["seq"], top, g[1] if g else 0) + 1, set=s, by=by, why=why)
        if mirror.ctl_write(run, "hot", n, at=max(n["seq"], top + 1)): return n  # somebody else wrote in between: read again
    raise SystemExit("other writers keep changing the live settings: nothing written")


if __name__ == "__main__":
    a = sys.argv[1:]; why = a[a.index("--why") + 1] if "--why" in a else ""; b = [x for x in a[1:] if "=" in x and x != why]
    print(json.dumps(write(a[0], {x.split("=", 1)[0]: json.loads(x.split("=", 1)[1]) for x in b}, os.environ.get("USER", ""), why, "--reset" in a)))
