"""Main-run learner: corrupt-state stop, breakdown monitor, KL learning-rate rule. Live settings stay in hotctl.py (hot.json).
install(L, T) at the END of rlv2._learner: its wrappers must be the outermost ones. RL_GUARD=0 turns the module off. Needs integrity.py and klmon.py beside it.

before each publication   weights finite; every `check_every` updates also replica weights = learner weights and small copies both ways
after each update         integrity.Signs: illegal actions, impossible kinds, more samples of a kind than the host sent, loss jumps
-> StateCorrupt           nothing is published or saved any more (latest.pt stays, no crash-*.pt), the learner process ends
klmon.Monitor             alarms on KL, clip fraction, explained variance, entropy, gradient norm, value loss: ALERTS ONLY
KL rule                   "observe" (default): every `every` updates it writes what it WOULD do, and changes nothing. "act" needs a kl_target.
RUN/guard.json overrides DEFAULTS live (complete list, unknown or bad values refuse the file); events: RUN/guard_log.jsonl and metrics stepper.guard"""
import json, math, os, socket, time
DEFAULTS = dict(stop_corrupt=1, check_every=10, loss_jump_x=10.0, monitor=1, lr_controller="observe", kl_target=None, every=50, factor=1.25, lr_lo=None, lr_hi=None, freeze=200)
RANGE = dict(stop_corrupt=(0, 1), check_every=(1, 1000), loss_jump_x=(2, 1e6), monitor=(0, 1), kl_target=(1e-5, .1), every=(5, 5000), factor=(1.01, 3), lr_lo=(1e-7, 1e-2), lr_hi=(1e-7, 1e-2), freeze=(0, 100000))
INT = ("stop_corrupt", "check_every", "monitor", "every", "freeze")


def settings(d):
    """DEFAULTS with a file's values, or ValueError"""
    if not isinstance(d, dict): raise ValueError("not an object")
    s = dict(DEFAULTS)
    for k, v in d.items():
        if k in ("by", "why"): continue
        if k not in DEFAULTS: raise ValueError(f"unknown setting {k!r}")
        if k == "lr_controller":
            if v not in ("off", "observe", "act"): raise ValueError(f"{k}: {v!r}")
        elif v is None and DEFAULTS[k] is None: pass
        elif isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not RANGE[k][0] <= v <= RANGE[k][1] or (k in INT and v != int(v)): raise ValueError(f"{k}: {v!r} is outside {RANGE[k]}")
        s[k] = int(v) if k in INT else v
    if s["lr_controller"] == "act" and s["kl_target"] is None: raise ValueError("lr_controller act needs a kl_target")
    if s["lr_lo"] is not None and s["lr_hi"] is not None and s["lr_lo"] >= s["lr_hi"]: raise ValueError("lr_lo >= lr_hi")
    return s


class Guard:
    def __init__(self, learner, run_dir):
        import integrity, klmon
        self.I, self.L, self.dir, self.s, self.mt = integrity, learner, str(run_dir), dict(DEFAULTS), None
        self.signs, self.mon, self.ctl, self.corrupt, self.events, self.hot, self.frozen, self.ms = integrity.Signs(), klmon.Monitor(), klmon.Controller(), "", [], None, 0, 0.0
        self.g = dict(ev_drop=.15, clipfrac_max=.3, kl_spike_x=4., kl_spike_abs=.02, ent_rel=.25, grad_x=10., loss_v_x=5., skip_updates=3, brake_min=.98); self.last = None

    def event(self, what, **k):
        e = {"what": what, "t": round(time.time(), 1), "update": self.L.updates, **k}; self.events.append(e); print("[guard] " + json.dumps(e, default=str), flush=True)
        try:
            with open(self.dir + "/guard_log.jsonl", "a") as h: h.write(json.dumps(e, default=str) + "\n")
        except OSError as x: print(f"[guard] log not written: {x!r}", flush=True)

    def poll(self):
        p = self.dir + "/guard.json"
        try: q = os.stat(p); mt = (q.st_mtime_ns, q.st_ino)
        except OSError:
            if self.mt is not None: self.mt, self.s = None, dict(DEFAULTS); self.event("settings", set=self.s)
            return
        if mt == self.mt: return
        self.mt = mt
        try:
            with open(p) as h: s = settings(json.load(h))
            if s["lr_controller"] == "act" and getattr(self.L, "_kl_adapt_cfg", None) is not None: raise ValueError("RL_LP_KL_ADAPT is set: two controllers")
        except (OSError, ValueError) as x: self.event("settings refused", error=str(x)[:300]); return
        if s != self.s: self.s = s; self.event("settings", set=s)

    def cards(self): r = self.L.replica; return [] if r is None else [r.a_device, *r.devices]

    def stop(self, why):
        """no publication and no save from here on"""
        self.corrupt = why; copies = "one card"; differ = []
        if self.cards():
            differ = self.I.same_params(self.L.replica); copies = "a copy test passes now"
            try: self.I.check_cards(self.cards(), "while training", None, sizes=(4096, 1 << 20), rounds=1, quiet=True)
            except self.I.StateCorrupt as x:
                copies = str(x); self.I.on_bad_machine(self.dir)
        self.event("stop_corrupt", why=why, replicas_differ=differ, copies=copies, node=socket.gethostname())
        raise self.I.StateCorrupt(f"node {socket.gethostname()}, update {self.L.updates}: {why}; {copies}. Nothing was saved")

    def finite(self, optimizer=False):
        import torch
        with torch.no_grad():
            ts = [p.detach() for n in (self.L.model, self.L.ema) for p in n.parameters()]
            if optimizer: ts += [v for s in self.L.opt.state.values() for v in s.values() if torch.is_tensor(v) and v.is_floating_point()]
            by = {}
            for x in ts: by.setdefault(x.device, []).append(x)
            return all(bool(torch.isfinite(torch.stack([n.float() for n in torch._foreach_norm(v, float("inf"))])).all()) for v in by.values())

    def before_publish(self):
        if self.corrupt: raise self.I.StateCorrupt(self.corrupt)
        if not self.s["stop_corrupt"]: return
        t = time.perf_counter()
        if not self.finite(): self.stop("non-finite weights")
        if self.cards() and self.L.updates % self.s["check_every"] == 0:
            bad = self.I.same_params(self.L.replica)
            if bad: self.stop(f"parameters on {', '.join(bad)} differ from the learner's")
            try: self.I.check_cards(self.cards(), "while training", None, sizes=(1 << 20,), rounds=1, quiet=True)
            except self.I.StateCorrupt as x: self.stop(str(x))
        self.ms = 1e3 * (time.perf_counter() - t)

    def after(self, m, epochs=1):
        """epochs: the setting before the update; hotctl may have restored another value at its end"""
        s, L = self.s, self.L; hot = getattr(L, "hot", None); now = json.dumps(getattr(hot, "now", None), sort_keys=True, default=str)
        if self.hot is not None and now != self.hot: self.signs.load(None); self.mon.reset(20)  # an operator changed the losses: another normal level
        self.hot = now
        why = self.signs.check(m, max(1, int(epochs), int(L.cfg.epochs)), s["loss_jump_x"])
        if why:
            if s["stop_corrupt"]: self.stop("; ".join(why))
            self.event("corrupt signs", why=why)
        try: self.watch(m, s, L)
        except Exception as x:  # advice only: never the learner's end
            self.last = None; self.event("guard error", error=f"{type(x).__name__}: {x}"[:300])
        out = dict(ok=not self.mon.active, alarms=sorted(self.mon.active), check_ms=round(self.ms, 2), lr_controller=s["lr_controller"], kl_rule=self.last, **({"events": self.events} if self.events else {})); self.events = []
        m["guard"] = out
        if isinstance(m.get("stepper"), dict): m["stepper"] = dict(m["stepper"], guard=out)  # spire.train writes only names it knows
        return m

    def watch(self, m, s, L):
        if s["monitor"]:
            for a in self.mon.check(L.updates, {**m, "illegal_chosen": 0}, self.g):  # illegal actions: Signs
                self.event("alarm", kind=a["kind"], why=a["why"])
                if s["lr_controller"] == "act" and self.frozen <= 0: self.lr(min(L.lr_mult / s["factor"], L.lr_safe_mult), f"alarm {a['kind']}"); L.lr_safe_mult = L.lr_mult; self.frozen = s["freeze"]
        if self.frozen > 0: self.frozen -= 1
        if s["lr_controller"] != "off": self.rule(m)

    def lr(self, mult, why):
        old = self.L.lr_mult; self.L.lr_mult = float(mult); self.event("lr", why=why, mult=[old, self.L.lr_mult])

    def rule(self, m):
        from spire.learner import lr_at
        s, L = self.s, self.L; lr = m.get("lr")
        if not lr: return
        self.ctl.add(m, float(lr), L.cfg.ema_decay if L.acting_weights == "ema" else None)
        t = s["kl_target"] or (L.cfg.kl_lr_target or .004) / 2
        d = self.ctl.decide(dict(every=s["every"], kl_target=t, guard=self.g), float(lr), self.frozen <= 0 and not self.mon.active)
        if d is None: return
        base = lr_at(L.cfg, L.updates); lo, hi = s["lr_lo"] or base / 4, s["lr_hi"] or base * 4; f = {"up": s["factor"], "down": 1 / s["factor"]}.get(d["decision"], 1.0)
        want = min(max(L.lr_mult * base * f, lo), hi); self.last = dict(update=L.updates, decision=d["decision"], kl=round(d["window_kl"], 6), settled_kl=round(d["settled_kl"], 6), kl_target=t, lr=float(lr), lr_wanted=want)
        self.event("kl rule", acted=s["lr_controller"] == "act", **self.last)
        if s["lr_controller"] == "act" and base > 0 and want != L.lr_mult * base:
            if want > L.lr_mult * base: L.lr_safe_mult = L.lr_mult
            self.lr(want / base, "kl rule"); L.lr_safe_mult = min(L.lr_safe_mult, L.lr_mult)


def ensure(learner):
    g, p = learner.__dict__.get("guard2"), getattr(learner, "lr_control_path", None)  # spire.train sets the path after a warm-up, before the first batch
    if g is None and p is not None: g = learner.guard2 = Guard(learner, os.path.dirname(p)); print("[guard] on:", json.dumps(g.s), "cards", max(1, len(g.cards())), flush=True)
    return g


def install(L, T=None):
    if os.environ.get("RL_GUARD", "1") == "0": print("[guard] OFF (RL_GUARD=0)", flush=True); return
    up, pub, save0 = L.Learner.update_prepared, L.Learner.publish, L.Learner.save

    def update_prepared(self, prepared):
        g = ensure(self)
        if g is None: return up(self, prepared)
        g.poll(); e = self.cfg.epochs; return g.after(up(self, prepared), e)

    def publish(self):
        g = self.__dict__.get("guard2")
        if g is not None: g.before_publish()
        return pub(self)

    def save(self, path, **k):
        g = self.__dict__.get("guard2")
        if g is not None and (g.corrupt or not g.finite(True)): g.event("save refused", path=str(path), why=g.corrupt or "non-finite weights or optimizer state"); raise g.I.StateCorrupt(f"{path} was not saved: {g.corrupt or 'non-finite weights or optimizer state'}")
        return save0(self, path, **k)
    L.Learner.update_prepared, L.Learner.publish, L.Learner.save = update_prepared, publish, save
    if T is not None and hasattr(T, "_standby_warmup"):  # warm take-over: a last test before warm.json, the file that makes the job script stop the old learner
        warm = T._standby_warmup

        def warmup(learner, sb, ls):
            st, rep = learner.stepper, learner.replica
            if st is None or rep is None: return warm(learner, sb, ls)
            seal = st.seal_pool

            def last():
                import integrity as I
                I.check_cards([rep.a_device, *rep.devices], "before the take-over"); rep.copy_from(learner.model); bad = I.same_params(rep)
                if bad: raise I.StateCorrupt(f"before the take-over: the weights did not arrive intact on {bad}")
                return seal()
            st.seal_pool = last
            try: return warm(learner, sb, ls)
            finally: del st.seal_pool
        T._standby_warmup = warmup
