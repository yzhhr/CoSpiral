"""Single-player anchor for the flat step: loss += c * KL(frozen net || student), summed over the policy steps of SINGLE-player decisions, over the minibatch's policy steps.
rl.json v2.anchor = {"path": distilled checkpoint of the SAME spec (rlnet file: "state"), "pi_coef": 1.0, "fade_samples": 93e6, "every": 4}; absent or pi_coef 0 = nothing is installed.
c(samples_seen) = pi_coef * max(0, 1 - samples_seen / fade_samples), re-read every update. Cost: the frozen net runs only on every `every`-th minibatch, there with weight c * every
(same expected gradient; whole minibatches, so all cards stay equally loaded and no new shapes appear). hot.json: anchor_coef, anchor_fade_samples, anchor_every.
metrics["anchor"]: coef, kl and top-1 agreement on the single-player steps it saw, their number."""
import copy, threading
import torch
A = dict(on=False, k=0, coef=0.0, every=4, fade=93e6, scale=0.0, start=0)


class Mode:
    """key of a captured graph: (tempered, anchored); as a condition it is `tempered`"""
    __slots__ = ("t", "a")
    def __init__(s, t, a): s.t, s.a = bool(t), a
    def __bool__(s): return s.t
    def __hash__(s): return hash((s.t, "anchor"))
    def __eq__(s, o): return isinstance(o, Mode) and (s.t, s.a) == (o.t, o.a)


ON = (Mode(False, True), Mode(True, True))


def coef(seen): return A["coef"] * max(0.0, 1.0 - (seen - A["start"]) / A["fade"])


def _kick(out, pmf, valid, den_pol, den_all, pi_coef, v_coef, acc, eps=None):
    eps = None  # the frozen policy itself: with kickstart's smoothing the KL to an unchanged student would not be 0
    from spire.kickstart import kick_terms
    kl, _, agree = kick_terms(out["logits"], out["value"], out["teacher_logits"], out["teacher_value"], eps)
    w = pmf * out["teacher_single"]; s = torch.where(w > 0, kl, 0.0).sum()
    with torch.no_grad(): acc[:3].add_(torch.stack([s.detach(), (agree.float() * w).sum(), w.sum()]))
    return pi_coef * s / den_pol


def install(L, v2):
    """after rowflat.install / multicard.install, before the Learner is built"""
    a = v2.get("anchor") or {}
    if not float(a.get("pi_coef", 0)): return False
    import frontv2, trunk32, spire.trainstep as TS
    from spire.kickstart import N_ACC
    A.update(coef=float(a["pi_coef"]), every=int(a.get("every", 4)), fade=float(a.get("fade_samples", 93e6)), start=float(a.get("start_samples", 0)), steppers=[], state=torch.load(a["path"], map_location="cpu", weights_only=False))
    A["base"] = (A["coef"], A["fade"], A["every"])
    assert A["state"]["meta"]["spec"] == v2["spec"], f"anchor {a['path']}: another architecture than the run"
    sd = A["state"]["state"]; M = TS.MicroStepper; init, body, den, sm = M.__init__, M._body, M.set_den, TS.kick_loss; TS.kick_loss = _kick

    def init2(self, model, *q, **k):
        init(self, model, *q, **k); assert self.teacher is None, "anchor and ppo.kickstart are both on"
        with torch.random.fork_rng(devices=[]): net = copy.deepcopy(model)
        net.load_state_dict(sd); net = net.to(self.device).eval().requires_grad_(False)
        for p in net.parameters(): p.grad = None
        def frozen(x):
            pre = {q: (x[q].view(torch.bfloat16) if q == "kval_f" else x[q]) for q in x if q[:2] in ("k_", "f_") or q[:4] in ("kadr", "kval")}
            st = frontv2.front_stage(net, x, _pre=pre); o, _ = frontv2.head_stage(net, x, st, frontv2.trunk_stage(net, x, st))[:2]; return o
        self.__dict__["_frozen"] = frozen; self.kick_acc = torch.zeros(N_ACC, device=self.device)
        A["steppers"] = [s for s in A["steppers"] if s is not self] + [self]
    M.__init__ = init2

    def body2(self, r, **kw):  # kw: `cold` in some versions of spire/trainstep.py, nothing in the previous run's
        if not (isinstance(self.tempered, Mode)): return body(self, r, **kw)
        def teacher(x): o = self._frozen(x); return dict(logits=o["logits"], value=o["value"])
        f, c, e = self.fwd, getattr(self, "_fwd_cold", None), self._fwd_eager; single = lambda x, o: {**o, "teacher_single": (x["cond"][:, 1] == 1)}  # noqa: E731
        self.teacher = teacher; self.fwd = lambda x: single(x, f(x)); self._fwd_cold = None if c is None else (lambda x: single(x, c(x))); self._fwd_eager = lambda x: single(x, e(x))
        try: return body(self, r, **kw)
        finally: self.teacher, self.fwd, self._fwd_cold, self._fwd_eager = None, f, c, e
    M._body = body2
    M.tempered = property(lambda s: ON[bool(s.__dict__.get("_temp", False))] if A["on"] else s.__dict__.get("_temp", False), lambda s, v: s.__dict__.__setitem__("_temp", v))

    def den2(self, *q, **k):
        if A["steppers"] and self is A["steppers"][0]: A["on"] = A["scale"] > 0 and A["k"] % A["every"] == 0; A["k"] += 1  # card 0 opens every minibatch, when all cards are idle
        return den(self, *q, **k)
    M.set_den = den2; up = L.Learner.update_prepared

    def update(self, *q, **k):
        now = getattr(self.__dict__.get("hot"), "now", None) or {}; A["coef"], A["fade"], A["every"] = float(now.get("anchor_coef", A["base"][0])), float(now.get("anchor_fade_samples", A["base"][1])), int(now.get("anchor_every", A["base"][2]))
        c = coef(self.samples_seen); A["scale"] = c * A["every"]; A["k"] = int(self.updates) % A["every"]
        assert self.stepper is A["steppers"][0], "the first stepper built is card 0's"
        for s in A["steppers"]: s.set_kick(A["scale"], 0.0); s.kick_acc.zero_()
        try: m = up(self, *q, **k)
        finally: A["on"] = False
        x = sum(s.kick_acc[:3].double().cpu() for s in A["steppers"]).tolist(); m["anchor"] = dict(coef=round(c, 5), every=A["every"], steps=int(x[2]), kl=x[0] / max(1.0, x[2]), agree=x[1] / max(1.0, x[2]))
        if isinstance(m.get("stepper"), dict): m["stepper"] = dict(m["stepper"], anchor=m["anchor"])  # spire.train writes only names it knows
        return m
    L.Learner.update_prepared = update; A["installed"] = True
    print(f"[anchor] {a['path']} coef {A['coef']} fade {A['fade']:.3g} samples, every {A['every']}th minibatch", flush=True); return True
