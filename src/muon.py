"""Muon for the trunk matrices of the main-run learner, Adam for everything else. Off unless the live setting muon_lr is above 0; then the training is that of the package without this file.
Recipe (arXiv 2509.26030): momentum m = .95 m + .05 g on the clipped gradient, 5 Newton-Schulz steps in float32, step = lr * .2 * sqrt(longer side) * polar(m), no weight decay on these matrices.
The fused trunk tensor is cut into the matrices it stands for: qkv = q, k, v; ff1 = gate, value.
Order of one optimizer step: gradient clip (spire) -> KL brake sets Adam's lr (spire._minibatch_lr) -> here: momentum, copy of the weights, Adam's step on everything, the trunk matrices put back, Muon's step on them -> EMA -> copy to the other cards.
Adam's moments of the trunk stay current, so switching back is clean. Only the learner's own card steps: the other cards get copies, so all cards hold the same weights.
Live settings: muon_lr (0 or absent: off), muon_kl_stop (default .0022): approx_kl of one update above twice this, or the mean of three updates above it, or a skipped non-finite step, turns Muon off until muon_lr or muon_kl_stop is written with another value.
The brake: Muon's lr is multiplied by the same factor as Adam's (lr_mult and the kl_lr_target brake). Ramp: from zero momentum the lr grows linearly over RAMP optimizer steps. Checkpoint: key "muon" beside "optimizer" (packages without this file ignore it)."""
import collections, json, math, os
import torch
RAMP, BETA, STOP = int(os.environ.get("RL_MUON_RAMP", "100")), .95, .0022


def polar(X, steps=5):
    """X (n, a, b) -> about U V^T of each matrix, by Newton-Schulz"""
    t = X.shape[-2] > X.shape[-1]; X = X.mT if t else X; X = X / X.flatten(1).norm(dim=1).clamp_min(1e-30)[:, None, None]
    for _ in range(steps): A = X @ X.mT; X = 3.4445 * X + (-4.7750 * A + 2.0315 * A @ A) @ X
    return X.mT if t else X


def pieces(f, t):
    """[(name, 2-D view)] of a tensor shaped like the fused trunk's"""
    o = []
    for i, k, v in f.views(t):
        if k.endswith("_b"): continue
        n = {"qkv": ("q", "k", "v"), "ff1": ("gate", "value")}.get(k, (k,)); o += [(f"{i}.{a}", b) for a, b in zip(n, v.chunk(len(n), 1))]
    return o


class Muon:
    def __init__(s, L):
        s.L, s.f, s.opt = L, L.model.fused, L.opt; s.p = s.f.flat; s.m = torch.zeros_like(s.p); s.k = 0; s.on = False; s.off = None; s.kl = collections.deque(maxlen=3); s.last = {}; s.lr = 0.
        P = pieces(s.f, s.p.data); mark = torch.zeros_like(s.p, dtype=torch.int8)
        for _, v in pieces(s.f, mark): v.add_(1)
        assert int(mark.max()) == 1, "a weight lies in two pieces"; s.all = bool((mark == 1).all()); s.mark = None if s.all else mark.bool()
        assert sum(any(q is s.p for q in g["params"]) for g in s.opt.param_groups) == 1 and not s.group().get("critic"), "the trunk must be in exactly one group of Adam"
        s.by = {}
        for i, (_, v) in enumerate(P): s.by.setdefault(tuple(v.shape), []).append(i)
        s.names = [n for n, _ in P]; s.n = sum(v.numel() for _, v in P); mine = sum(q.numel() for h in s.opt.param_groups for q in h["params"])
        print(f"[muon] ready, {len(P)} trunk matrices, {s.n} of {mine} weights ({s.p.numel() - s.n} weights of the trunk tensor stay on Adam), ramp {RAMP} steps:", " ".join(f"{n}{list(v.shape)}" for n, v in P), flush=True)
        s.step0 = s.opt.step; s.opt.step = s.step

    def group(s):
        """Adam's group that holds the trunk, looked up every time: Optimizer.load_state_dict puts new dictionaries in param_groups, a kept one shows the start lr for ever"""
        return next(g for g in s.opt.param_groups if any(q is s.p for q in g["params"]))

    def want(s):
        n = getattr(s.L.__dict__.get("hot"), "now", None) or {}; return float(n.get("muon_lr", 0.)), float(n.get("muon_kl_stop", STOP))

    def set(s):
        """before an update: on or off from the live settings"""
        w = s.want()
        if s.off is not None and tuple(s.off) != w: s.off = None; s.kl.clear()
        on = w[0] > 0 and s.off is None
        if on != s.on:
            if on and s.k == 0: s.m.zero_()
            if not on: s.m.zero_(); s.k = 0
            s.event("muon on" if on else "muon off", lr=w[0], steps=s.k); s.kl.clear()
        s.on, s.lr = on, w[0]

    def event(s, what, **k):
        h = s.L.__dict__.get("hot"); print(f"[muon] {what} {json.dumps(k)} at update {s.L.updates}", flush=True)
        if h is not None: h.event(what, **k)

    @torch.no_grad()
    def step(s, *a, **k):
        if not s.on or s.p.grad is None: return s.step0(*a, **k)
        from spire.learner import lr_at
        with torch.autocast(s.p.device.type, enabled=False):
            found = getattr(s.opt, "found_inf", None); ok = torch.ones((), device=s.p.device) if found is None else 1. - found.reshape(()).float()
            s.m.copy_(torch.where(ok > 0, s.m.lerp(s.p.grad, 1 - BETA), s.m)); old = s.p.detach().clone(); r = s.step0(*a, **k)
            if s.all: s.p.copy_(old)
            else: s.p.copy_(torch.where(s.mark, old, s.p))
            g = s.group(); base = lr_at(s.L.cfg, s.L.updates) * g.get("lr_mult", 1.); brake = g["lr"] / base if base > 0 else 1.  # lr_mult and the KL brake, as Adam has them
            s.k += 1; c = brake * (s.lr * min(1., s.k / RAMP) * .2); W, V = [v for _, v in pieces(s.f, s.p.data)], [v for _, v in pieces(s.f, s.m)]
            for sh, ix in s.by.items():
                U = polar(torch.stack([V[i] for i in ix]).float()); q = (c * ok * max(sh) ** .5).to(U.dtype) if torch.is_tensor(c) else c * ok * max(sh) ** .5
                for i, u in zip(ix, U): W[i].sub_((u * q).to(W[i].dtype))
            s.brake = brake; return r

    @torch.no_grad()
    def after(s, m):
        """the KL guard and the numbers of the update"""
        if s.on:
            kl, stop = m.get("approx_kl"), s.want()[1]; kl = float(kl) if kl is not None else float("nan"); s.kl.append(kl); bad = m.get("nonfinite_skipped") or 0
            why = f"non-finite: {bad} steps skipped, KL {kl}" if bad or not math.isfinite(kl) else f"KL {kl:.5f} above {2 * stop:g}" if kl > 2 * stop else f"mean KL of three updates {sum(s.kl) / 3:.5f} above {stop:g}" if len(s.kl) == 3 and sum(s.kl) > 3 * stop else None
            s.last = dict(on=1, lr=s.lr, steps=s.k, brake=round(float(s.brake), 4), momentum=float(s.m.norm()))
            if why: s.off = list(s.want()); s.event("ALARM muon switched itself off, Adam goes on", why=why); s.on = False; s.m.zero_(); s.k = 0; s.kl.clear()
        else: s.last = dict(on=0, lr=0., steps=0)
        if s.off is not None: s.last["stopped"] = 1
        m["muon"] = s.last
        if isinstance(m.get("stepper"), dict): m["stepper"] = dict(m["stepper"], muon=s.last)  # spire.train writes only names it knows
        return m

    def state(s): return dict(format=1, m=s.m.detach().clone(), k=int(s.k), off=s.off, names=list(s.names))

    def load(s, d):
        if d is None: s.m.zero_(); s.k = 0; print("[muon] no momentum in the checkpoint: starts from zero", flush=True); return
        assert d["names"] == s.names and d["m"].shape == s.p.shape, "momentum of another trunk"
        if not bool(torch.isfinite(d["m"]).all()): raise ValueError("non-finite muon momentum in the checkpoint")
        s.m.copy_(d["m"]); s.k, s.off = int(d["k"]), d["off"]; print(f"[muon] momentum loaded, {s.k} steps, stopped {s.off}", flush=True)


def install(L):
    init, load0, state0, up = L.Learner.__init__, L.Learner.load, L.Learner.state, L.Learner.update_prepared

    def init2(self, *a, **k):
        init(self, *a, **k)
        if getattr(self.model, "fused", None) is not None: self.muon = Muon(self)
        else: print("[muon] no fused trunk: not installed", flush=True)

    def load(self, path, *a, **k):
        x = load0(self, path, *a, **k)
        if self.__dict__.get("muon") is not None: self.muon.load(torch.load(str(path), map_location="cpu", weights_only=True, mmap=True).get("muon"))
        return x

    def state(self):
        d = state0(self); u = self.__dict__.get("muon")
        if u is not None and (u.k or u.off is not None): d["muon"] = u.state()
        return d

    def update_prepared(self, prepared, *a, **k):
        u = self.__dict__.get("muon")
        if u is None: return up(self, prepared, *a, **k)
        u.set(); return u.after(up(self, prepared, *a, **k))
    L.Learner.__init__, L.Learner.load, L.Learner.state, L.Learner.update_prepared = init2, load, state, update_prepared; print("[muon] installed, off until the live setting muon_lr is above 0", flush=True)
