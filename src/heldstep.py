"""Value warm-up done per optimizer step: while the policy is held only the value / auxiliary heads step (the others get no step, no moments, no weight decay, and are not in the clip norm).
After the release the other weights start with zero moments and step count 0; their learning rate ramps up linearly over `ramp` updates.
The gradient buffers stay where they are (the captured graphs hold their addresses): a tensor that must not step is hidden from AdamW for the call only."""
import os
import torch


class HeldStep:
    def __init__(self, learner, heads, ramp=30):
        self.opt, self.ramp, self.mode, self.f, self.zeroed, self.steps = learner.opt, max(1, int(ramp)), "all", 1.0, False, 0
        ps = [(n, p) for n, p in learner.model.named_parameters() if p.requires_grad]; mine = {id(p) for g in self.opt.param_groups if not g.get("critic") for p in g["params"]}
        self.head = [p for n, p in ps if n.startswith(heads) and id(p) in mine]; self.rest = [p for n, p in ps if not n.startswith(heads) and id(p) in mine]
        assert self.head and self.rest and len(self.head) + len(self.rest) == len(mine), "value heads not found among the optimizer's weights"
        self.all = learner._params; self.step0 = self.opt.step; self.opt.step = self.step
        self.check, self.snap, self.checked, self.differ = os.environ.get("RL_HELD_CHECK") == "1", None, 0, 0  # tests: compare every held tensor after every step

    def set(self, learner, held, f=1.0):
        """before an update"""
        self.mode, self.f = ("held" if held else "ramp" if f < 1 else "all"), float(f); learner._params = self.head if held else self.all
        if held and not self.zeroed: self.zero(); self.zeroed = True

    def zero(self):
        with torch.no_grad():
            for p in self.rest:
                for v in self.opt.state.get(p, {}).values():
                    if torch.is_tensor(v): v.zero_()

    def _only(self, hide):
        g = [p.grad for p in hide]
        try:
            for p in hide: p.grad = None
            return self.step0()
        finally:
            for p, x in zip(hide, g): p.grad = x

    def step(self, *a, **k):
        self.steps += 1
        if self.mode == "all": return self.step0(*a, **k)
        self._only(self.rest)
        if self.mode == "held":
            if self.check:
                if self.snap is None: self.snap = [p.detach().clone() for p in self.rest]
                self.checked += 1; self.differ += sum(not torch.equal(p, q) for p, q in zip(self.rest, self.snap))
                self.differ += sum(bool(v.any()) for p in self.rest for v in self.opt.state.get(p, {}).values() if torch.is_tensor(v))
            return None
        old = [g["lr"] for g in self.opt.param_groups]
        try:
            for g in self.opt.param_groups:
                if not g.get("critic"): g["lr"] = g["lr"] * self.f
            hide = self.head + [p for g in self.opt.param_groups if g.get("critic") for p in g["params"]]; self._only(hide)
        finally:
            for g, x in zip(self.opt.param_groups, old): g["lr"] = x


def load_heads(learner, heads, spec):
    """v2["head"] = {"path", "sha256", "at"}: value / auxiliary heads (online and average) from a file, their moments zero. Only when the loaded checkpoint is at update <= at, so a later restart keeps what was trained since.
    File: torch.save of {"model": {name: tensor}} or {"state": {...}} or the bare dictionary; it must hold every value_head / val_dist tensor in the run's shapes; other names are ignored; an auxiliary head may be missing."""
    import hashlib
    if learner.updates > int(spec["at"]): print(f"[v2] value head file not used: update {learner.updates} is after {spec['at']}", flush=True); return 0
    b = open(spec["path"], "rb").read(); h = hashlib.sha256(b).hexdigest()
    if h != spec["sha256"]: raise SystemExit(f"[v2] ALARM value head file {spec['path']} has sha256 {h}, expected {spec['sha256']}")
    import io
    d = torch.load(io.BytesIO(b), map_location="cpu", weights_only=False); d = d.get("model", d.get("state", d)); sd = {n: p for n, p in learner.model.state_dict(keep_vars=True).items() if n.startswith(heads)}
    miss = [n for n in sd if n not in d and not n.startswith("aux_head.")]; bad = [n for n in sd if n in d and (d[n].shape != sd[n].shape or not bool(torch.isfinite(d[n].float()).all()))]
    if miss or bad: raise SystemExit(f"[v2] ALARM value head file: missing {miss}, wrong shape or not finite {bad}")
    ema = learner.ema.state_dict(keep_vars=True); k = 0
    with torch.no_grad():
        for n, p in sd.items():
            if n not in d: continue
            p.copy_(d[n]); ema[n].copy_(d[n]); k += 1
            for v in learner.opt.state.get(p, {}).values():
                if torch.is_tensor(v): v.zero_()
    if learner.replica is not None: learner.replica.copy_from(learner.model)
    print(f"[v2] value head loaded: {k} tensors from {spec['path']} ({h[:12]}) at update {learner.updates}, moments zero", flush=True); return k
