"""Which rows count as confident, live. Setting confident_state_only: 0 (default): the rule of the learner's own mode "off", a row is confident if the TAKEN action had probability >= tau: a rare
action in a confident state is then always kept, so it is over-represented. 1: a row is confident if the MOST PROBABLE action had probability >= tau (mode "state_only"): the choice does not depend
on what was drawn. keep, tau and the exempt kinds stay as they are.
The actors send that probability as beh_maxp. If any segment of a batch lacks it, the whole batch uses the old rule and is counted: metrics conf_unbiased_mode (off / state_only / fallback)
and stepper.conf = {mode, want, fallback (batches since the start), lacking (segments of this batch), segments, taken / state (rows confident by either rule), offset: mean(value - return)
of confident and other rows, all and by player count}. The rule is fixed when a batch is prepared, so prefilled rows agree with the trained ones."""
import copy, json
import numpy as np


def on(learner):
    h = learner.__dict__.get("hot"); return int((getattr(h, "now", None) or {}).get("confident_state_only", 0))


def offsets(rb, conf):
    d = np.asarray(rb.values, np.float64) - np.asarray(rb.returns, np.float64); ok = np.isfinite(d); out = {}
    for k in ("all", 1, 2, 3, 4):
        g = ok if k == "all" else ok & (rb.n_seats == k)
        for name, q in (("conf", g & conf), ("other", g & ~conf)):
            n = int(q.sum())
            if n: out.setdefault(str(k), {})[name] = [round(float(d[q].mean()), 5), n]
    return out


def field(blob, name="beh_maxp"):
    from spire import ipc
    mv = memoryview(blob); (n,) = ipc._U32.unpack_from(mv, 0); h = json.loads(bytes(mv[4:4 + n])); base = ipc._pad(4 + n)
    for k, dt, shape, off in h["arrays"]:
        if k == name: return np.frombuffer(mv, np.dtype(dt), int(np.prod(shape)), base + off).reshape(shape)
    return None


def install(L):
    """before rlv2 takes ipc.decode_segment: full segments (1 in 200) are read by it, and it skips arrays it does not know; thin.decode keeps them"""
    from spire import ipc
    C = L.Learner
    if getattr(C, "_maxprob", False): return
    dec = ipc.decode_segment

    def decode(blob): s = dec(blob); s.beh_maxp = field(blob); return s
    ipc.decode_segment = decode
    prep, kept, upd = C.prepare, C._kept_rows, C.update_prepared; C._maxprob = True

    def prepare(self, segments, *a, **k):
        lack = sum(getattr(s, "beh_maxp", None) is None for s in segments); n = len(segments)
        for s in segments: s.beh_max_prob = None if lack else s.beh_maxp  # build_batch takes it along, in its own order
        p = prep(self, segments, *a, **k); w = on(self) and self.confident_keep < 1.0 and self.confident_unbiased_mode == "off"; p.rb.conf_rule = ("off" if not w else "fallback" if p.rb.beh_max_prob is None else "state_only", lack, n)
        return p

    def _kept_rows(self, rb):
        if getattr(rb, "conf_rule", ("off",))[0] == "state_only": self = copy.copy(self); self.confident_unbiased_mode = "state_only"
        return kept(self, rb)

    def update_prepared(self, prepared, *a, **k):
        rb = prepared.rb; m = upd(self, prepared, *a, **k); mode, lack, n = getattr(rb, "conf_rule", ("off", 0, 0))
        self._conf_fallback = getattr(self, "_conf_fallback", 0) + (mode == "fallback")
        try:
            t = np.exp(rb.logp.astype(np.float64)) >= self.confident_tau; s = None if rb.beh_max_prob is None else rb.beh_max_prob >= self.confident_tau
            c = dict(mode=mode, want=on(self), fallback=self._conf_fallback, lacking=lack, segments=n, taken=int(t.sum()), state=None if s is None else int(s.sum()), offset=offsets(rb, t if s is None else s))
        except Exception as x: c = dict(mode=mode, fallback=self._conf_fallback, error=f"{type(x).__name__}: {x}"[:200])  # a measurement never ends the learner
        m["conf_unbiased_mode"] = mode
        if isinstance(m.get("stepper"), dict): m["stepper"] = dict(m["stepper"], conf=c)
        return m
    C.prepare, C._kept_rows, C.update_prepared = prepare, _kept_rows, update_prepared
