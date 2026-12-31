"""No idle GPU between two updates: while the learner waits for the stop test of an update's last minibatch, it chooses the next update's first minibatch and
fills + uploads the first micro-batch of every card. The next update chooses its rows as always; a prefilled buffer is used only if block, rows and training
columns are IDENTICAL, else it is filled again: results cannot change. Off: RL_BOUNDARY=0. metrics["boundary"] = {gap_s, prefilled, used, refused};
gap_s: from the host's return of the last synchronisation to the first replay of the next update (host clock; the GPU has nothing to do in it)."""
import copy, os, time, types
import numpy as np


def _first(L, learner, p):
    """[(card, bucket, idx)] of the first micro-batch per card of Prepared p, exactly as update_prepared will choose them"""
    from spire import jointseat
    c = copy.copy(learner); c.updates = learner.updates + 1  # _kept_rows draws from the update index; the learner itself is not touched
    kept, conf = c._kept_rows(p.rb); jg = getattr(p.rb, "jgroups", None); n = len(p.rb)
    if jg is not None and jg.any: kept = kept[kept < jg.n]
    rows = np.arange(n if jg is None else jg.n) if conf is not None and learner.confident_policy_only else kept
    rng = copy.deepcopy(learner.rng); mb = np.array_split(rows[rng.permutation(len(rows))], max(1, round(len(rows) / learner.cfg.minibatch)))[0]
    if jg is not None and jg.any: mb = jg.expand(mb)
    micros = jointseat.group_micros(mb, p.buckets, learner.cfg, jg) if jg is not None else L.bucket_micros(mb, p.buckets, learner.cfg)
    rep = learner.replica; sides = [0] * len(micros) if rep is None else rep.assign(micros, record=False); out = {}
    for (b, i), s in zip(micros, sides): out.setdefault(s, (b, i))
    return [(s, b, i) for s, (b, i) in out.items()]


def install(L, T=None):
    import torch, spire.trainstep as TS
    C, M = L.Learner, TS.MicroStepper
    if getattr(C, "_boundary", False) or os.environ.get("RL_BOUNDARY", "1") == "0": return
    mbf, stop, run, upd, prep = C._minibatch_fast, M.should_stop, M.run, C.update_prepared, M.prepack

    def prefill(self):
        B = self._bd; peek = getattr(self, "peek_next", None); p = peek() if peek is not None else None
        if p is None or p.blk is None or p.cols is None or p.consume_version != self.version + 1 or self.cfg.epochs != 1: return
        import rowstep
        if not rowstep.has(p.blk): return  # its rows are not there yet (bench, first cycle)
        for s, b, i in _first(L, self, p):
            st = self.stepper if s == 0 else self.replica.workers[s - 1].stepper; pf, pi = p.cols[0], p.cols[1]
            with torch.cuda.device(st.device): prep(st, p.blk, i, pf, pi, b)
            at = [(r, k, slot) for r in st._res.values() for k, slot in enumerate(r.stages) if slot.prepared_for is i]
            if at: st._pre = (at[0][2], p.blk, i, pf[i], pi[i]); B["prefilled"] += 1

    def minibatch_fast(self, blk, mb, buckets, pf, pi, masks, acc, epoch, crit=None, ahead=None):
        st = self.stepper
        if st is not None: st._bd_last = self if ahead is None else None
        return mbf(self, blk, mb, buckets, pf, pi, masks, acc, epoch, crit, ahead)

    def should_stop(self):
        l = getattr(self, "_bd_last", None)  # also asked at the start of a minibatch, for the one before: then the answer is there already
        if l is not None and "_bd" in l.__dict__ and not self.kl_ready.query():
            self._bd_last = None
            t = time.perf_counter(); prefill(l); l._bd["prefill_s"] += time.perf_counter() - t
        return stop(self)

    def run2(self, blk, idx, pf_rows, pi_rows, bucket, crit_rows=None):
        q, self._pre = getattr(self, "_pre", None), None
        if q is not None:
            slot, b, i, pf, pi = q; same = b is blk and np.array_equal(i, idx) and np.array_equal(pf, pf_rows, equal_nan=True) and np.array_equal(pi, pi_rows) and slot.prepared_for is i
            slot.prepared_for = idx if same else None; self._bd_n = (getattr(self, "_bd_n", (0, 0))[0] + same, getattr(self, "_bd_n", (0, 0))[1] + (not same))
        r = run(self, blk, idx, pf_rows, pi_rows, bucket, crit_rows)
        if getattr(self, "_bd_t", None) is not None: self._bd_gap, self._bd_t = time.perf_counter() - self._bd_t, None
        return r

    def update_prepared(self, prepared, *a, **k):
        st = self.stepper
        if st is None: return upd(self, prepared, *a, **k)
        sts = [st] + ([w.stepper for w in self.replica.workers] if self.replica is not None else []); self._bd = dict(prefilled=0, prefill_s=0.0)
        for s in sts: s._bd_n, s._bd_gap, s._bd_t = (0, 0), None, getattr(self, "_bd_end", None)
        m = upd(self, prepared, *a, **k)
        m["boundary"] = dict(gap_s=[None if s._bd_gap is None else round(s._bd_gap, 4) for s in sts], used=sum(s._bd_n[0] for s in sts), refused=sum(s._bd_n[1] for s in sts), prefilled=self._bd["prefilled"], prefill_s=round(self._bd["prefill_s"], 4))
        if isinstance(m.get("stepper"), dict): m["stepper"] = dict(m["stepper"], boundary=m["boundary"])
        return m
    res = C.publish  # the first thing after the last synchronisation

    def publish(self): self._bd_end = time.perf_counter(); return res(self)
    C._minibatch_fast, M.should_stop, M.run, C.update_prepared, C.publish, C._boundary = minibatch_fast, should_stop, run2, update_prepared, publish, True
    if T is not None:
        init = T.Preparer.__init__

        def init2(self, *a, **k):
            init(self, *a, **k)
            def peek(): h = self.slot; return None if h is None else h.prepared  # noqa: E704
            self.learner.peek_next = peek
        T.Preparer.__init__ = init2
