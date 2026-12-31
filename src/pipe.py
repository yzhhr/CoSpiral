"""Filler thread per card. Micro-batches of the running minibatch, of the next one, and at an update's end of the next update's first minibatch
are filled (host) and uploaded to a staging buffer on the card while the card still computes; right before its replay a batch is copied inside the card.
Nothing about training changes: a prepared batch is used only if block, rows and training columns are identical, else it is filled again.
mode (multicard.py passes RL_PIPE): 0 off, 1 next minibatch, 2 also across updates. RL_PIPE_DEPTH: batches kept ready per card.
install(L, T, mode) after rowflat's hooks and instead of boundary.py, which does a part of the same."""
import copy, os, queue, sys, threading, time
from collections import deque
from concurrent.futures import Future
import numpy as np, torch
import spire.trainstep as TS
DEPTH = int(os.environ.get("RL_PIPE_DEPTH", "8"))
SUM = dict(every=int(os.environ.get("RL_SUM_EVERY", "10")), on=False, checked=0, bad=0, updates=0)  # batch checksums: host at the fill, card right after the replay that read the batch
STAT = dict(used=0, refused=0, wait_s=0.0, next_update=0); SL = threading.Lock()


class Slot:
    def __init__(s): s.pin = s.dev = None; s.up = s.free = None; s.views = {}


class Pipe:
    """one per MicroStepper"""
    def __init__(s, st):
        s.st, s.lock, s.q, s.free = st, threading.RLock(), deque(), queue.Queue(); s.stream = torch.cuda.Stream(device=st.device)
        s.dead = []  # dropped shapes (graphs, input buffer): their last replay may still be running
        s.todo = queue.SimpleQueue(); [s.free.put(Slot()) for _ in range(DEPTH)]
        threading.Thread(target=s.loop, daemon=True, name=f"filler-{st.device.index}").start()  # daemon: a learner that ends does not wait for batches nobody will use

    def loop(s):
        while True:
            f, a = s.todo.get()
            try: f.set_result(s.job(*a))
            except BaseException as x: f.set_exception(x)  # raised in the card's thread at the batch's run

    def stage(s, slot, shape, size):
        """host views of this shape in the slot's pinned buffer (same offsets as MicroStepper._resources)"""
        st = s.st
        if slot.pin is None or slot.pin.numel() < size:
            n = int(size * 1.1) // 512 * 512 + 512
            if slot.up is not None: slot.up.synchronize()
            if slot.free is not None: slot.free.synchronize()
            slot.pin, slot.dev, slot.views = torch.empty(n, dtype=torch.uint8, pin_memory=True), torch.empty(n, dtype=torch.uint8, device=st.device), {}
            s.stream.wait_stream(torch.cuda.default_stream(st.device))  # the allocator may hand out memory that queued compute still reads; this stream writes it
        v = slot.views.get(shape)
        if v is None: v = slot.views[shape] = host_stage(st, shape, slot.pin)
        return v

    def job(s, blk, idx, pf, pi, bucket):
        st = s.st; slot = s.free.get()
        try:
            with torch.cuda.device(st.device):
                with s.lock:  # a capture on this card must not see allocations of another thread (they would come from the graph's pool)
                    shape = st.shape_for(st.tok.shape_block(blk, idx), TS.batch_cap(st.cfg, bucket)); r = st._resources(shape); size = r.dev.numel(); v = s.stage(slot, shape, size)
                if slot.up is not None: slot.up.synchronize()
                pr, ir = pf[idx], pi[idx]; st._fill(v, blk, idx, shape, pr, ir, None)
                with s.lock:
                    if slot.free is not None: s.stream.wait_event(slot.free)
                    with torch.cuda.stream(s.stream): slot.dev[:size].copy_(slot.pin[:size], non_blocking=True)
                    if slot.up is None: slot.up = torch.cuda.Event(blocking=True)
                    slot.up.record(s.stream)
            return slot, r, pr, ir, None if v.sum is None else (v.sum, r)
        except BaseException: s.free.put(slot); raise

    def put(s, *a): f = Future(); s.q.append((a[0], a[1], f)); s.todo.put((f, a))

    def drop(s): s.free.put(s.q.popleft()[2].result()[0])

    def find(s, blk, idx):
        """the entry prepared for these rows; entries before it belong to minibatches that did not run (early stop) and are dropped"""
        for k, (b, i, _) in enumerate(s.q):
            if b is blk and np.array_equal(i, idx):
                for _ in range(k): s.drop()
                return s.q.popleft()
        return None

    def flush(s):
        while s.q: s.drop()


def host_stage(st, shape, buf):
    layout, nb = TS.packed_layout(shape, st.tok.width, st.draw_k, random_ban_input=st.random_ban_input); B, NF, A = shape.batch, st.nf, TS._ALIGN
    f = -(-nb // A) * A; i = f + -(-(B * NF * 4) // A) * A; h = TS.packed_views(buf, layout)
    o = TS._Stage(buf, {k: v.numpy() for k, v in h.items()}, buf[f:f + B * NF * 4].view(torch.float32).view(B, NF).numpy(), buf[i:i + B * 16].view(torch.int64).view(B, 2).numpy()); o.size = i + B * 16; return o


def stats():
    with SL: o = {k: round(v, 4) for k, v in STAT.items()}; STAT.update(dict.fromkeys(STAT, 0))
    return o


def install(L, T=None, MODE=2):
    """T: spire.train, whose Preparer tells the learner which batch comes next"""
    if not MODE: return
    assert os.environ.get("RL_BOUNDARY") == "0" or not getattr(L.Learner, "_boundary", False), "boundary.py and the filler threads do the same job"
    sys.setswitchinterval(5e-4)
    from spire import jointseat, lpprof
    M, C = TS.MicroStepper, L.Learner; init, run, cap, shp, stop, mbf = M.__init__, M.run, M._capture, M.shape_for, M.should_stop, C._minibatch_fast; res = M._resources; fill = M._fill

    def fill2(self, st, blk, idx, shape, *a, **k):
        fill(self, st, blk, idx, shape, *a, **k); size = getattr(st, "size", st.buf.numel())
        st.sum = int(np.add.reduce(st.buf[:size // 8 * 8].view(torch.int64).numpy())) if SUM["on"] else None
        if not threading.current_thread().name.startswith("filler-"): self._mainsum = None if st.sum is None else (st.sum, self._res.get(shape))

    def verify(self, q):
        """after the replay, on the compute stream: is the batch on the card still the one that was filled? (the replay never writes it)"""
        if q is None or q[1] is None: return
        want, r = q; cur = torch.cuda.current_stream(self.device)
        if getattr(self, "_sumbad", None) is None: self._sumbad, self._sumn = torch.zeros((), dtype=torch.int64, device=self.device), 0
        self._sumbad += (r.dev[:r.dev.numel() // 8 * 8].view(torch.int64).sum() != want).long(); self._sumn += 1
        if r.consumed is not None: r.consumed.record(cur)  # the next upload into this buffer waits for the sum too

    def init2(self, *a, **k): init(self, *a, **k); self._pipe = Pipe(self)

    def shape_for(self, nat, cap_=0):
        P = self._pipe
        with P.lock:
            old = dict(self._res); sh = shp(self, nat, cap_); P.dead += [r for k, r in old.items() if self._res.get(k) is not r]; return sh

    def resources(self, shape):
        with self._pipe.lock:
            new = shape not in self._res; r = res(self, shape)
            if new and self.copy_stream is not None: self.copy_stream.wait_stream(torch.cuda.default_stream(self.device))  # as in Pipe.stage: a fresh buffer may be memory in use
            return r

    def capture(self, r):
        P = self._pipe
        with P.lock:
            if P.dead: torch.cuda.synchronize(self.device); P.dead.clear()
            return cap(self, r)

    def run2(self, blk, idx, pf_rows, pi_rows, bucket, crit_rows=None):
        P = self._pipe; q = self._mainsum = None
        e = P.find(blk, idx)
        if e is None:
            with SL: STAT["missed"] = STAT.get("missed", 0) + 1
        else:
            b, i, fut = e; t = time.perf_counter(); slot, r, pr, ir, q = fut.result(); lpprof.add("run.pipe_wait", t); dt = time.perf_counter() - t
            sh = self.shape_for(self.tok.shape_block(blk, idx), TS.batch_cap(self.cfg, bucket))
            why = ("block" if b is not blk else "rows" if not np.array_equal(i, idx) else "columns" if not (np.array_equal(pr, pf_rows, equal_nan=True) and np.array_equal(ir, pi_rows))
                   else "stream" if self.copy_stream is None or self.shared_input else "shape" if sh != r.shape else "dropped" if self._res.get(sh) is not r else None); ok = why is None
            if not ok:
                k = f"refused {why}"
                with SL: STAT[k] = STAT.get(k, 0) + 1
                if STAT[k] <= 2: print("[pipe]", k, len(i), len(idx), "same rows sorted", len(i) == len(idx) and np.array_equal(np.sort(i), np.sort(idx)), "cols", None if pr.shape != pf_rows.shape else np.flatnonzero((np.nan_to_num(pr) != np.nan_to_num(pf_rows)).any(0)).tolist(), r.shape, sh, flush=True)
            if ok:
                cur = torch.cuda.current_stream(self.device); size = r.dev.numel(); cur.wait_event(slot.up); r.dev.copy_(slot.dev[:size], non_blocking=True)
                if slot.free is None: slot.free = torch.cuda.Event()
                slot.free.record(cur); at = r.stages[r.k]
                if r.consumed is None: r.consumed = torch.cuda.Event(); r.consumed.record(cur)
                if at.event is None: at.event = torch.cuda.Event()
                at.event.record(cur); at.prepared_for = idx
            P.free.put(slot)
            with SL: STAT["used" if ok else "refused"] += 1; STAT["wait_s"] += dt
            # a refused batch costs one new fill; the queue stays in step (one entry per run), so nothing else is dropped
            if not ok: q = None
        run(self, blk, idx, pf_rows, pi_rows, bucket, crit_rows); verify(self, q or self._mainsum); self._mainsum = None

    def pipes(self): return [self.stepper._pipe] + ([w.stepper._pipe for w in self.replica.workers] if self.replica is not None else [])

    def cut(self, mb, buckets, jg): return jointseat.group_micros(mb, buckets, self.cfg, jg) if jg is not None else L.bucket_micros(mb, buckets, self.cfg)

    def submit(self, blk, mb, buckets, pf, pi, jg):
        mi = cut(self, mb, buckets, jg); si = [0] * len(mi) if self.replica is None else self.replica.assign(mi, record=False); P = pipes(self)
        for (b, i), s in zip(mi, si): P[s].put(blk, i, pf, pi, b)
        self._psub = (blk, mb)

    def next_update(self):
        """the next update's first minibatch, chosen as update_prepared will choose it (as boundary._first)"""
        peek = getattr(self, "peek_next", None); p = peek() if peek is not None else None
        if p is None or p.blk is None or p.cols is None or p.consume_version != self.version + 1 or self.cfg.epochs != 1: return False
        import rowstep
        rb = rowstep.S["rows"].get(id(p.blk)) if not hasattr(rowstep, "has") else rowstep.get(p.blk) if rowstep.has(p.blk) else None
        if rb is None or len(rb) != len(p.blk) or not np.array_equal(rb.n[:, 4], np.asarray(p.blk.counts)[:len(rb), 0]): return False  # not attached yet; ids of freed blocks are used again
        c = copy.copy(self); c.updates = self.updates + 1; kept, conf = c._kept_rows(p.rb); jg = getattr(p.rb, "jgroups", None); n = len(p.rb)
        if jg is not None and jg.any: kept = kept[kept < jg.n]
        rows = np.arange(n if jg is None else jg.n) if conf is not None and self.confident_policy_only else kept
        mb = np.array_split(rows[copy.deepcopy(self.rng).permutation(len(rows))], max(1, round(len(rows) / self.cfg.minibatch)))[0]
        if jg is not None and jg.any: mb = jg.expand(mb)
        submit(self, p.blk, mb, p.buckets, p.cols[0], p.cols[1], jg)
        with SL: STAT["next_update"] += 1
        return True

    def minibatch_fast(self, blk, mb, buckets, pf, pi, masks, acc, epoch, crit=None, ahead=None):
        if self.stepper is None or crit is not None: return mbf(self, blk, mb, buckets, pf, pi, masks, acc, epoch, crit, ahead)
        jg = getattr(self, "_jg", None); sub = getattr(self, "_psub", None); self.stepper._plearner = None
        if not (sub is not None and sub[0] is blk and np.array_equal(sub[1], mb)):
            for p in pipes(self): p.flush()
            submit(self, blk, mb, buckets, pf, pi, jg)
        self._psub = None
        if ahead is not None: submit(self, blk, ahead, buckets, pf, pi, jg)
        elif MODE > 1 and not next_update(self): self.stepper._plearner = self  # not prepared yet: asked again at the stop test
        return mbf(self, blk, mb, buckets, pf, pi, masks, acc, epoch, crit, ahead)

    def should_stop(self):
        l = getattr(self, "_plearner", None)
        if l is not None and not self.kl_ready.query(): self._plearner = None; next_update(l)
        return stop(self)
    M._resources, M._fill = resources, fill2; up = C.update_prepared

    def update_prepared(self, *a, **k):
        SUM["on"] = SUM["every"] > 0 and self.updates % SUM["every"] == 0; m = up(self, *a, **k)
        if SUM["on"]:
            ss = [p.st for p in pipes(self)]; n = sum(getattr(s, "_sumn", 0) for s in ss); bad = sum(int(s._sumbad) for s in ss if getattr(s, "_sumbad", None) is not None)
            for s in ss: s._sumbad = None
            SUM.update(on=False, checked=SUM["checked"] + n, bad=SUM["bad"] + bad, updates=SUM["updates"] + 1)
            if bad:
                why = f"{bad} of {n} input batches in card memory were not the batches filled on the host"; print("[batch sum] ALARM", why, "update", self.updates, flush=True); g = self.__dict__.get("guard2")
                if g is not None and g.s["stop_corrupt"] and os.environ.get("RL_SUM_STOP", "1") == "1": g.stop(why)
        return m
    C.update_prepared = update_prepared
    M.__init__, M.run, M._capture, M.shape_for, M.should_stop, C._minibatch_fast = init2, run2, capture, shape_for, should_stop, minibatch_fast
    if T is not None:
        pi0 = T.Preparer.__init__

        def pinit(self, *a, **k):
            pi0(self, *a, **k)
            def peek(): h = self.slot; return None if h is None else h.prepared  # noqa: E704
            self.learner.peek_next = peek
        T.Preparer.__init__ = pinit
    from aside import KEEP_FREE
    M._capture_needs_cache = lambda self: torch.cuda.mem_get_info(self.device)[0] < KEEP_FREE  # emptying the cache at every capture stalls the card; the allocator does it itself before it gives up
    M.prepack = lambda self, *a, **k: None  # the filler threads have it already

