"""Weight publication outside the update: publish() copies the acting weights on the GPU (stream order: the next optimizer step cannot reach the
copy) and returns; one thread moves the copy to pinned memory and lets the wrapped publisher write the same files in version order.
A version still waiting when a newer one arrives is skipped (counted). A failed write is raised by the next publish() / flush()."""
import threading, time
import torch


class AsyncPublisher:
    def __init__(self, inner):
        self.inner, self.cv = inner, threading.Condition(); self.wait = self.err = self.plan = None; self.busy = False; self.free = []
        self.stats = dict(published=0, skipped=0, last_s=0.0, version=-1); self.t = None; self.stop = False

    def _plan(self, sd):
        """one flat buffer per output dtype"""
        key = tuple((k, tuple(v.shape), v.dtype, v.device) for k, v in sd.items())
        if self.plan is None or self.plan[0] != key:
            n, at = {}, {}; dt = getattr(self.inner, "dtype", None)
            for k, v in sd.items():
                t = dt if dt is not None and v.is_floating_point() else v.dtype; o = n.get((v.device, t), 0); at[k] = ((v.device, t), o, v.shape); n[v.device, t] = o + v.numel()
            self.plan = (key, n, at); self.free = [self._buf(n) for _ in range(3)]  # being written, waiting, being filled
        return self.plan

    @staticmethod
    def _buf(n):
        cuda = lambda d: d.type == "cuda"  # noqa: E731
        return {q: (torch.empty(c, dtype=q[1], device=q[0]), torch.empty(c, dtype=q[1], pin_memory=cuda(q[0]))) for q, c in n.items()}

    @torch.no_grad()
    def publish(self, state_dict, version):
        with self.cv:
            self._raise(); sd = dict(state_dict); plan = self.plan; new = self._plan(sd)
            if plan is not new and self.wait is not None: self.wait = None; self.stats["skipped"] += 1  # other shapes: old buffers are dropped
            if self.wait is not None: self.free.append(self.wait[0]); self.wait = None; self.stats["skipped"] += 1
            b = self.free.pop(); at = new[2]; dst, src = [], []
            for k, v in sd.items(): q, o, s = at[k]; dst.append(b[q][0][o:o + v.numel()].view(s)); src.append(v.detach())
            torch._foreach_copy_(dst, src); ev = {}
            for q in b:
                if q[0].type == "cuda" and q[0] not in ev: e = torch.cuda.Event(); e.record(torch.cuda.current_stream(q[0])); ev[q[0]] = e
            self.wait = (b, new, ev, version)
            if self.t is None: self.t = threading.Thread(target=self._run, name="publish", daemon=True); self.t.start()
            self.cv.notify_all()

    def _run(self):
        streams = {}
        while True:
            with self.cv:
                while self.wait is None and not self.stop: self.cv.wait()
                if self.wait is None: return
                (b, plan, ev, version), self.wait, self.busy = self.wait, None, True
            t0 = time.perf_counter()
            try:
                for d, e in ev.items():
                    st = streams.setdefault(d, None) or torch.cuda.Stream(d); streams[d] = st; st.wait_event(e)
                    with torch.cuda.stream(st):
                        for q, (g, h) in b.items():
                            if q[0] == d: h.copy_(g, non_blocking=True)
                    st.synchronize()
                for q, (g, h) in b.items():
                    if q[0].type != "cuda": h.copy_(g)
                self.inner.publish({k: b[q][1][o:o + s.numel()].view(s) for k, (q, o, s) in plan[2].items()}, version); er = None  # views of one host buffer: torch.save stores it once; the buffer is reused only after this call
            except BaseException as x: er = x  # noqa: BLE001
            with self.cv:
                self.busy = False; self.err = self.err or er
                if plan is self.plan: self.free.append(b)
                if er is None: self.stats.update(published=self.stats["published"] + 1, last_s=time.perf_counter() - t0, version=version)
                self.cv.notify_all()

    def _raise(self):
        e, self.err = self.err, None
        if e is not None: raise RuntimeError("weight publication failed") from e

    def flush(self, timeout=120.0):
        """returns when the newest version is on disk (before a checkpoint, a hand-over or the exit)"""
        with self.cv:
            if not self.cv.wait_for(lambda: self.wait is None and not self.busy, timeout): raise TimeoutError("weight publication")
            self._raise()

    def close(self):
        self.flush()
        with self.cv: self.stop = True; self.cv.notify_all()


def install(L):
    """Learner.publish gives the live weights (EMA or online) to an AsyncPublisher: no host copy inside the update"""
    pub = L.Learner.publish

    def publish(self):
        if not isinstance(self.publisher, AsyncPublisher): return pub(self)
        self.publisher.publish((self.ema if self.acting_weights == "ema" else self.model).state_dict(), self.version)
    L.Learner.publish = publish
