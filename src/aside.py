"""Learner helpers; none of them changes what is trained on.
Aside     rows of decisions that came without them are computed in a side thread from the moment the segment arrives, not inside the preparation of a batch (slow even for a few samples)
shapes    the sizes of the flat step's batch shapes are kept in RUN/shapes.jsonl; the next start begins with them, so a shape is captured once and not again at every growth
by_slot   age of the data per actor slot (env_id // 36); joins_sorted: how many cut segments would find their continuation if the batch were sorted by game"""
import json, os, queue, threading, time
import numpy as np
GATHER = float(os.environ.get("RL_ASIDE_GATHER", "2"))  # s: segments of this time are computed together (the cost is per call, hardly per sample)
KEEP_FREE = float(os.environ.get("RL_CAPTURE_FREE_GB", "10")) * 1e9
MAX_LEN = 8192  # longest decision the net's length table holds


class Aside:
    def __init__(self, make, C):
        """make(list of samples) -> RowBatch"""
        self.make, self.C, self.q, self.rush = make, C, queue.Queue(), threading.Event(); threading.Thread(target=self.loop, daemon=True, name="rows-aside").start()

    def put(self, seg, idx):
        j = dict(idx=np.asarray(idx, np.int64), done=threading.Event(), rows=None); seg.__dict__["aside"] = j; self.q.put((j, [seg.samples[int(i)] for i in idx]))

    def loop(self):
        while True:
            b = [self.q.get()]; self.rush.wait(GATHER); self.rush.clear()
            while True:
                try: b.append(self.q.get_nowait())
                except queue.Empty: break
            try:
                rb = self.make([x for _, s in b for x in s]); k = 0
                for j, s in b: j["rows"] = rb.take(np.arange(k, k + len(s))); k += len(s)
                self.C["aside"] = self.C.get("aside", 0) + k; self.C["aside_calls"] = self.C.get("aside_calls", 0) + 1
            except Exception as x:  # the preparation makes them itself, as before
                self.C["aside_failed"] = self.C.get("aside_failed", 0) + len(b); print(f"[v2] ALARM rows in the side thread: {type(x).__name__}: {x}", flush=True)
            finally:
                for j, _ in b: j["done"].set()

    def collect(self, segments, miss, version):
        """rows for the missing decisions of this batch (positions in the batch, rising) -> (positions covered, their RowBatches in the same order); waits for a computation that is under way"""
        o = np.cumsum([0] + [len(s) for s in segments]); at, parts = [], []; t = time.perf_counter(); k = np.unique(np.searchsorted(o, miss, side="right") - 1)
        js = [(int(i), segments[i].__dict__.get("aside")) for i in k]
        if any(j is not None and not j["done"].is_set() for _, j in js): self.rush.set()
        for i, j in js:
            if j is None: continue
            j["done"].wait(); m = miss[(miss >= o[i]) & (miss < o[i + 1])] - o[i]
            if j["rows"] is not None and j["rows"].version == version and np.array_equal(m, j["idx"]): at.append(m + o[i]); parts.append(j["rows"])
        self.C["aside_wait_s"] = self.C.get("aside_wait_s", 0.0) + time.perf_counter() - t
        return (np.concatenate(at) if at else np.zeros(0, np.int64)), parts


# ---- the ring
def _open(s): j = s.__dict__.get("aside"); return j is not None and not j["done"].is_set()


def install_ring(C):
    """a segment whose rows are still being made stays in the ring, at its place, and so do the later segments of its game: the batch is filled from the others and never waits for rows; the order of arrival is kept"""
    from spire.rollout import SegmentRing as R
    if getattr(R, "_aside", False): return
    take0 = R.take

    def take(self, min_samples, *, current_version=None, max_staleness=None, timeout=None):
        end = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._cv:
                envs, held, free = set(), [], []
                for s in self._q:
                    if s.meta.env_id in envs or _open(s): envs.add(s.meta.env_id); held.append(s)
                    else: free.append(s)
                k = sum(map(len, held))
                if held: all_ = self._q; self._q = type(all_)(free); self._n -= k
                try: out = take0(self, min_samples, current_version=current_version, max_staleness=max_staleness, timeout=0)
                finally:
                    if held: h = {id(s) for s in (*held, *self._q)}; self._q = type(all_)(s for s in all_ if id(s) in h); self._n += k  # in the order of arrival
                if out is not None:
                    if held: C["deferred"] = C.get("deferred", 0) + len(held); C["deferred_samples"] = C.get("deferred_samples", 0) + k
                    return out
                left = None if end is None else end - time.monotonic()
                if left is not None and left <= 0: return None
                self._cv.wait(min(x for x in (left, 0.1 if held else None, 3600.0) if x is not None))
    R.take, R._aside = take, True


# ---- shapes
_lk = threading.Lock(); _sh = dict(path=None, tab={}, loaded=0)


def _file():
    import hotctl
    return None if hotctl.RUN is None else os.path.join(hotctl.RUN, "shapes.jsonl")


def shapes_load(sig, cls):
    """{key: shape} of an earlier life with the same settings: the largest of every size that any card needed"""
    with _lk:
        p = _file()
        if p is None: return {}
        if _sh["path"] == (p, sig): return dict(_sh["tab"])
        tab = {}
        if os.path.exists(p):
            for l in open(p, errors="replace"):
                try: e = json.loads(l); ok = e["sig"] == sig and len(e["shape"]) == len(cls.__dataclass_fields__); k, v = tuple(e["key"]), [int(x) for x in e["shape"]]
                except (ValueError, KeyError, TypeError): continue  # a cut line
                if ok: tab[k] = [max(a, b) for a, b in zip(v, tab.get(k, v))]
        tab = {k: cls(*v) for k, v in tab.items()}; _sh.update(path=(p, sig), tab=tab, loaded=len(tab)); print(f"[shapes] {len(tab)} batch shapes known from {p}", flush=True); return dict(tab)


def shapes_note(sig, key, shape):
    from dataclasses import astuple
    try:
        with _lk:
            p = _file()
            if p is not None:
                with open(p, "a") as h: h.write(json.dumps(dict(sig=sig, key=[int(x) for x in key], shape=[int(x) for x in astuple(shape)])) + "\n")
    except OSError as x: print(f"[shapes] not written: {x!r}", flush=True)


# ---- the batch
from gamesort import key as game  # noqa: E402


def checked(segments, C):
    """a decision longer than the table would end the learner: its segment is dropped and counted"""
    out = [s for s in segments if not len(s) or int(np.asarray(s.samples.counts)[:, 0].max()) <= MAX_LEN]
    if len(out) < len(segments): C["too_long_segments"] = C.get("too_long_segments", 0) + len(segments) - len(out); print(f"[v2] ALARM {len(segments) - len(out)} segments with a decision above {MAX_LEN} tokens dropped, {C['too_long_segments']} so far", flush=True)
    return out


def slots(segments, version):
    """{actor slot: [segments, samples, mean age, largest age]}, ages in updates"""
    d = {}
    for s in segments:
        a = version - np.asarray(s.policy_version); r = d.setdefault(int(s.meta.env_id) // 36, [0, 0, 0.0, 0]); r[0] += 1; r[1] += len(s); r[2] += float(a.sum()); r[3] = max(r[3], int(a.max()))
    return {str(k): [n, m, round(t / max(1, m), 2), x] for k, (n, m, t, x) in sorted(d.items())}


def joins_sorted(segments):
    from spire.rollout import stitch_joins
    return int(stitch_joins(sorted(segments, key=game)).sum())
