"""Small pieces of learner code that can be changed while it trains. Three places, nothing else:
  row_filter(ctx) -> bool per row    rows that may be trained on (ctx.rows: kinds, n_seats, values, returns, logp, policy_version, rewards)
  reward(ctx)     -> float32 per row  the rewards of the batch (ctx.rows as above without returns; ctx.comp: floor, elite, boss, end per row, or None)
  metrics(ctx)    -> small dict       written to stepper.plug.metrics
A plug is RUN/plug.d/KIND-<first 12 of its sha256>.py with API = 1, a function named KIND and a function test() that asserts. It is switched on by the live setting  plug = {"KIND": "<sha256>"}  and off by {"KIND": null}.
Before it runs: the file and all folders above it belong to us alone (fastctl.private, checked in the shared directory by mirror.py), the hash is the one in the settings, and test() plus a trial batch pass in a process of their own.
While it runs: an error, a wrong shape or more than SLOW_MS on average takes it out, with an alarm, and the learner goes on without it."""
import ast, hashlib, os, subprocess, sys, threading, time, types
import numpy as np
KINDS, SLOW_MS, LIMIT_S, MIN_KEEP = ("row_filter", "reward", "metrics"), 100., 60., .5


def path(d, kind, sha): return os.path.join(d, "plug.d", f"{kind}-{sha[:12]}.py")


def build(src, kind, sha):
    """the function, only if the bytes are the ones named by the settings"""
    if hashlib.sha256(src).hexdigest() != sha: raise ValueError(f"plug {kind}: the file is not the one named in the settings (hash differs)")
    ast.parse(src); g = {"__name__": f"plug_{kind}_{sha[:12]}"}; exec(compile(src, f"plug:{kind}:{sha[:12]}", "exec"), g)
    if g.get("API") != 1 or not callable(g.get(kind)) or not callable(g.get("test")): raise ValueError(f"plug {kind}: needs API = 1, {kind}(ctx) and test()")
    return g


def trial(n=512, seed=0):
    r = np.random.default_rng(seed); f = lambda *a: r.normal(*a, n).astype(np.float32)  # noqa: E731
    rows = types.SimpleNamespace(kinds=r.integers(0, 14, n).astype(np.int8), n_seats=r.integers(1, 5, n).astype(np.int8), values=f(1., .3), returns=f(1., .4), logp=-np.abs(f(0., 1.)), policy_version=r.integers(90, 100, n).astype(np.int32), rewards=f(0., .01))
    for x in vars(rows).values(): x.flags.writeable = False
    return types.SimpleNamespace(update=100, rows=rows, comp=np.zeros((n, 4), np.int8))


def checked(kind, out, n):
    if kind == "metrics":
        import json
        if not isinstance(out, dict) or len(json.dumps(out)) > 4000: raise ValueError("metrics: expected a small dict")
        return out
    out = np.asarray(out)
    if out.shape != (n,): raise ValueError(f"{kind}: shape {out.shape}, expected ({n},)")
    if kind == "row_filter":
        if out.dtype != bool: raise ValueError("row_filter: expected bool")
        if out.mean() < MIN_KEEP: raise ValueError(f"row_filter: keeps only {out.mean():.0%} of the rows")
        return out
    if not np.isfinite(out).all() or np.abs(out).max(initial=0) > 3: raise ValueError("reward: not finite or above 3")
    return out.astype(np.float32)


def selftest(kind, file):
    src = open(file, "rb").read(); g = build(src, kind, hashlib.sha256(src).hexdigest()); g["test"]()
    for s in range(3):
        c = trial(seed=s); a, b = checked(kind, g[kind](c), 512), checked(kind, g[kind](c), 512)
        assert kind == "metrics" or np.array_equal(a, b), "the same input gave two answers"
    print("PLUG OK")


class Plugs:
    """lives in the learner process"""

    def __init__(self, d, event): self.dir, self.event, self.on, self.good, self.busy, self.bad, self.stat, self.lock = d, event, {}, {}, set(), {}, {}, threading.Lock()

    def _verify(self, kind, sha):
        try:
            p = path(self.dir, kind, sha); src = None
            for _ in range(40):  # the copy from the shared directory may come a moment after the settings
                if os.path.exists(p): src = open(p, "rb").read(); break
                time.sleep(.25)
            if src is None: raise FileNotFoundError(f"plug.d/{os.path.basename(p)} did not arrive (missing, or refused by the mirror: see its log)")
            if hashlib.sha256(src).hexdigest() != sha: raise ValueError(f"plug {kind}: the file is not the one named in the settings (hash differs)")
            q = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fastctl.py"), "plugtest", kind, p], capture_output=True, text=True, timeout=LIMIT_S, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
            if q.returncode or "PLUG OK" not in q.stdout: raise ValueError(f"plug {kind}: its test failed: {(q.stderr or q.stdout).strip()[-300:]}")
            g = build(src, kind, sha)
            with self.lock: self.good[kind, sha] = g[kind]
        except Exception as x:
            with self.lock: self.bad[kind, sha] = f"{type(x).__name__}: {x}"[:400]
        finally:
            with self.lock: self.busy.discard((kind, sha))

    def ready(self, want, wait=False):
        """True: all verified. False: the test is running in the background. ValueError: refused"""
        new = [(k, s) for k, s in want.items() if (k, s) not in self.good]
        for q in new:
            if q in self.bad: raise ValueError(self.bad.pop(q))  # a new settings file may try again
            if q not in self.busy:
                self.busy.add(q); t = threading.Thread(target=self._verify, args=q, daemon=True); t.start()
                if wait: t.join()
        if wait and new: return self.ready(want)
        return not new

    def set(self, want):
        with self.lock:
            self.on = {k: (s, self.good[k, s]) for k, s in want.items()}
            for k in KINDS:
                if self.stat.get(k, {}).get("sha") != want.get(k, "")[:12]: self.stat[k] = dict(sha=want[k][:12], n=0, ms=0.) if k in want else {}

    def call(self, kind, ctx, n):
        q = self.on.get(kind)
        if q is None: return None
        t = time.perf_counter(); s = self.stat[kind]
        try:
            for x in vars(ctx.rows).values(): x.flags.writeable = False
            out = checked(kind, q[1](ctx), n)
        except Exception as x: return self.out(kind, f"{type(x).__name__}: {x}"[:300])
        s["n"] += 1; s["ms"] += (time.perf_counter() - t) * 1e3
        if s["n"] >= 10 and s["ms"] / s["n"] > SLOW_MS: self.out(kind, f"{s['ms'] / s['n']:.0f} ms per call")
        return out

    def out(self, kind, why):
        with self.lock: q = self.on.pop(kind, (None,)); self.stat[kind] = dict(sha=(q[0] or "")[:12], off=why)
        self.event("ALARM plug taken out", kind=kind, sha=q[0], error=why)

    def state(self): return {k: (dict(v, ms=round(v["ms"] / max(1, v["n"]), 2)) if "ms" in v else v) for k, v in self.stat.items() if v}


def rows_of(segments, rb=None):
    c = lambda k: np.concatenate([np.asarray(getattr(s, k)) for s in segments])  # noqa: E731
    r = types.SimpleNamespace(kinds=c("kinds"), n_seats=np.concatenate([np.full(len(s), len(s.meta.characters), np.int8) for s in segments]), values=c("values"), logp=c("logp"), policy_version=c("policy_version"), rewards=c("rewards"))
    if rb is not None: r.returns = np.array(rb.returns)
    return r
