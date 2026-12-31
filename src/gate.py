"""Learner side, in the gateway process: which package every row comes from and which are refused, what is wanted against what runs, words to the actors, and package swaps one node after the other.
Wanted state: RUN/ctl.d/target-<number>.json (fastctl.check_target), copied here by mirror.py. A broken or refused one leaves the last good one in force."""
import json, os, sys, threading, time
import fastctl


class Gate:
    def __init__(self, gw):
        import spire.train as T
        self.gw, self.sup, self.lock = gw, None, threading.Lock(); self.marks = T.backlog_limits(T.build(T.TrainConfig, gw.cfg_d)); self.me = fastctl.me("learner")
        self.t, self.sig, self.alarm = None, {}, None; self.act, self.order = None, None; self.rows, self.ref, self.told = {}, {}, {}
        self.cur, self.fails, self.done, self.last, self.said, self.lt = None, [], [], 0., None, None

    def start(self):
        """from Gateway.start: its stop event exists only at the end of its own construction"""
        for f in (self._files, self._boss): threading.Thread(target=self._loop, args=(f,), daemon=True, name=f"fc-{f.__name__}").start()

    def _loop(self, f):
        while not self.gw.stop.wait(1.0):
            try: f()
            except Exception as x: self._say("ALARM", error=f"{f.__name__}: {type(x).__name__}: {x}"[:300])

    def _say(self, what, **k):
        if (what, str(k)) == self.said: return
        self.said = (what, str(k)); print(f"[fc] {what} {json.dumps(k)}", flush=True); self.gw.metrics.emit("event", what="fc: " + what, **k)

    # ---- files (local disk)
    def _new(self, name):
        p = self.gw.run_dir / name
        try: s = p.stat(); s = (s.st_mtime_ns, s.st_ino)
        except OSError: return None
        if self.sig.get(name) == s: return None
        self.sig[name] = s; return p.read_text()

    def _files(self):
        b = self._new("fc_actor.json")
        if b is not None: self.act = json.loads(b)
        b = self._new("target.json")
        if b is None: return
        try:
            d = fastctl.check_target(json.loads(b))
            if self.t and d["seq"] < self.t["seq"]: raise ValueError(f"target: seq {d['seq']} is below {self.t['seq']}")
        except ValueError as x: self.alarm = f"target refused, the last good one stays: {x}"[:300]; self._say("ALARM target refused", error=str(x)[:300]); return
        self.t, self.alarm, self.fails, self.done, self.last = d, None, [], [], 0.; self.order = None; self._say("target", **d)

    # ---- every segment
    def admit(self, node, head):
        p = head.get("pkg") or "none"; n = next((m[2][0] for m in head["arrays"] if m[0] == "actions"), 0); why = fastctl.deny(p, self.t)
        if why is None and (self.act or {}).get("need_comp") and not head.get("rw"): why = "no reward events, but reward weights are in use"
        with self.lock:
            d = self.rows if why is None else self.ref; k = p if why is None else f"{p}: {why}"; d[k] = d.get(k, 0) + n; c = self.told[k] = self.told.get(k, 0) + 1
        if why is not None and (c in (1, 100) or c % 1000 == 0): self._say("ALARM segments refused", pkg=p, why=why, segments=c, host=node.hello.get("host"), job=node.hello.get("job"))
        return why is None

    def words(self):
        """goes to every actor node with the backlog, 4 times a second; older actors read only the backlog"""
        w = {"marks": self.marks}
        if self.act: w["fcset"] = {k: self.act[k] for k in ("seq", "segment_len", "max_pending")}
        if self.order: w["swap"] = self.order
        return w

    # ---- what runs
    @staticmethod
    def of(n): return {**(n.hello.get("fc") or {}), **(n.status.get("fc") or {})}

    def wrong(self, role, r):
        """names that differ from the wanted state"""
        t = self.t or {}; w = t.get(role) or {}; out = [k for k, v in (("pkg", w.get("pkg")), ("table", t.get("table")), ("host", t.get("host") if role != "learner" else None)) if v and r.get(k) != v]
        return out + (["foreign files"] if r.get("foreign") else [])

    def seen(self, node):
        w = self.wrong("actor", self.of(node))
        if w and getattr(node, "fc_said", None) != w: node.fc_said = w; self._say("node differs from the target", job=node.hello.get("job"), host=node.hello.get("host"), names=w)

    def nodes(self):
        with self.gw.lock: return list(self.gw.nodes.values())

    def row(self):
        with self.lock: r, self.rows = self.rows, {}; f, self.ref = self.ref, {}
        t = max(1, sum(r.values()) + sum(f.values())); N = [(n, self.of(n)) for n in self.nodes()]; q = (self.act or {}).get("seq")
        return dict(target=self.t, alarm=self.alarm, learner=dict(self.me, wrong=self.wrong("learner", self.me)), rows=r, share={k: round(v / t, 4) for k, v in r.items()}, refused=f, settings=dict(seq=q, confirmed=sum(x.get("seq") == q and x.get("acks", 0) >= (n.hello.get("actors") or 1) for n, x in N), nodes=len(N)),
                    nodes=[dict(job=n.hello.get("job"), node=n.hello.get("host"), dps=n.status.get("decisions_per_s"), wrong=self.wrong("actor", x), **{k: x.get(k) for k in ("pkg", "host", "table", "build", "seq", "acks", "marks", "seg", "pend", "ok", "swap", "blocked", "disk_stuck")}) for n, x in N], swap=dict(now=self.cur and self.cur["job"], done=self.done, failed=self.fails))

    # ---- swaps
    def _boss(self):
        a = (self.t or {}).get("actor") or {}; now = time.monotonic(); N = {n.hello.get("job"): n for n in self.nodes()}
        if not a.get("swap"): self.order = None
        if self.cur:  # a swap under way counts until it ends, also when the target changed meanwhile: never two nodes at once
            j, want = self.cur["job"], self.cur["pkg"]; n = N.get(j); x = self.of(n) if n else {}; age = now - self.cur["t"]
            if n is not None and x.get("pkg") == want and x.get("ok"): self.done.append(j); self._say("node swapped", job=j, seconds=round(age)); self.cur, self.last = None, now
            elif want in x.get("blocked", ()) or age > 1500: want == a.get("pkg") and self.fails.append(j); self._say("ALARM swap failed", job=j, pkg=want, why=x.get("swap") or ("two failed starts, the old package is back" if want in x.get("blocked", ()) else f"not back after {age:.0f} s")); self.cur, self.last = None, now
            elif a.get("swap") and want == a["pkg"] and n is not None and n.status.get("fc", {}).get("swap") is None and x.get("pkg") != want and age > 5: self.order = dict(job=j, **{k: a[k] for k in ("pkg", "dir", "host")})
        if self.cur: return
        self.order = None
        if not a.get("swap"): return self._learner(N)
        if len(self.fails) >= 2: self._say("ALARM swaps stopped after 2 failures, the other nodes keep their package", failed=self.fails); return
        todo = [j for j, n in sorted(N.items(), key=lambda q: q[1].status.get("decisions_per_s") or 0) if (x := self.of(n)).get("api") and x.get("pkg") != a["pkg"] and a["pkg"] not in x.get("blocked", ()) and j not in self.fails]
        if not todo: return self._learner(N)
        busy = sum((n.status.get("decisions_per_s") or 0) > 0 for n in N.values()); settle = float(a.get("settle_s", 60)) * (3 if len(self.done) == 1 else 1)  # after the first one: a longer look
        j = todo[0]; idle = not (N[j].status.get("decisions_per_s") or 0)  # nodes that make nothing first: they cost nothing
        if self.last and now - self.last < settle or not idle and busy - 1 < int(a.get("min_others", 2)): return
        self.cur = dict(job=j, t=now, pkg=a["pkg"]); self.order = dict(job=j, **{k: a[k] for k in ("pkg", "dir", "host")}); self._say("swap ordered", job=j, pkg=a["pkg"], left=len(todo))

    def _learner(self, N):
        """the learner's own package: checked, then a clean stop; the job script starts the new one on the same cards"""
        l = (self.t or {}).get("learner") or {}; f = os.environ.get("FC_LEARNER_NEXT")
        if not l.get("swap") or l["pkg"] == self.me["pkg"] or self.lt == self.t["seq"] or self.sup is None: return
        self.lt = self.t["seq"]
        try: old = open(f + ".blocked").read().split() if f else []
        except OSError: old = []
        if not f or l["pkg"] in old: self._say("ALARM learner swap refused", why="this start script cannot swap" if not f else "that package failed here before"); return
        r, b = fastctl.safe_run([sys.executable, "-I", os.path.abspath(fastctl.__file__), "private", *(f"{l['dir']}/{x}" for x in ("rlpkg.tar", "start_learner.sh"))], 60.)
        if r != 0: self._say("ALARM learner swap refused", why=f"not a package that only we can write to ({r}): {b[-200:]!r}"); return
        r, b = fastctl.safe_run([sys.executable, os.path.abspath(fastctl.__file__), "id", l["dir"] + "/rlpkg.tar"], 180.)
        try: got = json.loads(b)["pkg"] if r == 0 else f"unreadable ({r}): {b[-200:]!r}"
        except (ValueError, KeyError): got = "unreadable"
        if got != l["pkg"]: self._say("ALARM learner swap refused", why=f"{l['dir']} holds {got}, wanted {l['pkg']}"); return
        with open(f + ".tmp", "w") as h: h.write(f"{l['dir']} {l['pkg']}\n")
        os.replace(f + ".tmp", f); self._say("learner stops for its new package", pkg=l["pkg"], dir=l["dir"]); self.sup.request_stop("package swap")
