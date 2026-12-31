"""Actor side of the fast channel. In the agent (Side): what this node runs, stop marks and live settings from the learner with confirmation, reads from the shared directory that cannot hang a thread, and the swap to another package inside the same job.
In every actor process (install_store): segment length and holding limit from shared memory, and the hand-over of finished segments at a swap.
A swap: the new package is unpacked and its hash checked while the old one plays on; then the actors stop, their finished segments go to the learner, and the agent ends with code 86. start_actor.sh starts the new package;
two failed starts bring the old one back, and that package is not tried again in this job."""
import dataclasses, json, os, sys, threading, time
import fastctl
SEG, PEND, SEQ, HAND, GEN, ACK = 0, 1, 2, 3, 4, 8  # places in the shared array; GEN counts the changes: the learner's guard restores old values under the SAME seq
PREP_LIMIT = float(os.environ.get("FC_PREP_LIMIT", "300"))  # s for unpacking a new package beside the playing actors
HOLD1 = int(os.environ.get("FC_HOLD_SOLO", "0"))  # single-player games keep at least this many steps in the actor whatever the live limit is; 0: one limit for all.
# Live switch without another package: an ODD act_max_pending (513) limits games of 2-4 players only, single-player games keep the limit the run started with (1280)
START_LIMIT = float(os.environ.get("FC_START_LIMIT", "900"))  # s, connected and not held back, without one decision: this package does not work


def say(*a): print(time.strftime("%H:%M:%S"), "[fc]", *a, flush=True)


def install_store(RO, shm, i):
    if shm is None: return
    R = RO.RolloutStore; add, abort, init = R.add_step, R.abort_episode, R.__init__

    def solo(c, own=0): return dataclasses.replace(c, max_pending_steps=max(HOLD1, own if c.max_pending_steps % 2 else 0, c.max_pending_steps))

    def init2(self, *a, **k): init(self, *a, **k); self._fc0, self._fcs, self._fcn, self._fc1 = self.cfg, 0, self.cfg, solo(self.cfg)

    def add2(self, env_id, *a, **k):
        q = shm[GEN]
        if q != self._fcs:
            c, z, n = shm[SEG], shm[PEND], shm[SEQ]
            if shm[GEN] == q:  # not torn: GEN is written last, and cleared first
                if q: self._fcn = dataclasses.replace(self._fc0, segment_len=c or self._fc0.segment_len, max_pending_steps=z or self._fc0.max_pending_steps); self._fc1 = solo(self._fcn, self._fc0.max_pending_steps)
                self._fcs = q; shm[ACK + i] = n if q else 0
        t = self._tracks.get(env_id); self.cfg = self._fc1 if t is not None and sum(c != 0 for c in t.meta.characters) == 1 else self._fcn  # add_step reads its limits from self.cfg
        return add(self, env_id, *a, **k)

    def abort2(self, env_id, reason="aborted"):
        if reason == "shutdown" and shm[HAND]:  # a swap: segments that are full have their rewards already; only the open one is lost
            t = self._tracks.get(env_id)
            if t is not None and not t.scout and t.pending: self._force_release(t)
        return abort(self, env_id, reason)
    R.__init__, R.add_step, R.abort_episode = init2, add2, abort2


class Side:
    def __init__(self, agent, host):
        self.A, self.code, self.shm = agent, 0, agent.ctx.Array("q", ACK + 256, lock=False); self.me = fastctl.me("actor", host); self.build = host
        if len(self.me["pkg"]) == 12: os.environ["FC_PKG"] = self.me["pkg"]  # every segment header carries it
        self.dir = os.environ.get("FC_DIR"); self.ok, self.state, self.busy, self.wait0, self.stuck = False, None, False, None, 0
        self.blocked = self._lines("blocked"); fastctl.report(str(agent.rdir), "actor", f"{agent.job}-{os.getpid()}", build=host)
        w = os.environ.get("FC_EXPECT")
        if w and w != self.me["pkg"]: say(f"ALARM this is package {self.me['pkg']}, the swap was for {w}: end"); os._exit(87)

    def _lines(self, n):
        try: return open(f"{self.dir}/{n}").read().split()
        except OSError: return []

    def hello(self): return dict(self.me, build=self.build, blocked=self.blocked)

    @staticmethod
    def limits(welcome):
        l = welcome["cfg_d"]["learner"]; h = max(1, int(l["backlog_high_iterations"] * l["iteration_samples"])); return h, min(h, max(0, int(l["backlog_low_iterations"] * l["iteration_samples"])))  # as spire.train.backlog_limits

    def own(self): return self.limits(self.A.welcome)  # of the learner the running actors started with: they keep its marks

    def backlog(self, c, welcome):
        """the learner's backlog for actors that may have started with another learner (a different number of cards). A learner without the fast channel sends no marks: they follow from its welcome"""
        return fastctl.remap(int(c["backlog"]), tuple(c["marks"]) if "marks" in c else self.limits(welcome), self.own())

    def word(self, c):
        s = c.get("fcset")
        if s and [int(s.get("segment_len") or 0), int(s.get("max_pending") or 0), int(s["seq"])] != self.shm[SEG:SEQ + 1]:
            self.gen = getattr(self, "gen", 0) + 1; self.shm[GEN] = 0; self.shm[SEG], self.shm[PEND], self.shm[SEQ] = int(s.get("segment_len") or 0), int(s.get("max_pending") or 0), int(s["seq"])
            for i in range(ACK, len(self.shm)): self.shm[i] = 0
            self.shm[GEN] = self.gen
        w = c.get("swap")
        if w and w.get("job") == self.A.job and not self.busy and w["pkg"] != self.me["pkg"] and w["pkg"] not in self.blocked:
            self.busy = True; threading.Thread(target=self._swap, args=(w,), daemon=True, name="fc-swap").start()

    def status(self, dec):
        A = self.A
        if dec > 0 and not self.ok:
            self.ok = True
            if self.dir:
                try: open(f"{self.dir}/ok", "w").close()
                except OSError as x: say(f"ALARM {x!r}")
        if not self.ok and os.environ.get("FC_EXPECT"):
            free = A.connected.is_set() and A.welcome and A.backlog.value < self.own()[0]
            self.wait0 = (self.wait0 or time.monotonic()) if free else None
            if self.wait0 and time.monotonic() - self.wait0 > START_LIMIT: say(f"ALARM no decision in {START_LIMIT:.0f} s after a swap: end"); self.code = 87; A.exit.set()
        q = self.shm[SEQ]; n = len(A.actors)
        return dict({k: self.me[k] for k in ("pkg", "host", "table")}, build=self.build, seq=q, acks=sum(self.shm[ACK + i] == q for i in range(n)) if q else 0, seg=self.shm[SEG], pend=self.shm[PEND], pend1=HOLD1, marks=self.own() if A.welcome else None, ok=self.ok, swap=self.state, blocked=self.blocked, foreign=len(fastctl.foreign(os.environ.get("RL_STAGE") or "/")), disk_stuck=self.stuck)

    # ---- shared directory
    def read(self, p):
        try: return fastctl.safe_read(p)
        except TimeoutError as x: self.stuck += 1; say(f"ALARM shared directory: {x}"); raise

    def stop_file(self, d):
        try: return self.read(d / "STOP") is not None
        except OSError: return False

    def sampling(self, d, have, tries):
        """(name, bytes) of the newest line-up shares, (None, None) if they are the ones in use or cannot be read"""
        sh = 'f=$(ls "$1/sampling.d" 2>/dev/null | grep "^active-.*[.]json$" | sort | tail -1); if [ -n "$f" ]; then [ "$f" = "$2" ] && exit 45; echo "$f"; exec cat "$1/sampling.d/$f"; fi; [ -e "$1/sampling.active.json" ] || exit 44; echo sampling.active.json; exec cat "$1/sampling.active.json"'
        for i in range(tries):
            r, b = fastctl.safe_run(["/bin/sh", "-c", sh, "sh", str(d), have or ""], 10.)
            if r in (44, 45): return None, None
            if r == 0:
                n, _, b = b.partition(b"\n")
                try: json.loads(b); return n.decode(), b
                except ValueError: pass  # half written
            if r is None: self.stuck += 1
            say(f"ALARM line-up shares not read ({'shared directory hangs' if r is None else f'code {r}'}), the old ones stay"); i + 1 < tries and time.sleep(2)
        return None, None

    # ---- swap
    def _swap(self, w):
        A, pkg, d = self.A, w["pkg"], w["dir"]; self.state = f"prepares {pkg}"; say(f"swap {self.me['pkg']} -> {pkg} from {d}: unpacking while the actors play")
        try:
            if not self.dir: raise RuntimeError("this job's script cannot swap (no FC_DIR)")
            r, b = fastctl.safe_run([sys.executable, "-I", os.path.abspath(fastctl.__file__), "private", *(f"{d}/{x}" for x in ("env.sh", "start_actor.sh", "rlpkg.tar"))], 60.)  # before anything of it runs
            if r != 0: raise RuntimeError(f"not a package that only we can write to ({'shared directory hangs' if r is None else f'code {r}'}): {b.decode(errors='replace')[-200:]}")
            e = {k: v for k, v in os.environ.items() if k not in ("RLBASE", "R2BASE")}; e.update(RLBASE=d, RL_NO_REDIRECT="1", HOST_=w["host"])
            r, b = fastctl.safe_run(["/bin/bash", "-c", 'test -r "$RLBASE/start_actor.sh" && test -r "$RLBASE/caps/caps.json" && source "$RLBASE/env.sh" && echo "STAGE $RL_STAGE" && nice -n 10 "$PY" "$RL_STAGE/code/fastctl.py" id "$RL_STAGE" "$HOST_"'], PREP_LIMIT, e)
            if r != 0: raise RuntimeError(f"the package could not be unpacked ({'shared directory hangs' if r is None else f'code {r}'}): {b.decode(errors='replace')[-300:]}")
            got = json.loads(b.decode().strip().splitlines()[-1])
            if got["pkg"] != pkg: raise RuntimeError(f"{d} holds package {got['pkg']}, wanted {pkg}")
            with open(f"{self.dir}/next.tmp", "w") as h: h.write(f"{d} {w['host']} {pkg}\n")
            os.replace(f"{self.dir}/next.tmp", f"{self.dir}/next")
        except Exception as x: self._block(pkg, f"{type(x).__name__}: {x}"[:400]); return
        t = time.time(); self.state = f"hands over to {pkg}"; n0 = A.sent_segments; self.shm[HAND] = 1; A.stop_ev.set()  # the watchdog leaves the actors alone from here; drain and sender go on
        with A.alock: ps = [a.proc for a in A.actors if a.proc is not None]
        end = time.monotonic() + 60
        for p in ps: p.join(max(.1, end - time.monotonic()))
        while time.monotonic() < end and (A.out_q.qsize() or any(int(a.owner.ctr[0]) != int(a.owner.ctr[1]) for a in A.actors)): time.sleep(.05)
        c = A.chan
        try:  # the learner reads everything up to this word and closes the connection; closing it here could throw away what is still on its way
            if c is not None and A.connected.is_set(): c.send(8, b"")  # wire.BYE
        except OSError: pass
        while time.monotonic() < end and A.connected.is_set(): time.sleep(.02)
        self.code = 86; A.exit.set(); say(f"handed over {A.sent_segments - n0} segments in {time.time() - t:.1f} s, {sum(p.is_alive() for p in ps)} actors still alive")
        if c is not None and A.connected.is_set(): c.close()

    def _block(self, pkg, why):
        say(f"ALARM swap to {pkg} given up, the actors played on: {why}"); self.state = f"failed {pkg}: {why}"[:300]; self.blocked.append(pkg); self.busy = False
        try:
            if self.dir: open(f"{self.dir}/blocked", "a").write(pkg + "\n")
        except OSError: pass
