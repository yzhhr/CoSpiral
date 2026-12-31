"""Node-local run directory of the learner <-> the run directory in the shared directory. The learner and its supervisor only touch LOCAL, so a blocked call can delay a copy, never training.
  python mirror.py seed  SHARED LOCAL            before the learner starts (and once more after a hand-over)
  python mirror.py run   SHARED LOCAL            beside the learner; SIGTERM: once the learner has ended, copy everything that is left, then exit (at most FLUSH_S)
Learner -> SHARED: *.jsonl (appended), ckpt/ (every save in a directory of its own, ckpt/latest.pt is a relative symlink), sampling.d and rendezvous.d (one new file per version),
small json files (written in place, padded, never renamed over a file another node may hold open).
SHARED -> learner, live settings: RUN/ctl.d/NAME-<number, 9 digits>.json with NAME in CTL; the highest number that parses wins, an existing file is never replaced or deleted
(ctl_write below). Without such a file the old RUN/NAME.json is read. STOP and KICK_RELEASE are plain files that only have to exist.
Each kind has its own process: a hang in one leaves the others running. Every *.jsonl is a kind of its own ("jsonl:metrics"): one blocked file never stops another.
A jsonl process that hangs for JSONL_S is killed (such a wait ends on SIGKILL) and started again; the rows wait in the LOCAL file and nothing is lost or written twice.
A file that stays blocked for MOVE_S is moved aside under a new name; readers find the old NAME again, beginning later. One that takes more than SLOW_S is reported as ALARM in the log and in LOCAL/mirror.json."""
import glob, json, os, re, shutil, signal, sys, threading, time
SLOW_S, FLUSH_S, KEEP = float(os.environ.get("RL_MIRROR_SLOW", "120")), float(os.environ.get("RL_MIRROR_FLUSH", "600")), int(os.environ.get("RL_KEEP_SAVES", "6"))
CTL = ("hot", "guard", "lr_control", "sampling", "curriculum", "target")
FLAGS = ("STOP", "KICK_RELEASE")
INPLACE = ("train_state.json", "config.json", "practice_table.json", "FINISHED.json", "FAILED.json")
FULL = ("actor_ctl.jsonl", "shaping.jsonl", "hot_log.jsonl", "rewardw.jsonl")  # histories the learner reads back
TAIL = 1 << 20
JSONL_S = float(os.environ.get("RL_MIRROR_JSONL", "60"))
MOVE_S = float(os.environ.get("RL_MIRROR_MOVE", "240"))  # blocked for so long: the file in the shared directory is renamed to NAME.stuck-MMDD-HHMMSS and a new NAME begins (rows from the last confirmed one on)
MOVABLE = ("nodes", "metrics", "episodes", "outcomes", "guard_log", "errors")  # never the histories in FULL: a learner start reads those back


def sig(p):
    try: s = os.stat(p); return s.st_mtime_ns, s.st_ino, s.st_size
    except OSError: return None


def copy_new(src, dst):
    """dst appears complete or not at all; for names nobody holds yet"""
    t = os.path.join(os.path.dirname(dst), f".{os.path.basename(dst)}.{os.getpid()}.tmp")
    with open(src, "rb") as a, open(t, "wb") as b:
        shutil.copyfileobj(a, b, 8 << 20); b.flush(); os.fsync(b.fileno()); st = os.fstat(a.fileno())
    os.utime(t, ns=(st.st_atime_ns, st.st_mtime_ns)); os.replace(t, dst)


def in_place(data, dst):
    fd = os.open(dst, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        n = os.fstat(fd).st_size; os.pwrite(fd, data + b"\n" * max(0, n - len(data)), 0); os.fsync(fd)
    finally: os.close(fd)


def newest(N, name):
    """(key, bytes) of the setting that is valid now, or (None, None)"""
    c = []
    for f in (os.listdir(f"{N}/ctl.d") if os.path.isdir(f"{N}/ctl.d") else []):
        m = re.fullmatch(re.escape(name) + r"-(\d+)\.json", f)
        if m: c.append((int(m[1]), f))
    for k, f in sorted(c, reverse=True):
        try: b = open(f"{N}/ctl.d/{f}", "rb").read(); json.loads(b); return f"{f}:{len(b)}", b
        except (OSError, ValueError): continue  # half written: the one before stays valid until it parses
    s = sig(f"{N}/{name}.json")
    if s is None: return None, None
    b = open(f"{N}/{name}.json", "rb").read(); json.loads(b); return f"{s}", b


def highest(N, name):
    return max([int(m[1]) for m in (re.fullmatch(re.escape(name) + r"-(\d+)\.json", f) for f in (os.listdir(f"{N}/ctl.d") if os.path.isdir(f"{N}/ctl.d") else [])) if m], default=0)


def broken(N, name):
    """why the highest number of a setting is not the one in use, or None. Younger than 20 s: it may still be being written"""
    k = highest(N, name); p = f"{N}/ctl.d/{name}-{k:09d}.json"
    try:
        if not k or time.time() - os.stat(p).st_mtime < 20: return None
        json.loads(open(p, "rb").read()); return None
    except ValueError as x: return f"{os.path.basename(p)} is not valid JSON and is ignored: {x}"[:300]
    except OSError as x: return f"{os.path.basename(p)}: {x!r}"[:300]


def plugs(N, W):
    """plug.d: new files of ours, checked for owner and rights (fastctl.private) before they are copied. The hash is checked by the learner"""
    import fastctl
    d = f"{N}/plug.d"; n = 0
    for f in (sorted(os.listdir(d)) if os.path.isdir(d) else []):
        if not re.fullmatch(r"(row_filter|reward|metrics)-[0-9a-f]{12}\.py", f) or os.path.exists(f"{W}/plug.d/{f}"): continue
        try: fastctl.private(f"{d}/{f}")
        except (PermissionError, OSError) as x:
            if REFUSED.get(f) != str(x): REFUSED[f] = str(x); print(f"[mirror] ALARM plug.d/{f} refused: {x}", flush=True)
            continue
        os.makedirs(f"{W}/plug.d", exist_ok=True); put(open(f"{d}/{f}", "rb").read(), f"{W}/plug.d/{f}"); n += 1
    return n


REFUSED = {}


def ctl_write(run, name, obj, at=None):
    """for the tools: a new version of a live setting. Two writers at once get different numbers"""
    assert name in CTL, name; d = f"{run}/ctl.d"; os.makedirs(d, exist_ok=True); b = json.dumps(obj, indent=1).encode()
    k = max([int(m[1]) for m in (re.fullmatch(re.escape(name) + r"-(\d+)\.json", f) for f in os.listdir(d)) if m], default=0) + 1
    if at is not None:  # exactly this number, or False if somebody has it (or a higher one) already
        if k > at: return False
        k = at
    while True:
        try: fd = os.open(f"{d}/{name}-{k:09d}.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644); break
        except FileExistsError:
            if at is not None: return False
            k += 1
    try: os.write(fd, b); os.fsync(fd)
    finally: os.close(fd)
    return f"{d}/{name}-{k:09d}.json"


def put(b, dst):
    t = f"{dst}.{os.getpid()}.tmp"  # LOCAL side only
    with open(t, "wb") as h: h.write(b)
    os.replace(t, dst)


def seed(N, W):
    os.makedirs(f"{W}/ckpt", exist_ok=True); off = {}
    for p in glob.glob(f"{W}/.mirror-off-*"): os.unlink(p)  # belongs to the files as they were before this copy
    if os.path.exists(f"{N}/STOP"): os.unlink(f"{N}/STOP")  # the supervisor clears an old stop file at its start; here that is the one in the shared directory
    pulled = {}
    for n in CTL:
        try: k, b = newest(N, n)
        except ValueError as x: k = b = None; print(f"[mirror] ALARM {n}.json is not valid JSON and is ignored: {x}", flush=True)
        pulled[n] = k
        if b is not None: put(b, f"{W}/{n}.json")
    for f in ["KICK_RELEASE", "rl.json", "rl_config.json", "train_state.json", "sampling.active.json", "practice_table.json", "autoscale.json"]:
        if os.path.exists(f"{N}/{f}"): copy_new(f"{N}/{f}", f"{W}/{f}")
    plugs(N, W)
    s = glob.glob(f"{N}/sampling.d/active-*.json")
    if s: os.makedirs(f"{W}/sampling.d", exist_ok=True); copy_new(max(s), f"{W}/sampling.d/{os.path.basename(max(s))}")
    for p in glob.glob(f"{N}/*.jsonl"):
        f = os.path.basename(p); n = os.path.getsize(p)
        with open(p, "rb") as h:
            if f not in FULL and n > TAIL: h.seek(n - TAIL); h.readline()
            b = h.read()
        with open(f"{W}/{f}", "wb") as h: h.write(b)
        off[f] = len(b)
    c = [p for p in [f"{N}/ckpt/latest.pt", *glob.glob(f"{N}/ckpt/crash-u*.pt"), *glob.glob(f"{N}/ckpt/saves/*/ckpt.pt")] if os.path.exists(p)]
    if c:
        b = max(c, key=os.path.getmtime); copy_new(b, f"{W}/ckpt/latest.pt"); print(f"[mirror] resume from {os.path.realpath(b)}", flush=True)
    elif os.path.exists(f"{N}/ckpt/init.pt"): copy_new(f"{N}/ckpt/init.pt", f"{W}/ckpt/init.pt")
    json.dump(dict(off=off, ckpt=sig(f"{W}/ckpt/latest.pt"), pull=pulled), open(f"{W}/.mirror-seed.json", "w"))


class Mirror:
    def __init__(self, N, W):
        self.N, self.W = N, W; s = json.load(open(f"{W}/.mirror-seed.json")); self.off, self.pulled = s["off"], s["pull"]
        self.seen = {f"{W}/ckpt/latest.pt": tuple(s["ckpt"]) if s["ckpt"] else None}; self.small = {f: sig(f"{W}/{f}") for f in ("train_state.json", "practice_table.json")}
        self.done_s = {os.path.basename(p) for p in glob.glob(f"{W}/sampling.d/active-*.json")}; self.stat, self.stop = {}, threading.Event(); self.rdv, self.act = sig(f"{W}/rendezvous.json"), sig(f"{W}/sampling.active.json")

    def jsonl(self, f):
        """append the new complete rows of LOCAL/f to RUN/f. `plan` (local, written before each append) says where the chunk begins on both sides, so that a successor of a killed process finds out how much of it arrived"""
        p, q, plan = f"{self.W}/{f}", f"{self.N}/{f}", f"{self.W}/.mirror-off-{f}.json"
        if not hasattr(self, "o"):
            self.o = self.off.get(f, 0); d = json.load(open(plan)) if os.path.exists(plan) else None
            if d:
                self.o = d["off"]
                if d["len"]:  # the last append was not confirmed
                    fd = os.open(q, os.O_RDONLY | os.O_CREAT, 0o644)
                    try: k = min(d["len"], max(0, os.fstat(fd).st_size - d["at"])); b = os.pread(fd, k, d["at"])
                    finally: os.close(fd)
                    with open(p, "rb") as h: h.seek(self.o); a = h.read(k)
                    if k and a == b: self.o += k; print(f"[mirror] {f}: {k} of {d['len']} bytes of the last append had arrived", flush=True)
                    elif k: print(f"[mirror] ALARM {f}: other rows at the place of the last append, it is written again", flush=True)
        if not os.path.exists(p) or os.path.getsize(p) <= self.o: return 0
        with open(p, "rb") as h: h.seek(self.o); b = h.read(64 << 20)
        b = b[:b.rfind(b"\n") + 1]
        if not b: return 0
        fd = os.open(q, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            put(json.dumps(dict(off=self.o, at=os.fstat(fd).st_size, len=len(b))).encode(), plan); k = 0
            while k < len(b): k += os.write(fd, b[k:])
        finally: os.close(fd)
        self.o += len(b); put(json.dumps(dict(off=self.o, at=0, len=0)).encode(), plan); return 1

    def files(self):
        n = 0
        for f in INPLACE:
            p = f"{self.W}/{f}"; s = sig(p)
            if s == self.small.get(f): continue
            if s is None:  # removed by the learner's side
                if f in ("FINISHED.json", "FAILED.json") and os.path.exists(f"{self.N}/{f}"): os.unlink(f"{self.N}/{f}")
            else:
                b = open(p, "rb").read(); in_place(b, f"{self.N}/{f}")
            self.small[f] = s; n += 1
        return n

    def rendezvous(self):
        """where the actors find this learner. Not removed at the end: actors that cannot connect read it again"""
        p = f"{self.W}/rendezvous.json"; s = sig(p)
        if s is None or s == self.rdv: return 0
        b = open(p, "rb").read(); d = f"{self.N}/rendezvous.d"; os.makedirs(d, exist_ok=True); copy_new(p, f"{d}/{s[0]:020d}.json"); in_place(b, f"{self.N}/rendezvous.json"); self.rdv = s; return 1

    def sampling(self):
        n = 0; p = f"{self.W}/sampling.active.json"; s = sig(p)
        if s is not None and s != self.act: b = open(p, "rb").read(); self.version(b); in_place(b, f"{self.N}/sampling.active.json"); self.act = s; n += 1
        for p in glob.glob(f"{self.W}/sampling.d/active-*.json"):
            if os.path.basename(p) not in self.done_s: self.version(open(p, "rb").read()); self.done_s.add(os.path.basename(p)); n += 1
        return n

    def version(self, b):
        d = f"{self.N}/sampling.d"; os.makedirs(d, exist_ok=True); o = f"{d}/active-{int(json.loads(b)['version']):09d}.json"
        if not os.path.exists(o):
            t = f"{d}/.{os.path.basename(o)}.{os.getpid()}.tmp"
            with open(t, "wb") as h: h.write(b)
            os.replace(t, o)

    def ckpt(self):
        n = 0
        if not hasattr(self, "cfd"): os.makedirs(f"{self.N}/ckpt/saves", exist_ok=True); self.cfd = os.open(f"{self.N}/ckpt", os.O_RDONLY)
        C = f"/proc/self/fd/{self.cfd}"  # no lookup in RUN itself, which a stuck rename there would block
        for p in glob.glob(f"{self.W}/ckpt/*.pt"):
            s = sig(p); f = os.path.basename(p)
            if s is None or s == self.seen.get(p): continue
            if f == "latest.pt":
                d = f"saves/{time.strftime('%m%d-%H%M%S', time.localtime(s[0] / 1e9))}-{s[0] % 10**9:09d}"; os.makedirs(f"{C}/{d}", exist_ok=True); copy_new(p, f"{C}/{d}/ckpt.pt")
                l = f"{C}/.latest.{os.getpid()}"
                if os.path.lexists(l): os.unlink(l)
                os.symlink(f"{d}/ckpt.pt", l); os.replace(l, f"{C}/latest.pt"); self.stat["last_ckpt"] = time.time()
            elif not os.path.exists(f"{C}/{f}"): copy_new(p, f"{C}/{f}")
            self.seen[p] = s; n += 1
        return n

    def prune(self):
        C = f"{self.N}/ckpt"; cur = os.path.dirname(os.path.realpath(f"{C}/latest.pt")); a = sorted(d for d in glob.glob(f"{C}/saves/*") if os.path.isdir(d))
        for d in a[:-KEEP]:
            if os.path.realpath(d) != cur: shutil.rmtree(d, ignore_errors=True)
        k = sorted(glob.glob(f"{self.W}/ckpt/hot-*.pt"))  # the learner deletes its own old ones; follow it
        if k:
            for p in glob.glob(f"{C}/hot-*.pt"):
                if os.path.basename(p) < os.path.basename(k[0]): os.unlink(p)
        return 0

    def pull(self, names):
        n = 0
        for f in names:
            if f in FLAGS:
                x = os.path.exists(f"{self.N}/{f}")
                if x != os.path.exists(f"{self.W}/{f}"): (put(b"", f"{self.W}/{f}") if x else os.unlink(f"{self.W}/{f}")); n += 1
                continue
            k, b = newest(self.N, f)
            if k == self.pulled.get(f): continue
            if b is None: f in ("sampling", "curriculum") or os.path.exists(f"{self.W}/{f}.json") and os.unlink(f"{self.W}/{f}.json")
            else: put(b, f"{self.W}/{f}.json"); print(f"[mirror] new {f}: {k}", flush=True)
            self.pulled[f] = k; n += 1
        return n

    def settings(self):
        n = plugs(self.N, self.W); n += self.pull(CTL); b = {f: x for f in CTL for x in [broken(self.N, f)] if x}
        if b != self.__dict__.get("bad"):
            self.bad = b; put(json.dumps(b).encode(), f"{self.W}/ctl_bad.json")
            for x in b.values(): print(f"[mirror] ALARM {x}", flush=True)
        return n

    def flags(self): return self.pull(FLAGS)

    def learner(self):
        """is this run's learner still alive? A stop may send SIGTERM to all processes at once: the last checkpoint is written after that, so the copy must not end before the learner"""
        for p in ([self._lp] if self.__dict__.get("_lp") else [q for q in os.listdir("/proc") if q.isdigit()]):
            try: a = open(f"/proc/{p}/cmdline", "rb").read().split(b"\0")
            except OSError: continue
            if b"rldist.learner_node" in a and any(x.startswith(b"/") and os.path.realpath(os.fsdecode(x)) == self.W for x in a): self._lp = p; return True
        if self.__dict__.pop("_lp", None): return self.learner()  # that one ended: look for another
        return False

    def loop(self, name, every):
        """one child process"""
        for q in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1): signal.signal(q, lambda *_: self.stop.set())
        mark = f"{self.W}/.mirror-{name}.json"; parent = os.getppid()
        while True:
            last = (self.stop.is_set() and not self.learner()) or os.getppid() != parent; t = time.time(); put(json.dumps(dict(self.stat, busy=t)).encode(), mark); n = 1
            try: n = self.jsonl(name[6:] + ".jsonl") if name.startswith("jsonl:") else getattr(self, name)(); err = None
            except Exception as x: err = f"{type(x).__name__}: {x}"[:300]; print(f"[mirror] {name}: {err}", flush=True)  # tried again in the next round
            took = time.time() - t; self.stat.update(t=round(time.time(), 1), s=round(took, 2), err=err); put(json.dumps(self.stat).encode(), mark)
            if took > 20: print(f"[mirror] slow: {name} took {took:.0f} s", flush=True)
            if last and not n: os._exit(0)
            time.sleep(.2) if last else time.sleep(min(every, 1)) if self.stop.is_set() else self.stop.wait(every)

    def rest(self, names):
        """the end of the job and a file is still blocked: its rows go into a file of a new name, RUN/nodes.jsonl.rest-TIME"""
        pid = os.fork()
        if not pid:
            for f in names:
                try:
                    d = f"{self.W}/.mirror-off-{f}.json"; o = json.load(open(d))["off"] if os.path.exists(d) else self.off.get(f, 0)
                    with open(f"{self.W}/{f}", "rb") as h: h.seek(o); b = h.read()
                    with open(f"{self.N}/{f}.rest-{time.strftime('%m%d-%H%M%S')}", "wb") as h: h.write(b)
                    print(f"[mirror] {f}: the last {len(b)} bytes are in {f}.rest-*", flush=True)
                except Exception as x: print(f"[mirror] ALARM {f}: rest not written: {x!r}", flush=True)
            os._exit(0)
        for _ in range(200):
            if os.waitpid(pid, os.WNOHANG)[0]: return
            time.sleep(.1)
        os.kill(pid, signal.SIGKILL)

    def aside(self, f):
        """rename the blocked RUN/f in a process of its own, for that call can hang too; -> its pid"""
        pid = os.fork()
        if pid: return pid
        for q in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1): signal.signal(q, signal.SIG_DFL)
        try: g = f"{f}.stuck-{time.strftime('%m%d-%H%M%S')}"; os.rename(f"{self.N}/{f}", f"{self.N}/{g}"); print(f"[mirror] ALARM {f}: still blocked, moved aside to {g}, a new file begins", flush=True); os._exit(0)
        except Exception as x: print(f"[mirror] ALARM {f}: could not be moved aside: {x!r}", flush=True); os._exit(1)

    def run(self):
        for q in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1): signal.signal(q, lambda *_: self.stop.set())
        kids, told, end, killed, hung = {}, {}, None, {}, {}; moving, moved = {}, {}
        def child(name, every):
            put(json.dumps(dict(busy=time.time())).encode(), f"{self.W}/.mirror-{name}.json"); pid = os.fork()
            if not pid: self.loop(name, every)
            kids[name] = pid
        def rows():  # one process per file, also for a file that appears later
            for p in glob.glob(f"{self.W}/*.jsonl"):
                k = "jsonl:" + os.path.basename(p)[:-6]
                if k not in kids and k not in done: child(k, 2)
        done = set(); rows()
        for name, every in dict(files=1, rendezvous=1, sampling=1, ckpt=2, prune=60, settings=1, flags=1).items(): child(name, every)
        while True:
            now = time.time(); st = {}
            if end is None: rows()
            for k in list(kids):
                try: st[k] = json.load(open(f"{self.W}/.mirror-{k}.json"))
                except (OSError, ValueError): st[k] = {}
                pid, code = os.waitpid(kids[k], os.WNOHANG)
                if pid:
                    del kids[k]
                    if k in killed and code == signal.SIGKILL:
                        n = killed.pop(k); print(f"[mirror] {k}: started again after {n:.0f} s without an answer from the shared directory, the others went on", flush=True); child(k, 2)
                        if end: os.kill(kids[k], signal.SIGTERM)
                        continue
                    if end: done.add(k)
                    if end is None or code: print(f"[mirror] ALARM the {k} process ended with {code}", flush=True)
            for k in list(hung):
                if st.get(k, {}).get("t", 0) > hung[k]: print(f"[mirror] {k}: goes on after {now - hung.pop(k):.0f} s", flush=True)
            late = {k: round(now - min(v["busy"], hung.get(k, now))) for k, v in st.items() if k in kids and now - min(v.get("busy", now), hung.get(k, now)) > SLOW_S}
            for k, v in late.items():
                if now - told.get(k, 0) > 60: told[k] = now; print(f"[mirror] ALARM {k}: a call to the shared directory has been stuck for {v} s; training and the other kinds go on", flush=True)
            for k, v in st.items():
                if k in kids and k.startswith("jsonl:") and k not in killed and now - v.get("busy", now) > JSONL_S and v.get("t", 0) < v.get("busy", 0): killed[k] = now - v["busy"]; hung.setdefault(k, v["busy"]); os.kill(kids[k], signal.SIGKILL)
            for k, (pid, t0) in list(moving.items()):
                if os.waitpid(pid, os.WNOHANG)[0]: del moving[k]
                elif now - t0 > 150: os.kill(pid, signal.SIGKILL)
            for k in hung:  # one move per blocked time and at most one in 5 min
                if end is None and k[6:] in MOVABLE and k not in moving and now - hung[k] > MOVE_S and now - moved.get(k, 0) > 300: moved[k] = now; moving[k] = (self.aside(k[6:] + ".jsonl"), now)
            put(json.dumps(dict(t=now, stuck=late, ended=[k for k in st if k not in kids], kinds=st)).encode(), f"{self.W}/mirror.json")
            if self.stop.is_set() and end is None and not self.learner():
                end = now + FLUSH_S
                for p in kids.values(): os.kill(p, signal.SIGTERM)
            if end:
                if not kids: print("[mirror] everything copied", flush=True); os._exit(0)
                # a stuck process cannot be ended; do not wait for it longer than the checkpoint needs
                if now > end or (set(kids) <= set(late) and "ckpt" not in kids): self.rest([k[6:] + ".jsonl" for k in kids if k.startswith("jsonl:")]); print(f"[mirror] ALARM not everything was copied: {sorted(kids)}", flush=True); os._exit(1)
            time.sleep(.3 if end else 1)


if __name__ == "__main__":
    if sys.argv[1] == "write": print(ctl_write(sys.argv[2], sys.argv[3], json.load(sys.stdin))); sys.exit()  # mirror.py write RUN NAME < file.json
    N, W = os.path.realpath(sys.argv[2]), os.path.realpath(sys.argv[3])
    seed(N, W) if sys.argv[1] == "seed" else Mirror(N, W).run()
