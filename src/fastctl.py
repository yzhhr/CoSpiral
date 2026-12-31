"""Fast channel, shared by learner, actor and eval: what really runs (hashes of the loaded files), file access that cannot hang the caller, checks of files that carry code.
Only the standard library. Command line:
  python fastctl.py id TREE_OR_TAR [HOST]     the identity of a package: {"pkg", "host", "table"}
  python fastctl.py report RUN ROLE WHO DIR HOST   writes the version report of a job
  python fastctl.py private PATH...           ends with an error unless only we (and root) can change these files and the folders above them
  python fastctl.py plugtest KIND FILE        the unit test of a plug (run by the learner in a process of its own)"""
import hashlib, json, os, re, subprocess, sys, tarfile, threading, time
API = 1
CODE = re.compile(r"src/.*\.(py|so|json)")
HOSTS = "host/"
TABLE = "vocab/catalog.json"
AGENT = "src/rldist/agent.py"


def _digest(items): return hashlib.sha256("".join(f"{n}\0{h}\n" for n, h in sorted(items)).encode()).hexdigest()[:12]


def _file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def _identity(files, host, agent=""):
    """files: [(path inside the package, function that gives its sha256)]; agent: text of code/rldist/agent.py, which names the host folder that build HOST really runs"""
    m = re.search(r"release-\{HOST\}([\w.-]*)", agent); hd = HOSTS + ("release" if host in (None, "", "stock") else f"release-{host}{m[1] if m else ''}") + "/"
    if host not in (None, "", "stock") and agent and not any(n.startswith(hd) for n, _ in files): raise ValueError(f"the package holds no game host {hd}")
    if not any(n.startswith(hd) for n, _ in files): hd = HOSTS + "release/"  # the learner package holds one host folder, only for its tables
    code = [(n, f()) for n, f in files if CODE.fullmatch(n) and "__pycache__" not in n]; h = [(n[len(hd):], f()) for n, f in files if n.startswith(hd)]
    t = [x for n, x in h if n == TABLE]; assert code, "no code files: not a package"
    return dict(pkg=_digest(code), host=_digest([x for x in h if x[0].endswith((".dll", ".so", ".exe")) or x[0] == "SpireHost"]), table=t[0][:12] if t else None)


def tree_id(root, host=None):
    """the package unpacked in root, from the bytes of its files"""
    L = []
    for top in ("code", "act", "src"):
        for d, ds, fs in os.walk(os.path.join(root, top)):
            ds[:] = [x for x in ds if x != "__pycache__"]
            for f in fs: p = os.path.join(d, f); L.append((os.path.relpath(p, root), lambda p=p: _file(p)))
    try: agent = open(os.path.join(root, AGENT)).read()
    except OSError: agent = ""
    return _identity(L, host, agent)


def tar_id(path, host=None):
    """the same from rlpkg.tar, nothing is unpacked"""
    L, last, agent = [], {}, ""
    with tarfile.open(path) as z:
        for m in z:
            n = m.name[2:] if m.name.startswith("./") else m.name
            if m.isfile() and (CODE.fullmatch(n) or n.startswith(HOSTS)):
                b = z.extractfile(m).read(); last[n] = hashlib.sha256(b).hexdigest()
                if n == AGENT: agent = b.decode()
            elif m.islnk() and (CODE.fullmatch(n) or n.startswith(HOSTS)): last[n] = last[m.linkname[2:] if m.linkname.startswith("./") else m.linkname]
    L = [(n, lambda h=h: h) for n, h in last.items()]; return _identity(L, host, agent)


def foreign(root, names=None):
    """modules of this process that carry a name of the package but were loaded from somewhere else"""
    root = os.path.realpath(root) + "/"; own = set()
    for d in ("code", "act"):
        try: own |= {f[:-3] for f in os.listdir(root + d) if f.endswith(".py")}
        except OSError: pass
    out = []
    for n, m in list(sys.modules.items()):
        f = getattr(m, "__file__", None)
        if f and (n in own or n.split(".")[0] in ("rldist", "spire")) and not os.path.realpath(f).startswith(root): out.append(f"{n}={f}")
    return sorted(out)[:20]


ME = None


def me(role, host=None):
    """the report of this process, made once: later edits of files do not change what was loaded"""
    global ME
    if ME is None:
        r = os.environ.get("RL_STAGE")
        try: ME = dict(role=role, api=API, **tree_id(r, host))
        except Exception as x: ME = dict(role=role, api=API, pkg="unknown", host=None, table=None, error=f"{type(x).__name__}: {x}"[:200])
        w = os.environ.get("FC_EXPECT")
        if w: ME["wanted"] = w
    return dict(ME, foreign=foreign(os.environ.get("RL_STAGE") or "/"))


def report(run, role, who, **k):
    """RUN/versions.d/ROLE-WHO-TIME.json, one new file per start. In a side thread: a stuck file system never stops the caller"""
    e = dict(me(role), who=who, job=os.environ.get("RL_JOB_ID"), node=os.uname().nodename.split(".")[0], t=round(time.time(), 1), **k)
    def go():
        try:
            d = f"{run}/versions.d"; os.makedirs(d, exist_ok=True); n = f"{d}/{role}-{who}-{int(e['t'] * 1000)}.json"; fd = os.open(n, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            try: os.write(fd, json.dumps(e).encode())
            finally: os.close(fd)
        except OSError as x: print(f"[fc] ALARM version report not written: {x!r}", flush=True)
    threading.Thread(target=go, daemon=True).start(); print("[fc] this process runs " + json.dumps(e), flush=True); return e


def safe_run(cmd, timeout, env=None):
    """(exit code, output) of a command, or (None, output so far) if it did not end in time. A process stuck in a call to the shared directory cannot be killed: it is given up, never waited for"""
    try: p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd="/", start_new_session=True, env=env)
    except OSError as x: return 127, repr(x).encode()
    out = []; t = threading.Thread(target=lambda: [out.append(b) for b in iter(lambda: p.stdout.read1(1 << 20), b"")], daemon=True); t.start(); end = time.monotonic() + timeout
    while p.poll() is None and time.monotonic() < end: time.sleep(.02)
    if p.returncode is None:
        try: os.killpg(p.pid, 9)
        except OSError: pass
        return None, b"".join(out)
    t.join(2); return p.returncode, b"".join(out)


def safe_read(path, timeout=10.0):
    """bytes of a file, None if it is not there, TimeoutError if the file system hangs"""
    r, b = safe_run(["/bin/sh", "-c", 'if [ -e "$1" ]; then exec cat -- "$1"; else exit 44; fi', "sh", str(path)], timeout)
    if r is None: raise TimeoutError(f"{path}: no answer in {timeout:.0f} s")
    if r == 44: return None
    if r: raise OSError(f"{path}: {b[-200:]!r}")
    return b


def private(path):
    """raises unless nobody but us (and root) can change path: file and every folder above it"""
    p = os.path.realpath(path); first = True
    while True:
        s = os.lstat(p)
        if s.st_uid not in (os.getuid(), 0) or first and s.st_uid != os.getuid(): raise PermissionError(f"{p} belongs to uid {s.st_uid}")
        if s.st_mode & 0o022 and not (not first and s.st_mode & 0o1000 and s.st_uid == 0): raise PermissionError(f"{p} can be written by others (mode {s.st_mode & 0o7777:o})")
        if p == "/": return
        p, first = os.path.dirname(p), False


def remap(b, frm, to):
    """backlog b, meant for the stop marks frm = (high, low), as a number that means the same for marks to. Needs a gap of 2 or more between the marks of to: otherwise no number means keep going as you are"""
    (H, L), (h, l) = frm, to
    if (H, L) == (h, l): return b
    if b >= H: return h + (b - H)
    if b > L: return min(h - 1, l + 1 + (b - L - 1) * max(0, h - l - 1) // max(1, H - L - 1)) if h - 1 > l else l + (h > l)
    return b * l // L if L else 0


def deny(pkg, target):
    """why segments of package pkg are refused, or None"""
    t = target or {}; p = pkg or "none"
    if p in t.get("deny", ()): return "on the deny list"
    if t.get("allow") and p not in t["allow"]: return "not on the allow list"
    return None


def check_target(d):
    """ValueError unless d is a complete target state"""
    HEX = re.compile(r"[0-9a-f]{12}")
    if not isinstance(d, dict) or isinstance(d.get("seq"), bool) or not isinstance(d.get("seq"), int): raise ValueError("target: seq (int) is missing")
    bad = set(d) - {"seq", "learner", "actor", "eval", "host", "table", "settings", "deny", "allow", "by", "why"}
    if bad: raise ValueError(f"target: unknown names {sorted(bad)}")
    for r in ("learner", "actor", "eval"):
        q = d.get(r)
        if q is None: continue
        if not isinstance(q, dict) or not HEX.fullmatch(str(q.get("pkg"))): raise ValueError(f"target: {r}.pkg is not a package hash")
        if set(q) - {"pkg", "dir", "host", "swap", "settle_s", "min_others"}: raise ValueError(f"target: unknown names in {r}: {sorted(q)}")
        if q.get("swap") and not (str(q.get("dir", "")).startswith("/") and re.fullmatch(r"[\w./-]+", q["dir"])): raise ValueError(f"target: {r}.swap needs dir")
        if r == "actor" and q.get("swap") and not re.fullmatch(r"\w+", str(q.get("host"))): raise ValueError("target: actor.host must be a host name")
    for k in ("host", "table"):
        if d.get(k) is not None and not HEX.fullmatch(str(d[k])): raise ValueError(f"target: {k}")
    for k in ("deny", "allow"):
        if not isinstance(d.get(k, []), list) or not all(x == "none" or HEX.fullmatch(str(x)) for x in d.get(k, [])): raise ValueError(f"target: {k} is a list of package hashes or \"none\"")
    a = (d.get("actor") or {}).get("pkg")
    if a and deny(a, d): raise ValueError(f"target: the wanted actor package {a} would itself be refused")
    return d


if __name__ == "__main__":
    if sys.argv[1] == "id": p = sys.argv[2]; print(json.dumps((tree_id if os.path.isdir(p) else tar_id)(p, *sys.argv[3:4])))
    elif sys.argv[1] == "report":
        run, role, who, extra, host = sys.argv[2:7]; me(role, host); f = {n: _file(f"{extra}/{n}")[:12] for n in sorted(os.listdir(extra)) if n.endswith((".py", ".json"))}; report(run, role, who, build=host, files=f)
        for t in threading.enumerate(): t is threading.current_thread() or t.join(40)
    elif sys.argv[1] == "private": [private(p) for p in sys.argv[2:]]; print("private")
    elif sys.argv[1] == "plugtest": import plug; plug.selftest(sys.argv[2], sys.argv[3])
    else: raise SystemExit(__doc__)
