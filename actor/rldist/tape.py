"""Record what an actor sends its game hosts, and replay it: host CPU cost per decision and frame equality on real play.

Recording (AO_TAPE=<dir>, bench only): the first AO_TAPE_HOSTS hosts of each actor write every command and the digest
of every reply. Replay: python -m rldist.tape replay DIR --n 16 --env DOTNET_X=1 ...: the same commands to fresh hosts;
every reply must have the same digest."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

REC = struct.Struct("<BI")


def install() -> None:
    d = os.environ.get("AO_TAPE")
    if not d:
        return
    import spire.host as SH
    HP, k = SH.HostProcess, int(os.environ.get("AO_TAPE_HOSTS", "4"))
    spawn0, send0 = HP._spawn, HP._send
    Path(d).mkdir(parents=True, exist_ok=True)

    def _spawn(self):  # type: ignore[no-untyped-def]
        r = spawn0(self)
        nm = self.cfg.name
        self._tape = None
        if "-h" in nm and int(nm.rsplit("-h", 1)[1]) < k:
            self._tape = open(f"{d}/{nm}-g{self.generation}.tape", "wb", buffering=2048)
        return r

    def _send(self, message):  # type: ignore[no-untyped-def]
        t = getattr(self, "_tape", None)
        if t is not None:
            t.write(REC.pack(0, len(message)) + bytes(message))
        return send0(self, message)
    disp0 = HP._dispatch

    def _dispatch(self, gen, item):  # type: ignore[no-untyped-def]
        t = getattr(self, "_tape", None)
        if t is not None and isinstance(item, (bytes, bytearray)):
            t.write(REC.pack(1, len(item)) + hashlib.blake2b(item, digest_size=8).digest())
        return disp0(self, gen, item)
    HP._spawn, HP._send, HP._dispatch = _spawn, _send, _dispatch


def load(p: Path) -> list[tuple[bytes, list[tuple[int, bytes]]]]:
    b, o, out = p.read_bytes(), 0, []
    while o + 5 <= len(b):
        k, n = REC.unpack_from(b, o)
        o += 5
        if k == 0:
            if o + n > len(b):
                break
            out.append((b[o:o + n], []))
            o += n
        else:
            if o + 8 > len(b):
                break
            out[-1][1].append((n, b[o:o + 8]))
            o += 8
    while out and not out[-1][1]:
        out.pop()
    return out


def replay(a: argparse.Namespace) -> None:
    from . import paths
    paths.setup()
    from spire.host import _host_preexec, real_host_spec
    os.environ.setdefault("SPIREHOST_PER_SEAT_CALC", "0")
    spec = real_host_spec(a.config)
    env = dict(spec.process_env() or os.environ)
    for kv in a.env:
        k, _, v = kv.partition("=")
        env.pop(k, None) if v == "" else env.__setitem__(k, v)
    cmd = list(spec.command)
    if a.dll:
        cmd[1] = a.dll
    tapes = sorted(Path(a.dir).glob("*.tape"), key=lambda p: -p.stat().st_size)[:a.n]
    CLK = os.sysconf("SC_CLK_TCK")
    res: list[dict] = []
    cpus = sorted(os.sched_getaffinity(0))

    def cpu(pid: int) -> float:
        s = open(f"/proc/{pid}/stat").read()
        r = s[s.rfind(")") + 2:].split()
        return (int(r[11]) + int(r[12])) / CLK

    def one(i: int, p: Path) -> None:
        t = load(p)[:a.max]
        if len(t) <= a.warm:
            return
        pr = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
                              preexec_fn=_host_preexec(), bufsize=0)
        if a.pin:
            os.sched_setaffinity(pr.pid, {cpus[i % len(cpus)]})
        f = pr.stdout.fileno()  # type: ignore[union-attr]

        def rd(n: int) -> bytes:
            out = bytearray()
            while len(out) < n:
                x = os.read(f, n - len(out))
                if not x:
                    raise EOFError
                out += x
            return bytes(out)
        bad = nd = 0
        c0 = w0 = 0.0
        lat = []
        for k, (m, reps) in enumerate(t):
            if k == a.warm:
                c0, w0 = cpu(pr.pid), time.time()
            t0 = time.perf_counter()
            view = memoryview(m)
            while view:
                view = view[os.write(pr.stdin.fileno(), view):]  # type: ignore[union-attr]
            for n, dg in reps:
                (ln,) = struct.unpack("<I", rd(4))
                x = rd(ln)
                bad += ln != n or hashlib.blake2b(x, digest_size=8).digest() != dg
            if k >= a.warm:
                nd += 1
                lat.append(time.perf_counter() - t0)
        c1, w1 = cpu(pr.pid), time.time()
        rss = int(open(f"/proc/{pr.pid}/statm").read().split()[1]) * 4096 / 2**20
        pr.kill()
        lat.sort()
        res.append(dict(tape=p.name, n=nd, cpu=c1 - c0, wall=w1 - w0, bad=bad, rss=rss, p50=lat[len(lat) // 2], p99=lat[int(len(lat) * .99)]))
    th = [threading.Thread(target=one, args=(i, p)) for i, p in enumerate(tapes)]
    [x.start() for x in th]
    [x.join() for x in th]
    n = sum(r["n"] for r in res)
    print("TAPE", json.dumps(dict(tag=a.tag, hosts=len(res), decisions=n, cpu_ms=round(1e3 * sum(r["cpu"] for r in res) / max(1, n), 4),
                                  wall_ms=round(1e3 * sum(r["wall"] for r in res) / max(1, n), 4), bad_frames=sum(r["bad"] for r in res),
                                  rss_mb=round(sum(r["rss"] for r in res) / max(1, len(res))),
                                  p50_ms=round(1e3 * sum(r["p50"] for r in res) / max(1, len(res)), 3),
                                  p99_ms=round(1e3 * sum(r["p99"] for r in res) / max(1, len(res)), 3))), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("dir")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--warm", type=int, default=1500)
    ap.add_argument("--max", type=int, default=6000)
    ap.add_argument("--pin", type=int, default=1)
    ap.add_argument("--dll", default="")
    ap.add_argument("--config", default="")
    ap.add_argument("--tag", default="")
    replay(ap.parse_args(sys.argv[1:]))
