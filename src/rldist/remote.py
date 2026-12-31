"""Remote game hosts (disaggregated sim): SpireHost processes on CPU-only nodes, driven by actors on GPU nodes.

Direction of trust: a sim node connects OUT to an actor node's broker (TCP inside a trusted network) and proves itself with
the run's token (``<run>/.simtoken``, mode 600, on the shared run dir); the broker answers ``K`` (pooled) or ``F``
(full) and only then does the sim start a SpireHost with the socket as its stdin/stdout. Nothing here listens for
requests to start processes.

* :class:`Broker` (inside the agent): TCP listener + pool of authenticated sockets, served to this node's actor
  processes over a unix socket by fd passing (``socket.send_fds``); advertises itself in ``<run>/sims/<id>.json``.
* :func:`install_actor_side` (inside an actor process, via patches): hosts named ``a<slot>-h<i>`` with
  ``i >= RL_SIM_LOCAL`` ask the broker for a socket on every (re)spawn and fall back to a local process when none is
  pooled (so a fleet without sim nodes behaves exactly like the co-located mode). Frames then travel on the socket
  through the same epoll mux as the pipe transport: no extra copies or threads.
* ``python -m rldist.remote sim RUN --slots N`` (on a CPU-only node): N host slots, each a loop of
  connect -> token -> host on the socket -> host exits (actor closed it / restart) -> reconnect.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import random
import secrets
import select
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

TOKEN_FILE = ".simtoken"


def token(run: Path, create: bool = False) -> bytes:
    p = run / TOKEN_FILE
    if create and not p.exists():
        tmp = p.with_name(f"{TOKEN_FILE}.{os.getpid()}")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.write(fd, secrets.token_hex(24).encode())
        os.close(fd)
        try:
            os.link(tmp, p)  # first writer wins
        except FileExistsError:
            pass
        os.unlink(tmp)
    return p.read_bytes().strip()


def _log(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), "[sim]", *a, flush=True)


# --------------------------------------------------------------------------- broker (agent side)
class Broker:
    def __init__(self, run: Path, ident: str, uds: Path, pool_max: int = 16) -> None:
        self.run, self.ident, self.uds = run, ident, uds
        self.tok = token(run, create=True)
        self.pool: queue.Queue[socket.socket] = queue.Queue()
        self.pool_max = pool_max
        self.served = self.refused = self.handed = 0
        self.tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.tcp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.tcp.bind(("0.0.0.0", 0))
        self.tcp.listen(256)
        self.port = self.tcp.getsockname()[1]
        if uds.exists():
            uds.unlink()
        self.us = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.us.bind(str(uds))
        os.chmod(uds, 0o600)
        self.us.listen(256)
        self.ad = run / "sims" / f"{ident}.json"
        self.ad.parent.mkdir(exist_ok=True)
        self.stop = threading.Event()
        for f in (self._accept_tcp, self._accept_uds, self._advertise):
            threading.Thread(target=f, daemon=True, name=f.__name__).start()

    def _advertise(self) -> None:
        host = socket.gethostname()
        while not self.stop.is_set():
            d = {"host": host, "addr": socket.gethostbyname(host), "port": self.port, "time": time.time(),
                 "want": max(0, self.pool_max - self.pool.qsize()), "handed": self.handed}
            tmp = self.ad.with_suffix(".tmp")
            tmp.write_text(json.dumps(d))
            os.replace(tmp, self.ad)
            self.stop.wait(10)
        self.ad.unlink(missing_ok=True)

    def _auth(self, c: socket.socket) -> None:
        try:
            c.settimeout(5)
            got = b""
            while not got.endswith(b"\n") and len(got) < 128:
                b = c.recv(128 - len(got))
                if not b:
                    break
                got += b
            if not secrets.compare_digest(got.strip(), self.tok):
                c.close()
                return
            if self.pool.qsize() >= self.pool_max:
                self.refused += 1
                c.sendall(b"F")
                c.close()
                return
            c.sendall(b"K")
            c.settimeout(None)
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.pool.put(c)
        except OSError:
            c.close()

    def _accept_tcp(self) -> None:
        while not self.stop.is_set():
            try:
                c, _ = self.tcp.accept()
            except OSError:
                return
            threading.Thread(target=self._auth, args=(c,), daemon=True).start()

    def _serve(self, u: socket.socket) -> None:
        with u:
            try:
                while True:
                    req = u.recv(16)
                    if not req:
                        return
                    timeout = float(req.decode().strip() or 0)
                    try:
                        s = self.pool.get(timeout=timeout) if timeout > 0 else self.pool.get_nowait()
                    except queue.Empty:
                        u.sendall(b"N")
                        continue
                    socket.send_fds(u, [b"Y"], [s.fileno()])
                    s.close()
                    self.handed += 1
            except OSError:
                return

    def _accept_uds(self) -> None:
        while not self.stop.is_set():
            try:
                u, _ = self.us.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(u,), daemon=True).start()

    def close(self) -> None:
        self.stop.set()
        for s in (self.tcp, self.us):
            s.close()
        while not self.pool.empty():
            self.pool.get_nowait().close()
        self.ad.unlink(missing_ok=True)


# --------------------------------------------------------------------------- actor side
class _SockProc:
    """Stands in for the Popen of a remote host: alive while the socket is open."""

    def __init__(self, conn: Any) -> None:
        self.conn = conn
        self.pid = -1
        self.stdin = self.stdout = self.stderr = None
        self.returncode: int | None = None

    def poll(self) -> int | None:
        if self.returncode is None and self.conn.state == "closed":
            self.returncode = 0
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        end = time.monotonic() + (timeout or 0)
        while self.poll() is None and time.monotonic() < end:
            time.sleep(0.05)
        if self.poll() is None:
            raise subprocess.TimeoutExpired("remote-host", timeout or 0)
        return 0

    def kill(self) -> None:
        if self.conn.state != "closed":
            self.conn.mux._close(self.conn)
        self.returncode = -9


REMOTE_STATS = {"remote_spawns": 0, "local_fallback": 0}


def install_actor_side() -> None:
    uds = os.environ.get("RL_SIM_BROKER")
    if not uds:
        return
    local_n = int(os.environ.get("RL_SIM_LOCAL", "1000000"))
    wait_s = float(os.environ.get("RL_SIM_WAIT", "3"))
    import logging
    import weakref

    import spire.host as SH
    import spire.pipes as SP
    HP = SH.HostProcess
    if getattr(HP, "_rl_remote", False):
        return
    spawn0 = HP._spawn
    lock = threading.Lock()
    state: dict[str, Any] = {"u": None}

    def get_fd() -> int | None:
        with lock:
            try:
                if state["u"] is None:
                    u = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    u.connect(uds)
                    state["u"] = u
                u = state["u"]
                u.sendall(f"{wait_s}".encode().ljust(16))
                msg, fds, _, _ = socket.recv_fds(u, 1, 1)
                return fds[0] if fds else None
            except OSError:
                state["u"] = None
                return None

    def _spawn(self) -> None:  # type: ignore[no-untyped-def]
        name = self.cfg.name
        idx = int(name.rsplit("-h", 1)[1]) if "-h" in name else -1
        fd = get_fd() if idx >= local_n and isinstance(self.mux, SP.PosixPipeMux) else None
        if fd is None:
            if idx >= local_n:
                REMOTE_STATS["local_fallback"] += 1
            self._remote = False
            return spawn0(self)
        REMOTE_STATS["remote_spawns"] += 1
        self._remote = True
        gen = self.generation + 1
        mux = self.mux
        os.set_blocking(fd, False)
        wfd = os.dup(fd)
        conn = SP.PosixPipeConn(mux, fd, name, wfd, lambda item: self._dispatch(gen, item), mux.max_bytes)
        mux._conns[fd] = conn
        mux._ep.register(fd, mux._in)
        self._proc = _SockProc(conn)
        self._conn = conn
        self._q = __import__("queue").Queue()
        self.generation = gen
        self._threads = []
        self._finalizer = weakref.finalize(self, lambda: None)
        self._fresh = True
        self._logger.info("--- remote host on fd %d", fd)

    def _write(self, conn, message):  # type: ignore[no-untyped-def]
        view = memoryview(message)
        while view:
            try:
                view = view[os.write(conn.handle, view):]
            except BlockingIOError:
                select.select([], [conn.handle], [], 5.0)
    HP._spawn = _spawn
    SP.PosixPipeMux._write = _write
    HP._rl_remote = True
    logging.getLogger(__name__).info("remote hosts: index >= %d via %s", local_n, uds)


# --------------------------------------------------------------------------- sim node
def sim_main(a: argparse.Namespace) -> int:
    run = Path(a.run_dir).resolve()
    opts = json.loads((run / "rl.json").read_text())
    from . import paths
    paths.setup()
    from . import patches
    patches.apply(dict(opts, fast_extract=False))  # host env (SPIREHOST_* switches) exactly as on an actor node
    from spire.host import _host_preexec, real_host_spec
    d = paths.localize(json.loads((run / "rl_config.json").read_text()))
    sec = d["hosts"]
    spec = real_host_spec(sec.get("real_config") or None)
    cmd = list(spec.command_with(*sec.get("extra_args", [])))
    env = dict(spec.process_env() or os.environ)
    while not (run / TOKEN_FILE).exists():  # created by the first broker (agent) of the run
        if (run / "STOP").exists() or (run / "FINISHED.json").exists():
            return 0
        time.sleep(15)
    tok = token(run)
    stop = threading.Event()
    counters = {"hosts": 0, "busy": 0, "refused": 0, "errors": 0}
    clock = threading.Lock()
    logdir = Path(a.log_dir or f"{os.environ.get('RL_TMP', '/tmp')}/{os.environ.get('USER', 'u')}-sim")
    logdir.mkdir(parents=True, exist_ok=True)

    def brokers() -> list[dict[str, Any]]:
        out = []
        for p in (run / "sims").glob("*.json"):
            try:
                b = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            if time.time() - b.get("time", 0) < 60:
                out.append(b)
        return out

    def slot(i: int) -> None:
        rng = random.Random(i * 7919 + os.getpid())
        back = 1.0
        while not stop.is_set():
            bs = [b for b in brokers() if b.get("want", 1) > 0] or brokers()
            if not bs:
                stop.wait(5 + rng.random() * 5)
                continue
            b = rng.choice(bs)
            try:
                s = socket.create_connection((b["addr"], b["port"]), timeout=10)
                s.sendall(tok + b"\n")
                ok = s.recv(1)
            except OSError:
                with clock:
                    counters["errors"] += 1
                stop.wait(back + rng.random())
                back = min(30.0, back * 2)
                continue
            if ok != b"K":
                s.close()
                with clock:
                    counters["refused"] += 1
                stop.wait(back + rng.random())
                back = min(30.0, back * 2)
                continue
            back = 1.0
            s.settimeout(None)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with open(logdir / f"slot{i:03d}.stderr.log", "ab") as err:
                p = subprocess.Popen(cmd, stdin=s.fileno(), stdout=s.fileno(), stderr=err, env=env,
                                     preexec_fn=_host_preexec())
                s.close()
                with clock:
                    counters["hosts"] += 1
                    counters["busy"] += 1
                p.wait()
                with clock:
                    counters["busy"] -= 1
        return

    ths = [threading.Thread(target=slot, args=(i,), daemon=True) for i in range(a.slots)]
    for k, t in enumerate(ths):
        t.start()
        if k % 8 == 7:
            time.sleep(1.0)  # staggered host start-up
    import signal
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    t0 = time.time()
    while not stop.is_set() and not (run / "STOP").exists() and not (run / "FINISHED.json").exists():
        stop.wait(60)
        with clock:
            _log(f"up {time.time() - t0:.0f}s {counters} brokers={len(brokers())}")
    stop.set()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sim")
    s.add_argument("run_dir")
    s.add_argument("--slots", type=int, default=0, help="host slots (default: 1.5 x CPUs)")
    s.add_argument("--log-dir", default="")
    a = ap.parse_args(argv)
    if a.slots <= 0:
        a.slots = int(1.5 * len(os.sched_getaffinity(0)))
    return sim_main(a)


if __name__ == "__main__":
    sys.exit(main())
