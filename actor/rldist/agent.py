"""Node agent: runs spire actor processes on this node and streams their segments to the learner's gateway.

    python -m rldist.agent --run-dir RUNS/x [--gpus 0,1|cpu] [--actors-per-gpu K] [--cpus-per-actor C]

Sizing (per node, from what this process may use): actors = min(GPUs x actors_per_gpu, CPUs / cpus_per_actor);
envs per actor = --max-envs, capped by memory (host_mb per game host). See Agent.plan.
Each actor is one spire.train.actor_main process (unchanged) bound to one GPU, writing into a local shared-memory
ring; the agent copies blobs out of the rings and sends them over TCP. Weights arrive over TCP and are written to the
node-local run directory the actors poll (spire's FileWeightSource protocol). While no learner is reachable the
actors are throttled (backlog = inf), their hosts stay up; a new learner_id restarts the actor processes.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import pickle
import queue
import shutil
import signal
import socket
import subprocess
import threading
import time
from multiprocessing.connection import wait
from pathlib import Path
from typing import Any

from . import paths

paths.setup()

import numpy as np  # noqa: E402

from spire.ipc import ShmRing  # noqa: E402

from . import entries, wire  # noqa: E402
import fcagent  # noqa: E402
import fastctl  # noqa: E402

PAUSE = 1 << 40
CLK = os.sysconf("SC_CLK_TCK")
PAGE = os.sysconf("SC_PAGE_SIZE")


def log(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), "[agent]", *a, flush=True)


def tree_usage(root: int) -> tuple[dict[int, float], float, int]:
    """({pid: cpu seconds}, rss GiB, processes) of ``root`` and all its descendants."""
    stats: dict[int, tuple[int, float, int]] = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                s = f.read()
        except OSError:
            continue
        rest = s[s.rfind(")") + 2:].split()
        stats[int(d)] = (int(rest[1]), (int(rest[11]) + int(rest[12])) / CLK, int(rest[21]) * PAGE)
    kids: dict[int, list[int]] = {}
    for pid, (pp, _, _) in stats.items():
        kids.setdefault(pp, []).append(pid)
    cpu: dict[int, float] = {}
    rss = 0.0
    todo = [root]
    while todo:
        p = todo.pop()
        if p in stats:
            cpu[p] = stats[p][1]
            rss += stats[p][2]
        todo.extend(kids.get(p, []))
    return cpu, rss / 2**30, len(cpu)


def cpu_delta(prev: dict[int, float], cur: dict[int, float]) -> float:
    """CPU seconds used between two samples by the processes alive at the second (new ones: since birth)."""
    return sum(v - prev.get(p, 0.0) for p, v in cur.items() if v >= prev.get(p, 0.0))


def gpu_query() -> list[dict[str, Any]]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    rows = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 4:
            rows.append({"i": int(p[0]), "name": p[1], "util": float(p[2]), "mem_mb": float(p[3])})
    return rows


import hashlib  # noqa: E402

HOST = "stock"  # name of the game host in version reports


class GpuSampler:
    """nvidia-smi every `period` s in a daemon thread; window() -> per-GPU mean util / max mem since the last call
    (nodes.jsonl: "util" is the window mean, "util_now" the last sample, "util_n" the samples in the window)."""

    def __init__(self, period: float = 2.0) -> None:
        import threading
        self.lock = threading.Lock()
        self.acc: dict[int, list] = {}
        self.last: list[dict[str, Any]] = []
        self.period = period
        threading.Thread(target=self._loop, daemon=True, name="gpu-sampler").start()

    def _loop(self) -> None:
        while True:
            rows = gpu_query()
            with self.lock:
                self.last = rows
                for r in rows:
                    a = self.acc.setdefault(r["i"], [r["name"], 0.0, 0, 0.0])
                    a[1] += r["util"]
                    a[2] += 1
                    a[3] = max(a[3], r["mem_mb"])
            time.sleep(self.period)

    def window(self) -> list[dict[str, Any]]:
        with self.lock:
            acc, self.acc = self.acc, {}
            now_ = {r["i"]: r["util"] for r in self.last}
        return [{"i": i, "name": a[0], "util": round(a[1] / a[2], 1), "mem_mb": a[3], "util_now": now_.get(i),
                 "util_n": a[2]} for i, a in sorted(acc.items()) if a[2]]


def mem_limit_gb() -> float:
    m = os.environ.get("RL_MEM_MB")
    if m:
        return float(m) / 1024
    for p in ("/sys/fs/cgroup/memory.max",):
        try:
            v = Path(p).read_text().strip()
            if v.isdigit():
                return int(v) / 2**30
        except OSError:
            pass
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 2**20
    return 64.0


class ActorProc:
    def __init__(self, slot: int, gpu: int, owner: ShmRing, rx: Any, tx: Any, spec: Any) -> None:
        self.slot, self.gpu, self.owner, self.rx, self.tx, self.spec = slot, gpu, owner, rx, tx, spec
        self.proc: Any = None
        self.incarnation = 0
        self.beat: Any = None
        self.started = 0.0


class Agent:
    def __init__(self, a: argparse.Namespace) -> None:
        self.a = a
        self.rdir = Path(a.run_dir).resolve()
        self.ctx = mp.get_context("spawn")
        if a.gpus == "cpu":  # tests: CPU inference
            self.gpus = [-1]
        else:
            self.gpus = [int(x) for x in a.gpus.split(",")] if a.gpus else list(range(_n_visible_gpus()))
        assert self.gpus, "no GPU visible"
        self.cpus = a.cpus or len(os.sched_getaffinity(0))
        self.mem_gb = a.mem_gb or mem_limit_gb()
        self.n_actors, self.envs = self.plan()
        job = os.environ.get("RL_JOB_ID", str(os.getpid()))
        self.local = Path(a.local_dir or f"{os.environ.get('RL_TMP', '/tmp')}/{os.environ.get('USER', 'u')}-rl") / f"agent-{job}-{os.getpid()}"
        self.local.mkdir(parents=True, exist_ok=True)
        self.broker = None
        if a.remote_envs > 0:  # disaggregated sim: extra envs per actor on CPU-only sim nodes (rldist.remote)
            from . import remote
            self.broker = remote.Broker(self.rdir, f"{socket.gethostname()}-{job}-{os.getpid()}",
                                        self.local / "sim.sock", pool_max=a.remote_pool)
            os.environ["RL_SIM_BROKER"] = str(self.local / "sim.sock")
            os.environ["RL_SIM_LOCAL"] = str(self.envs)
            self.envs += a.remote_envs
            log(f"sim broker on port {self.broker.port}: envs {self.envs - a.remote_envs} local + "
                f"{a.remote_envs} remote-preferred per actor")
        self.host = socket.gethostname()
        self.job = job
        self.backlog = self.ctx.Value("q", PAUSE, lock=False)
        self.msg_q = self.ctx.Queue()
        self.stop_ev: Any = None
        self.actors: list[ActorProc] = []
        self.alock = threading.Lock()
        self.out_q: queue.Queue[bytes] = queue.Queue(maxsize=a.queue_segments)
        self.chan: wire.Channel | None = None
        self.connected = threading.Event()
        self.exit = threading.Event()
        self.learner_id: str | None = None
        self.welcome: dict[str, Any] = {}
        self.weights_version = -1
        self.dropped = 0
        self.sent_segments = 0
        self.actor_restarts = 0
        # (time, decisions, seconds, throttled_s, inference FLOPs, padded tokens, real tokens)
        self.reports: list[tuple[float, int, float, float, float, int, int]] = []
        self.rlock = threading.Lock()
        self.last_connected = time.time()
        self.fc = fcagent.Side(self, HOST)

    # ---------------------------------------------------------------- sizing
    def plan(self) -> tuple[int, int]:
        """Actors are the unit of parallelism: each is one Python loop (tokenize -> GPU forward -> sample) over its
        envs. So: as many actors as the CPUs carry (cpus_per_actor), at most actors_per_gpu per GPU (MPS shares the GPU between them), each with
        max_envs hosts (enough to keep its batch full while hosts step), capped by memory."""
        a = self.a
        n = max(1, min(len(self.gpus) * a.actors_per_gpu, int(self.cpus // a.cpus_per_actor)))
        if a.actors:
            n = a.actors
        e_mem = int((self.mem_gb * 0.85 - n * a.actor_gb) * 1024 / a.host_mb / n)
        e = max(1, min(a.max_envs, e_mem))
        if a.envs:
            e = a.envs
        log(f"plan: cpus={self.cpus} gpus={self.gpus} mem={self.mem_gb:.0f}G -> actors={n} envs/actor={e} "
            f"(mem cap {e_mem})")
        return n, e

    # ---------------------------------------------------------------- actors
    def _cfg_for(self, ap: ActorProc) -> dict[str, Any]:
        d = paths.localize(copy.deepcopy(self.welcome["cfg_d"]))
        for name, env in (("max_pending_steps", "RL_MAX_PENDING_STEPS"), ("segment_len", "RL_SEGMENT_LEN")):
            if os.environ.get(env):  # actor-side override of the learner's value: when finished segments leave the actor
                d["rollout"][name] = int(os.environ[env])
        d["run_root"] = str(self.local)
        if os.environ.get("RL_BEH_MAXP", "1") == "1" and d["learner"]["confident_keep"] < 1.0:
            d["learner"]["confident_unbiased_mode"] = "state_only"  # in an actor this only switches the recording on
        if os.environ.get("RL_HOST_CONFIG"):  # this machine's own host file
            d["hosts"]["real_config"] = os.environ["RL_HOST_CONFIG"]
        d["actor"]["devices"] = [f"cuda:{ap.gpu}" if ap.gpu >= 0 else "cpu"]
        if ap.gpu < 0:  # CPU inference (GPU-less nodes, small students): no CUDA graphs
            d["actor"]["use_graphs"] = False
            d["actor"]["device"] = "cpu"
        d["actor"]["actors"] = self.n_actors
        d["hosts"]["envs_per_actor"] = self.envs
        return d

    def _spawn(self, ap: ActorProc) -> None:
        ap.beat = self.ctx.Value("d", time.time(), lock=False)
        ap.proc = self.ctx.Process(target=entries.actor_entry,
                                   args=(dict(self.welcome["opts"], fast_extract=self.a.fast_extract, native=self.a.native, _fc=self.fc.shm),
                                         self._cfg_for(ap), ap.slot, ap.incarnation,
                                         (ap.spec, ap.tx), self.msg_q, self.stop_ev, ap.beat, self.backlog),
                                   name=f"actor{ap.slot}")
        ap.proc.start()
        ap.started = time.monotonic()

    def stop_actors(self, timeout: float = 90.0) -> None:
        with self.alock:
            actors, self.actors = self.actors, []
        if not actors:
            return
        self.stop_ev.set()
        deadline = time.monotonic() + timeout
        for ap in actors:
            if ap.proc is None:
                ap.owner.close()
                continue
            ap.proc.join(max(0.1, deadline - time.monotonic()))
            if ap.proc.is_alive():
                ap.proc.kill()
                ap.proc.join(5)
            ap.owner.close()
        for p in getattr(self, "servers", []):
            p.join(10)
            if p.is_alive():
                p.kill()
        self.servers = []

    def start_actors(self) -> None:
        c = self.welcome["cfg_d"]
        log(f"effective reward gamma {c['ppo']['gae']['gamma']} (ppo.gae.gamma; rewards.gamma {c['rewards']['gamma']} is not used), "
            f"max probability recorded as beh_maxp: {os.environ.get('RL_BEH_MAXP', '1') == '1' and c['learner']['confident_keep'] < 1.0}")
        run_dir = self.local / self.welcome["cfg_d"]["run_name"]
        w = run_dir / "weights"
        if w.exists():
            shutil.rmtree(w)
        w.mkdir(parents=True)
        self.weights_version = -1
        self._sync_sampling(run_dir, force=True)
        self.stop_ev = self.ctx.Event()
        shm_mb = int(self.welcome["cfg_d"].get("shm_mb", 256))
        actors = []
        for i in range(self.n_actors):
            owner, spec = ShmRing.create(shm_mb << 20)
            rx, tx = self.ctx.Pipe(duplex=False)
            ap = ActorProc(self.welcome["slot_base"] + i, self.gpus[i % len(self.gpus)], owner, rx, tx, spec)
            actors.append(ap)
        with self.alock:
            self.actors = actors
        stop_ev = self.stop_ev
        self._start_servers(run_dir)

        def spawner() -> None:  # staggered: host start-up is CPU-heavy and collapses when all start at once
            for k, ap in enumerate(actors):
                if stop_ev.is_set():
                    return
                with self.alock:
                    if ap in self.actors:
                        self._spawn(ap)
                if k + 1 < len(actors):
                    time.sleep(self.a.stagger)
        threading.Thread(target=spawner, daemon=True, name="spawner").start()
        log(f"started {len(actors)} actors x {self.envs} envs, slots {actors[0].slot}..{actors[-1].slot}")

    # ---------------------------------------------------------------- shared inference servers (RL_INFER_SERVER=1)
    def _start_servers(self, run_dir: Path) -> None:
        self.servers: list[Any] = []
        if os.environ.get("RL_INFER_SERVER", "0") != "1" or self.gpus[0] < 0:
            return
        from . import inferd
        dirs = []
        per = int(os.environ.get("RL_INFER_SERVERS", "1"))  # per GPU: launches of several servers overlap on it (MPS)
        for k, g in enumerate([g for _ in range(per) for g in self.gpus]):
            d = self.local / f"infer{k}-{time.time_ns()}"
            d.mkdir()
            dirs.append(str(d))
            cfg = paths.localize(copy.deepcopy(self.welcome["cfg_d"]))
            cfg["run_root"] = str(self.local)
            p = self.ctx.Process(target=inferd.server_entry, name=f"infer{k}",
                                 args=(dict(self.welcome["opts"], fast_extract=self.a.fast_extract, native=self.a.native),
                                       cfg, g, str(d), self.stop_ev))
            p.start()
            self.servers.append(p)
        os.environ["RL_INFER_DIR"] = "|".join(dirs)

    def _servers_ok(self) -> bool:
        return all(p.is_alive() for p in getattr(self, "servers", []))

    def _sync_sampling(self, run_dir: Path, force: bool = False) -> None:
        dst = run_dir / "sampling.active.json"
        try:
            # newest version in sampling.d (train.SamplingWeights); the single file is the old layout
            name, b = self.fc.sampling(self.rdir, None if force or not dst.exists() else getattr(self, "_sampling_src", None), 6 if force else 1)
            if b is not None:
                tmp = dst.with_suffix(".tmp")
                tmp.write_bytes(b)
                os.replace(tmp, dst)
                self._sampling_src = name
        except OSError:
            pass

    def watchdog(self) -> None:
        t_samp = time.monotonic()
        while not self.exit.is_set():
            time.sleep(2.0)
            if not self.welcome:
                continue
            hb = float(self.welcome["cfg_d"].get("heartbeat_timeout_s", 900))
            if not self._servers_ok() and not self.stop_ev.is_set():
                log("inference server died: restarting it and the actors")
                self.actor_restarts += 1
                self.stop_actors()
                time.sleep(5)
                self.start_actors()
                continue
            with self.alock:
                actors = list(self.actors)
            for ap in actors:
                if ap.proc is None:
                    continue
                hung = time.time() - ap.beat.value > hb and time.monotonic() - ap.started > hb
                if ap.proc.is_alive() and not hung:
                    continue
                if self.stop_ev.is_set():
                    continue
                reason = "heartbeat" if ap.proc.is_alive() else f"exit {ap.proc.exitcode}"
                if ap.proc.is_alive():
                    ap.proc.kill()
                ap.proc.join(10)
                self.actor_restarts += 1
                ap.incarnation += 1
                log(f"actor {ap.slot} died ({reason}); restart #{ap.incarnation}")
                time.sleep(min(60, 2 * ap.incarnation))
                with self.alock:
                    if ap in self.actors:
                        self._spawn(ap)
            if time.monotonic() - t_samp > 30 and self.welcome:
                t_samp = time.monotonic()
                self._sync_sampling(self.local / self.welcome["cfg_d"]["run_name"])

    # ---------------------------------------------------------------- data path
    def drain(self) -> None:
        """Local shm rings -> outgoing queue (dropped while no learner is connected)."""
        while not self.exit.is_set():
            with self.alock:
                by_conn = {ap.rx: ap for ap in self.actors}
            if not by_conn:
                time.sleep(0.2)
                continue
            for conn in wait(list(by_conn), timeout=0.2):
                ap = by_conn[conn]
                try:
                    while conn.poll():
                        start, n = conn.recv()
                        ring = ap.owner
                        p = start % ring.capacity
                        blob = np.frombuffer(ring.data, np.uint8, n, p).tobytes()
                        ring.ctr[1] = start + n
                        if not self.connected.is_set():
                            self.dropped += 1
                            continue
                        try:  # never stall the actors for long: a learner that cannot keep up loses segments
                            self.out_q.put(blob, timeout=2.0)
                        except queue.Full:
                            self.dropped += 1
                except Exception:  # noqa: BLE001 - a ring closed under us (actors restarting)
                    continue

    def sender(self) -> None:
        while not self.exit.is_set():
            try:
                blob = self.out_q.get(timeout=0.5)
            except queue.Empty:
                continue
            chan = self.chan
            if chan is None or not self.connected.is_set():
                self.dropped += 1
                continue
            try:
                chan.send(wire.SEG, blob)
                self.sent_segments += 1
            except OSError:
                self._disconnect()

    def forward_msgs(self) -> None:
        batch: list[Any] = []
        t_last = time.monotonic()
        while not self.exit.is_set():
            try:
                m = self.msg_q.get(timeout=0.25)
                kind, slot, payload = m
                if kind == "actor":
                    with self.rlock:
                        inf = payload.get("infer") or {}
                        self.reports.append((time.time(), int(payload.get("decisions", 0)),
                                             float(payload.get("seconds", 0.0)), float(payload.get("throttled_s", 0.0)),
                                             float(inf.get("flops", 0.0)), int(inf.get("tokens_pad", 0)),
                                             int(inf.get("tokens_real", 0))))
                batch.append(m)
            except queue.Empty:
                pass
            except (EOFError, OSError):
                time.sleep(0.25)
            if batch and (time.monotonic() - t_last > 0.5 or len(batch) > 500):
                t_last = time.monotonic()
                chan = self.chan
                if chan is not None and self.connected.is_set():
                    try:
                        chan.send(wire.MSG, pickle.dumps(batch, protocol=pickle.HIGHEST_PROTOCOL))
                    except OSError:
                        self._disconnect()
                batch = []  # reports of a disconnected period are not replayed

    def status(self) -> None:
        gpu_sampler = GpuSampler()
        cpu0, _, _ = tree_usage(os.getpid())
        t0 = time.time()
        while not self.exit.wait(self.a.status_interval):
            cpu1, rss, nproc = tree_usage(os.getpid())
            t1 = time.time()
            with self.rlock:
                recent = [r for r in self.reports if r[0] > t1 - 60]
                self.reports = recent
            win = min(60.0, t1 - t0) if recent else 1.0
            dec = sum(r[1] for r in recent if r[0] > t1 - win)
            gpus = gpu_sampler.window() or gpu_query()
            st = {"actors": len(self.actors), "envs": self.envs, "envs_total": len(self.actors) * self.envs,
                  "sim": (None if self.broker is None else {"pool": self.broker.pool.qsize(), "handed": self.broker.handed,
                                                            "refused": self.broker.refused}),
                  "cpus": self.cpus, "gpus": len(self.gpus), "decisions_per_s": round(dec / max(win, 1e-6), 1),
                  "cpu_used": round(cpu_delta(cpu0, cpu1) / max(t1 - t0, 1e-6), 2),
                  "cpu_frac": round(cpu_delta(cpu0, cpu1) / max(t1 - t0, 1e-6) / self.cpus, 3),
                  "rss_gb": round(rss, 1), "procs": nproc, "weights_version": self.weights_version,
                  "sent_segments": self.sent_segments, "dropped": self.dropped,
                  "actor_restarts": self.actor_restarts,
                  "throttled_frac": round(sum(r[3] for r in recent) / max(1e-6, sum(r[2] for r in recent)), 3),
                  "gpu": gpus}
            # inference MFU over the window: measured padded-token FLOPs (spire.actor TorchPolicy counters)
            # against the dense BF16 peak of this host's GPUs
            rw = [r for r in recent if r[0] > t1 - win]
            fl, tpad, treal = sum(r[4] for r in rw), sum(r[5] for r in rw), sum(r[6] for r in rw)
            st["infer_tflops"] = round(fl / max(win, 1e-6) / 1e12, 3)
            st["tokens_per_decision"] = round(treal / dec, 2) if dec else None
            st["tokens_pad_per_decision"] = round(tpad / dec, 2) if dec else None
            try:
                from spire.mfu import peak_by_name
                peaks = [peak_by_name(g.get("name", ""))[0] for g in gpus] if gpus else []
                if peaks and all(peaks):
                    st["peak_tflops_per_gpu"] = peaks[0]
                    st["mfu"] = round(st["infer_tflops"] / sum(peaks), 4)  # type: ignore[arg-type]
            except Exception:  # noqa: BLE001
                pass
            st["fc"] = self.fc.status(dec)
            chan = self.chan
            if chan is not None:
                st["net"] = chan.stats()  # cumulative per connection; the dashboard differences consecutive rows
                st["net_conn"] = id(chan)
            cpu0, t0 = cpu1, t1
            if chan is not None and self.connected.is_set():
                try:
                    chan.send(wire.STATUS, json.dumps(st).encode())
                except OSError:
                    self._disconnect()
            log(json.dumps({k: v for k, v in st.items() if k != "gpu"}),
                "gpu", [(g["i"], g["util"], int(g["mem_mb"])) for g in gpus])

    # ---------------------------------------------------------------- control
    def _disconnect(self) -> None:
        if self.connected.is_set():
            log("disconnected")
        self.connected.clear()
        self.backlog.value = PAUSE
        chan, self.chan = self.chan, None
        if chan is not None:
            chan.close()

    def _connect(self) -> wire.Channel | None:
        try:
            rdv = json.loads(self.fc.read(self.rdir / "rendezvous.json") or b"")
        except (OSError, json.JSONDecodeError):
            return None
        for host in rdv["addrs"]:
            try:
                sock = socket.create_connection((host, rdv["port"]), timeout=5)
                sock.settimeout(None)
                wire.tune(sock)
                log(f"connected to {host}:{rdv['port']} (learner {rdv['learner_id']})")
                return wire.Channel(sock)
            except OSError:
                continue
        return None

    def _write_weights(self, payload: bytearray) -> None:
        hl = int.from_bytes(payload[:4], "little")
        head = json.loads(payload[4:4 + hl])
        wdir = self.local / self.welcome["cfg_d"]["run_name"] / "weights"
        name = head["file"]
        tmp = wdir / (name + ".tmp")
        with open(tmp, "wb") as f:
            f.write(memoryview(payload)[4 + hl:])
        os.replace(tmp, wdir / name)
        ptr = wdir / "LATEST.tmp"
        ptr.write_text(json.dumps(head))
        os.replace(ptr, wdir / "LATEST")
        self.weights_version = int(head["version"])
        files = sorted(wdir.glob("acting-*.pt"))
        for old in files[:-3]:
            try:
                old.unlink()
            except OSError:
                pass

    def session(self, chan: wire.Channel) -> None:
        hello = {"host": self.host, "job": self.job, "gpus": len(self.gpus), "cpus": self.cpus,
                 "mem_gb": round(self.mem_gb), "actors": self.n_actors, "envs": self.envs, "fc": self.fc.hello()}
        if self.welcome:  # ask for our slots back: running actors keep their slot ids
            hello["want_slot_base"] = self.welcome["slot_base"]
        chan.send(wire.HELLO, json.dumps(hello).encode())
        kind, payload = chan.recv()
        assert kind == wire.WELCOME
        welcome = pickle.loads(payload)
        hold = False  # a new learner process of the same run: actors keep running, paused until its first weights
        if welcome["learner_id"] != self.learner_id:
            same_run = (bool(self.welcome) and welcome["slot_base"] == self.welcome["slot_base"]
                        and welcome["cfg_d"].get("run_name") == self.welcome["cfg_d"].get("run_name")
                        and self.actors_alive())
            if same_run:
                log(f"new learner {welcome['learner_id']} (was {self.learner_id}), same slots: actors kept, "
                    f"paused until its weights (restart only on a version rollback)")
                hold = True
                self.backlog.value = PAUSE
            else:
                log(f"new learner {welcome['learner_id']} (was {self.learner_id}): (re)starting actors")
                self.stop_actors()
                self.welcome = welcome
                self._clear_out_q()
                self.start_actors()
            self.learner_id = welcome["learner_id"]
        self.chan = chan
        self.connected.set()
        self.last_connected = time.time()
        while not self.exit.is_set():
            kind, payload = chan.recv()
            if kind == wire.WEIGHTS:
                if hold:
                    hl = int.from_bytes(payload[:4], "little")
                    v = int(json.loads(payload[4:4 + hl])["version"])
                    if v < self.weights_version:  # the learner resumed from an older checkpoint
                        log(f"learner weights v{v} < ours v{self.weights_version}: rollback, restarting actors")
                        self.stop_actors()
                        self.welcome = welcome
                        self._clear_out_q()
                        self.start_actors()
                    else:
                        log(f"learner weights v{v} >= ours v{self.weights_version}: actors continue")
                    hold = False
                self._write_weights(payload)
            elif kind == wire.CTRL:
                c = json.loads(payload)
                if "backlog" in c:  # the learner's backlog, or "pause" while our send queue is backed up
                    full = self.out_q.qsize() > 0.75 * self.out_q.maxsize
                    self.backlog.value = PAUSE if (full or hold) else self.fc.backlog(c, welcome)
                self.fc.word(c)
                if c.get("stop"):
                    log(f"learner says stop: {c.get('reason')}")
                    self.exit.set()
            self.last_connected = time.time()

    def _clear_out_q(self) -> None:
        while not self.out_q.empty():  # segments of the old learner's policy versions
            try:
                self.out_q.get_nowait()
            except queue.Empty:
                break

    def actors_alive(self) -> bool:
        return bool(self.actors) and any(a.proc is not None and a.proc.is_alive() for a in self.actors)

    def run(self) -> int:
        for f in (self.drain, self.sender, self.forward_msgs, self.status, self.watchdog):
            threading.Thread(target=f, daemon=True, name=f.__name__).start()
        while not self.exit.is_set():
            if self.fc.stop_file(self.rdir):
                log("STOP file: exit")
                break
            if time.time() - self.last_connected > self.a.idle_exit:
                log(f"no learner for {self.a.idle_exit:.0f} s: exit")
                break
            chan = self._connect()
            if chan is None:
                time.sleep(5)
                continue
            self.chan = chan
            try:
                self.session(chan)
            except (ConnectionError, OSError, AssertionError, EOFError) as e:
                log(f"session ended: {type(e).__name__}: {e}")
            finally:
                self._disconnect()
            time.sleep(2)
        self.exit.set()
        self.stop_actors()
        return self.fc.code


def _n_visible_gpus() -> int:
    v = os.environ.get("CUDA_VISIBLE_DEVICES")
    if v is not None:
        return len([x for x in v.split(",") if x.strip()])
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20).stdout
        return len(out.strip().splitlines())
    except OSError:
        return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--gpus", default="", help="local CUDA indices to use (default: all visible)")
    ap.add_argument("--cpus", type=int, default=0, help="CPUs to use (default: this job's affinity)")
    ap.add_argument("--cpu-list", default="", help="pin the agent and everything it starts to these CPUs (1,2,5)")
    ap.add_argument("--mem-gb", type=float, default=0.0)
    ap.add_argument("--actors", type=int, default=0, help="override the planned actor count")
    ap.add_argument("--envs", type=int, default=0, help="override the planned envs per actor")
    ap.add_argument("--actors-per-gpu", type=int, default=10)
    ap.add_argument("--cpus-per-actor", type=float, default=2.5)
    ap.add_argument("--max-envs", type=int, default=32)
    ap.add_argument("--no-native", dest="native", action="store_false",
                    help="numpy tokenizer instead of the C one (A/B)")
    ap.add_argument("--no-fast-extract", dest="fast_extract", action="store_false",
                    help="plain SpireNet in the actors' CUDA graphs (default: FastExtractor, ~2x)")
    ap.add_argument("--stagger", type=float, default=15.0, help="seconds between actor process starts")
    ap.add_argument("--host-mb", type=float, default=300.0)
    ap.add_argument("--actor-gb", type=float, default=3.0)
    ap.add_argument("--queue-segments", type=int, default=64)
    ap.add_argument("--status-interval", type=float, default=30.0)
    ap.add_argument("--idle-exit", type=float, default=3 * 3600.0)
    ap.add_argument("--local-dir", default="")
    ap.add_argument("--remote-envs", type=int, default=0, help="extra envs per actor served by sim nodes")
    ap.add_argument("--remote-pool", type=int, default=16, help="authenticated idle sim connections to hold")
    a = ap.parse_args(argv)
    if a.cpu_list:
        os.sched_setaffinity(0, {int(x) for x in a.cpu_list.split(",")})
    ag = Agent(a)
    signal.signal(signal.SIGTERM, lambda *_: ag.exit.set())
    signal.signal(signal.SIGINT, lambda *_: ag.exit.set())
    return ag.run()


if __name__ == "__main__":
    raise SystemExit(main())
