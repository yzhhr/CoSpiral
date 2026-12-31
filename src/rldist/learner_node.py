"""Learner node: spire's Supervisor + learner process, with a TCP gateway in place of local actors.

    python -m rldist.learner_node --run-dir RUNS/x [--port 0] [--lanes 4] [--max-updates N] [--duration S]

* First start: builds <run>/ckpt/init.pt from the run's init checkpoint (teacher EMA or distilled student) and resumes
  from it; later starts (any restart) resume from <run>/ckpt/latest.pt.
* <run>/weights is a symlink to node-local storage (the learner publishes every update; never into the shared directory); the gateway
  pushes each new version to the agents over TCP.
* <run>/rendezvous.json = {host, addrs, port, learner_id}: agents poll it and (re)connect. Agents keep their game
  hosts alive across learner restarts and restart only their actor processes when learner_id changes.
* Per-node throughput (decisions/s, CPU / GPU use, bytes) goes to <run>/nodes.jsonl.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing as mp
import os
import pickle
import queue
import shutil
import signal
import socket
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from . import paths

paths.setup()

import torch  # noqa: E402

import fastctl  # noqa: E402
import gate  # noqa: E402

import spire.train as T  # noqa: E402
from spire.ipc import ShmRing  # noqa: E402

from . import entries, patches, wire  # noqa: E402


# --------------------------------------------------------------------------- init checkpoint

def make_init_checkpoint(cfg: Any, opts: dict[str, Any], out: Path) -> None:
    """A spire learner checkpoint (format 1) whose online and EMA weights are the init source's, fresh optimizer."""
    os.environ["RL_V2_ROLE"] = "init"
    patches.apply(opts)
    del os.environ["RL_V2_ROLE"]
    from spire.learner import Learner
    from spire.tokenize import Tokenizer
    vocab, catalog = T.load_vocab(cfg)
    tok = Tokenizer(vocab, cfg.tokenizer)
    net = T.build_net(cfg, tok, catalog)
    src = torch.load(opts["init"], map_location="cpu", weights_only=False)
    state = src["state"] if opts["kind"] == "student" else src["ema"]
    missing, unexpected = net.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"init weights do not fit the run's network: missing {missing[:8]} unexpected {unexpected[:8]}")
    lr = Learner(net, tok, cfg.ppo, device="cpu", fast=False, graphs=False, acting_weights=cfg.learner.acting_weights)
    lr.ema.load_state_dict(lr.model.state_dict())
    lr.ema_steps = 1 << 30  # EMA warm-up is over: the init weights are already an EMA
    if opts["kind"] == "teacher" and "ret_moments" in src:
        lr.ret_moments.load(src["ret_moments"])
    out.parent.mkdir(parents=True, exist_ok=True)
    lr.save(out, extra=T.checkpoint_extra(cfg, vocab, catalog))


# --------------------------------------------------------------------------- gateway

def table_of(blob: Any) -> Any:
    """segment header; card_table: hash made by rowexp.encode of the actor package, pkg: its package, both missing in older ones"""
    n = int.from_bytes(bytes(blob[:4]), "little")
    return json.loads(bytes(blob[4:4 + n]))


def put_blob(ring: ShmRing, blob: bytes | bytearray, stop: threading.Event) -> bool:
    """ShmRing.put for an already encoded (8-byte padded) segment blob; blocks while the ring is full."""
    n = len(blob)
    cap = ring.capacity
    if n > cap:
        raise ValueError(f"segment blob of {n} bytes exceeds the lane capacity {cap}")
    head = int(ring.ctr[0])
    pos = head % cap
    start = head + (cap - pos if pos + n > cap else 0)
    while start + n - int(ring.ctr[1]) > cap:
        if stop.is_set():
            return False
        time.sleep(0.001)
    p = start % cap
    ring.data[p:p + n] = blob
    ring.ctr[0] = start + n
    assert ring.conn is not None
    ring.conn.send((start, n))
    return True


@dataclasses.dataclass
class Node:
    nid: int
    chan: wire.Channel
    addr: str
    hello: dict[str, Any]
    slot_base: int
    connected: float = dataclasses.field(default_factory=time.time)
    segments: int = 0
    seg_bytes: int = 0
    status: dict[str, Any] = dataclasses.field(default_factory=dict)
    alive: bool = True
    weights_sent: int = -1


class Gateway:
    SLOTS_PER_NODE = 256

    def __init__(self, run_dir: Path, cfg_d: dict[str, Any], opts: dict[str, Any], lanes: list[ShmRing],
                 backlog: Any, port: int, metrics: Any) -> None:
        self.run_dir, self.cfg_d, self.opts, self.lanes, self.backlog = run_dir, cfg_d, opts, lanes, backlog
        self.metrics = metrics
        self.card_table = T.load_vocab(T.build(T.TrainConfig, cfg_d))[1].hash
        self.refused: dict[str, int] = {}  # card table of refused segments -> segments
        self.fc = gate.Gate(self)
        print(f"[card table] gateway takes only segments made with {self.card_table}", flush=True)
        self.lane_locks = [threading.Lock() for _ in lanes]
        self.msgs: queue.Queue[tuple[str, int, dict[str, Any]]] = queue.Queue()
        self.stop = threading.Event()
        self.learner_id = uuid.uuid4().hex[:12]
        self.nodes: dict[int, Node] = {}
        self.lock = threading.Lock()
        # node ids of earlier learner processes of this run (nodes.jsonl) are not handed to new nodes: a returning
        # node asks for its own (want_slot_base) and keeps its running actors
        self.next_nid = 0
        try:
            with open(self.run_dir / "nodes.jsonl", "rb") as fh:
                start = max(0, fh.seek(0, 2) - (1 << 20))
                fh.seek(start)
                for line in fh.read().splitlines()[1 if start else 0:]:
                    try:
                        self.next_nid = max(self.next_nid, int(json.loads(line)["nid"]) + 1)
                    except (ValueError, KeyError, TypeError):
                        pass
        except FileNotFoundError:
            pass
        self.weights: tuple[int, str, bytes] | None = None
        self.wcond = threading.Condition()
        self.nodes_log = open(run_dir / "nodes.jsonl", "a", buffering=1)
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("0.0.0.0", port))
        self.srv.listen(64)
        self.port = self.srv.getsockname()[1]
        self.threads = [threading.Thread(target=f, daemon=True, name=n) for f, n in
                        ((self._accept, "gw-accept"), (self._watch_weights, "gw-weights"),
                         (self._ctrl, "gw-ctrl"), (self._curriculum, "gw-curriculum"))]

    def start(self) -> None:
        self.fc.start()
        for t in self.threads:
            t.start()
        host = socket.gethostname()
        addrs = [os.environ.get("RL_RDV_HOST", "")] if os.environ.get("RL_RDV_HOST") else []
        addrs += [host]
        try:
            addrs.append(socket.gethostbyname(host))
        except OSError:
            pass
        rdv = {"host": host, "addrs": addrs, "port": self.port, "learner_id": self.learner_id, "pid": os.getpid(),
               "job": os.environ.get("RL_JOB_ID", ""), "time": time.time()}
        tmp = self.run_dir / "rendezvous.json.tmp"
        tmp.write_text(json.dumps(rdv))
        os.replace(tmp, self.run_dir / "rendezvous.json")
        self.metrics.emit("event", what="gateway", **rdv)

    # ---------------------------------------------------------------- connections
    def _accept(self) -> None:
        while not self.stop.is_set():
            try:
                sock, addr = self.srv.accept()
            except OSError:
                return
            wire.tune(sock)
            threading.Thread(target=self._serve, args=(sock, addr), daemon=True, name=f"gw-{addr[0]}").start()

    def _serve(self, sock: socket.socket, addr: Any) -> None:
        chan = wire.Channel(sock)
        node: Node | None = None
        try:
            kind, payload = chan.recv()
            assert kind == wire.HELLO, kind
            hello = json.loads(payload)
            with self.lock:
                want = hello.get("want_slot_base")  # a node that served an earlier learner process of this run
                if (isinstance(want, int) and want % self.SLOTS_PER_NODE == 0
                        and want // self.SLOTS_PER_NODE not in self.nodes):
                    nid = want // self.SLOTS_PER_NODE  # keeps its slot ids: its running actors continue
                    self.next_nid = max(self.next_nid, nid + 1)
                else:
                    nid = self.next_nid
                    while nid in self.nodes:
                        nid += 1
                    self.next_nid = nid + 1
                node = Node(nid, chan, f"{addr[0]}:{addr[1]}", hello, slot_base=nid * self.SLOTS_PER_NODE)
                self.nodes[nid] = node
            chan.send_obj(wire.WELCOME, {"cfg_d": self.cfg_d, "slot_base": node.slot_base, "nid": nid,
                                          "learner_id": self.learner_id, "opts": self.opts})
            self.metrics.emit("event", what="node_join", nid=nid, addr=node.addr, slot_base=node.slot_base, **hello)
            threading.Thread(target=self._send_weights, args=(node,), daemon=True, name=f"gw-w{nid}").start()
            lane = nid % len(self.lanes)
            while not self.stop.is_set():
                kind, payload = chan.recv()
                if kind == wire.SEG:
                    head = table_of(payload)
                    tab = head.get("card_table")
                    if tab != self.card_table:  # rows and actions of another card table are never trained on
                        with self.lock:
                            k = self.refused[str(tab)] = self.refused.get(str(tab), 0) + 1
                        if k in (1, 10, 100) or k % 1000 == 0:
                            print(f"[card table] ALARM refused {k} segments with table {tab}, ours is {self.card_table}: node {hello.get('host')} job {hello.get('job')}", flush=True)
                            self.metrics.emit("event", what="card_table_refused", table=str(tab), ours=self.card_table, segments=k, host=hello.get("host"), job=hello.get("job"))
                        continue
                    if not self.fc.admit(node, head):
                        continue
                    with self.lane_locks[lane]:
                        if not put_blob(self.lanes[lane], payload, self.stop):
                            break
                    node.segments += 1
                    node.seg_bytes += len(payload)
                elif kind == wire.MSG:
                    for m in pickle.loads(payload):
                        self.msgs.put(m)
                elif kind == wire.STATUS:
                    node.status = json.loads(payload)
                    self.fc.seen(node)
                    rec = {"t": round(time.time(), 1), "nid": nid, "addr": node.addr, "host": hello.get("host"),
                           "job": hello.get("job"), "segments": node.segments, "seg_mb": round(node.seg_bytes / 2**20, 1),
                           **node.status, "lnet": chan.stats(), "learner_host": socket.gethostname()}
                    self.nodes_log.write(json.dumps(rec) + "\n")
                elif kind == wire.BYE:
                    break
        except (ConnectionError, OSError, EOFError, AssertionError, json.JSONDecodeError) as e:
            if node is not None:
                self.metrics.emit("event", what="node_error", nid=node.nid, error=f"{type(e).__name__}: {e}"[:300])
        finally:
            if node is not None:
                node.alive = False
                with self.lock:
                    self.nodes.pop(node.nid, None)
                with self.wcond:
                    self.wcond.notify_all()
                self.metrics.emit("event", what="node_leave", nid=node.nid, addr=node.addr, segments=node.segments)
            chan.close()

    def _send_weights(self, node: Node) -> None:
        """Push the newest published weights to one node (intermediate versions are skipped when it lags)."""
        try:
            while node.alive and not self.stop.is_set():
                with self.wcond:
                    self.wcond.wait_for(lambda: self.stop.is_set() or not node.alive or
                                        (self.weights is not None and self.weights[0] != node.weights_sent), 1.0)
                    w = self.weights
                if w is None or w[0] == node.weights_sent or not node.alive:
                    continue
                version, name, data = w
                head = json.dumps({"version": version, "file": name}).encode()
                node.chan.send(wire.WEIGHTS, len(head).to_bytes(4, "little") + head + data)
                node.weights_sent = version
        except (ConnectionError, OSError):
            node.alive = False

    def _watch_weights(self) -> None:
        wdir = self.run_dir / "weights"
        last = None
        while not self.stop.is_set():
            try:
                ptr = json.loads((wdir / "LATEST").read_text())
                if ptr["version"] != last:
                    data = (wdir / ptr["file"]).read_bytes()
                    last = ptr["version"]
                    with self.wcond:
                        self.weights = (int(ptr["version"]), ptr["file"], data)
                        self.wcond.notify_all()
            except (FileNotFoundError, json.JSONDecodeError, KeyError):
                pass
            time.sleep(0.1)

    def _curriculum(self) -> None:
        """Stage-3 player-count curriculum (rldist.curriculum): curriculum.json -> sampling.json, every 30 s."""
        from . import curriculum
        last = None
        while not self.stop.is_set():
            try:
                v = self.weights[0] if self.weights is not None else 0
                new = curriculum.apply(self.run_dir, v, last)
                if new is not last and new is not None:
                    self.metrics.emit("event", what="curriculum", update=v, players={str(k): round(x, 4) for k, x in new.items()})
                last = new
            except Exception as e:  # a bad edit must not stop the gateway
                print(f"[gw] curriculum: {e!r}", flush=True)
            self.stop.wait(30.0)

    def _ctrl(self) -> None:
        """Backlog (the actors' back-pressure signal) to every node, 4x per second."""
        while not self.stop.is_set():
            msg = json.dumps({"backlog": int(self.backlog.value), **self.fc.words()}).encode()
            with self.lock:
                nodes = list(self.nodes.values())
            for n in nodes:
                try:
                    n.chan.send(wire.CTRL, msg)
                except OSError:
                    n.alive = False
            time.sleep(0.25)

    def broadcast_stop(self, reason: str) -> None:
        msg = json.dumps({"stop": True, "reason": reason}).encode()
        with self.lock:
            nodes = list(self.nodes.values())
        for n in nodes:
            try:
                n.chan.send(wire.CTRL, msg)
            except OSError:
                pass

    def summary(self) -> list[dict[str, Any]]:
        with self.lock:
            return [{"nid": n.nid, "host": n.hello.get("host"), "segments": n.segments,
                     "dps": n.status.get("decisions_per_s"), "actors": n.status.get("actors"),
                     "envs": n.status.get("envs")} for n in self.nodes.values()]

    def close(self) -> None:
        self.stop.set()
        try:
            self.srv.close()
        except OSError:
            pass
        with self.wcond:
            self.wcond.notify_all()
        rdv = self.run_dir / "rendezvous.json"
        try:
            if json.loads(rdv.read_text()).get("learner_id") == self.learner_id:
                rdv.unlink()
        except (OSError, json.JSONDecodeError):
            pass
        self.nodes_log.close()


# --------------------------------------------------------------------------- supervisor

def spawn_learner(cfg_d: dict[str, Any], opts: dict[str, Any], resume: bool, lanes: int, shm_mb: int) -> dict[str, Any]:
    """The learner process + its lanes / queues (DistSupervisor._run_processes; earlier for a warm standby)."""
    ctx = mp.get_context("spawn")
    p: dict[str, Any] = {"stop": ctx.Event(), "msg_q": ctx.Queue(), "backlog": ctx.Value("q", 0, lock=False),
                         "lbeat": ctx.Value("d", time.time(), lock=False), "owners": []}
    readers = []
    for _ in range(lanes):
        owner, spec = ShmRing.create(shm_mb << 20)
        rx, tx = ctx.Pipe(duplex=False)
        owner.conn = tx
        p["owners"].append(owner)
        readers.append((spec, rx))
    p["learner"] = ctx.Process(target=entries.learner_entry, args=(opts, cfg_d, readers, p["msg_q"], p["stop"], resume,
                                                                   p["backlog"], p["lbeat"]), name="learner")
    p["learner"].start()
    return p


class DistSupervisor(T.Supervisor):
    def __init__(self, cfg: Any, *, resume: bool, opts: dict[str, Any], port: int, lanes: int,
                 pre: dict[str, Any] | None = None) -> None:
        super().__init__(cfg, resume=resume)
        self.opts, self.port, self.n_lanes = opts, port, lanes
        self.pre = pre  # a warm-standby learner process spawned (and compiled) before this supervisor
        self.final_stop = False
        self.gateway: Gateway | None = None

    def _should_stop(self, t_start: float) -> bool:
        stop = super()._should_stop(t_start)
        if stop and self.stop_reason in ("duration", "max_updates", "stop_file"):
            self.final_stop = True
        return stop

    def _run_processes(self) -> int:
        cfg = self.cfg
        cfg_d = T.config_dict(cfg)
        p = self.pre or spawn_learner(cfg_d, self.opts, self.resume, self.n_lanes, cfg.shm_mb)
        stop, msg_q, backlog, lbeat, owners, learner = (p[k] for k in ("stop", "msg_q", "backlog", "lbeat", "owners",
                                                                       "learner"))
        self._shared = {"backlog": backlog, "lbeat": lbeat}
        if self.pre is not None:  # the standby learner waited for this supervisor: let it load + train now
            lbeat.value = time.time()
            (Path(os.environ["RL_STANDBY_DIR"]) / "go").touch()
        gw = self.gateway = Gateway(self.run_dir, cfg_d, self.opts, owners, backlog, self.port, self.metrics)
        gw.fc.sup = self
        gw.start()
        t_start = time.monotonic()
        t_nodes = time.monotonic()
        code = 0
        try:
            while not self._should_stop(t_start):
                self._drain(msg_q, 0.25)
                while True:
                    try:
                        self.agg.handle(*gw.msgs.get_nowait())
                    except queue.Empty:
                        break
                self.agg.maybe_emit()
                if time.monotonic() - t_nodes > 30:
                    t_nodes = time.monotonic()
                    self.metrics.emit("nodes", nodes=gw.summary())
                    self.metrics.emit("versions", **gw.fc.row())
                if not learner.is_alive():
                    self._drain(msg_q, 1.0)
                    err = self.agg.learner_error
                    self.stop_reason = f"learner died (exit code {learner.exitcode})" + (f": {err['error']}" if err else "")
                    code = 1
                    break
                if time.time() - lbeat.value > cfg.learner.heartbeat_s:
                    learner.kill()
                    self.stop_reason = f"learner hung: no heartbeat for {cfg.learner.heartbeat_s:.0f} s (killed)"
                    code = 1
                    break
        finally:
            if self.final_stop:
                gw.broadcast_stop(self.stop_reason)
            stop.set()
            gw.stop.set()  # unblocks put_blob; the learner drains what it has and saves
            deadline = time.monotonic() + 120
            while learner.is_alive() and time.monotonic() < deadline:
                self._drain(msg_q, 0.25)
            if learner.is_alive():
                learner.terminate()
            learner.join(timeout=10)
            self._drain(msg_q, 0.5)
            gw.close()
            for o in owners:
                o.close()
        return code


def local_scratch() -> Path:
    base = os.environ.get("RL_LOCAL") or f"{os.environ.get('RL_TMP', '/tmp')}/{os.environ.get('USER', 'u')}-rl"
    return Path(base) / f"learner-{os.environ.get('RL_JOB_ID', os.getpid())}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--cpu-list", default="", help="pin the learner processes to these CPUs")
    ap.add_argument("--max-updates", type=int, default=None)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--check-only", action="store_true", help="load + validate the config, then exit")
    ap.add_argument("--replicas", type=int, default=int(os.environ.get("RL_REPLICAS", "0")),
                    help="extra learner cards cuda:1..R (spire.replica splits each minibatch over 1+R cards)")
    ap.add_argument("--backpressure", choices=["throttle", "drop_oldest", "none"], default=None,
                    help="override learner.backpressure (drop_oldest: actors never wait; stale data is dropped)")
    ap.add_argument("--pipeline-prepare", type=int, default=None, help="override learner.pipeline_prepare (0/1)")
    ap.add_argument("--compile", type=int, default=None, help="override learner.compile (0/1)")
    a = ap.parse_args(argv)
    if a.cpu_list:
        os.sched_setaffinity(0, {int(x) for x in a.cpu_list.split(",")})
    run = Path(a.run_dir).resolve()
    opts = json.loads((run / "rl.json").read_text())
    loc = run / "rl_config.local.json"  # paths into this node's staged copy of the source tree
    d = paths.localize(json.loads((run / "rl_config.json").read_text()))
    ls = d.setdefault("learner", {})
    if a.replicas > 0:
        ls["replica_device"] = [f"cuda:{i}" for i in range(1, 1 + a.replicas)]
        # spire.sysutil.cuda_blocking_sync(1) fails its cudaSetDevice assert on some machines (default compute
        # mode); spinning waits cost the learner 1-2 of its cores instead
        ls["blocking_sync"] = False
        ev = d.setdefault("eval", {})
        if not ev.get("enabled", False) and ev.get("device", "").startswith("cuda:"):
            ev["device"] = "cuda:0"  # in-learner eval off: its card must not collide with a replica (check_dual)
    if a.backpressure:
        ls["backpressure"] = a.backpressure
    if a.pipeline_prepare is not None:
        ls["pipeline_prepare"] = bool(a.pipeline_prepare)
    if a.compile is not None:
        ls["compile"] = bool(a.compile)
    if a.check_only:  # hand-over between two learners: validate this job's config before stopping the running learner
        loc = Path(os.environ.get("TMPDIR", "/tmp")) / f"rl_config.check.{os.getpid()}.json"
    loc.write_text(json.dumps(d, indent=1))
    cfg = T.load_config(loc, duration_s=a.duration, max_updates=a.max_updates)
    if a.check_only:
        print("[rl] config check ok", flush=True)
        return 0
    cfg = dataclasses.replace(cfg, run_root=str(run.parent), run_name=run.name)
    # weights: node-local (published every update); the learner writes there directly (RL_WEIGHTS_DIR)
    wloc = local_scratch() / "weights"
    if wloc.exists():
        shutil.rmtree(wloc)
    wloc.mkdir(parents=True)
    os.environ["RL_WEIGHTS_DIR"] = str(wloc)
    latest = run / "ckpt" / "latest.pt"
    crashes = sorted((run / "ckpt").glob("crash-u*.pt"), key=lambda p: p.stat().st_mtime)
    if crashes and (not latest.exists() or crashes[-1].stat().st_mtime > latest.stat().st_mtime):
        # the learner died after its last regular save: continue from its crash checkpoint
        cfg = dataclasses.replace(cfg, resume_from=str(crashes[-1]))
        latest = crashes[-1]
    resume = True
    if not latest.exists() and opts.get("kind") == "scratch":  # tests: fresh network
        resume = False
    elif not latest.exists():
        init = run / "ckpt" / "init.pt"
        if not init.exists():
            print(f"[rl] building {init} from {opts['init']}", flush=True)
            make_init_checkpoint(cfg, opts, init)
        cfg = dataclasses.replace(cfg, resume_from=str(init))
    pre = None
    sb = os.environ.get("RL_STANDBY_DIR")
    if sb:  # warm standby (hand-over between two learners): the learner process compiles + runs dump updates now, while
        # the old learner trains; this process touches nothing in RUN until the job script writes old_gone
        sbp = Path(sb)
        sbp.mkdir(parents=True, exist_ok=True)
        assert resume and latest.exists(), "warm standby needs a checkpoint to take over from"
        st = json.loads((run / "train_state.json").read_text()) if (run / "train_state.json").exists() else {}
        cfg_d = T.config_dict(dataclasses.replace(cfg, run_start=int(st.get("starts", 0)) + 1))
        pre = spawn_learner(cfg_d, opts, resume, a.lanes, cfg.shm_mb)
        print(f"[rl] standby: learner pid {pre['learner'].pid} warming up", flush=True)
        stopped = []
        signal.signal(signal.SIGTERM, lambda *_: stopped.append(1))
        while not (sbp / "old_gone").exists():
            if stopped or (sbp / "abort").exists() or not pre["learner"].is_alive():
                (sbp / "abort").touch()
                pre["learner"].join(timeout=30)
                if pre["learner"].is_alive():
                    pre["learner"].kill()
                print(f"[rl] standby aborted (learner exit {pre['learner'].exitcode})", flush=True)
                return 3
            time.sleep(0.5)
        print("[rl] standby: old learner gone, taking over", flush=True)
    wl = run / "weights"
    if wl.is_symlink() or wl.is_file():
        wl.unlink()
    elif wl.is_dir():
        shutil.rmtree(wl)
    wl.symlink_to(wloc, target_is_directory=True)
    (run / "FINISHED.json").unlink(missing_ok=True)
    print(f"[rl] learner start: resume from {cfg.resume_from or latest}", flush=True)
    fastctl.report(os.environ.get("RL_MIRROR_OF") or str(run), "learner", os.environ.get("RL_JOB_ID", str(os.getpid())))
    sup = DistSupervisor(cfg, resume=resume, opts=opts, port=a.port, lanes=a.lanes, pre=pre)
    signal.signal(signal.SIGTERM, lambda *_: sup.request_stop("sigterm"))
    signal.signal(signal.SIGUSR1, lambda *_: sup.request_stop("sigusr1"))
    code = sup.run()
    if sup.final_stop:
        (run / "FINISHED.json").write_text(json.dumps({"reason": sup.stop_reason, "time": time.time()}))
    print(f"[rl] learner stop: {sup.stop_reason} code {code}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
