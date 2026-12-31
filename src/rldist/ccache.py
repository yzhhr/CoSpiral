"""Portable torch compile cache ("mega-cache", torch.compiler.save/load_cache_artifacts) kept in the shared directory.

RL_MEGA_CACHE=<dir>  (set by the job): every actor / learner process loads
<dir>/mega-<role>-<key>.bin before it compiles anything (inductor FX graphs, AOTAutograd entries, triton kernels, PGO dynamic
shape profiles, autotune results -> the local TORCHINDUCTOR_CACHE_DIR), and saves its own artifacts there once its
compilation has been quiet for RL_MEGA_QUIET seconds (again after later recompiles; a save replaces the file only when
it carries more artifacts than the file has: atomic rename, so concurrent writers on many nodes are safe).
<key> = torch version + CUDA + GPU compute capability + GPU model (compiled kernels are per arch).

Dynamo tracing itself is not cached by torch (it runs in every process); this only removes inductor / triton work.
"""
from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path

_STATE: dict = {"loaded": 0, "saved_bytes": 0, "installed": False}


def key() -> str:
    import torch
    gpu = os.environ.get("RL_MEGA_GPU", "")  # "<compute_cap>-<name>" from nvidia-smi (no CUDA init here)
    if gpu:
        cc, _, name = gpu.partition("-")
        return f"t{torch.__version__.split('+')[0]}-cu{torch.version.cuda}-sm{cc}-{re.sub(r'[^A-Za-z0-9]+', '_', name).strip('_')}"
    cc = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
    name = re.sub(r"[^A-Za-z0-9]+", "_", torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu").strip("_")
    return f"t{torch.__version__.split('+')[0]}-cu{torch.version.cuda}-sm{cc[0]}{cc[1]}-{name}"


def path() -> Path | None:
    d = os.environ.get("RL_MEGA_CACHE", "")
    role = os.environ.get("RL_MEGA_ROLE", "proc")  # actor / learner: different graphs, one file each
    return Path(d) / f"mega-{role}-{key()}.bin" if d else None


def _log(msg: str) -> None:
    print(f"[mega] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def load() -> int:
    """load the shared artifacts into this process's inductor caches; returns bytes loaded (0: none)."""
    p = path()
    if p is None or not p.is_file():
        return 0
    import torch
    t = time.time()
    try:
        data = p.read_bytes()
        from torch.compiler._cache import CacheArtifactManager as M
        arts = M.deserialize(data)  # = torch.compiler.load_cache_artifacts(data), keeping the artifact keys
        if arts is None:
            raise ValueError("cannot deserialize")
        info = M.populate_caches(arts)
        _STATE["keys"] = _keys(arts)
    except Exception as e:  # noqa: BLE001  (a corrupt / incompatible file: compile normally)
        _log(f"load {p} failed: {e!r}")
        return 0
    n = _count(info)
    _STATE["loaded"] = len(data)
    _STATE["loaded_n"] = n
    _log(f"loaded {p.name}: {len(data) / 2**20:.1f} MiB, {n} artifacts in {time.time() - t:.1f}s")
    return len(data)


def _count(info) -> int:  # type: ignore[no-untyped-def]
    try:
        arts = getattr(info, "artifacts", None)
        if isinstance(arts, dict):
            return sum(len(v) for v in arts.values())
        return sum(len(v) for v in vars(info).values() if isinstance(v, (list, dict)))
    except Exception:  # noqa: BLE001
        return -1


def _keys(arts) -> set:  # type: ignore[no-untyped-def]
    return {(typ, a.key) for typ, lst in (arts or {}).items() for a in lst}


def _own_keys() -> set:
    from torch.compiler._cache import CacheArtifactManager as M
    return {(a.type(), a.key) for a in M._seen_artifacts}


def _known_keys(p: Path) -> set:
    """keys in the shared file: its sidecar <file>.keys (written by every save), else what this process loaded."""
    import json
    try:
        return {tuple(k) for k in json.loads(p.with_name(p.name + ".keys").read_text())}
    except Exception:  # noqa: BLE001
        return set(_STATE.get("keys", ()))


def save(force: bool = False) -> int:
    """write the union of this process's artifacts (everything it compiled or hit) and the file's, when this process
    has artifacts the file lacks (cheap check on the key sidecar first: the merge + serialize of ~0.5 GB costs ~20 s
    of a CPU core / the GIL, so processes with nothing new skip it)."""
    p = path()
    if p is None:
        return 0
    import json
    import torch
    t = time.time()
    try:
        new = _own_keys() - _known_keys(p)
    except Exception:  # noqa: BLE001
        new = {("?", "?")}
    if not new and not force:
        return 0
    _merge_file(p)  # union with what other processes saved meanwhile
    try:
        art = torch.compiler.save_cache_artifacts()
    except Exception as e:  # noqa: BLE001
        _log(f"save failed: {e!r}")
        return 0
    if art is None:
        return 0
    data, info = art
    old = p.stat().st_size if p.is_file() else 0
    if not force and (len(data) <= max(old, _STATE["saved_bytes"])):
        return 0
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp.{os.uname().nodename}.{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, p)
    _STATE["saved_bytes"] = len(data)
    try:
        ks = p.with_name(f"{p.name}.keys.tmp.{os.uname().nodename}.{os.getpid()}")
        ks.write_text(json.dumps(sorted(_own_keys())))
        os.replace(ks, p.with_name(p.name + ".keys"))
    except Exception as e:  # noqa: BLE001
        _log(f"key sidecar: {e!r}")
    _log(f"saved {p.name}: {len(data) / 2**20:.1f} MiB, {len(new)} new artifacts (was {old / 2**20:.1f} MiB) in "
         f"{time.time() - t:.1f}s")
    return len(data)


def _merge_file(p: Path) -> None:
    """add the artifacts of the file at p that this process has not recorded to torch's in-process list, so that the
    next save_cache_artifacts() writes the union (torch records only what this process compiled or hit)."""
    try:
        if not p.is_file():
            return
        from torch.compiler._cache import CacheArtifactManager as M
        arts = M.deserialize(p.read_bytes())
        for typ, lst in (arts or {}).items():
            for a in lst:
                if a not in M._seen_artifacts:
                    M._new_cache_artifacts[typ].append(a)
                    M._seen_artifacts.add(a)
    except Exception as e:  # noqa: BLE001  (internal API: a failed merge only means a smaller save)
        _log(f"merge failed: {e!r}")


def _compiles() -> int:
    try:
        from torch._dynamo.utils import compilation_time_metrics as m
        return sum(len(v) for v in m.values())
    except Exception:  # noqa: BLE001
        return 0


def _watch(quiet: float, poll: float) -> None:
    last_n, last_t, saved_n = _compiles(), time.time(), -1
    while True:
        time.sleep(poll)
        n = _compiles()
        if n != last_n:
            last_n, last_t = n, time.time()
        elif n > 0 and n != saved_n and time.time() - last_t >= quiet:
            save()
            saved_n = n


def install() -> None:
    """idempotent: load now (call before anything is compiled), then save in the background after quiet periods."""
    if _STATE["installed"] or path() is None or not os.environ.get("RL_MEGA_ROLE"):
        return  # only actor / learner processes (entries.py, bench_*.py set RL_MEGA_ROLE): not agents / sim nodes
    _STATE["installed"] = True
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
    load()
    if os.environ.get("RL_MEGA_SAVE", "1") == "1":
        threading.Thread(target=_watch, args=(float(os.environ.get("RL_MEGA_QUIET", "90")), 15.0), daemon=True,
                         name="mega-cache").start()
