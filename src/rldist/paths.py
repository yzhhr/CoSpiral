"""Folders of this repository, and the process environment that has to be set before ``spire`` is imported."""
from __future__ import annotations

import os
import sys
from pathlib import Path

RL = Path(__file__).resolve().parents[1]  # src/: every module of the learner is importable from here
REPO = RL.parent


def spire_root() -> Path:
    return REPO


def setup() -> Path:
    if str(RL) not in sys.path:
        sys.path.insert(0, str(RL))
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    return REPO


def localize(obj, root: Path | None = None):  # type: ignore[no-untyped-def]
    """Replace ``{repo}`` in every string of a config by this repository's folder: one config serves all machines."""
    root = root or REPO
    if isinstance(obj, dict):
        return {k: localize(v, root) for k, v in obj.items()}
    if isinstance(obj, list):
        return [localize(v, root) for v in obj]
    return obj.replace("{repo}", str(root)) if isinstance(obj, str) else obj
