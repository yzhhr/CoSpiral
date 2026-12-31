"""Live player-count curriculum for stage 3: ``<run>/curriculum.json`` -> ``<run>/sampling.json`` lineup weights.

    {"chars": "IRONCLAD,SILENT,DEFECT,NECROBINDER,REGENT,FOOL",
     "points": [[0, "1:0.7,2:0.1,3:0.1,4:0.1"], [3000, "1:0.4,2:0.2,3:0.2,4:0.2"]]}

``points``: (learner update, player-count weights), piecewise linear in the update, constant after the last point.
The previous run weights multisets equally within each size. Other runs draw iid seats from ``chars`` (mkconfig.coop_lineups). The learner gateway re-reads the file
every 30 s (edit it any time; no restart) and rewrites sampling.json when p(n) moved by more than 0.005; the
supervisor then publishes it to every actor (sampling.active.json) within 30 s.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .mkconfig import CHARS, coop_lineups, parse_weights


def dist_at(points: list[list[Any]], update: int) -> dict[int, float]:
    pts = sorted((int(u), {int(n): w for n, w in parse_weights(s)}) for u, s in points)
    if update <= pts[0][0]:
        d = pts[0][1]
    elif update >= pts[-1][0]:
        d = pts[-1][1]
    else:
        for (u0, d0), (u1, d1) in zip(pts, pts[1:]):
            if u0 <= update <= u1:
                t = (update - u0) / max(1, u1 - u0)
                d = {n: (1 - t) * d0.get(n, 0.0) + t * d1.get(n, 0.0) for n in set(d0) | set(d1)}
                break
    z = sum(d.values())
    return {n: w / z for n, w in sorted(d.items()) if w > 0}


def apply(run_dir: Path, update: int, last: dict[int, float] | None) -> dict[int, float] | None:
    """Rewrite sampling.json if the curriculum's p(n) at ``update`` differs from ``last``; returns the p(n) in force."""
    path = run_dir / "curriculum.json"
    if not path.exists():
        return last
    cur = json.loads(path.read_text())
    d = dist_at(cur["points"], update)
    if last is not None and set(d) == set(last) and max(abs(d[n] - last[n]) for n in d) <= 0.005:
        return last
    chars = cur.get("chars", ",".join(CHARS))
    spec = ",".join(f"{n}:{w:.6f}" for n, w in d.items())
    sp = run_dir / "sampling.json"
    if not sp.exists():  # the supervisor writes it at start (with the ascensions): wait for it
        return last
    s = json.loads(sp.read_text())
    s["lineups"] = coop_lineups(spec, chars)
    for n, prob in parse_weights(spec):  # every line-up of one player count equally often
        group = [pair for pair in s["lineups"] if pair[0].count("+") + 1 == n]
        for pair in group:
            pair[1] = prob / len(group)
    s["comment"] = f"written by rldist.curriculum at update {update}: players {spec}"
    tmp = sp.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, indent=1))
    os.replace(tmp, sp)
    return d
