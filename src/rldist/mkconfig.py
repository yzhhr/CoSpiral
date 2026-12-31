"""Line-up helpers: player-count mixes and character multisets."""
from __future__ import annotations

from typing import Any

CHARS = ("IRONCLAD", "SILENT", "DEFECT", "NECROBINDER", "REGENT", "FOOL")


def parse_weights(spec: str, names: tuple[str, ...] | None = None) -> list[list[Any]]:
    out = []
    for part in spec.split(","):
        name, _, w = part.partition(":")
        name = name.strip()
        if names is not None:
            assert name in names, f"unknown {name!r}"
        out.append([int(name) if names is None else name, float(w or 1.0)])
    return out


def coop_lineups(players: str, chars: str) -> list[list[Any]]:
    """Stage-3 mix: player count n ~ the given weights; each seat's character iid uniform over ``chars``, so a
    multiset lineup (canonical: sorted names joined by '+') has weight p(n) * multinomial / |chars|^n."""
    import itertools
    import math
    from collections import Counter
    cs = tuple(c.strip() for c in chars.split(","))
    assert all(c in CHARS for c in cs), cs
    out: list[list[Any]] = []
    for n, pn in parse_weights(players):
        for combo in itertools.combinations_with_replacement(sorted(cs), n):
            mult = math.factorial(n)
            for k in Counter(combo).values():
                mult //= math.factorial(k)
            out.append(["+".join(combo), pn * mult / len(cs) ** n])
    return out
