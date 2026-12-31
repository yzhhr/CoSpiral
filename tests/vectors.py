"""Reads tests/vectors/ and lets the released network answer the stored messages. Used by test_no_game.py and make_vectors.py; made by make_vectors.py."""
import contextlib
import gzip
import io
import json
import sys
import tempfile
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src")) if str(R / "src") not in sys.path else None
DIR, WEIGHTS = R / "tests/vectors", R / "weights/cospiral-2-4p.safetensors"


def load():
    """the stored messages, each as bytes without the length in front: one frame, or the team frame and one frame per seat"""
    from spire.proto import read_message
    f = io.BytesIO(gzip.decompress((DIR / "messages.bin.gz").read_bytes()))
    return [bytes(m) for m in iter(lambda: read_message(f), None)]


def expected():
    return json.loads((DIR / "expected.json").read_text())


@contextlib.contextmanager
def tables():
    """(card table, text tables) as files: made up, so Policy refuses them unless check_table=False"""
    with tempfile.TemporaryDirectory() as t:
        cat, txt = Path(t) / "catalog.json", Path(t) / "texts.json"
        cat.write_bytes(gzip.decompress((DIR / "card-table.json.gz").read_bytes()))
        txt.write_text('{"tables": {"powers": {}, "events": {}}}')
        yield cat, txt


def policy(**k):
    """the released weights on the made-up card table. Never do this for real play"""
    import spire.vocab as V
    from spiral_policy import Policy
    check, V.check_card_table = V.check_card_table, lambda *a, **k: None
    try:
        with tables() as (cat, txt):
            return Policy(WEIGHTS, cat, txt, check_table=False, **k)
    finally:
        V.check_card_table = check


def answers(p, messages):
    """what the network answers to every message (score None = row left out); a new Game for each run, as in real play. TERMINAL needs no answer"""
    from rldist.seatview import split_payload
    from spire.proto import parse_frame
    from spire.schema import Kind
    out, game, run = [], None, None
    for m in messages:
        team, seats = split_payload(m)
        f = parse_frame(team)
        if f.is_terminal:
            out.append(dict(kind="TERMINAL"))
            continue
        if f.episode_id != run:
            game, run = p.new_game(), f.episode_id
        row = game.act(team, {s: x.payload for s, x in enumerate(seats)})
        out.append(dict(kind=Kind(f.kind).name, value=round(game.value, 4), row=row, left_out=sorted(int(i) for i in game.guard.active_bans),
                        scores=[None if i in game.guard.active_bans else round(float(x), 4) for i, x in enumerate(game.scores)]))
    return out
