"""Play full games with the released policy against a game host you supply (docs/INTERFACE.md):

    python examples/play.py --host my_host.toml --texts texts.json --players 2 --games 10

The host file names the program, its id list and its card table:
    command = ["/path/to/host", "--serve"]
    vocab = "vocab.json"
    catalog = "catalog.json"
    [env]
    SPIREHOST_PER_SEAT_CALC = "1"
With --list docs/final-eval.csv it plays the games of our final evaluation. Each finished game prints one JSON line."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
CHARS = ["DEFECT", "FOOL", "IRONCLAD", "NECROBINDER", "REGENT", "SILENT"]


def play(host, game, characters, ascension, seed, flags, cap_per_seat=30000):
    """one game; returns (last frame, decisions)"""
    from rldist.seatview import split_payload
    from spire.actor import seed_to_wire
    from spire.proto import ResetCmd
    n = 0
    host.send_reset(ResetCmd(tuple(characters), ascension, seed_to_wire(seed) if isinstance(seed, str) else seed, flags=flags, max_decisions=cap_per_seat * len(characters)))
    wait = host.reset_timeout
    while True:
        payload = host._recv_guarded(wait)
        raw, extra = split_payload(payload)
        f = host.receive(raw)
        if f.is_error:
            raise RuntimeError(f"the host refused the action: {f.error_code}")
        if f.is_terminal:
            return f, n
        seats = dict(enumerate(x.payload for x in extra))  # one frame per seat, in seat order
        host.send_step(game.act(raw, seats))
        n, wait = n + 1, 60.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--texts", required=True, help="English text tables of your copy of the game (docs/INTERFACE.md)")
    ap.add_argument("--weights", default=str(REPO / "weights/cospiral-2-4p.safetensors"))
    ap.add_argument("--players", type=int, default=2, choices=[2, 3, 4])
    ap.add_argument("--games", type=int, help="default 1, or the whole list")
    ap.add_argument("--ascension", type=int, default=10)
    ap.add_argument("--first-seed", type=int, default=1)
    ap.add_argument("--list", default="", help="games with given seeds: JSON [[id, line-up, seed], ...], or docs/final-eval.csv, of which the games with --players are taken")
    ap.add_argument("--skip", type=int, default=0, help="leave out the first games of --list")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    os.environ.setdefault("SPIREHOST_PER_SEAT_CALC", "1")
    from spiral_policy import Policy
    from spire.host import HostConfig, HostProcess, HostUnrecoverable, real_host_spec
    from spire.schema import G, Result
    spec = real_host_spec(a.host)
    p = Policy(a.weights, spec.catalog, a.texts, vocab=spec.vocab, device=a.device)
    L = list(itertools.combinations_with_replacement(CHARS, a.players))
    ours = {}
    if a.list.endswith(".csv"):
        rows = sorted((r for r in csv.DictReader(open(a.list)) if r["line_up"].count("+") + 1 == a.players), key=lambda r: int(r["game"].split("-")[1]))
        jobs, ours = [[r["game"], r["line_up"], r["seed"]] for r in rows][a.skip:][:a.games], {r["game"]: r["result"] for r in rows}
    elif a.list:
        jobs = json.loads(Path(a.list).read_text())[a.skip:][:a.games]
    else:
        jobs = [[i, "+".join(L[i % len(L)]), a.first_seed + i] for i in range(a.games or 1)]
    start = lambda: HostProcess(HostConfig(command=spec.command, env=spec.process_env(), start_timeout=300.0, reset_timeout=60.0,
                                  expected_hashes=(p.vocab.hash, p.table)))  # noqa: E731
    host = start()
    try:
        for tag, lineup, seed in jobs:
            t, m0 = time.time(), p.missing_seat_frames
            ids = [p.vocab.id("character", c) for c in sorted(lineup.split("+"))]
            try:
                f, n = play(host, p.new_game(), ids, a.ascension, seed, p.reset_flags)
            except HostUnrecoverable:  # the host does not start or keeps dying
                raise
            except RuntimeError as e:  # refused action or host failure: a lost game in our statistics; go on with a new host process
                print(json.dumps(dict(id=tag, lineup=lineup, seed=seed, result="failed", **({"published": ours[tag]} if tag in ours else {}), error=str(e)[:200])), flush=True)
                host.close()
                host = start()
                continue
            print(json.dumps(dict(id=tag, lineup=lineup, seed=seed, result=Result(f.result).name.lower(), **({"published": ours[tag]} if tag in ours else {}), floor=int(f.gvals[int(G.TOTAL_FLOOR)]),
                                  decisions=n, missing_seat_frames=p.missing_seat_frames - m0, seconds=round(time.time() - t, 1))), flush=True)
    finally:
        host.close()


if __name__ == "__main__":
    main()
