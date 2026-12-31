"""Works without any game file:  python tests/test_no_game.py    (CPU, about a minute; needs weights/ and tools/build_native.py done)

Uses the made-up messages of tests/vectors/ (written by tests/make_vectors.py): three runs with 2, 3 and 4 players, every kind of decision,
per-seat frames and all 32 tables. The facts and numbers are random, so the choices mean nothing; no data of real games is used."""
import hashlib
import json
import struct
import sys
import tempfile
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R / "tests"), str(R / "examples"), str(R / "tools")]
import numpy as np
import torch
import vectors
from rldist.seatview import split_payload
from spire.proto import ResetCmd, StepCmd, check_frame, decode_command, encode_quit, encode_reset, encode_step, parse_frame
from spire.schema import Kind

TOLERANCE = .02  # float32 on different CPUs and PyTorch versions; far below the usual distance of two scores


def commands():
    """the exact bytes of RESET, STEP and QUIT, and the seed text as a number"""
    from spire.actor import seed_to_wire
    seed = seed_to_wire("0123456789AB")
    assert seed == sum(d * 34 ** (11 - i) for i, d in enumerate(range(12)))
    reset = struct.pack("<I11i2I3i", 64, 0x4D435053, 1, 2, 0, -1, 10, 3, 5, 0, 0, 1, seed & 0xFFFFFFFF, seed >> 32, 134216475, 0, 0)
    assert encode_reset(ResetCmd((3, 5), 10, seed, flags=134216475)) == reset
    assert encode_step(7, 12) == struct.pack("<I4i", 16, 0x4D435053, 2, 7, 12) and encode_quit() == struct.pack("<I2i", 8, 0x4D435053, 3)
    print("commands: RESET, STEP and QUIT have the documented bytes")


def tables_refused():
    """a missing text file and a wrong card table both stop"""
    from spiral_policy import Policy
    with vectors.tables() as (cat, txt):
        for bad in ((cat, txt.with_name("missing.json")), (cat, txt)):
            try:
                Policy(vectors.WEIGHTS, *bad)
            except (FileNotFoundError, ValueError) as e:
                print("refused as it should be:", str(e)[:70])
            else:
                raise AssertionError("wrong tables were accepted")


def frames(M, want):
    """the stored bytes are intact and obey every rule that check_frame tests"""
    n = 0
    for m, w in zip(M, want, strict=True):
        assert hashlib.sha256(m).hexdigest()[:16] == w["sha256"], "tests/vectors/messages.bin.gz is damaged"
        team, seats = split_payload(m)
        assert 1 + len(seats) == w["frames"] and len(seats) in (0, w["players"])
        for raw in (team, *(s.payload for s in seats)):
            check_frame(parse_frame(raw, verify_hashes=True))
            n += 1
    print(f"frames: {n} in {len(M)} messages, all valid")


def same(got, want):
    """the same rows left out, the same scores, the same choice"""
    worst = 0.
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        assert g["kind"] == w["kind"], (i, g["kind"], w["kind"])
        if g["kind"] == "TERMINAL":
            continue
        assert g["left_out"] == w["left_out"], f"message {i}: rows left out {g['left_out']}, expected {w['left_out']}"
        a, b = (np.array([-1e9 if x is None else x for x in d["scores"]]) for d in (g, w))
        assert a.shape == b.shape, f"message {i}: {len(a)} scores, expected {len(b)}"
        d = max(float(np.abs(a - b).max()), abs(g["value"] - w["value"]))
        worst = max(worst, d)
        assert d <= TOLERANCE, f"message {i} ({g['kind']}): a score differs by {d:.4f}"
        assert g["row"] == w["row"] or b[w["row"]] - b[g["row"]] <= 2 * TOLERANCE, f"message {i}: row {g['row']}, expected {w['row']}"
    print(f"network: scores agree with tests/vectors/expected.json, largest difference {worst:.4f}")


def seat_frames_matter(p, M):
    """the three easy mistakes with per-seat frames: two seats exchanged, the team frame sent for every seat, no frames at all"""
    team, (a, b) = split_payload(next(m for m in M if len(split_payload(m)[1]) == 2))
    a, b = a.payload, b.payload

    def score(f):
        g = p.new_game()
        g.act(team, f)
        return g.scores
    right = score({0: a, 1: b})
    ok = np.isfinite(right)
    change = lambda x: float(np.abs(x[ok] - right[ok]).max())  # noqa: E731
    try:
        swapped = change(score({0: b, 1: a}))
    except AssertionError:
        swapped = None
    copied, missing = change(score({0: team, 1: team})), p.missing_seat_frames
    without = change(score({}))
    assert missing == 0 and p.missing_seat_frames == 2, (missing, p.missing_seat_frames)
    assert all(x is None or x > 5 * TOLERANCE for x in (swapped, copied, without)), (swapped, copied, without)
    print(f"per-seat frames: exchanged = {'refused' if swapped is None else f'a score changes by {swapped:.2f}'}, "
          f"team frame for all = changes by {copied:.2f}, none = changes by {without:.2f} and is counted")


def through_a_host(p, want):
    """whole runs over a pipe with examples/minimal_host.py and the loop of examples/play.py"""
    from play import play
    from spire.host import HostConfig, HostProcess
    with tempfile.TemporaryDirectory() as t:
        host = HostProcess(HostConfig(command=(sys.executable, str(R / "examples/minimal_host.py")), expected_hashes=(p.vocab.hash, p.table), log_path=str(Path(t) / "host.log")))
        try:
            for players in (2, 3, 4):
                game = p.new_game()
                rows, act = [], game.act
                game.act = lambda *x: rows.append(act(*x)) or rows[-1]
                last, n = play(host, game, [2] * players, 10, "0123456789AB", p.reset_flags)
                assert last.is_terminal and n == len(rows) == sum(w["players"] == players and w["kind"] != "TERMINAL" for w in want)
                assert rows == [w["row"] for w in want if w["players"] == players and "row" in w], "other rows than without a host"
        finally:
            host.close()
    print("host: three whole runs through examples/minimal_host.py, same choices")


def errors():
    """a wrong step number and a wrong row: ERROR, then the same decision again"""
    import minimal_host as mh
    first = mh.Replay(2).next()
    for code in (mh.BAD_INDEX, mh.STALE_STEP):
        f = parse_frame(mh.error(first, code), verify_hashes=True)
        assert f.is_error and f.error_code == code
    assert decode_command(encode_step(3, 4)[4:]) == StepCmd(3, 4)
    print("errors: ERROR frames are read correctly")


def main():
    torch.set_num_threads(2)
    M, want = vectors.load(), vectors.expected()
    assert {w["kind"] for w in want} == {k.name for k in Kind if k.name != "NONE"}, "a kind of decision is missing"
    commands()
    frames(M, want)
    errors()
    tables_refused()
    p = vectors.policy()
    same(vectors.answers(p, M), want)
    assert p.missing_seat_frames == 0
    seat_frames_matter(p, M)
    through_a_host(p, want)
    print("all good")


if __name__ == "__main__":
    main()
