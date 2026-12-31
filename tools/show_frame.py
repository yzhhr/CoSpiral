"""Prints frames with table and column names, or the differences of two:

    python tools/show_frame.py FILE [--message N] [--seat S] [--table ACTIONS ...]
    python tools/show_frame.py FILE --message N --diff OTHER [--other-message N]     the first differing values, by name
FILE: one message as your host sends it, with or without its length in front, or many with their lengths; .gz is read too. Without FILE: tests/vectors.
--seat S shows the frame of seat S instead of the team frame."""
import argparse
import gzip
import io
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
import numpy as np
import spire.schema as SC
from rldist.seatview import split_payload
from spire.proto import H, frame_problems, parse_frame, read_message

NAMES = {**{int(t): (t.name, SC.COLUMNS[t]) for t in SC.Table}, 16: ("FORECAST", SC.ForecastCol), 17: ("TURN", SC.TurnCol), 18: ("FOE", SC.FoeCol), 19: ("ROUTE", SC.RouteCol),
         20: ("STRUCT_REF", SC.StructRefCol), 21: ("PUB_RUN", SC.PubRunCol), 22: ("PUB_CARD_META", SC.PubCardMetaCol), 23: ("PUB_FOE_PASSIVE", SC.PubFoePassiveCol),
         24: ("PUB_CARD_ROW_EXTRA", SC.PubCardRowExtraCol), 25: ("PUB_MAP_NODE_ODDS", SC.PubMapNodeOddsCol), 26: ("PUB_PARENT_MENU", SC.PubParentMenuCol),
         27: ("POT_CALC", SC.PotCalcCol), 28: ("CARD_X_CALC", SC.CardXCalcCol), 29: ("FOE_CALC5", SC.FoeCalc5Col), 30: ("FOE_CALC6", SC.FoeCalc6Col), 31: ("TURN_CALC6", SC.TurnCalc6Col)}


def messages(path):
    raw = Path(path).read_bytes()
    raw = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    if raw[:4] == SC.FRAME_MAGIC.to_bytes(4, "little"):
        return [raw]
    f = io.BytesIO(raw)
    return [bytes(m) for m in iter(lambda: read_message(f), None)]


def tables(raw):
    """{table name: (column names, rows)}, with HEADER and GLOBAL as tables of one row"""
    w = np.frombuffer(raw, "<i4")
    out = {"HEADER": (H, w[None, :16]), "GLOBAL": (SC.G, w[None, 16:80])}
    x = 80
    for k in range(int(w[H.N_TABLES])):
        t, n, c, off, _ = (int(v) for v in w[x:x + 5])
        out[NAMES[t][0]] = (NAMES[t][1], w[off // 4:off // 4 + n * c].reshape(n, c))
        x = x + 5 if k != 15 else off // 4 + n * c
        x += n * c if k > 15 else 0
    return {k: ({int(c): c.name for c in e}, a) for k, (e, a) in out.items()}


def differences(a, b, skip=("HOST_US", "AUTO_STEPS")):
    """every differing value of two frames as text"""
    out = []
    for t, (names, x) in tables(a).items():
        y = tables(b).get(t, (None, x[:0]))[1]
        if len(x) != len(y):
            out.append(f"{t}: {len(x)} rows, the other has {len(y)}")
        n = min(len(x), len(y))
        out += [f"{t}[{i}].{names.get(int(j), int(j))}: {x[i, j]}, the other has {y[i, j]}" for i, j in np.argwhere(x[:n] != y[:n]) if names.get(int(j)) not in skip]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?", default=str(R / "tests/vectors/messages.bin.gz"))
    ap.add_argument("--message", type=int, default=0)
    ap.add_argument("--seat", type=int)
    ap.add_argument("--table", nargs="*")
    ap.add_argument("--diff")
    ap.add_argument("--other-message", type=int)
    a = ap.parse_args()

    def pick(path, i):
        team, seats = split_payload(messages(path)[i])
        return team if a.seat is None else seats[a.seat].payload
    raw = pick(a.file, a.message)
    if a.diff:
        d = differences(raw, pick(a.diff, a.message if a.other_message is None else a.other_message))
        print("\n".join([f"{len(d)} differences"] + d[:60]))
        sys.exit(bool(d))
    for t, (names, x) in tables(raw).items():
        if a.table and t not in a.table or not a.table and not len(x):
            continue
        print(f"\n{t}: {len(x)} rows")
        if t in ("HEADER", "GLOBAL"):
            print("  " + ", ".join(f"{n} {x[0, j]}" for j, n in names.items()))
            continue
        cols = [(n, x[:, j].astype(str)) for j, n in names.items()]
        for i in range(-1, len(x)):
            print(f"{i if i >= 0 else 'row':>4} " + " ".join((n if i < 0 else v[i]).rjust(max(len(n), *(len(s) for s in v), 0) if len(v) else len(n)) for n, v in cols))
    bad = frame_problems(parse_frame(raw, verify_hashes=True))
    print("\ncheck_frame:", "no problem" if not bad else "; ".join(bad))


if __name__ == "__main__":
    main()
