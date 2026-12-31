"""The smallest complete host: the whole conversation of docs/INTERFACE.md in about 60 lines, standard library only.

It has no game in it. It replays the made-up messages of tests/vectors/ in their order, whatever action it receives, so it shows the protocol
and nothing else: replace ``Replay`` by something that runs the game and builds frames (docs/COLUMNS.md).
Started by ``HostProcess``, for example from tests/test_no_game.py; it reads commands on stdin and writes messages on stdout."""
import gzip
import struct
import sys
from pathlib import Path

MESSAGES = Path(__file__).resolve().parents[1] / "tests/vectors/messages.bin.gz"
COMMAND, RESET, STEP, QUIT, TERMINAL, ERROR = 0x4D435053, 1, 2, 3, 2, 3
BAD_INDEX, STALE_STEP, BAD_MESSAGE = 1, 2, 3
MSG_TYPE, STEP_ID, FRAME_BYTES, N_TABLES, N_ACTIONS = 2, 6, 7, 8, 12  # words of the frame header
N_SEATS = 0  # word 0 of RESET behind magic and type


def word(frame, i):
    return struct.unpack_from("<i", frame, 4 * i)[0]


def receive(f):
    """one message without its length, or None at the end of the input"""
    head = f.read(4)
    return f.read(struct.unpack("<I", head)[0]) if len(head) == 4 else None


def send(f, body):
    f.write(struct.pack("<I", len(body)) + body)
    f.flush()


def error(pending, code):
    """an ERROR frame: header, GLOBAL with the code in word 0, 16 empty tables"""
    w = list(struct.unpack("<160i", pending[:640]))
    w[MSG_TYPE], w[FRAME_BYTES], w[N_TABLES], w[N_ACTIONS] = ERROR, 640, 16, 0
    w[16:80] = [code] + [0] * 63
    for t in range(16):
        w[80 + 5 * t + 1], w[80 + 5 * t + 3], w[80 + 5 * t + 4] = 0, 640, 0x811C9DC5 - 2**32  # rows, offset, hash of nothing
    return struct.pack("<160i", *w)


class Replay:
    """the stored run with this number of players"""

    def __init__(self, seats):
        with gzip.open(MESSAGES) as f:
            runs, new = [], True
            for m in iter(lambda: receive(f), None):
                if new:
                    runs.append([])
                runs[-1].append(m)
                new = word(m, MSG_TYPE) == TERMINAL
        self.left = runs[seats - 2]  # the stored runs have 2, 3 and 4 players

    def next(self, action=None):
        return self.left.pop(0)


def main():
    i, o, game, pending = sys.stdin.buffer, sys.stdout.buffer, None, None
    while (m := receive(i)) is not None:
        magic, kind, *w = struct.unpack(f"<{len(m) // 4}i", m)
        if magic != COMMAND or kind == QUIT:
            return
        if kind == RESET:  # w: seats, view, view seat, ascension, 4 characters, seed given, seed low, seed high, flags, limit, 0
            game = Replay(w[N_SEATS])
            pending = game.next()
        elif kind == STEP and pending is not None:
            step, row = w
            code = STALE_STEP if step != word(pending, STEP_ID) else BAD_INDEX if not 0 <= row < word(pending, N_ACTIONS) else 0
            if code:
                send(o, error(pending, code))
                pending = pending[:word(pending, FRAME_BYTES)]  # sent again without the per-seat frames
            else:
                pending = game.next(row)
        else:
            sys.exit("STEP without a game")
        send(o, pending)
        if word(pending, MSG_TYPE) == TERMINAL:
            pending = None


if __name__ == "__main__":
    main()
