"""Writes tests/vectors/ (needs only this repository):  python tests/make_vectors.py

card-table.json.gz   a made-up card table in the form of catalog.json (random facts, no game data)
messages.bin.gz      what a host would send in three made-up runs with 2, 3 and 4 players: per message a length (uint32) and the frames, the
                     team frame first and, when several seats may act in combat, one frame per seat. All 32 tables are present and all calculated tables have rows
expected.json        for every message what the network must answer: value, one score per row of ACTIONS (null = left out), the rows left out, the chosen row
The frames obey every rule of docs/COLUMNS.md that check_frame tests. The numbers in them are random, so the choices mean nothing,
and most relations between two calculated values that hold in a real game do not hold here."""
import gzip
import hashlib
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R / "tests")]
import numpy as np
import spire.schema as SC
import spire.vocab as V
from spire.proto import H, check_frame, fnv1a32, frame_message, parse_frame
from spire.removal import is_removal_prompt
from spire.schema import ActionCol, CardCol, CreatureCol, G, Kind, PotionCol, SeatCol, Table, Verb, Zone
from spire.synth import FrameGen

FLAGS, OUT = 134216475, R / "tests/vectors"
HEAD, NBASE, STRIDE = SC.HEADER_LEN + SC.GLOBAL_LEN, SC.N_TABLES, SC.DIR_STRIDE
COLS = {**{t: SC.N_COLS[t] for t in range(NBASE)}, 16: SC.FORECAST_N_COLS, **dict(zip(SC.CALC_TABLES, SC.CALC_N_COLS)), 20: SC.STRUCT_REF_N_COLS,
        **dict(zip(SC.PUB_V2_TABLES, SC.PUB_V2_N_COLS)), **dict(zip(SC.CALC5_TABLES, SC.CALC5_N_COLS)), **dict(zip(SC.CALC6_TABLES, SC.CALC6_N_COLS))}


def split(raw):
    """(header + GLOBAL, {table number: rows}) of a frame"""
    w = np.frombuffer(raw, "<i4")
    head, t, x = w[:HEAD].copy(), {}, HEAD
    for k in range(int(w[H.N_TABLES])):
        n, c, off = (int(v) for v in w[x + 1:x + 4])
        t[int(w[x])] = w[off // 4:off // 4 + n * c].reshape(n, c).copy()
        x = x + STRIDE if k != NBASE - 1 else off // 4 + n * c
        if k >= NBASE:
            x += n * c
    return head, t


def join(head, t):
    """the frame: header, GLOBAL, directory of tables 0-15, their data, then tables 16-31 each behind its own directory entry"""
    entry = lambda k, a, pos: [k, len(a), COLS[k], pos * 4, int(np.uint32(fnv1a32(a.tobytes())).astype(np.int32))]  # noqa: E731
    base, more, pos = [], [], HEAD + NBASE * STRIDE
    for k in range(NBASE):
        base += entry(k, t[k], pos)
        pos += t[k].size
    for k in range(NBASE, 32):
        a = t.get(k, np.zeros((0, COLS[k]), "<i4"))
        more += [np.array(entry(k, a, pos + STRIDE), "<i4"), a.ravel()]
        pos += STRIDE + a.size
    head = head.copy()
    head[H.N_TABLES], head[H.FRAME_BYTES], head[H.N_ACTIONS] = 32, pos * 4, len(t[Table.ACTIONS])
    return np.concatenate([head, np.array(base, "<i4"), *(t[k].ravel() for k in range(NBASE)), *more]).astype("<i4").tobytes()


def calculated(r, t, own, first):
    """random rows of the calculated tables as the frame of seat ``first`` holds them; TURN and TURN_CALC6 for the seats ``own``"""
    t, cre, seats = {k: v.copy() for k, v in t.items()}, t[Table.CREATURES], t[Table.SEATS]
    I = lambda a, b: int(r.integers(a, b))  # noqa: E731
    turn, turn6 = [], []
    foes = np.flatnonzero((cre[:, CreatureCol.KIND] == SC.CreatureKind.ENEMY) & (cre[:, CreatureCol.ALIVE] == 1))
    hits = {e: I(0, 25) for e in foes}
    for s in own:
        p = int(seats[s, SeatCol.CREATURE_ROW])
        hp, block, inc, end = int(cre[p, CreatureCol.HP]), int(cre[p, CreatureCol.BLOCK]), sum(hits.values()), I(0, 6)
        now, reach = min(hp, max(0, inc - block - end)), I(0, 25)
        low = min(hp, max(0, inc - block - end - reach))
        turn.append([p, hp, block, inc, end, 0, 0, now, reach, low, (now >= hp) | (low >= hp) << 1])
        frost, bound = I(0, low + 1), I(0, 3)
        turn6.append([p, bound, min(bound, 1), 0, I(0, 12), I(0, 15), I(0, 6), I(0, 20), I(0, 10), I(0, 3), I(0, 20), low - frost, I(0, 15), low, 0, 0, 0, now, low, (frost > 0) << 7])
    foe, foe5, foe6 = [], [], []
    for e in foes:
        hp, block = int(cre[e, CreatureCol.HP]), int(cre[e, CreatureCol.BLOCK])
        hidden, dmg, hit = hp < 0, I(0, 60), hits[e]
        dealt = 0 if hidden else min(hp, max(0, dmg - block))
        foe.append([e, -1 if hidden else hp + block, dmg, hit, (not hidden and dmg >= hp + block) | hidden << 2])
        foe5.append([e, 0, I(0, 6), dealt, I(0, 6), 0, 0, 0, 0, 0, 0])
        foe6.append([e, dealt, -1 if hidden else hp - dealt, 0, 0, 0, 0, -1, 0, I(0, 12), hit, hit, 0, (not hidden and dealt == hp) | hidden << 3])
    pot = []
    for i, q in enumerate(t[Table.POTIONS]):
        if q[PotionCol.ZONE] == SC.ItemZone.OWNED:
            full = q[PotionCol.SEAT] == first
            pot.append([i, -1, 0, 0, I(0, 15), I(0, 10), I(0, 3), I(0, 4), 0, 0, I(0, 3), 0, 0, 0, I(0, 9) if full else 0, I(0, 2) if full else 0, 1 | full << 9])
    t.update({k: np.array(v, "<i4").reshape(-1, COLS[k]) for k, v in {17: turn, 18: foe, 27: pot, 29: foe5, 30: foe6, 31: turn6}.items()})
    c = t[Table.CARDS]
    for i in np.flatnonzero(c[:, CardCol.ZONE] == Zone.HAND):
        c[i, CardCol.HAND_FLAGS] = c[i, CardCol.HAND_FLAGS] & 15 | (int(c[i, CardCol.SEAT]) in own) * I(0, 16) << 4
    return t


def messages(voc, table):
    """[(players, [frame, ...]), ...]; the last message of each run is the TERMINAL frame"""
    gen, r = FrameGen(voc, table), np.random.default_rng(1)
    for ep, n in enumerate((2, 3, 4), 1):
        step = 0
        for kind in [*range(1, 13), Kind.COMBAT, Kind.COMBAT, Kind.REWARD, "removal"]:
            removal, kind = kind == "removal", Kind.CARD_SELECT if kind == "removal" else kind
            while True:
                ctx = gen.random_ctx(r, n, view=int(SC.ViewMode.TEAM))
                ctx.reset_flags, ctx.ascension = FLAGS, 10
                head, t = split(gen.frame(r, int(kind), ctx))
                a = t[Table.ACTIONS]
                if kind == Kind.MAP:  # one seat votes for the team
                    a = a[a[:, ActionCol.SEAT] == a[0, ActionCol.SEAT]]
                a = t[Table.ACTIONS] = a[a[:, ActionCol.VERB] != Verb.UNDO_END_TURN]
                who = sorted(set(a[:, ActionCol.SEAT].tolist()))
                if len(a) > 1 and (kind != Kind.COMBAT or len(who) > 1) and (not removal or is_removal_prompt(parse_frame(join(head, t)))):
                    break
            g = head[SC.HEADER_LEN:]
            g[G.ACTING_SEAT] = who[0] if len(who) == 1 else -1
            head[H.EPISODE_ID], head[H.STEP_ID] = ep, step
            x = np.arange(len(t[Table.CARDS]))[(t[Table.CARDS][:, CardCol.ZONE] == Zone.HAND)][:2]  # two hand cards that cost X
            if g[G.IN_COMBAT]:
                t[28] = np.array([[i, -2, 3, 3, 3, -1, 0, 1 | 1024] for i in x], "<i4").reshape(-1, COLS[28])
                live = [s for s in range(n) if t[Table.CREATURES][t[Table.SEATS][s, SeatCol.CREATURE_ROW], CreatureCol.ALIVE] == 1]
                own = [s for s in who if s in live] or live
                frames = [join(head, calculated(r, t, own, own[0]))]
                if len(who) > 1:
                    frames += [join(head, calculated(r, t, [s] if s in live else [], s)) for s in range(n)]
            else:
                frames = [join(head, t)]
            for f in frames:
                check_frame(parse_frame(f, verify_hashes=True))
            yield n, frames
            step += 1
        ctx.episode_id, ctx.step_id = ep, step
        head, t = split(gen.terminal(r, ctx, int(SC.Result.WIN)))
        f = join(head, t)
        check_frame(parse_frame(f, verify_hashes=True))
        yield n, [f]


def main():
    OUT.mkdir(exist_ok=True)
    voc = V.Vocab.load(R / "configs/vocab.json")
    cat = V.make_synthetic_catalog(voc, 0)
    M = list(messages(voc, V.canonical_hash(cat)))
    pack = lambda p, b: (OUT / p).write_bytes(gzip.compress(b, 9, mtime=0))  # noqa: E731
    pack("card-table.json.gz", json.dumps(cat, sort_keys=True, separators=(",", ":")).encode())
    pack("messages.bin.gz", b"".join(frame_message(b"".join(f)) for _, f in M))
    import vectors
    A = vectors.answers(vectors.policy(), vectors.load())
    keep = [dict(players=n, frames=len(f), sha256=hashlib.sha256(b"".join(f)).hexdigest()[:16], **a) for (n, f), a in zip(M, A)]
    (OUT / "expected.json").write_text("[" + ",\n".join(json.dumps(x, allow_nan=False) for x in keep) + "]\n")
    print(len(M), "messages,", sum(len(f) for _, f in M), "frames")


if __name__ == "__main__":
    main()
