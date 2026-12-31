"""SEAT view for co-op self-play: every decision of a multi-seat game is taken by ONE seat from its own view.

The features are defined in the code below; they are calculated from the frame and the card table and have no trained part except the output layers.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

import spire.schema as S
from spire.proto import parse_frame
from spire.schema import (DIR_STRIDE, G, H, HEADER_LEN, N_TABLES, ActionCol, CardCol, CreatureCol, OptionCol,
                          PotionCol, PowerCol, SeatCol, Table, TurnCol, VarCol, Verb, Zone)

_DIR0 = HEADER_LEN + 64  # word index of the table directory
_OPT_KEEP = (OptionCol.SEAT, OptionCol.VAR_OFF, OptionCol.VAR_CNT, OptionCol.REF_OFF, OptionCol.REF_CNT)
_DECK_KEEP = (CardCol.COUNT, CardCol.CARD_ID, CardCol.UPGRADE_LEVEL, CardCol.ENERGY_COST, CardCol.COST_FLAGS,
              CardCol.ENERGY_COST_COLOR, CardCol.STAR_COST, CardCol.STAR_COST_COLOR, CardCol.KEYWORD_BITS,
              CardCol.ENCHANT_ID, CardCol.ENCHANT_AMOUNT, CardCol.ENCHANT_STATUS, CardCol.AFFLICTION_ID,
              CardCol.AFFLICTION_AMOUNT)
_VAR_PARENTS = ((Table.CARDS, CardCol.VAR_OFF, CardCol.VAR_CNT), (Table.POWERS, 7, 8), (Table.RELICS, 7, 8),
                (Table.POTIONS, 5, 6), (Table.OPTIONS, OptionCol.VAR_OFF, OptionCol.VAR_CNT))
# trailers: (table id, n cols) -> name; 20 is STRUCT_REF (7 cols) or HDRAW (3 cols)
_SR = (S.STRUCT_REF_TABLE, S.STRUCT_REF_N_COLS)
_PCM = (S.PUB_V2_TABLES[1], S.PUB_V2_N_COLS[1])
_PCRE = (S.PUB_V2_TABLES[3], S.PUB_V2_N_COLS[3])
_POT = (S.CALC5_TABLES[0], S.CALC5_N_COLS[0])
_CXC = (S.CALC5_TABLES[1], S.CALC5_N_COLS[1])
_FOE5 = (S.CALC5_TABLES[2], S.CALC5_N_COLS[2])
_TURN = (S.CALC_TABLES[0], S.CALC_N_COLS[0])
_FOE = (S.CALC_TABLES[1], S.CALC_N_COLS[1])
_FOE6 = (S.CALC6_TABLES[0], S.CALC6_N_COLS[0])
_TC6 = (S.CALC6_TABLES[1], S.CALC6_N_COLS[1])
_F66 = (S.CALC6R6_TABLES[1], S.CALC6R6_N_COLS[1])
_HD = (S.HDRAW_TABLE, S.HDRAW_N_COLS)
# teammates' TURN columns that may depend on the teammate's hand (end-of-turn effects of cards in hand, reachable
# block / minimum HP loss, flags): zeroed in every SEAT view; OWNER_ROW, HP, BLOCK, INCOMING, HP_LOSS_NOW stay
_TURN_HAND_COLS = [TurnCol.END_BLOCK, TurnCol.END_DMG, TurnCol.END_LOSS, TurnCol.BLOCK_REACHABLE, TurnCol.HP_LOSS_MIN,
                   TurnCol.FLAGS]
_FOE_HAND_COLS = {  # hand-derived columns of the FOE-family (zeroed when the observer is not the host's calc seat)
    _FOE: [S.FoeCol.TO_KILL, S.FoeCol.DMG_REACHABLE, S.FoeCol.FLAGS],
    _FOE5: list(range(1, S.CALC5_N_COLS[2])),
    _FOE6: list(range(1, S.CALC6_N_COLS[0])),
    _F66: list(range(1, S.CALC6R6_N_COLS[1])),
}


class SeatState:
    """Per host (= per game stream): teammates' deck lists and per-combat play counts."""

    def __init__(self) -> None:
        self.reset()
        self.foe_zeroed = 0
        self.views = 0
        self.views_multi = 0  # decisions with more than one candidate seat (joint softmax)
        self.no_per_seat = 0  # multi-seat combat decisions without the host's per-seat calc frames (fallback)

    def reset(self) -> None:
        self.deck: dict[int, np.ndarray] = {}  # seat -> its DECK rows (last out-of-combat frame)
        self.plays: dict[int, Counter] = {}  # seat -> Counter[(card_id, upgrade)] this combat

    def observe(self, f) -> None:
        """Every full (TEAM) OBS frame: refresh deck lists out of combat; a new combat clears the play counts."""
        if int(f.gvals[G.IN_COMBAT]) == 1:
            return
        self.plays.clear()
        cards = f.table(Table.CARDS)
        if len(cards):
            dk = cards[cards[:, CardCol.ZONE] == Zone.DECK]
            for t in np.unique(dk[:, CardCol.SEAT]):
                if t >= 0:
                    self.deck[int(t)] = dk[dk[:, CardCol.SEAT] == t].copy()

    def acted(self, f, a: int) -> None:
        """The host action ``a`` of the full frame ``f`` was sent: count card plays per seat."""
        row = f.actions[a]
        if row[ActionCol.VERB] == Verb.PLAY_CARD and row[ActionCol.SRC_TABLE] == Table.CARDS:
            c = f.table(Table.CARDS)[row[ActionCol.SRC_ROW]]
            seat = int(c[CardCol.SEAT])
            self.plays.setdefault(seat, Counter())[(int(c[CardCol.CARD_ID]), int(c[CardCol.UPGRADE_LEVEL]))] += 1


def calc_seat(f) -> int:
    """Feature tables."""
    a = int(f.gvals[G.ACTING_SEAT])
    if a >= 0:
        return a
    seats = f.table(Table.SEATS)
    cre = f.table(Table.CREATURES)

    def alive(s: int) -> bool:
        p = int(seats[s, SeatCol.CREATURE_ROW])
        return p >= 0 and cre[p, CreatureCol.ALIVE] == 1 and seats[s, SeatCol.PRIVATE_VISIBLE] == 1
    for s in range(len(seats)):
        if alive(s) and seats[s, SeatCol.READY_TO_END_TURN] == 0:
            return s
    for s in range(len(seats)):
        if alive(s):
            return s
    return -1


def _trailer_chain(w: np.ndarray, x: int) -> list[list]:
    out = []
    while x + DIR_STRIDE <= len(w):
        tid, n, c, off, h = w[x:x + DIR_STRIDE].tolist()
        if off != (x + DIR_STRIDE) * 4 or n < 0 or c <= 0:
            raise ValueError(f"unexpected trailer entry ({tid}, {n}, {c}, {off}) at word {x}")
        d0 = x + DIR_STRIDE
        out.append([tid, c, w[d0:d0 + n * c].reshape(n, c).copy(), h])
        x = d0 + n * c
    if x != len(w):
        raise ValueError("trailer chain does not end at the frame end")
    return out


_TEAM_CACHE: list = [None, None]  # (TEAM payload, its trailers by (tid, cols)): one TEAM frame per decision, n views


def _team_trailers(team) -> dict:
    p = team.payload
    if _TEAM_CACHE[0] is not p:
        wt = np.asarray(team.words, dtype=np.int32)
        dt = wt[_DIR0:_DIR0 + N_TABLES * DIR_STRIDE].reshape(N_TABLES, DIR_STRIDE)
        t_end = int(dt[N_TABLES - 1, 3]) // 4 + max(int(dt[N_TABLES - 1, 1]), 0) * int(dt[N_TABLES - 1, 2])
        _TEAM_CACHE[0], _TEAM_CACHE[1] = p, {(e[0], e[1]): e for e in _trailer_chain(wt, t_end)}
    return _TEAM_CACHE[1]


def _remap(rows: np.ndarray, tcol: int, rcol: int, table: int, m: np.ndarray) -> np.ndarray:
    """Rewrite (table, row) refs to ``table`` through ``m``; returns the mask of refs that now point nowhere."""
    hit = (rows[:, tcol] == table) & (rows[:, rcol] >= 0)
    r = rows[hit, rcol]
    new = np.where(r < len(m), m[np.minimum(r, len(m) - 1)], -1)
    rows[hit, rcol] = new
    lost = np.zeros(len(rows), bool)
    lost[np.flatnonzero(hit)[new < 0]] = True
    return lost


def split_payload(payload) -> tuple[bytes, list]:
    """(TEAM frame bytes, per-seat calc frames) of a reply: the rl/host build (SPIREHOST_PER_SEAT_CALC=1) appends to
    every co-op simultaneous-combat OBS the same decision encoded once per seat with that seat's own-hand calc."""
    n = int(np.frombuffer(payload, np.int32, 1, 4 * H.FRAME_BYTES)[0])
    if n >= len(payload):
        return payload, []
    mv = memoryview(payload)
    out, off = [], n
    while off < len(payload):
        m = int(np.frombuffer(payload, np.int32, 1, off + 4 * H.FRAME_BYTES)[0])
        assert m > 0 and off + m <= len(payload), "bad per-seat frame length"
        out.append(_RawFrame(bytes(mv[off:off + m])))
        off += m
    return bytes(mv[:n]), out


class _RawFrame:
    """A per-seat calc frame as :func:`project` reads it (words + GLOBAL scalars), without parse_frame's full parse
    (~70 us; project rebuilds and parses the view anyway)."""
    __slots__ = ("payload", "words", "gvals", "_full")

    def __init__(self, payload: bytes) -> None:
        from spire.proto import _GLOBAL_S, GLOBAL_OFFSET
        self.payload = payload
        self.words = np.frombuffer(payload, np.int32)
        self.gvals = _GLOBAL_S.unpack_from(payload, GLOBAL_OFFSET)
        self._full = None

    def __getattr__(self, name: str):  # anything else: the parsed Frame (parsed on first use)
        if self._full is None:
            self._full = parse_frame(self.payload)
        return getattr(self._full, name)


def candidates(f) -> list[tuple[int, np.ndarray]]:
    """The seats that may act at this decision and the host action rows of each: every seat that owns a legal
    action (one action per step; any of them may be the one chosen by the joint softmax). UNDO_END_TURN is never
    offered (end turn is irreversible: a seat that ended its turn has left the candidate set until the next round).
    Seatless actions (none in combat) go to the first candidate."""
    act = f.actions
    own = act[:, ActionCol.SEAT]
    ok = act[:, ActionCol.VERB] != Verb.UNDO_END_TURN
    seats = sorted(set(own[ok & (own >= 0)].tolist()))
    if not seats:
        a = int(f.gvals[G.ACTING_SEAT])
        s0 = a if a >= 0 else max(calc_seat(f), 0)
        return [(s0, np.flatnonzero(ok))]
    out = []
    for k, t in enumerate(seats):
        sel = ok & ((own == t) | ((own < 0) if k == 0 else False))
        out.append((t, np.flatnonzero(sel)))
    return out


def project(f, s: int, idx: np.ndarray, st: SeatState | None = None, team=None):
    """The frame as seat ``s`` sees it, with only the host actions ``idx`` (in that order).

    ``team``: when ``f`` is the host's per-seat calc frame of seat ``s`` (every hand-derived calc from seat ``s``'s
    own hand), the TEAM frame of the same decision: the teammates' TURN / TURN_CALC6 rows (public parts) come from it.
    Without it, FOE-family calc is zeroed unless ``s`` is the host's calc seat of ``f``."""
    st = st if st is not None else SeatState()
    w = np.asarray(f.words, dtype=np.int32)
    d = w[_DIR0:_DIR0 + N_TABLES * DIR_STRIDE].reshape(N_TABLES, DIR_STRIDE)
    a = []
    for t in range(N_TABLES):
        n, c, o = int(d[t, 1]), int(d[t, 2]), int(d[t, 3]) // 4
        a.append(w[o:o + max(n, 0) * c].reshape(max(n, 0), c).copy())
    v1_end = int(d[N_TABLES - 1, 3]) // 4 + max(int(d[N_TABLES - 1, 1]), 0) * int(d[N_TABLES - 1, 2])
    tr = _trailer_chain(w, v1_end) if int(w[H.N_TABLES]) != N_TABLES else []
    trd = {(e[0], e[1]): e for e in tr}
    in_combat = int(f.gvals[G.IN_COMBAT]) == 1
    if team is not None:  # splice the teammates' TURN / TURN_CALC6 rows (the per-seat frame has only seat s's)
        ttr = _team_trailers(team)
        cre0 = a[Table.CREATURES]
        own_l = np.zeros(len(cre0) + 1, bool)  # creature row -> owned by s (index -1 / out of range: False)
        own_l[:len(cre0)] = cre0[:, CreatureCol.SEAT] == s if len(cre0) else False

        def owned(r: np.ndarray) -> np.ndarray:
            return own_l[np.where((r >= 0) & (r < len(cre0)), r, -1)]
        for key in (_TURN, _TC6):
            e, et = trd.get(key), ttr.get(key)
            if e is None or et is None:
                continue
            mine = e[2][owned(e[2][:, 0])] if len(e[2]) else e[2]
            mates = et[2][~owned(et[2][:, 0])] if len(et[2]) else et[2]
            x = np.concatenate([mine, mates]) if len(mates) else mine
            e[2] = x[np.argsort(x[:, 0], kind="stable")] if len(x) else x

    seats, cards, cre = a[Table.SEATS], a[Table.CARDS], a[Table.CREATURES]
    seats[:, SeatCol.PRIVATE_VISIBLE] = (seats[:, SeatCol.SEAT] == s).astype(np.int32)
    # ---- CARDS: keep own + seatless rows, append one deck-list row per teammate master-deck card
    cs = cards[:, CardCol.SEAT]
    keep = (cs < 0) | (cs == s)
    m = np.where(keep, np.cumsum(keep) - 1, -1)
    deck_rows = []
    for t in range(len(seats)):
        if t == s:
            continue
        if not in_combat:
            dk = cards[(cs == t) & (cards[:, CardCol.ZONE] == Zone.DECK)]
        else:
            dk = st.deck.get(t, np.zeros((0, cards.shape[1]), np.int32))
        if not len(dk):
            continue
        rows = np.zeros((len(dk), cards.shape[1]), np.int32)
        rows[:, list(_DECK_KEEP)] = dk[:, list(_DECK_KEEP)]
        rows[:, CardCol.ZONE] = Zone.DECK
        rows[:, CardCol.SEAT] = t
        rows[:, CardCol.LINK_ROW] = -1
        pl = st.plays.get(t) if in_combat else None
        if pl:
            used: set = set()
            for i, r in enumerate(rows):
                k = (int(r[CardCol.CARD_ID]), int(r[CardCol.UPGRADE_LEVEL]))
                if k in pl and k not in used:  # all plays of (id, upgrade) on its first deck row
                    rows[i, CardCol.SEL_COUNT] = pl[k]
                    used.add(k)
        deck_rows.append(rows)
    own = cards[keep].copy()
    lk = own[:, CardCol.LINK_ROW]
    ok = (lk >= 0) & (lk < len(m))
    lk[ok] = m[lk[ok]]
    lk[(lk >= len(m))] = -1
    cards = np.concatenate([own, *deck_rows]) if deck_rows else own
    a[Table.CARDS] = cards
    # ---- POWERS the host marks invisible to s (VISIBLE_MASK): removed, creature slices / order re-derived
    pw = a[Table.POWERS]
    pmap = None
    if len(pw):
        pkeep = (pw[:, PowerCol.VISIBLE_MASK] & (1 << s)) != 0
        if not pkeep.all():
            pmap = np.where(pkeep, np.cumsum(pkeep) - 1, -1)
            pre = np.r_[0, np.cumsum(pkeep)]
            off, cnt = cre[:, CreatureCol.POWER_OFF].copy(), cre[:, CreatureCol.POWER_CNT].copy()
            okc = (off >= 0) & (off + cnt <= len(pkeep))
            cre[okc, CreatureCol.POWER_OFF] = pre[off[okc]]
            cre[okc, CreatureCol.POWER_CNT] = pre[off[okc] + cnt[okc]] - pre[off[okc]]
            pw = pw[pkeep]
            pw[:, PowerCol.ORDER] = np.arange(len(pw)) - cre[pw[:, PowerCol.OWNER_ROW], CreatureCol.POWER_OFF]
            a[Table.POWERS] = pw
    # ---- OPTIONS of teammates: content hidden
    opts = a[Table.OPTIONS]
    hid_opt = (opts[:, OptionCol.SEAT] >= 0) & (opts[:, OptionCol.SEAT] != s)
    if hid_opt.any():
        kept = opts[np.ix_(hid_opt, list(_OPT_KEEP))].copy()
        opts[hid_opt] = 0
        opts[np.ix_(hid_opt, list(_OPT_KEEP))] = kept
        opts[hid_opt, OptionCol.REF_TABLE] = -1
        opts[hid_opt, OptionCol.REF_ROW] = -1
    if len(opts):
        lost = _remap(opts, OptionCol.REF_TABLE, OptionCol.REF_ROW, Table.CARDS, m)
        opts[lost, OptionCol.REF_TABLE] = -1
    # ---- ACTIONS: the seat's own + team actions
    act = a[Table.ACTIONS][idx].copy()
    if len(act):
        _remap(act, ActionCol.SRC_TABLE, ActionCol.SRC_ROW, Table.CARDS, m)
    a[Table.ACTIONS] = act
    # ---- REFS
    refs = a[Table.REFS]
    if len(refs):
        hid_ref_owner = (refs[:, 0] == Table.OPTIONS) & (refs[:, 1] >= 0)
        hid_ref_owner[hid_ref_owner] = hid_opt[refs[hid_ref_owner, 1]] if len(hid_opt) else False
        refs[hid_ref_owner, 2:] = 0
        for tc, rc in ((0, 1), (4, 5)):
            lost = _remap(refs, tc, rc, Table.CARDS, m)
            refs[lost, rc] = -1
    # ---- VARS: drop the teammate cards' (and hidden options') vars, re-slice every parent
    vars_ = a[Table.VARS]
    if len(vars_):
        drop = _remap(vars_, VarCol.OWNER_TABLE, VarCol.OWNER_ROW, Table.CARDS, m)
        if pmap is not None:
            drop |= _remap(vars_, VarCol.OWNER_TABLE, VarCol.OWNER_ROW, Table.POWERS, pmap)
        ho = (vars_[:, VarCol.OWNER_TABLE] == Table.OPTIONS) & (vars_[:, VarCol.OWNER_ROW] >= 0)
        if hid_opt.any():
            drop |= ho & hid_opt[np.where(ho, vars_[:, VarCol.OWNER_ROW], 0)]
        keepv = ~drop
        prefix = np.r_[0, np.cumsum(keepv)]
        a[Table.VARS] = vars_[keepv]
        for t, oc, cc in _VAR_PARENTS:
            x = a[t]
            if not len(x):
                continue
            if t == Table.CARDS:
                x = x[:len(own)]  # appended deck-list rows get an empty slice below
            if t == Table.POWERS and pmap is not None:
                pass  # a[POWERS] is already the kept rows; their offsets still index the original VARS
            off, cnt = x[:, oc].copy(), x[:, cc].copy()
            okp = (off >= 0) & (off + cnt <= len(keepv))
            x[okp, oc] = prefix[off[okp]]
            x[okp, cc] = prefix[off[okp] + cnt[okp]] - prefix[off[okp]]
        if len(cards) > len(own):
            cards[len(own):, CardCol.VAR_OFF] = len(a[Table.VARS])
            cards[len(own):, CardCol.VAR_CNT] = 0
    elif len(cards) > len(own):
        cards[len(own):, CardCol.VAR_OFF] = 0
        cards[len(own):, CardCol.VAR_CNT] = 0
    # ---- trailers
    mate_cre = (cre[:, CreatureCol.SEAT] >= 0) & (cre[:, CreatureCol.SEAT] != s) if len(cre) else np.zeros(0, bool)
    pots = a[Table.POTIONS]
    mate_pot = (pots[:, PotionCol.SEAT] >= 0) & (pots[:, PotionCol.SEAT] != s) if len(pots) else np.zeros(0, bool)

    def rows_of(key):
        e = trd.get(key)
        return e

    for key in (_SR, _PCM):
        e = rows_of(key)
        if e is not None and len(e[2]):
            x = e[2]
            lost = _remap(x, 0, 1, Table.CARDS, m)
            if pmap is not None:
                lost |= _remap(x, 0, 1, Table.POWERS, pmap)
            ho = (x[:, 0] == Table.OPTIONS) & (x[:, 1] >= 0) & (x[:, 1] < len(hid_opt))
            if hid_opt.any():
                lost |= ho & hid_opt[np.where(ho, x[:, 1], 0)]
            e[2] = x[~lost]
    for key in (_PCRE, _CXC):
        e = rows_of(key)
        if e is not None and len(e[2]):
            x = e[2]
            r = x[:, 0]
            new = np.where((r >= 0) & (r < len(m)), m[np.clip(r, 0, max(len(m) - 1, 0))] if len(m) else -1, -1)
            x[:, 0] = new
            e[2] = x[new >= 0]
    e = rows_of(_HD)
    if e is not None and len(e[2]):
        x = e[2]
        x = x[x[:, 0] == s]
        r = x[:, 2]
        x[:, 2] = np.where((r >= 0) & (r < len(m)), m[np.clip(r, 0, max(len(m) - 1, 0))], -1)
        e[2] = x
    for key, cols in ((_TURN, _TURN_HAND_COLS), (_TC6, None)):
        e = rows_of(key)
        if e is not None and len(e[2]) and mate_cre.any():
            x = e[2]
            r = x[:, 0]
            hm = np.zeros(len(x), bool)
            okr = (r >= 0) & (r < len(mate_cre))
            hm[okr] = mate_cre[r[okr]]
            if cols is None:
                x[hm, 1:] = 0
            else:
                x[np.ix_(hm, cols)] = 0
    e = rows_of(_POT)
    if e is not None and len(e[2]) and mate_pot.any():
        x = e[2]
        r = x[:, 0]
        hm = np.zeros(len(x), bool)
        okr = (r >= 0) & (r < len(mate_pot))
        hm[okr] = mate_pot[r[okr]]
        x[hm, 1:] = 0
    if in_combat and team is None and calc_seat(f) != s:
        st.foe_zeroed += 1
        for key, cols in _FOE_HAND_COLS.items():
            e = rows_of(key)
            if e is not None and len(e[2]):
                e[2][:, cols] = 0
    st.views += 1
    # ---- repack
    dirw = [0] * (N_TABLES * DIR_STRIDE)
    parts = [w[:_DIR0], None]
    pos = _DIR0 + N_TABLES * DIR_STRIDE
    d4 = d[:, 4].tolist()
    for t in range(N_TABLES):
        x = a[t]
        dirw[t * DIR_STRIDE:(t + 1) * DIR_STRIDE] = (t, x.shape[0], x.shape[1], pos * 4, d4[t])
        parts.append(x.ravel())
        pos += x.size
    parts[1] = np.array(dirw, np.int32)
    for tid, c, x, h in tr:
        parts.append(np.array((tid, x.shape[0], c, (pos + DIR_STRIDE) * 4, h), np.int32))
        parts.append(x.ravel())
        pos += DIR_STRIDE + x.size
    out = np.concatenate(parts).astype(np.int32, copy=False)
    out[H.N_ACTIONS] = len(act)
    out[H.FRAME_BYTES] = len(out) * 4
    out[HEADER_LEN + G.VIEW_MODE], out[HEADER_LEN + G.VIEW_SEAT], out[HEADER_LEN + G.ACTING_SEAT] = 1, s, s
    return parse_frame(out.tobytes())


def install(seed: int = 0) -> None:
    """Patch spire.host.HostProcess for co-op self-play with a joint softmax over seats.

    ``receive``: a multi-seat OBS reply (TEAM frame [+ per-seat calc frames]) becomes one SEAT view per candidate seat
    (:func:`candidates`); the actor gets the first as the frame and all of them in ``host._rl_views`` = list of
    (seat, view frame, host action rows). The actor's joint sampler sets ``host._rl_choice`` = index of the chosen view
    and sends that view's action index. ``send_step`` maps it back to the host's row, counts card plays for the seat
    that played, and asserts one action in flight per host (no queue: the host offers a decision only when every
    action queue is empty and the executor idle, CombatReadiness.Engine)."""
    import os
    import spire.host as SH
    HP = SH.HostProcess
    if getattr(HP, "_rl_seatview", False):
        return
    os.environ.setdefault("SPIREHOST_PER_SEAT_CALC", "1")  # inherited by the hosts the actor spawns
    recv0, send0, reset0 = HP.receive, HP.send_step, HP.send_reset

    def state(self) -> SeatState:
        st = getattr(self, "_rl_sv", None)
        if st is None:
            st = self._rl_sv = SeatState()
        return st

    def receive(self, payload):  # type: ignore[no-untyped-def]
        team_b, per_seat = split_payload(payload)
        f = recv0(self, team_b)
        self._rl_inflight = False
        self._rl_views = None
        self._rl_choice = 0
        if f.msg_type == SH._MSG_OBS and int(f.gvals[G.N_SEATS]) > 1:
            st = state(self)
            st.observe(f)
            cand = candidates(f)
            if per_seat and len(per_seat) != int(f.gvals[G.N_SEATS]):
                raise AssertionError(f"{len(per_seat)} per-seat frames for {int(f.gvals[G.N_SEATS])} seats")
            if int(f.gvals[G.IN_COMBAT]) == 1 and len(cand) > 1 and not per_seat:
                st.no_per_seat += 1
            views = []
            for s, idx in cand:
                if per_seat:
                    views.append((s, project(per_seat[s], s, idx, st, team=f), idx))
                else:
                    views.append((s, project(f, s, idx, st), idx))
            st.views_multi += len(views) > 1
            self._rl_views = views
            return views[0][1]
        return f

    def send_step(self, action_index, *, step_id=None):  # type: ignore[no-untyped-def]
        assert not getattr(self, "_rl_inflight", False), "no-queue rule: an action is already in flight on this host"
        views = getattr(self, "_rl_views", None)
        if views is not None:
            s, q, idx = views[getattr(self, "_rl_choice", 0)]
            assert 0 <= action_index < len(idx), "action index outside the chosen seat's view"
            action_index = int(idx[action_index])
            self._rl_views = None
            self._rl_choice = 0
            if self.last_frame is not None:
                st = state(self)
                st.acted(self.last_frame, action_index)
                assert int(self.last_frame.actions[action_index, ActionCol.SEAT]) in (s, -1), "action of another seat"
                assert int(self.last_frame.actions[action_index, ActionCol.VERB]) != Verb.UNDO_END_TURN
        self._rl_inflight = True
        return send0(self, action_index, step_id=step_id)

    def send_reset(self, cmd):  # type: ignore[no-untyped-def]
        assert not int(cmd.flags) & (1 << 7), "ResetFlag OfferUndoEndTurn (bit 7): end turn must stay irreversible"
        state(self).reset()
        self._rl_views = None
        self._rl_inflight = True
        return reset0(self, cmd)

    HP.receive, HP.send_step, HP.send_reset = receive, send_step, send_reset
    HP._rl_seatview = True
