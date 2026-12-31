"""Child-process patches applied before spire builds its network.

* ``cards = "smart"``: the catalog is wrapped in SmartCatalog (verbatim copy of common.py's, so a student
  distilled with ``--cards smart`` sees the same static card features in RL).
"""
from __future__ import annotations

import collections
import re
from typing import Any

import numpy as np

from spire.vocab import Catalog, StaticFeatures

TEXT_FLAGS = {
    "deal_damage": r"\bdeal\b", "all_enemies": r"all enemies", "random_enemy": r"random enem",
    "gain_block": r"gain .*block", "draw": r"\bdraw\b", "discard": r"\bdiscard\b(?! pile)",
    "exhaust_text": r"exhaust", "add_card": r"\badd\b", "upgrade": r"upgrade", "gain_energy": r"energyicons|\benergy\b",
    "lose_hp": r"lose .*hp|lose \{hplos", "heal": r"\bheal", "apply": r"\bapply\b", "times": r"\btimes?\b|hitcount",
    "next_turn": r"next turn", "this_turn": r"this turn", "whenever": r"whenever", "start_turn": r"start of your turn",
    "end_turn": r"end of your turn|end of turn", "for_each": r"for each|equal to", "conditional": r"\bif\b",
    "cost_change": r"cost[s]? \d|costs? 0|cheaper", "shuffle": r"shuffle", "play_top": r"\bplay the\b|\bplay\b.*top",
    "strength": r"strength", "dexterity": r"dexterity", "vulnerable": r"vulnerable", "weak": r"\bweak\b",
    "status_card": r"wound|burn|dazed|slimed|void", "transform": r"transform", "retain": r"retain",
    "x_cost": r"\bx\b", "gold": r"\bgold\b", "max_hp": r"max hp", "potion": r"potion", "orb": r"channel|evoke|orb",
    "attack_word": r"\battack", "skill_word": r"\bskill", "power_word": r"\bpower", "permanent": r"permanently|for the rest of combat",
    "double": r"double|twice", "remove": r"\bremove", "enemy_target": r"the enemy|an enemy", "curse": r"curse",
}


class SmartCatalog(Catalog):
    """Catalog whose card features append parsed effect terms: per-var numeric values, text flags,
    gold keyword terms, name words (e.g. STRIKE), endlessly-upgradable flag."""

    def features(self, cat, spec=None):
        sf = super().features(cat, spec)
        if cat != "card" or spec is not None:
            return sf
        ents = self.entries["card"]
        names = self.vocab["card"].entries
        var_ct, gold_ct, word_ct = collections.Counter(), collections.Counter(), collections.Counter()
        for i, levels in ents.items():
            for lv in levels:
                var_ct.update(lv.get("vars", {}).keys())
            gold_ct.update(set(re.findall(r"\[gold\](.*?)\[/gold\]", levels[0].get("text", ""))))
            word_ct.update(set(names[i].split("_")))
        var_names = sorted(k for k, n in var_ct.items() if n >= 2)
        golds = sorted(k for k, n in gold_ct.items() if n >= 2)
        words = sorted(k for k, n in word_ct.items() if n >= 2)
        cols = ([f"var:{k}" for k in var_names] + [f"has:{k}" for k in var_names] + ["var:other_sum", "var:delta_sum"]
                + [f"txt:{k}" for k in TEXT_FLAGS] + [f"gold:{k}" for k in golds] + [f"word:{k}" for k in words]
                + ["endless_upgrade", "is_upgraded_level", "text_len"])
        V, L, _ = sf.nums.shape
        extra = np.zeros((V, L, len(cols)), np.float32)
        vi = {k: j for j, k in enumerate(var_names)}
        nv = len(var_names)
        flags = {k: re.compile(r, re.I) for k, r in TEXT_FLAGS.items()}
        off_t = 2 * nv + 2
        off_g = off_t + len(TEXT_FLAGS)
        off_w = off_g + len(golds)
        off_e = off_w + len(words)
        for i, levels in ents.items():
            text = levels[0].get("text", "")
            low = text.lower()
            gset = set(re.findall(r"\[gold\](.*?)\[/gold\]", text))
            wset = set(names[i].split("_"))
            base0 = {k: (v.get("base") or 0) for k, v in levels[0].get("vars", {}).items()}
            for l in range(L):
                rec = levels[min(l, len(levels) - 1)]
                row = extra[i, l]
                other = delta = 0.0
                for k, v in rec.get("vars", {}).items():
                    b = float(v.get("base") or 0)
                    delta += b - float(base0.get(k, 0))
                    if k in vi:
                        row[vi[k]] = b
                        row[nv + vi[k]] = 1.0
                    else:
                        other += b
                row[2 * nv] = other
                row[2 * nv + 1] = delta
                for j, (k, rx) in enumerate(flags.items()):
                    row[off_t + j] = float(bool(rx.search(low)))
                for j, g in enumerate(golds):
                    row[off_g + j] = float(g in gset)
                for j, w in enumerate(words):
                    row[off_w + j] = float(w in wset)
                row[off_e] = float((rec.get("max_upgrade_level") or 0) > 5)
                row[off_e + 1] = float(l >= 1 and len(levels) > 1)
                row[off_e + 2] = len(text) / 10.0
        return StaticFeatures(sf.ids, np.concatenate([sf.nums, extra], -1), sf.id_fields, sf.id_cats,
                              sf.num_fields + tuple(cols))


_APPLIED: dict[str, Any] = {}


def apply_floor_cap(per_seat: int) -> None:
    """Anti-loop watcher: an episode whose floor (TOTAL_FLOOR) has not advanced for ``per_seat`` x seats decisions
    ends like spire's pile cap (TERMINAL LOSS / DECISION_CAP stand-in: with rewards.caps_as_failure the death reward,
    no bootstrap), recorded as result "floor_cap" in episodes.jsonl. Hooked onto Actor._pile_cap, which spire calls
    on every decision frame when actor.pile_cap > 0 (the run configs set 600)."""
    from spire import actor as A
    from spire.rewards import frame_facts
    from spire.schema import G
    orig = A.Actor._pile_cap
    if getattr(orig, "_rl_floor_cap", False):
        return

    def _pile_cap(self, env, f):  # type: ignore[no-untyped-def]
        if orig(self, env, f):
            return True
        st = self.__dict__.setdefault("_rl_floor", {})
        floor = int(f.glob[G.TOTAL_FLOOR])
        prev = st.get(env.idx)
        if prev is None or env.decisions < prev[2] or floor != prev[0]:
            st[env.idx] = (floor, env.decisions, env.decisions)
            return False
        st[env.idx] = (prev[0], prev[1], env.decisions)
        limit = per_seat * max(1, int(f.n_seats))
        if env.decisions - prev[1] <= limit:
            return False
        st.pop(env.idx, None)
        facts = frame_facts(f)
        env.last_facts = facts
        env.last_frame = env.terminal = f
        if f.glob[G.IN_COMBAT]:
            env.last_combat = f
        result = "floor_cap"
        cap = facts._replace(msg_type=A._MSG_TERMINAL, result=A._RES_LOSS, terminal_reason=A._DECISION_CAP)
        if self.store is not None and self.store.in_episode(env.env_id):
            if self.store.end_episode(env.env_id, cap) == A.Outcome.OVERFLOW:
                result = "overflow"
        if env.fight is not None:
            self._fight_terminal(env, result)
        self._end_episode(env, result, f"floor {floor}: {env.decisions - prev[1]} decisions without a new floor "
                                       f"(> {limit}) at step {f.step_id}")
        self._start_episode(env)
        return True
    _pile_cap._rl_floor_cap = True  # type: ignore[attr-defined]
    A.Actor._pile_cap = _pile_cap


def apply_fast_extractor() -> None:
    """Actor inference through fastkern's FastExtractor (inductor-compiled extractor pieces + Triton map-DP;
    bit-identical logits / values, CUDA-graph capturable): GraphRunner gets its CompiledSpireNet instead of the
    SpireNet (weights still load in place into the SpireNet = its _orig_mod)."""
    from fk import FastExtractor
    import spire.actor as A
    if getattr(A.GraphRunner, "_rl_fk", False):
        return
    GR = A.GraphRunner

    def runner(fwd, tok, **kw):  # type: ignore[no-untyped-def]
        return GR(FastExtractor(fwd).c.eval(), tok, **kw)
    runner._rl_fk = True  # type: ignore[attr-defined]
    A.GraphRunner = runner


TEAM_COUNTERS = {"multi_seat_decisions": 0, "seats_with_actions": 0, "undo_offered": 0, "chose_not_lowest_seat": 0,
                 "by_seat": [0, 0, 0, 0]}


def apply_team_rules() -> None:
    """Stage-3 rules asserted on the TEAM-view host stream (the seat-view patch asserts the same in its own hooks):
    one action in flight per host (the host offers a decision only when every action queue is empty and the executor
    idle: no card queue), UNDO_END_TURN never offered (ResetFlag bit 7 OfferUndoEndTurn off: end turn irreversible),
    per-seat calc frames off (team-hand calcs are part of the omniscient TEAM view)."""
    import os
    import spire.host as SH
    from spire.schema import ActionCol, G, Verb
    HP = SH.HostProcess
    if getattr(HP, "_rl_team_rules", False):
        return
    os.environ["SPIREHOST_PER_SEAT_CALC"] = "0"
    recv0, send0, reset0 = HP.receive, HP.send_step, HP.send_reset

    def receive(self, payload):  # type: ignore[no-untyped-def]
        f = recv0(self, payload)
        self._rl_inflight = False
        if f.msg_type == SH._MSG_OBS and int(f.gvals[G.N_SEATS]) > 1:
            act = f.actions
            undo = int((act[:, ActionCol.VERB] == Verb.UNDO_END_TURN).sum())
            TEAM_COUNTERS["undo_offered"] += undo
            assert undo == 0, "UNDO_END_TURN offered: end turn must stay irreversible"
            seats = {int(x) for x in act[:, ActionCol.SEAT].tolist() if x >= 0}
            if len(seats) > 1:
                TEAM_COUNTERS["multi_seat_decisions"] += 1
                TEAM_COUNTERS["seats_with_actions"] += len(seats)
        return f

    def send_step(self, action_index, *, step_id=None):  # type: ignore[no-untyped-def]
        assert not getattr(self, "_rl_inflight", False), "no-queue rule: an action is already in flight on this host"
        f = self.last_frame
        if f is not None and int(f.gvals[G.N_SEATS]) > 1:
            own = f.actions[:, ActionCol.SEAT]
            t = int(own[action_index])
            if t >= 0:
                TEAM_COUNTERS["by_seat"][min(t, 3)] += 1
                TEAM_COUNTERS["chose_not_lowest_seat"] += int(t > int(own[own >= 0].min()))
        self._rl_inflight = True
        return send0(self, action_index, step_id=step_id)

    def send_reset(self, cmd):  # type: ignore[no-untyped-def]
        assert not int(cmd.flags) & (1 << 7), "ResetFlag OfferUndoEndTurn (bit 7): end turn must stay irreversible"
        self._rl_inflight = True
        return reset0(self, cmd)

    HP.receive, HP.send_step, HP.send_reset = receive, send_step, send_reset
    HP._rl_team_rules = True


def apply_episode_log() -> None:
    """episodes.jsonl extras (dashboard): every fight of the episode with its result, decisions per seat, the raw
    seat order and the boss ordinal of the fight the episode ended in. Tracked on the host stream (cheap: a few
    global reads per frame, the creature table only when a fight starts) and put on the record by Actor._record."""
    import spire.actor as SA
    import spire.host as SH
    from spire.schema import ActionCol, CreatureCol, CreatureKind, G, Table
    HP = SH.HostProcess
    if getattr(HP, "_rl_episode_log", False):
        return
    recv0, send0, reset0 = HP.receive, HP.send_step, HP.send_reset

    def receive(self, payload):  # type: ignore[no-untyped-def]
        f = recv0(self, payload)
        if f.msg_type == SH._MSG_OBS:
            g = f.gvals
            enc = self.__dict__.setdefault("_rl_enc", [])
            fl = int(g[G.TOTAL_FLOOR])
            if bool(g[G.IN_COMBAT]):
                if not enc or enc[-1][4] is not None or enc[-1][0] != fl:
                    if enc and enc[-1][4] is None:
                        enc[-1][4] = "won"
                    cre = f.table(Table.CREATURES)
                    mids = tuple(cre[cre[:, CreatureCol.KIND] == CreatureKind.ENEMY, CreatureCol.MODEL_ID].tolist())
                    enc.append([fl, int(g[G.ACT_INDEX]), int(g[G.ROOM_TYPE]), mids, None])
            elif enc and enc[-1][4] is None:
                enc[-1][4] = "won"
        return f

    def send_step(self, action_index, *, step_id=None):  # type: ignore[no-untyped-def]
        f = self.last_frame
        if f is not None:
            t = int(f.actions[action_index, ActionCol.SEAT]) if len(f.actions) else 0
            sd = self.__dict__.setdefault("_rl_seatdec", [0, 0, 0, 0])
            sd[min(max(t, 0), 3)] += 1
        return send0(self, action_index, step_id=step_id)

    def send_reset(self, cmd):  # type: ignore[no-untyped-def]
        self._rl_enc, self._rl_seatdec = [], [0, 0, 0, 0]
        return reset0(self, cmd)

    rec0 = SA.Actor._record

    def _record(self, env, result, detail, practice=None):  # type: ignore[no-untyped-def]
        rec = rec0(self, env, result, detail, practice)
        h = env.host
        job = env.job
        names = [x.strip() for x in job.lineup.split("+")]
        sd = getattr(h, "_rl_seatdec", [0, 0, 0, 0])[:len(names)]
        order = sorted(range(len(names)), key=names.__getitem__)
        rec.seat_decisions = tuple(sd[i] for i in order)
        rec.seat_lineup = job.lineup
        encs, bosses = [], 0
        for fl, act, room, mids, res in getattr(h, "_rl_enc", []):
            rname = self._name(self._room_names, room)
            bosses += rname == "Boss"
            encs.append({"floor": fl, "act": act, "room": rname, "enemies": sorted(
                self._name(self._monster_names, m) for m in mids), "result": res or result})
        rec.encounters = encs
        rec.boss_index = bosses if encs and encs[-1]["room"] == "Boss" else 0
        return rec

    HP.receive, HP.send_step, HP.send_reset = receive, send_step, send_reset
    SA.Actor._record = _record
    HP._rl_episode_log = True


def card_cols(opts: dict[str, Any]) -> list[str] | None:
    """The card column layout pinned by the distilled init (meta['card_cols'], saved since smart2): rl.json's copy,
    else read from the init checkpoint; None = the catalog's current layout (older students)."""
    if "card_cols" in opts:
        return opts["card_cols"]
    if opts.get("kind") == "student" and opts.get("init"):
        import torch
        meta = torch.load(opts["init"], map_location="cpu", weights_only=False).get("meta") or {}
        return meta.get("card_cols")
    return None


def _apply0(opts: dict[str, Any] | None) -> None:
    """Idempotent; ``opts`` is the run's rl.json (``cards``: "orig" | "smart"; ``floor_cap``: decisions per seat
    without floor progress before an episode is cut, 0 = off)."""
    opts = opts or {}
    import os as _os
    if _os.environ.get("RL_MEGA_CACHE"):  # portable shared compile cache (rldist/ccache.py): before any compile
        from . import ccache
        ccache.install()
    if opts.get("seat_view", True):  # multi-seat games: each decision from one seat's partial view (seatview.py)
        import os
        from . import seatview
        seatview.install(seed=os.getpid())
    else:  # TEAM view (--team-view): one frame with every seat's legal actions, one softmax = the joint choice
        apply_team_rules()
    if opts.get("fast_extract"):
        apply_fast_extractor()
    if opts.get("native") is False:  # A/B: numpy tokenizer even when spire._native (rl/native, v12) is present
        import spire.tokenize as TK
        TK._native = None
    if opts.get("floor_cap", 0) > 0:
        apply_floor_cap(int(opts["floor_cap"]))
    if opts.get("episode_log", False):  # needs a learner whose spire.train accepts the extra record fields
        apply_episode_log()
    from . import remote
    remote.install_actor_side()  # no-op unless the agent runs a sim broker (RL_SIM_BROKER)
    if _APPLIED.get("cards") == opts.get("cards", "orig"):
        return
    import spire.train as T
    cards = opts.get("cards", "orig")
    if cards in ("smart", "smart2"):
        orig = T.load_vocab
        cols = card_cols(opts)

        def load_vocab(cfg):  # type: ignore[no-untyped-def]
            vocab, cat = orig(cfg)
            if cat is None:
                return vocab, None
            from spire.vocab import check_card_table
            check_card_table(cat.hash, "our own net")  # no exception here
            print(f"[card table] {cat.hash} loaded (pid {__import__('os').getpid()})", flush=True)
            from . import smart2
            if cards == "smart2":
                return vocab, smart2.SmartCatalogV2(cat.raw, vocab, cols)
            return vocab, (SmartCatalog(cat.raw, vocab) if cols is None else
                           smart2.FrozenSmartCatalog(cat.raw, vocab, cols))
        T.load_vocab = load_vocab
    else:
        assert cards == "orig", f"unknown cards variant {cards!r}"
    _APPLIED["cards"] = opts.get("cards", "orig")


def apply(opts: dict[str, Any] | None) -> None:
    _apply0(opts)
    if (opts or {}).get("v2") and not _APPLIED.get("v2"):
        _APPLIED["v2"] = "1"
        import rlv2
        rlv2.install(opts)
