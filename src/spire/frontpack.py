"""Same-math front-end speed options of the learner forward (each behind its own env switch, default off).

RL_FP_PACK=1   the masked small MLP branches (hand / choice / creature / potion / option / global control modules)
               run on the rows of their token group only, packed into a fixed number of rows per shape.
RL_FP_MERGE=1  the linear projections of parameter-free entity / global / action features run as one matmul each.
RL_FP_SPLIT=1  the entity table is cut into its token / kid / var / action parts by one split (cheaper backward).
RL_FP_ACT=1    the action head runs on the legal action rows only (the padded rows are masked out of every output).
RL_FP_HBF16=1  (with SPLIT; not the same math: one more bf16 rounding) that table is stored in bf16 under autocast; sums stay fp32.
RL_FP_BAG=1    the embedding-bag table gradient is one compacted ``index_add_`` instead of one per id slot.

Parameters, their names and shapes are unchanged. PACK and BAG need row capacities. They are chosen on the host from
exact counts of the micro-batch before it runs (:class:`Caps`); a micro-batch over a shape's capacity gets a larger
capacity first (counted, the shape is captured again), so no row is ever dropped. Without capacities (``_pre`` has no
"fp") the original dense code runs."""

from __future__ import annotations

import os
import threading
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .schema import Zone
from .tokenize import Ent

if TYPE_CHECKING:
    from .model import SpireNet

PACK = os.environ.get("RL_FP_PACK", "0") == "1"
MERGE = os.environ.get("RL_FP_MERGE", "0") == "1"
BAG = os.environ.get("RL_FP_BAG", "0") == "1"
SPLIT = os.environ.get("RL_FP_SPLIT", "0") == "1"
HBF16 = os.environ.get("RL_FP_HBF16", "0") == "1"
ACT = os.environ.get("RL_FP_ACT", "0") == "1"
CAPPED = PACK or MERGE or BAG or ACT  # these need row capacities
ON = CAPPED or SPLIT

# (module attribute, key in ``pre``, index of the feature tensor (its mask follows), prefix of the layers)
GROUPS: dict[str, tuple[tuple[str, str, int, str], ...]] = {
    "hand": (("orb_control_v1", "oc1", 0, ""), ("fool_control_v1", "fc1", 0, "hand"),
             ("defect_detail_v1", "dd1", 0, "hand"), ("ironclad_control_v1", "ic1", 0, "hand"),
             ("ironclad_control_v2", "ic2", 0, "hand"), ("silent_control_v1", "sc1", 0, "hand"),
             ("silent_control_v2", "sc2", 0, "hand"), ("regent_control_v1", "rc1", 0, "hand"),
             ("necro_control_v1", "nc1", 0, "hand"), ("necro_control_v2", "nc2", 0, "hand")),
    "choice": (("fool_control_v1", "fc1", 2, "choice"), ("ironclad_control_v1", "ic1", 2, "choice"),
               ("ironclad_control_v2", "ic2", 6, "opt"), ("silent_control_v1", "sc1", 2, "choice"),
               ("regent_control_v1", "rc1", 2, "choice"), ("necro_control_v1", "nc1", 4, "choice")),
    "cre": (("fool_control_v1", "fc1", 4, "cr"), ("defect_detail_v1", "dd1", 4, "cre"),
            ("ironclad_control_v2", "ic2", 2, "cre"), ("silent_control_v1", "sc1", 4, "cre"),
            ("silent_control_v2", "sc2", 2, "cre"), ("regent_control_v1", "rc1", 4, "cr"),
            ("necro_control_v1", "nc1", 2, "cre"), ("necro_control_v2", "nc2", 2, "cre")),
    "pot": (("defect_detail_v1", "dd1", 2, "pot"), ("ironclad_control_v1", "ic1", 4, "pot"),
            ("ironclad_control_v2", "ic2", 4, "pot")),
}
# RL_FP_MERGE: entity rows by type; every mechanism feature column is nonzero on the rows of one type only
ROW_TYPES: dict[str, tuple[Ent, ...]] = {
    "r_card": (Ent.CARD,), "r_var": (Ent.VAR,), "r_relic": (Ent.RELIC,),
    "r_misc": (Ent.SEAT, Ent.CREATURE, Ent.POTION, Ent.POWER, Ent.MAP_NODE, Ent.OPTION, Ent.FORECAST, Ent.CELL)}
MECH_ROWS = {"relic": ("r_relic",) * 5,
             "class": ("r_var", "r_var", "r_var", "r_misc", "r_card", "r_card", "r_misc", "r_misc"),
             "tactical": ("r_misc",) * 7}
NAMES = ("hand", "choice", "cre", "pot", "ids", *ROW_TYPES, "acts")
CHECK = os.environ.get("RL_FP_CHECK", "0") == "1"  # tests: also count nonzero features outside their packed rows


def _type_mask(types: Any, ents: tuple[Ent, ...]) -> Any:
    m = types == int(ents[0])
    for e in ents[1:]:
        m = m | (types == int(e))
    return m


def _group_masks(types: Any, zone: Any) -> tuple[Any, Any, Any, Any]:
    """Token groups (numpy or torch, the same rule on host and device): disjoint, and each branch's mask is inside."""
    card = types == int(Ent.CARD)
    return (card & (zone == int(Zone.HAND)), (card & (zone == int(Zone.CHOICE))) | (types == int(Ent.OPTION)),
            types == int(Ent.CREATURE), types == int(Ent.POTION))


def unsupported(net: "SpireNet") -> str:
    """Why PACK cannot be used with ``net`` ("" = it can): modules whose branches are not in GROUPS."""
    if net.fool_control_v1 is not None and net.fool_control_v1.v2:
        return "fool_control_v1.v2"
    for a in ("orb_control_v1", "fool_control_v1", "defect_detail_v1", "ironclad_control_v1", "ironclad_control_v2",
              "silent_control_v1", "silent_control_v2", "regent_control_v1", "necro_control_v1", "necro_control_v2"):
        if getattr(net, a) is None:
            return f"no {a}"
    if net.regent_control_v2 is not None:
        return "regent_control_v2"
    return ""


# ---------------------------------------------------------------------------------------------------- host: capacities
_COUNT_LOCK = threading.Lock()
_COUNTS: list[tuple[Any, np.ndarray]] = []  # (block row0 (kept alive: identity), counts) of the last blocks


class Caps:
    """Row capacities per micro-batch shape, from exact host counts."""

    def __init__(self, net: "SpireNet") -> None:
        why = unsupported(net) if PACK else ""
        if why:
            raise RuntimeError(f"RL_FP_PACK: unsupported network ({why})")
        if MERGE and not columns_disjoint(net):
            raise RuntimeError("RL_FP_MERGE: unsupported decoder column layout")
        self.zone = net.silent_control_v1._c_zone if PACK else 0
        self.slots = (net.decoder.id_max > 0).sum(1).cpu().numpy().astype(np.int64)  # id slots per entity type
        self.caps: dict[Any, tuple[int, ...]] = {}
        self.regrows = 0

    def _counts(self, blk: Any) -> np.ndarray:
        """(samples, len(NAMES)) row counts of ``blk``, exact ("ids" and the token groups: upper bounds). Computed once
        per block (by the learner's ``prepare``, off the training path) and shared by its cards."""
        with _COUNT_LOCK:
            hit = next((c for r, c in _COUNTS if r is blk.row0), None)
            if hit is None:
                n = len(blk.counts)
                row0 = np.asarray(blk.row0)
                nt = 64  # entity types < 64
                key = np.repeat(np.arange(n, dtype=np.int64) * nt, np.diff(row0))
                ty = blk.types
                by_type = np.bincount(key + ty, minlength=n * nt).reshape(n, nt)
                rows = np.flatnonzero(ty == int(Ent.CARD))
                own, zone = key[rows] // nt, blk.raw[rows, self.zone]
                hand, choice = (np.bincount(own[zone == int(z)], minlength=n) for z in (Zone.HAND, Zone.CHOICE))
                t = lambda e: by_type[:, int(e)]  # noqa: E731
                slots = np.zeros(nt, np.int64)
                slots[:len(self.slots)] = self.slots
                hit = np.stack([
                    hand, choice + t(Ent.OPTION), t(Ent.CREATURE), t(Ent.POTION), by_type @ slots,
                    *(sum(t(e) for e in ents) for ents in ROW_TYPES.values()), blk.counts[:, 3]], 1).astype(np.int64)
                _COUNTS.append((blk.row0, hit))
                del _COUNTS[:-3]
            return hit

    def need(self, blk: Any, idx: np.ndarray) -> tuple[int, ...]:
        return tuple(self._counts(blk)[np.asarray(idx, np.int64)].sum(0).tolist())

    def fits(self, shape: Any, blk: Any, idx: np.ndarray) -> bool:
        cur = self.caps.get(shape)
        return cur is not None and all(n <= c for n, c in zip(self.need(blk, idx), cur))

    def ensure(self, shape: Any, blk: Any, idx: np.ndarray) -> bool:
        """Make the capacities of ``shape`` hold this micro-batch; True if existing ones grew (recapture)."""
        need, cur = self.need(blk, idx), self.caps.get(shape)
        if cur is not None and all(n <= c for n, c in zip(need, cur)):
            return False
        B, T = shape.batch, shape.tokens
        R = shape.rows
        prior = (0.14 * T * B, (1.0 if T < 150 else 0.06 * T) * B, 5.0 * B, 3.0 * B, 0.42 * 13 * R,
                 0.24 * R, 0.42 * R, 0.12 * R, 0.15 * R, 14.0 * B)
        full = (B * T,) * 4 + (13 * R,) + (R,) * 4 + (B * shape.actions,)
        new = []
        for j, (n, p, f) in enumerate(zip(need, prior, full)):
            if cur is not None and n <= cur[j]:
                new.append(cur[j])
                continue
            q = 4096 if j == 4 else 256 if B >= 64 else 64
            # small batches vary most and their packed rows cost little: room for every row, so they never grow
            new.append(f if B <= 48 else min(f, -(-int(max(n * 1.35, p * (1.0 + 2.0 / B ** 0.5))) // q) * q))
        assert all(n <= c for n, c in zip(need, new)), (need, new)
        self.caps[shape] = tuple(new)
        self.regrows += cur is not None
        return cur is not None


# ------------------------------------------------------------------------------------- device: row indices (no grad)
def _compact(sel: Tensor, val: Tensor, cap: int, fill: Tensor) -> tuple[Tensor, Tensor]:
    """``val`` of the selected rows packed into ``cap`` slots (others: ``fill``), and the number that did not fit."""
    rank = sel.cumsum(0)
    sink = cap + (torch.arange(sel.shape[0], device=sel.device) & 255)
    slot = torch.where(sel & (rank <= cap), rank - 1, sink)
    out = torch.cat([fill, val.new_zeros(256)]).scatter(0, slot, val)[:cap]
    return out, (rank[-1] - cap).clamp_min(0)


@torch.no_grad()
def prepare(net: "SpireNet", batch: dict[str, Tensor], caps: tuple[int, ...] | None) -> dict[str, Any]:
    """The "fp" entry of ``pre``: packed token rows per group (unused slots: BT, BT+1, ...), the id capacity (as a
    tensor's length) and ``lost`` (rows over capacity: always 0 with capacities from :class:`Caps`)."""
    types, dest = batch["types"], batch["dest"]
    B, T = batch["tok_mask"].shape
    BT = B * T
    out: dict[str, Any] = {}
    lost = torch.zeros((), dtype=torch.long, device=types.device)
    if PACK:
        assert caps is not None
        tok = dest < BT
        zone = batch["raw"][:, net.silent_control_v1._c_zone]
        for name, m, cap in zip(NAMES, _group_masks(types, zone), caps):
            fill = BT + torch.arange(cap, device=types.device)
            out[name], over = _compact(m & tok, dest.long(), cap, fill)
            lost = lost + over
    if MERGE:
        assert caps is not None
        M = types.shape[0]
        for name, cap in zip(ROW_TYPES, caps[5:9]):
            row = torch.arange(M, device=types.device)
            out[name], over = _compact(_type_mask(types, ROW_TYPES[name]), row, cap,
                                       M + torch.arange(cap, device=types.device))
            lost = lost + over
    if ACT:
        assert caps is not None
        leg = batch["act_mask"].reshape(-1)
        n = leg.shape[0]
        out["acts"], over = _compact(leg, torch.arange(n, device=leg.device), caps[9],
                                     n + torch.arange(caps[9], device=leg.device))
        lost = lost + over
    if BAG:
        assert caps is not None
        out["ids"] = torch.zeros(caps[4], dtype=torch.bool, device=types.device)
    out["lost"] = lost
    return out


# --------------------------------------------------------------------------------------------- PACK: the MLP branches
def _hidden(m: Any, pfx: str, f: Tensor) -> tuple[Tensor, Tensor]:
    ln, lin, out = ((m.ln, m.in_proj, m.out) if not pfx else
                    (getattr(m, pfx + "_ln"), getattr(m, pfx + "_in"), getattr(m, pfx + "_out")))
    return F.gelu(lin(ln(f)), approximate="tanh"), out.weight


def packed_branches(net: "SpireNet", P_tok: Tensor, pre: dict[str, Any], B: int, T: int) -> tuple[Tensor, Tensor]:
    """(P_tok + every branch's masked output, the fool-control global post residual (B, d))."""
    BT, d = P_tok.shape
    fp = pre["fp"]
    rows, vals = [], []
    for name, branches in GROUPS.items():
        idx = fp[name]
        cap = idx.shape[0]
        real = idx < BT
        pick = torch.where(real, idx, torch.arange(cap, device=idx.device) % BT)
        hs, ws = [], []
        for attr, key, j, pfx in branches:
            f, m = pre[key][j], pre[key][j + 1]
            h, w = _hidden(getattr(net, attr), pfx, f[pick])
            hs.append(h * (m[pick] * real).to(h.dtype).unsqueeze(-1))
            ws.append(w)
        # sum_i out_i(h_i) = one matmul over the concatenated hidden units
        vals.append(F.linear(torch.cat(hs, 1), torch.cat(ws, 1)).to(P_tok.dtype))
        # unused slots: distinct scratch rows after the tokens (offset per group)
        rows.append(torch.where(real, idx, idx + sum(r.shape[0] for r in rows)))
    fc = net.fool_control_v1
    g0 = torch.arange(B, device=P_tok.device) * T  # the GLOBAL token is token 0 of its sample
    f, m = pre["fc1"][6], pre["fc1"][7]
    h = F.gelu(fc.glob_in(fc.glob_ln(f[g0])), approximate="tanh")
    h = h * m[g0].to(h.dtype).unsqueeze(-1)
    g_in, g_post = F.linear(h, torch.cat([fc.glob_in_out.weight, fc.glob_post_out.weight], 0)).to(P_tok.dtype).chunk(2, 1)
    rows.append(g0)
    vals.append(g_in)
    n = sum(r.shape[0] for r in rows)
    delta = P_tok.new_zeros(BT + n, d).index_copy(0, torch.cat(rows), torch.cat(vals))[:BT]
    return P_tok + delta, g_post


# ------------------------------------------------------------------------------------------ MERGE: linear projections
def can_merge(net: "SpireNet", pre: dict[str, Any] | None, flags: Any) -> bool:
    if pre is None or not all(flags):
        return False
    need = ("relic_mech", "class_mech", "tactical_mech", "fool_mech", "class_deck_mech", "combat_tactical_v2",
            "pile_forecast_v1", "macro_obs_v1", "crystal_mech", "crystal_mech_v2", "coop_screen",
            "multiseat_intent_missing", "forecast_in", "calc_in", "ahead_in")
    return (all(getattr(net, a) is not None for a in need) and net.pile_forecast_v2 is None
            and net.macro_obs_v1.pubrun_fix_v1 is None
            and all(len(pre[k][0]) == len(v) for k, v in MECH_ROWS.items()))


def columns_disjoint(net: "SpireNet") -> bool:
    """The decoder's FORECAST | calc | AHEAD columns directly follow the input projection's and belong to those entity
    types only (read off the decoder's own tables); no parameter gradient of the screen table's padding row."""
    n = net.decoder.n_wide
    if not (net._fc_lo + net.config.d_id == net.in_proj.weight.shape[1] and net._fc_hi == net._cc_lo
            and net._cc_hi == net._ah_lo and net._ah_hi == n and net.coop_screen.padding_idx == 0
            and not bool(net.coop_screen.weight[0].any())):
        return False
    for lo, hi, ents in ((net._fc_lo, net._fc_hi, {Ent.FORECAST}), (net._cc_lo, net._cc_hi, {Ent.TURN, Ent.FOE, Ent.ROUTE}),
                         (net._ah_lo, net._ah_hi, {Ent.AHEAD})):
        t = ((net.decoder.num_wcol >= lo) & (net.decoder.num_wcol < hi)).any(1).nonzero().view(-1).tolist()
        if not set(t) <= {int(e) for e in ents}:
            return False
    return True


def merged_entities(net: "SpireNet", batch: dict[str, Tensor], dec_types: Tensor, e_id: Tensor, wide: Tensor,
                    pre: dict[str, Any], B: int, T: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """(entity rows x, global pre delta, global post delta, action delta) of ``SpireNet._forward`` section 1."""
    from .class_deck_mech import D_TRADER_EMB, N_TRADER_OPT_STATIC
    types = batch["types"]
    M = types.shape[0]
    d_id = net.config.d_id
    W = net.in_proj.weight

    def only(f: Tensor, m: Tensor) -> Tensor:
        return f * m.unsqueeze(-1).to(f.dtype)

    # 1. every row: all decoder columns (the FORECAST / calc / AHEAD columns are zero on other types: columns_disjoint),
    #    the entity type and the co-op screen as one-hot columns (their embedding tables are the weights: no contended
    #    embedding gradient). Multi-seat INTENT / FORECAST rows use their own weights for a few columns: add the
    #    weight difference on those rows.
    multi = batch["cond"][(batch["rel"][:, 0] // T).clamp(0, B - 1), 1] > 1
    intent = (dec_types == int(Ent.INTENT)) | (dec_types == int(Ent.FORECAST))
    miss = net._intent_missing_columns
    n_ty, n_sc = net.type_emb.num_embeddings, net.coop_screen.num_embeddings
    screen = torch.where(types == int(Ent.SEAT), (batch["raw"][:, net._seat_screen_slot].long() >> 1) & 15, 0)
    hot_ty = dec_types.long().unsqueeze(1) == torch.arange(n_ty, device=types.device)
    hot_sc = screen.unsqueeze(1) == torch.arange(1, n_sc, device=types.device)  # row 0: the padding row (zero)
    f_all = torch.cat([wide, only(wide[:, miss - d_id], intent & multi), hot_ty.to(wide.dtype), hot_sc.to(wide.dtype)], 1)
    w_all = torch.cat([W[:, d_id:], net.forecast_in.weight, net.calc_in.weight, net.ahead_in.weight,
                       net.multiseat_intent_missing - W[:, miss], net.type_emb.weight.T, net.coop_screen.weight[1:].T], 1)
    x = (F.linear(f_all, w_all, net.in_proj.bias) + F.linear(e_id, W[:, :d_id])).float()

    # 2. mechanism features: each on the packed rows of its entity type(s)
    parts: dict[str, list[tuple[Tensor, Tensor]]] = {k: [] for k in ROW_TYPES}
    g_feats: list[Tensor] = []
    g_pre: list[Tensor] = []
    g_post: list[Tensor] = []

    def add_g(f: Tensor, m: Any) -> None:
        g_feats.append(f)
        g_pre.append(m.global_in.weight)
        g_post.append(m.global_post.weight)

    for key, m in (("relic", net.relic_mech), ("class", net.class_mech), ("tactical", net.tactical_mech)):
        ef, gf = pre[key]
        ew, gpw, gpow = m.mech_weights(torch.float32)
        for name, f, w in zip(MECH_ROWS[key], ef, ew.split([f.shape[1] for f in ef], 1)):
            parts[name].append((f, w))
        g_feats.append(gf)
        g_pre.append(gpw)
        g_post.append(gpow)
    n0 = N_TRADER_OPT_STATIC
    fm, cd, ct, mo, pf = (net.fool_mech, net.class_deck_mech, net.combat_tactical_v2, net.macro_obs_v1,
                          net.pile_forecast_v1)
    card, cre, g = pre["fool"]
    parts["r_card"].append((card, fm.card_in.weight))
    parts["r_misc"].append((cre, fm.creature_in.weight))
    add_g(g, fm)
    card, power, relic, opt, lose, gain, g = pre["cdm"]
    w_opt = cd.option_in.weight
    parts["r_card"].append((card, cd.card_in.weight))
    parts["r_misc"] += [(power, cd.power_in.weight), (opt, w_opt[:, :n0])]
    parts["r_relic"].append((relic, cd.relic_in.weight))
    add_g(g, cd)
    card, pot, cre, g = pre["ct2"]
    parts["r_card"].append((card, ct.card_in.weight))
    parts["r_misc"] += [(pot, ct.potion_in.weight), (cre, ct.creature_in.weight)]
    add_g(g, ct)
    card, opt, mp, g = pre["mo1"][:4]
    parts["r_card"].append((card, mo.card_out.weight))
    parts["r_misc"] += [(opt, mo.option_out.weight), (mp, mo.map_node_out.weight)]
    add_g(g, mo)
    acts, act_w = [], []
    for key, m in (("cm1", net.crystal_mech), ("cm2", net.crystal_mech_v2)):
        cell, act, g = pre[key]
        parts["r_misc"].append((cell, m.cell_in.weight))
        acts.append(act)
        act_w.append(m.act_in.weight)
        g_feats.append(g)
        g_pre.append(torch.zeros_like(m.global_post.weight))
        g_post.append(m.global_post.weight)
    pf_feat, seat_on, b_tok = pre["pf1"]
    add_g(pf_feat, pf)

    rows, vals = [], []
    off = 0
    for name, ps in parts.items():
        idx = pre["fp"][name]
        cap = idx.shape[0]
        real = idx < M
        pick = torch.where(real, idx, torch.arange(cap, device=idx.device) % M)
        fs, ws = [f[pick] for f, _ in ps], [w for _, w in ps]
        if name == "r_misc":  # the pile-forecast seat rows read their sample's features
            fs.append(only(pf_feat[b_tok[pick]], seat_on[pick]))
            ws.append(pf.seat_in.weight)
        y = F.linear(only(torch.cat(fs, 1), real), torch.cat(ws, 1))
        if name == "r_misc":  # trader options: two embedding tables through the option projection
            alt = torch.arange(cap, device=idx.device) % cd.n_relic_rows
            for ids, emb, w in ((lose[pick], cd.lose_relic_emb.weight, w_opt[:, n0:n0 + D_TRADER_EMB]),
                                (gain[pick], cd.gain_relic_emb.weight, w_opt[:, n0 + D_TRADER_EMB:])):
                on = (ids > 0) & real
                y = y + F.linear(emb, w)[torch.where(on, ids, alt)] * on.to(y.dtype).unsqueeze(-1)
        rows.append(torch.where(real, idx, idx + off))  # unused slots: distinct scratch rows after the entity rows
        vals.append(y.to(x.dtype))
        off += cap
    x = x + x.new_zeros(M + off, x.shape[1]).index_copy(0, torch.cat(rows), torch.cat(vals))[:M]

    # 3. per-sample and per-action features
    both = F.linear(torch.cat(g_feats, 1), torch.cat([torch.cat(g_pre, 1), torch.cat(g_post, 1)], 0))
    d_pre, d_post = both.chunk(2, 1)
    return x, d_pre, d_post, F.linear(torch.cat(acts, 1), torch.cat(act_w, 1))


@torch.no_grad()
def outside(pre: dict[str, Any], types: Tensor) -> Tensor:
    """RL_FP_CHECK: number of nonzero mechanism-feature rows whose type is not in the feature's packed group (0)."""
    fs = [(n, f) for k, v in MECH_ROWS.items() for n, f in zip(v, pre[k][0])]
    c, m, t = pre["cdm"], pre["mo1"], pre["ct2"]
    fs += [("r_card", pre["fool"][0]), ("r_misc", pre["fool"][1]), ("r_card", c[0]), ("r_misc", c[1]), ("r_relic", c[2]),
           ("r_misc", c[3]), ("r_misc", c[4][:, None]), ("r_misc", c[5][:, None]), ("r_card", t[0]), ("r_misc", t[1]),
           ("r_misc", t[2]), ("r_card", m[0]), ("r_misc", m[1]), ("r_misc", m[2]), ("r_misc", pre["cm1"][0]),
           ("r_misc", pre["cm2"][0]), ("r_misc", pre["pf1"][1][:, None])]
    return torch.stack([((f != 0).any(1) & ~_type_mask(types, ROW_TYPES[n])).sum() for n, f in fs]).sum()


# ------------------------------------------------------------------------------------------ ACT: the action head
def packed_action_scores(net: "SpireNet", h: Tensor, P_act: Tensor, R_act: Tensor, cond: Tensor,
                         act_delta: Tensor | None, idx: Tensor, B: int, T: int, A: int) -> Tensor:
    """(B, A) action scores of ``SpireNet._forward`` section 5, computed on the legal rows ``idx`` (others: 0)."""
    from .model import _take
    BT, n, d, cap = B * T, B * A, h.shape[2], idx.shape[0]
    real = idx < n
    pick = torch.where(real, idx, torch.arange(cap, device=idx.device) % n)
    rel = R_act[pick]
    smp = pick // A
    ra = rel.reshape(-1)
    refs = _take(h.reshape(BT, d), ra, ra < BT).view(cap, 3 * d)
    if net.mend_target_gate is not None:
        target = rel[:, 1]
        local = target % T
        is_mend = (target < BT) & (local >= 2) & (local < 2 + cond[:, 1][smp])
        src, tgt, seat = refs.chunk(3, dim=1)
        refs = torch.cat([src, tgt * torch.where(is_mend, net.mend_target_gate, 1).unsqueeze(1), seat], dim=1)
    a = P_act[pick].to(h.dtype) + net.act_refs(refs) + net.act_ctx(h[:, 0])[smp]
    if act_delta is not None:
        a = a + act_delta[pick].to(a.dtype)
    sc = net.act_score(a).view(-1).float()
    slot = torch.where(real, idx, n + torch.arange(cap, device=idx.device))
    return sc.new_zeros(n + cap).index_copy(0, slot, sc)[:n].view(B, A)


# --------------------------------------------------------------------------------------------- BAG: one-pass gradient
class BagSumOnce(torch.autograd.Function):
    """``model._BagSum`` whose backward packs the nonzero ids into ``cap.shape[0]`` slots and adds them at once."""

    @staticmethod
    def forward(ctx: Any, ids: Tensor, table: Tensor, cap: Tensor) -> Tensor:
        ctx.save_for_backward(ids, cap)
        ctx.n_rows = table.shape[0]
        return F.embedding_bag(ids, table, mode="sum", padding_idx=0)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[None, Tensor, None]:
        ids, cap = ctx.saved_tensors
        n, scratch, C, K = ctx.n_rows, 1024, cap.shape[0], ids.shape[1]
        flat = ids.reshape(-1)
        fill = torch.full((C,), -1, dtype=torch.long, device=ids.device)
        at = _compact(flat > 0, torch.arange(flat.shape[0], device=ids.device), C, fill)[0]
        real = at >= 0
        pos = torch.where(real, at, torch.arange(C, device=ids.device) % flat.shape[0])
        dst = torch.where(real, flat[pos], n + (torch.arange(C, device=ids.device) & (scratch - 1)))
        out = grad.new_zeros(n + scratch, grad.shape[1]).index_add_(0, dst, grad[pos // K])
        return None, out[:n], None

