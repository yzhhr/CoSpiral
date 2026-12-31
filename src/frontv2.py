"""Front end v2 of SpireNet: organised features, few merged projections (retrained; NOT weight-compatible with v1).

Install on a freshly built SpireNet with ``frontv2.apply(net, {...})`` (archs.py: ext {"front": {...}}); works with the
stock blocks and with archs.TrunkExt. Everything before the transformer is replaced; trunk, heads, conditioning, value and
the parameter-free extractors (CompiledSpireNet._extract_all -> ``pre``) are unchanged.

pack (no grad, parameter free; could move to the actors):
  every scalar feature is assigned to exactly one row segment of the padded layout and concatenated there (bf16):
    TOK (B*T rows)  token entity columns, relic/class/fool/tactical-map/cdm/ct2/macro/crystal-cell columns, all
                    *_control / defect_detail features + their masks, acting-seat flag
    KID (Nk rows)   power/intent/forecast/calc columns, tactical power + forecast fix, cdm power, calc5/calc6 kids,
                    STRUCT_REF / PUB_* numbers, forecast candidate-group sums, sums over kids owned by a kid
    VAR (Nv rows)   var columns + class var buckets          ACT (B*A rows)  action columns + crystal action features
    GLB (B rows)    every global mechanism vector, fool_control glob, act dominion
  Categorical ids stay an embedding bag; LUT-style extras (armed relic, trade relics, roles, ...) are extra id rows.
learned (one GEMM per segment for the numbers + one for the gathered/embedded part):
  tok:  [x | g | s] = P_tok(F_tok) + E_tok(ids);   s = compact link state (d_s)
  var:  v = gelu(P_var(F) + E_var(ids, s[src], s[tgt]))          (links only for AoE vars)
  kid:  k = gelu(P_kid(F) + E_kid(ids, s[related], sum v, child ids))
  tok:  x + O([gelu(g), s[related], sum_out-edges s, sum_in-edges s, sum v, sum k])     one merged output GEMM
  glb:  [pre | post | seat] = P_glb(F_glb) + E_glb(dominion id, sum of k over run-level kids)
There is no row capacity beyond the collator's own padded shape, so no row can overflow."""
from __future__ import annotations
import os
import types as _types
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

import spire.model as SM
from spire.model import FULL_FAST_FLAGS, MAX_RANDOM_BAN_CARDS, PLAN_ASC_MASK, PLAN_ID_SHIFT, _take
from spire.schema import StructRefRole, Zone
from spire.tokenize import CYCLE_BAN_SLOTS, Ent, Mode

TOK_TYPES = tuple(range(int(Ent.GLOBAL), int(Ent.CELL) + 1))
KID_TYPES = (13, 14, 15) + tuple(range(int(Ent.FORECAST), int(Ent.CALC6R6_RUN)))
VAR_TYPES, ACT_TYPES = (int(Ent.VAR),), (int(Ent.ACTION),)
STRUCT0 = int(Ent.STRUCT_REF)
SINK = 256
N_INTENT_HOT = 32

# segment of every float tensor of ``pre``: M = unpadded entity rows, T = padded token rows, K = padded kid rows,
# G = per sample, A = padded action rows. value = (row space, segment)
PRE_SEG: dict[str, tuple[str, str]] = {}
for _i in range(5):
    PRE_SEG[f"relic.0.{_i}"] = ("M", "tok")
for _i in range(8):
    PRE_SEG[f"class.0.{_i}"] = ("M", "var" if _i < 3 else "tok")
for _i in range(7):
    PRE_SEG[f"tactical.0.{_i}"] = ("M", "tok" if _i in (3, 4, 5) else "kid")
PRE_SEG.update({k: ("M", "tok") for k in ("fool.0", "fool.1", "cdm.0", "cdm.2", "cdm.3", "ct2.0", "ct2.1", "ct2.2",
                                          "mo1.0", "mo1.1", "mo1.2", "cm1.0", "cm2.0", "pf1.1")})
PRE_SEG["cdm.1"] = ("M", "kid")
PRE_SEG.update({k: ("K", "kid") for k in ("c5.0", "c5.6", "c5.9", "c6.0", "c6.3")})
PRE_SEG.update({k: ("G", "glb") for k in ("relic.1", "class.1", "tactical.1", "fool.2", "cdm.6", "ct2.3", "pf1.0",
                                          "mo1.3", "cm1.2", "cm2.2")})
PRE_SEG.update({k: ("A", "act") for k in ("cm1.1", "cm2.1")})
for _m, _n in (("oc1", 1), ("fc1", 4), ("dd1", 3), ("ic1", 3), ("ic2", 4), ("sc1", 3), ("sc2", 2), ("rc1", 3),
               ("nc1", 3), ("nc2", 2)):
    for _i in range(2 * _n):  # (features, row mask) pairs
        PRE_SEG[f"{_m}.{_i}"] = ("T", "tok")
PRE_SEG["fc1.6"] = PRE_SEG["fc1.7"] = ("T0", "glb")  # GLOBAL-token rows only
# tensors of ``pre`` that are not scalar features: ids / links consumed explicitly, or masks implied by the type one-hot
PRE_OTHER = {"cdm.4": "id (lost relic)", "cdm.5": "id (gained relic)", "pf1.2": "row -> sample index",
             "ext_tok_kid.0": "types", "ext_tok_kid.1": "raw", "ext_tok_kid.2": "types", "ext_tok_kid.3": "raw",
             "c5.1": "id (potion)", "c5.2": "id valid", "c5.3": "id valid", "c5.4": "= type POT_CALC",
             "c5.5": "= type POT_CALC", "c5.7": "= type CARD_X_CALC", "c5.8": "= type CARD_X_CALC",
             "c5.10": "= type FOE_CALC5", "c5.11": "= type FOE_CALC5", "c5.12": "row -> sample index",
             "c6.1": "= type FOE_CALC6", "c6.2": "= type FOE_CALC6", "c6.4": "= type TURN_CALC6",
             "c6.5": "= type TURN_CALC6", "c6.6": "row -> sample index", "c6.7": "link (seat token)",
             "c6.8": "link valid"}


def flat(p: Any, pre: str = ""):
    if isinstance(p, Tensor):
        yield pre, p
    elif isinstance(p, dict):
        for k, v in p.items():
            yield from flat(v, pre + k)
    elif isinstance(p, (tuple, list)):
        for i, v in enumerate(p):
            yield from flat(v, f"{pre}.{i}")


def _symlog(x: Tensor) -> Tensor:
    return (x.sign() * x.abs().log1p()).clamp(-8.0, 8.0)


def _bits(x: Tensor, n: int) -> list[Tensor]:
    return [((x >> b) & 1).float() for b in range(n)]


class _Bag(torch.autograd.Function):
    """Sum of embedding rows (id 0 = none) with an atomic table gradient; none-ids go to spread scratch rows."""

    @staticmethod
    def forward(ctx, ids, table):
        ctx.save_for_backward(ids)
        ctx.n = table.shape[0]
        return F.embedding_bag(ids, table, mode="sum", padding_idx=0)

    @staticmethod
    def backward(ctx, grad):
        (ids,) = ctx.saved_tensors
        n, scratch = ctx.n, 1024
        out = grad.new_zeros(n + scratch, grad.shape[1])
        spread = n + torch.arange(ids.shape[0], device=ids.device) % scratch
        for j in range(ids.shape[1]):
            col = ids[:, j]
            out.index_add_(0, torch.where(col > 0, col, spread), grad)
        out[0].zero_()
        return None, out[:n]


class SegDecoder(nn.Module):
    """FeatureDecoder restricted to the entity types of one segment: type one-hot + only that segment's columns."""

    def __init__(self, layout, types: tuple[int, ...]) -> None:
        super().__init__()
        t = {k: torch.from_numpy(v) for k, v in layout.decoder_tables().items()}
        tl = [x for x in types if x < STRUCT0]
        nw = layout.n_wide
        cols = sorted({int(c) for x in tl for c in t["num_wcol"][x] if int(c) < nw})
        kn = max(1, max(int((t["num_wcol"][x] < nw).sum()) for x in tl))
        for x in tl:  # used slots come first in every row
            assert bool((t["num_wcol"][x][kn:] >= nw).all())
        self.k_ids = max(1, max(int((t["id_max"][x] > 0).sum()) for x in tl))
        for x in tl:
            assert bool((t["id_max"][x][self.k_ids:] == 0).all())
        self.cols, self.types, self.n = cols, types, len(types) + len(cols)
        nt = t["num_wcol"].shape[0]
        ok = torch.zeros(nt, dtype=torch.bool)
        ok[list(tl)] = True
        remap = torch.full((nw + 1,), len(cols), dtype=torch.long)
        remap[cols] = torch.arange(len(cols))
        wcol = torch.where(ok[:, None], remap[t["num_wcol"][:, :kn].long()], len(cols))
        for k in ("num_src", "num_src2", "num_mode", "num_arg", "num_scale", "num_null"):
            self.register_buffer(k, t[k][:, :kn].clone(), persistent=False)
        self.register_buffer("num_wcol", wcol, persistent=False)
        for k in ("id_slot", "id_add", "id_max", "id_off"):
            v = t[k][:, :self.k_ids].clone()
            v[~ok] = 0
            self.register_buffer(k, v, persistent=False)
        self.register_buffer("tlist", torch.tensor(types), persistent=False)

    def forward(self, t: Tensor, raw: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """(ids (R, k), type one-hot (R, nt), wide (R, n_cols))"""
        raw = raw.int()
        ids = torch.gather(raw, 1, self.id_slot[t]).long() + self.id_add[t]
        ids = torch.minimum(ids.clamp(min=0), self.id_max[t]) + self.id_off[t]
        xi = torch.gather(raw, 1, self.num_src[t])
        x, y = xi.float(), torch.gather(raw, 1, self.num_src2[t]).float()
        mode, arg = self.num_mode[t], self.num_arg[t]
        sx = x * self.num_scale[t]
        out = torch.where(mode == int(Mode.LIN), sx, _symlog(sx))
        out = torch.where(mode == int(Mode.BIT), ((xi >> arg) & 1).float(), out)
        out = torch.where(mode == int(Mode.EQ), (xi == arg).float(), out)
        missing = xi == -1
        out = torch.where(mode == int(Mode.MISS), missing.float(), out)
        out = torch.where(mode == int(Mode.RATIO), (x / y.clamp(min=1.0)).clamp(-2.0, 2.0), out)
        out = torch.where(mode == int(Mode.SYMDIFF), _symlog((x - y) * self.num_scale[t]), out)
        out = torch.where(mode == int(Mode.SYMPROD), _symlog(sx * y), out)
        out = out.masked_fill(self.num_null[t] & missing, 0.0)
        n = len(self.cols)
        wide = out.new_zeros(out.shape[0], n + 1).scatter(1, self.num_wcol[t], out)[:, :n]
        return ids, (t.unsqueeze(-1) == self.tlist).float(), wide


# co-op, several acting seats: every feature group that can be nonzero on an enemy token; its value may depend on the acting seat
SEAT_REF = ("class.0.3", "class.0.7", "fool.1", "ct2.2", "fc1.4", "fc1.5", "dd1.4", "dd1.5", "ic2.2", "ic2.3", "sc1.4", "sc1.5", "sc2.2", "sc2.3", "rc1.4", "rc1.5", "nc1.2", "nc1.3", "nc2.2", "nc2.3")


def seat_ref_cols(front):
    """{packed token column: SEAT_REF column}"""
    p, out = len(front.dec_tok.types) + len(front.dec_tok.cols), {}
    for nm, w in front.plan["tok"]:
        if nm in SEAT_REF: out.update({p + i: len(out) + i for i in range(w)})
        p += w
    return out


LEAN = os.environ.get("FRONT_LEAN", "1") == "1"  # flat path: write/read only the token rows that are used (0: the plain formulation, for tests)


class _Rows(torch.autograd.Function):
    """h[idx] as float32 for a few rows of a big bf16 matrix; one zero-filled float32 buffer collects the gradient (repeated rows sum in float32)"""

    @staticmethod
    def forward(ctx, h, idx):
        ctx.save_for_backward(idx); ctx.n, ctx.dt = h.shape[0], h.dtype
        return h.index_select(0, idx).float()

    @staticmethod
    def backward(ctx, g):
        (idx,) = ctx.saved_tensors
        return g.new_zeros(ctx.n, g.shape[1]).index_add_(0, idx, g).to(ctx.dt), None


def seat_tokens(act_seat, row, G):
    """token row of the acting seat behind each per-decision row (N: none)"""
    N = row.shape[0]
    return torch.full((G + 1,), N, dtype=torch.long, device=row.device).scatter(0, torch.where(act_seat, row, G), torch.arange(N, device=row.device))[:G]


def add_rows(x, idx, y):
    """x with y added to rows idx (idx == len(x): dropped); the gradient of y is a plain read of those rows"""
    N = x.shape[0]; ok = idx < N; j = torch.where(ok, idx, 0)
    return x.index_add(0, j, y.to(x.dtype) * ok[:, None].to(x.dtype))


class FrontV2(nn.Module):
    def __init__(self, net: SM.SpireNet, *, d_g: int = 192, d_s: int = 64, d_v: int = 128, d_k: int = 192,
                 row_mlp: bool = False, row_norm: bool | None = None, zero_mech: bool = False, bf16_res: bool = False, hidden_rows: int = 0, in_norm: bool = True, seat_ref: bool = False, owner_char: bool = False, init_std: float = 0.02) -> None:
        """row_mlp: LayerNorm + one hidden layer on the packed kid / var rows and LayerNorm on the related-entity summary
        (v1's phi_kid / phi_var; without it these paths start 3-30x weaker than the direct features and stay underused).
        row_norm (default = row_mlp): the LayerNorms alone, i.e. every kid / var row is ONE wide matmul -> LayerNorm -> GELU.
        bf16_res: under bf16 autocast the token residual stream enters the trunk as bf16 (else in_norm makes it float32).
        zero_mech: the direct manual token / global / action columns start at 0, as in v1."""
        super().__init__()
        cfg, d, di = net.config, net.config.d_model, net.config.d_id
        L = net._front_layout
        self.d, self.di, self.d_g, self.d_s, self.d_v, self.d_k = d, di, d_g, d_s, d_v, d_k
        assert cfg.char_experts == 0 and not cfg.pile_forecast_v2
        self.has_so, self.has_pv2, self.has_c5 = net.structured_obs is not None, net.public_inputs_v2 is not None, \
            net.calc5_inputs is not None
        self.dec_tok, self.dec_kid = SegDecoder(L, TOK_TYPES), SegDecoder(L, KID_TYPES)
        self.dec_var, self.dec_act = SegDecoder(L, VAR_TYPES), SegDecoder(L, ACT_TYPES)
        miss = net._intent_missing_columns.tolist()  # column of in_proj = d_id + wide column
        self.register_buffer("miss_cols", torch.tensor([self.dec_kid.cols.index(c - di) for c in miss]), persistent=False)
        self.screen_slot = net._seat_screen_slot if net.coop_screen is not None else None
        # extra id rows (appended to the shared table; 0 stays "none")
        reg, n = {}, 0
        rel_rows = L.regions["relic"][1]
        for k, r in (("armed", rel_rows), ("lose", rel_rows), ("gain", rel_rows), ("screen", 16), ("sr_role", 8),
                     ("sr_ct", 32), ("pcm_role", 8), ("enc2", L.regions["encounter"][1]), ("stuck", 16), ("ms_type", 8),
                     ("ms_rider", 16), ("ms_combo", 64), ("pkind", 16), ("ikind", 16), ("vcat", 8), ("mord", 33),
                     ("sord", 33), ("dom", 16), ("hidden", hidden_rows),
                     ("owner_char", L.character_rows if owner_char else 0)):  # hidden: learned "not given" ids for partial views (visibility.py)
            reg[k] = L.n_rows + n
            n += r
        self.reg, self.n_vocab = reg, L.n_rows
        self.ban_map = tuple(int(getattr(net, "_ban_card_" + q, 0)) for q in ("rows", "off", "levels", "static_off"))
        self.extra = nn.Parameter(torch.empty(n, di).normal_(0.0, init_std))
        # every card / relic / potion / orb / arrow / option / creature row of a player and every action row names its owner's character (id slot
        # behind the others, rows start at zero); its owner seat is one of the row's ordinary ids already
        self.owner_char = owner_char
        if owner_char:
            with torch.no_grad(): self.extra[reg["owner_char"] - L.n_rows:].zero_()
        # raw slot holding the owner seat of every entity type that has one (visibility.py)
        so = torch.full((int(max(Ent)) + 1,), -1, dtype=torch.long)
        for e in (Ent.CARD, Ent.CREATURE, Ent.RELIC, Ent.POTION, Ent.ORB, Ent.ARROW, Ent.OPTION, Ent.SEAT, Ent.ACTION):
            so[int(e)] = L.slot(e, next(q.src for q in L.specs[e].ids if q.table == "p:seat"))
        self.register_buffer("seat_slot", so, persistent=False)
        # feature columns: read off a dry run of the extractor on an empty batch
        self.plan: dict[str, list[tuple[str, int]]] = {"tok": [], "kid": [], "var": [], "act": [], "glb": []}
        pre = net._front_pre
        seen = set()
        for nm, x in flat(pre):
            if nm in PRE_OTHER:
                continue
            if nm not in PRE_SEG:
                raise ValueError(f"frontv2: extractor output {nm} {tuple(x.shape)} has no segment")
            w = 1 if x.dim() == 1 else x.shape[1]
            self.plan[PRE_SEG[nm][1]].append((nm, w))
            seen.add(nm)
        self.widths = {k: sum(w for _, w in v) for k, v in self.plan.items()}
        self.n_so = (6 + 17 + 11 + 4 + 17 + N_INTENT_HOT) if self.has_so else 0
        self.n_pv2 = (25 + 19 + 19 + 14 + 14 + 14) if self.has_pv2 else 0
        self.n_child = (6 if self.has_so else 0) + (25 if self.has_pv2 else 0)
        c_tok = self.dec_tok.n + self.widths["tok"]
        c_kid = self.dec_kid.n + 4 + self.widths["kid"] + self.n_so + self.n_pv2 + self.n_child
        # co-op, several seats may act (perseat.py): the few seat-dependent columns of shared rows travel on extra kid rows, in columns of their
        # own behind all others; the actor adds them, pack() leaves them zero, so single-player records keep their bytes
        self.seat_ref, self.c_kid0 = seat_ref, c_kid
        self.n_ref = sum(w for n, w in self.plan["tok"] if n in SEAT_REF) if seat_ref else 0
        c_kid += self.n_ref
        c_var, c_act = self.dec_var.n + self.widths["var"], self.dec_act.n + self.widths["act"]
        assert net.history_proj is None, "frontv2: public_history is not mapped"
        c_glb = self.widths["glb"] + (8 if self.has_c5 else 0)
        self.c = dict(tok=c_tok, kid=c_kid, var=c_var, act=c_act, glb=c_glb)
        self.k_tok, self.k_act = 13 + owner_char, self.dec_act.k_ids + owner_char  # id slots per row
        o = d + d_g + d_s
        lin = nn.Linear
        self.p_tok, self.e_tok = lin(c_tok, o, bias=False), lin(di, o)
        self.p_kid, self.e_kid = lin(c_kid, d_k, bias=False), lin(di + d_s + d_v + di, d_k)
        self.p_var, self.e_var = lin(c_var, d_v, bias=False), lin(di + 2 * d_s, d_v)
        self.p_act, self.e_act = lin(c_act, d, bias=False), lin(di + d_v, d, bias=False)
        self.out = lin(d_g + 3 * d_s + d_v + d_k, d, bias=False)
        self.p_glb = lin(c_glb, 3 * d, bias=False)
        self.e_glb = lin(di + d_k, 3 * d, bias=False)
        self.row_mlp, self.bf16_res, self.in_norm = row_mlp, bf16_res, in_norm  # in_norm False: the output matmul IS the trunk input (every block norms its input anyway)
        self.row_norm = row_mlp if row_norm is None else row_norm
        if self.row_norm:
            self.n_s, self.n_v, self.n_k = nn.LayerNorm(d_s), nn.LayerNorm(d_v), nn.LayerNorm(d_k)
        if row_mlp:
            self.h_v, self.h_k = lin(d_v, d_v), lin(d_k, d_k)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=init_std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        if zero_mech:
            with torch.no_grad():
                self.p_tok.weight[:d, self.dec_tok.n:] = 0.0
                self.p_act.weight[:, self.dec_act.n:] = 0.0
                self.p_glb.weight.zero_()

    # ------------------------------------------------------------------ input contract
    # mech = the extractor's part of the input, weight independent, produced on the learner (mech_from_pre) or on an actor
    # (to_coo there, from_coo here):
    #   M_tok (B*T, w) M_kid (Nk, w) M_var (Nv, w) M_act (B*A, w) M_glb (B, w)   scalar features, column order self.plan
    #   I_lose I_gain I_aseat (B*T)  I_pot I_potst I_seat (Nk)                   ids / flags / token links (0 = none)
    def spaces(self, B, T, Nk, Nv, A):
        """Flat address space of the sparse form: [(name, rows, width)]; ids last."""
        n = dict(tok=B * T, kid=Nk, var=Nv, act=B * A, glb=B)
        return ([("M_" + g, n[g], self.widths[g]) for g in ("tok", "kid", "var", "act", "glb")],
                [(i, B * T, 1) for i in ("I_lose", "I_gain", "I_aseat")] + [(i, Nk, 1) for i in ("I_pot", "I_potst", "I_seat")])

    @torch.no_grad()
    def mech_from_pre(self, batch, pre: dict[str, Any]) -> dict[str, Tensor]:
        types, dest = batch["types"], batch["dest"]
        B, T = batch["tok_mask"].shape
        A, Nk, Nv = batch["act_mask"].shape[1], batch["kid_mask"].shape[0], batch["var_mask"].shape[0]
        BT = B * T
        dt = self._dt(types.device)
        P = dict(flat(pre))
        row, row_ok = self._rows(dest, types.shape[0], BT + Nk + Nv + B * A)
        rng = dict(tok=(0, BT), kid=(BT, BT + Nk), var=(BT + Nk, BT + Nk + Nv), act=(BT + Nk + Nv, BT + Nk + Nv + B * A))
        o = {}
        for seg, plan in self.plan.items():
            out = []
            lo, hi = rng.get(seg, (0, B))
            for nm, w in plan:
                x, space = P.get(nm), PRE_SEG[nm][0]
                if x is None or x.shape[0] == 0:  # skipped by the batch flags: all rows zero
                    out.append(torch.zeros(hi - lo, w, device=types.device, dtype=dt))
                    continue
                x = x.reshape(x.shape[0], w)
                if space == "M":
                    x = torch.where(row_ok[lo:hi, None], x[row[lo:hi]].to(dt), 0)
                elif space == "T0":
                    x = x.reshape(B, T, w)[:, 0]
                out.append(x.to(dt))
            o["M_" + seg] = torch.cat(out, 1) if out else torch.zeros(hi - lo, 0, device=types.device, dtype=dt)
        z = torch.zeros(BT, dtype=torch.long, device=types.device)

        def at(nm):
            return torch.where(row_ok[:BT], P[nm][row[:BT]].long(), 0) if P.get(nm) is not None else z
        o["I_lose"], o["I_gain"], o["I_aseat"] = at("cdm.4"), at("cdm.5"), at("pf1.1")
        zk = torch.zeros(Nk, dtype=torch.long, device=types.device)
        o["I_pot"] = o["I_potst"] = o["I_seat"] = zk
        if "c5.1" in P:
            o["I_pot"] = torch.where(P["c5.4"] & P["c5.2"], P["c5.1"].long(), 0)
            o["I_potst"] = torch.where(P["c5.4"] & P["c5.3"], P["c5.1"].long(), 0)
        if "c6.8" in P:  # 1 + token index inside the sample
            o["I_seat"] = torch.where(P["c6.8"], P["c6.7"].long() % T + 1, 0)
        return o

    @torch.no_grad()
    def to_coo(self, mech, caps=None):
        """Sparse form: (i32 flat address, bf16 value) of the scalars and (i32 address, i16 value) of the ids; exact."""
        out = {}
        for tag, pre_ in (("f", "M_"), ("i", "I_")):
            adr, val, off = [], [], 0
            for nm in [n for n in ("M_tok", "M_kid", "M_var", "M_act", "M_glb", "I_lose", "I_gain", "I_aseat", "I_pot",
                                   "I_potst", "I_seat") if n.startswith(pre_)]:
                x = mech[nm].reshape(-1)
                j = x.nonzero()[:, 0]
                adr.append(j + off)
                val.append(x[j])
                off += x.numel()
            adr, val = torch.cat(adr), torch.cat(val)
            cap = caps[tag] if caps else -(-(adr.numel() + 1) // 4096) * 4096
            assert adr.numel() <= cap, "capacity must come from the collator's exact count"
            out["adr_" + tag] = F.pad(adr, (0, cap - adr.numel()), value=off).to(torch.int32)  # off = dropped sink cell
            out["val_" + tag] = F.pad(val, (0, cap - val.numel())).to(torch.bfloat16 if tag == "f" else torch.int16)
        return out

    @torch.no_grad()
    def from_coo(self, coo, B, T, Nk, Nv, A):
        fs, is_ = self.spaces(B, T, Nk, Nv, A)
        o = {}
        for tag, sp in (("f", fs), ("i", is_)):
            n = sum(r * w for _, r, w in sp)
            x = torch.zeros(n + 1, device=coo["adr_f"].device, dtype=coo["val_" + tag].dtype)
            x = x.scatter(0, coo["adr_" + tag].long(), coo["val_" + tag])
            lo = 0
            for nm, r, w in sp:
                y = x[lo:lo + r * w]
                o[nm] = y.view(r, w) if tag == "f" else y.long()
                lo += r * w
        return o

    @staticmethod
    def _dt(dev):
        return torch.get_autocast_dtype(dev.type) if torch.is_autocast_enabled(dev.type) else torch.float32

    @staticmethod
    def _rows(dest, M, N):
        """padded slot -> (unpadded row, exists)"""
        inv = torch.full((N + 2,), M, dtype=torch.long, device=dest.device).scatter(
            0, dest, torch.arange(M, device=dest.device))
        ok = inv[:N] < M
        return torch.where(ok, inv[:N], 0), ok

    # ------------------------------------------------------------------ parameter-free packing
    @torch.no_grad()
    def pack(self, net, batch, mech: dict[str, Tensor]) -> dict[str, Tensor]:
        """mech + the raw batch (entity decoder, links, table kids) -> model inputs of :meth:`forward`."""
        types, raw, rel, dest, edges = (batch[k] for k in ("types", "raw", "rel", "dest", "edges"))
        B, T = batch["tok_mask"].shape
        A, Nk, Nv = batch["act_mask"].shape[1], batch["kid_mask"].shape[0], batch["var_mask"].shape[0]
        BT = B * T
        k0, v0, a0 = BT, BT + Nk, BT + Nk + Nv
        N, M, dev = a0 + B * A, types.shape[0], types.device
        dt = self._dt(dev)
        row, row_ok = self._rows(dest, M, N)
        seg_rng = dict(tok=(0, BT), kid=(k0, v0), var=(v0, a0), act=(a0, N))

        def ent(seg):
            lo, hi = seg_rng[seg]
            r, ok = row[lo:hi], row_ok[lo:hi]
            t = torch.where(ok, types[r].long(), 0)
            return t, torch.where(ok[:, None], raw[r], 0), torch.where(ok[:, None], rel[r], N)

        def feats(seg):
            return [mech["M_" + seg].to(dt)]

        o: dict[str, Tensor] = {}
        # --- tokens
        tt, tr, trel = ent("tok")
        ids, hot, wide = self.dec_tok(tt, tr)
        cols = [ids[:, j] for j in range(ids.shape[1])] + [torch.zeros_like(tt)] * (self.k_tok - self.owner_char - ids.shape[1])
        last, prev = cols[-1], cols[-2]
        if self.screen_slot is not None:
            sc = torch.where(tt == int(Ent.SEAT), (tr[:, self.screen_slot].long() >> 1) & 15, 0)
            last = torch.where(sc > 0, self.reg["screen"] + sc, last)
        if self.has_pv2:
            p2 = net.public_inputs_v2
            rid = tr[:, p2._r_id].long()
            armed = (tt == int(Ent.RELIC)) & (((tr[:, p2._r_flags].int() >> 3) & 1) != 0)
            rid = torch.where((rid > 0) & (rid < p2._relic_rows), rid, 0)  # row 0 of the region: armed, unknown relic
            last = torch.where(armed, self.reg["armed"] + rid, last)
        lose, gain = mech["I_lose"], mech["I_gain"]
        last = torch.where(lose > 0, self.reg["lose"] + lose, last)
        prev = torch.where(gain > 0, self.reg["gain"] + gain, prev)
        cols[-1], cols[-2] = last, prev
        if self.owner_char:
            cols.append(torch.where(tt != int(Ent.SEAT), self._owner_char(batch["cond"], tt, tr, T), 0))
        o["ids_tok"] = torch.stack(cols, 1)
        o["F_tok"] = torch.cat([hot.to(dt), wide.to(dt), *feats("tok")], 1)
        o["act_seat"] = mech["I_aseat"] > 0
        # --- vars
        vt, vr, vrel = ent("var")
        o["ids_var"], hot, wide = self.dec_var(vt, vr)
        o["F_var"] = torch.cat([hot.to(dt), wide.to(dt), *feats("var")], 1)
        # --- actions
        at_, ar, arel = ent("act")
        o["ids_act"], hot, wide = self.dec_act(at_, ar)
        if self.owner_char:
            o["ids_act"] = torch.cat([o["ids_act"], self._owner_char(batch["cond"], at_, ar, A)[:, None]], 1)
        o["F_act"] = torch.cat([hot.to(dt), wide.to(dt), *feats("act")], 1)
        # --- kids
        kt, kr, krel = ent("kid")
        own = krel[:, 0]
        own_ok = own < BT
        own_s = torch.where(own_ok, own, 0)
        kid_owned = (own >= k0) & (own < v0)  # STRUCT_REF / PUB_CARD_META of a POWER kid
        own2 = torch.where(kid_owned, krel[torch.where(kid_owned, own - k0, 0), 0], N)  # that kid's token
        own_tok = torch.where(own_ok, own, own2)
        ids, hot, wide = self.dec_kid(kt, kr)
        kc = [ids[:, j] if j < ids.shape[1] else torch.zeros_like(kt) for j in range(5)]
        multi = (batch["cond"][own_s // T, 1] > 1) & own_ok & ((kt == int(Ent.INTENT)) | (kt == int(Ent.FORECAST)))
        fk = [hot, wide, wide[:, self.miss_cols] * multi[:, None], *feats("kid")]
        child = []
        if self.has_so:
            f, kc, sr6 = self._struct_obs(net.structured_obs, kt, kr, own, own_ok, v0, BT, kc)
            fk += f
            child.append(sr6)
        if self.has_pv2:
            f, kc, pcm = self._public(net.public_inputs_v2, kt, kr, own, own_ok, own_s, v0, tt, tr, B, T, kc)
            fk += f
            child.append(pcm)
        if self.has_c5:
            c5 = net.calc5_inputs
            kc[0] = torch.where(mech["I_pot"] > 0, c5._pot_off + mech["I_pot"], kc[0])
            kc[1] = torch.where(mech["I_potst"] > 0, c5._pot_st_off + mech["I_potst"], kc[1])
        ar_k = torch.arange(Nk, device=dev)
        o["kid_parent"] = torch.where(kid_owned, own - k0, Nk + (ar_k & (SINK - 1)))
        if child:
            ch = torch.cat(child, 1)
            fk.append(ch.new_zeros(Nk + SINK, ch.shape[1]).index_add(0, o["kid_parent"], ch)[:Nk])
        o["ids_kid"] = torch.stack(kc, 1)
        if self.seat_ref:
            fk.append(kt.new_zeros(Nk, self.n_ref))
        o["F_kid"] = torch.cat([x.to(dt) for x in fk], 1)
        own_any = own_tok
        seat = mech["I_seat"]  # TURN_CALC6 reports to its seat token
        own_tok = torch.where((seat > 0) & (own_any < BT), torch.where(own_any < BT, own_any, 0) // T * T + seat - 1, own_tok)
        ok = own_tok < BT
        o["kid_dst"] = torch.where(ok, own_tok, BT + (ar_k & (SINK - 1)))
        run = torch.zeros_like(ok)
        for e in (Ent.STRUCT_REF, Ent.PUB_CARD_META, Ent.POT_CALC, Ent.FOE_CALC6, Ent.TURN_CALC6):
            run = run | (kt == int(e))
        o["kid_glb"] = torch.where(run & (own_any < BT), torch.where(own_any < BT, own_any, 0) // T,
                                   B + (ar_k & (SINK - 1)))
        # --- links (token rows): token / kid related entity, AoE var source and target
        vsrc, vtgt = vrel[:, 0], vrel[:, 1]
        aoe = (vsrc < BT) & (vtgt < BT)
        link = torch.cat([trel[:, 1], krel[:, 1], torch.where(aoe, vsrc, N), torch.where(aoe, vtgt, N)])
        lok = link < BT
        o["link_ok"] = lok
        o["link"] = torch.where(lok, link, torch.arange(link.shape[0], device=dev) % BT)
        ar_v = torch.arange(Nv, device=dev)
        # var destinations live in [tokens | kids | actions | sink]
        vd = torch.where(vsrc < v0, vsrc, torch.where((vsrc >= a0) & (vsrc < N), vsrc - Nv,
                                                      N - Nv + (ar_v & (SINK - 1))))
        o["var_dst"] = vd
        o["var_tgt"] = torch.where(aoe, vtgt, N - Nv + (ar_v & (SINK - 1)))
        e0, e1 = edges[:, 0], edges[:, 1]
        eok = (e0 < BT) & (e1 < BT)
        ar_e = torch.arange(edges.shape[0], device=dev)
        o["edge_src"] = torch.where(eok, e1, ar_e % BT)
        o["edge_dst"] = torch.where(eok, e0 + BT * edges[:, 2].clamp(0, 1), 2 * BT + (ar_e & (SINK - 1)))
        # --- per sample
        fg = feats("glb")
        gid = torch.zeros(B, dtype=torch.long, device=dev)
        if self.has_c5:
            c5 = net.calc5_inputs
            g0 = tr.view(B, T, -1)[:, 0]
            isg = tt.view(B, T)[:, 0] == int(Ent.GLOBAL)
            dom = torch.where(isg, g0[:, c5._g_dom_id].long().clamp(0, 15), 0)
            fl = torch.where(isg, g0[:, c5._g_dom_flags].int(), 0)
            fg.append(torch.stack(_bits(fl, 8), 1).to(dt))
            gid = torch.where(dom > 0, self.reg["dom"] + dom, 0)
        o["ids_glb"] = gid[:, None]
        o["F_glb"] = torch.cat(fg, 1)
        o["act_rel"] = arel
        # owner seat of every row (-1 = nobody: enemies, run, map): kids and vars belong to the row they describe
        def seat_of(t_, r_):
            sl = self.seat_slot[t_]
            return torch.where(sl >= 0, torch.gather(r_.long(), 1, sl.clamp(min=0)[:, None])[:, 0], -1)
        w = seat_of(tt, tr)
        wk = torch.where(own_any < BT, w[torch.where(own_any < BT, own_any, 0)], -1)
        wk = torch.where((seat > 0) & (own_any < BT), w[torch.where(own_tok < BT, own_tok, 0)], wk)
        wa = seat_of(at_, ar)
        pool = torch.cat([w, wk, wa, w.new_full((1,), -1)])  # vars point into [tokens | kids | actions]
        o["own"] = torch.cat([w, wk, pool[vd.clamp(max=pool.shape[0] - 1)], wa])
        return o

    def _owner_char(self, cond, t, r, per):
        """table row of the owner seat's character, 0 = nobody's row; per = rows of one sample"""
        sl = self.seat_slot[t]; w = torch.where(sl >= 0, torch.gather(r.long(), 1, sl.clamp(min=0)[:, None])[:, 0], -1)
        i = torch.arange(t.shape[0], device=t.device) // per; c = cond[i, 2 + w.clamp(0, 3)].long()
        return torch.where((w >= 0) & (w < 4) & (c > 0), self.reg["owner_char"] + c, 0)

    def _struct_obs(self, so, kt, kr, own, own_ok, v0, BT, kc):
        """STRUCT_REF numbers + ids; FORECAST per-intent numbers and order-invariant candidate-group context."""
        dev, Nk = kt.device, kt.shape[0]
        is_sr = (kt == int(Ent.STRUCT_REF)) & (own < v0)
        g = lambda c: torch.where(is_sr, kr[:, c].long(), 0)  # noqa: E731
        role, vid, up, ench, cnt = g(so._sr_role), g(so._sr_vid), g(so._sr_up), g(so._sr_ench), g(so._sr_cnt)
        R = StructRefRole
        is_ct = role == int(R.OPTION_CARD_TYPE)
        is_ch = (role == int(R.OPTION_CHARACTER)) | (role == int(R.RELIC_CHARACTER))
        is_cd = (role == int(R.POWER_CARD)) | (role == int(R.RELIC_STORED_CARD))
        is_rl = (role == int(R.EVENT_LOSE_RELIC)) | (role == int(R.EVENT_GAIN_RELIC))
        pos = vid > 0
        ref = torch.where(is_ct & pos, self.reg["sr_ct"] + vid.clamp(0, 31), 0)
        ref = torch.where(is_ch & pos & (vid < so._char_rows), so._char_off + vid, ref)
        ref = torch.where(is_cd & pos & (vid < so._card_rows), so._card_off + vid, ref)
        ref = torch.where(is_rl & pos & (vid < so._relic_rows), so._relic_off + vid, ref)
        st = torch.where(is_cd & pos & (vid < so._card_st_rows),
                         so._card_st_off + vid * so._card_levels + up.clamp(0, so._card_levels - 1), 0)
        st = torch.where(is_rl & pos & (vid < so._relic_st_rows), so._relic_st_off + vid, st)
        en_ok = is_cd & (ench > 0) & (ench < so._ench_rows)
        for j, v in enumerate((ref, st, torch.where(en_ok, so._ench_off + ench, 0),
                               torch.where(role > 0, self.reg["sr_role"] + role.clamp(0, 7), 0))):
            kc[j] = torch.where(is_sr, v, kc[j])
        sr6 = torch.stack([_symlog(cnt.float()), (cnt == 1).float(), (cnt >= 2).float(), up * 0.5, (up > 0).float(),
                           en_ok.float()], 1) * is_sr[:, None]
        # FORECAST
        is_fc = (kt == int(Ent.FORECAST)) & own_ok
        f = lambda c: kr[:, c].float()  # noqa: E731
        hits, dm = f(so._fc_hits), [f(c) for c in (so._fc_dmg0, so._fc_dmg1, so._fc_dmg2, so._fc_dmg3)]
        miss = [x == -1.0 for x in dm]
        tot = [torch.where(m, 0.0, x.clamp(min=0.0) * hits.clamp(min=1.0)) for x, m in zip(dm, miss)]
        it = torch.stack([hits * 0.2, f(so._fc_ccnt) * 0.2, *(torch.where(m, 0.0, _symlog(x)) for x, m in zip(dm, miss)),
                          *(m.float() for m in miss), *(torch.where(m, 0.0, _symlog(x)) for x, m in zip(tot, miss)),
                          *_bits(kr[:, so._fc_flags].int(), 3)], 1)
        it = torch.where(is_fc[:, None], it, 0.0)
        ah, cd = kr[:, so._fc_ahead].long(), kr[:, so._fc_cand].long()
        cls, mo, sh = kr[:, so._fc_cls].long(), kr[:, so._fc_mord].long(), kr[:, so._fc_sord].long()
        prob = (f(so._fc_prob).clamp(0.0, 10000.0) * 1e-4)
        meta = torch.stack([(ah == 1).float(), (ah == 2).float(), *((cls == i).float() for i in range(4)), prob,
                            f(so._fc_ncand) * 0.25, ((mo >= 0) & (mo == sh)).float(), (mo < 0).float(),
                            (sh < 0).float()], 1) * is_fc[:, None]
        kc[3] = torch.where(is_fc & (mo >= 0), self.reg["mord"] + (mo + 1).clamp(1, 32), kc[3])
        kc[4] = torch.where(is_fc & (sh >= 0), self.reg["sord"] + (sh + 1).clamp(1, 32), kc[4])
        big = (BT + 1) * 14
        key = torch.where(is_fc, torch.where(own_ok, own, 0) * 14 + (ah - 1).clamp(0, 1) * 7
                          + torch.where(cd >= 0, cd.clamp(0, 5), 6), big)
        s_key, perm = torch.sort(key)
        new = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), (s_key[1:] != s_key[:-1]).long()])
        gid = torch.zeros_like(perm).scatter(0, perm, torch.cumsum(new, 0))
        hot = (kr[:, so._fc_itype].long().clamp(0, N_INTENT_HOT - 1)[:, None]
               == torch.arange(N_INTENT_HOT, device=dev)).float()
        hot = torch.where(is_fc[:, None], hot, 0.0)
        val = torch.cat([is_fc.float()[:, None], tot[0][:, None] * is_fc[:, None], it, hot], 1)
        dst = torch.where(is_fc, gid, Nk + (torch.arange(Nk, device=dev) & (SINK - 1)))
        s = val.new_zeros(Nk + SINK, val.shape[1]).index_add(0, dst, val)[:Nk]
        s = torch.where(is_fc[:, None], s[gid], 0.0)
        n = s[:, 0]
        grp = torch.stack([n * 0.25, 1.0 / n.clamp(min=1.0) * is_fc, (n >= 1.5).float(), _symlog(s[:, 1])], 1)
        return [sr6, it, meta, grp, s[:, 2:]], kc, sr6

    def _public(self, p, kt, kr, own, own_ok, own_s, v0, tt, tr, B, T, kc):
        """PUB_* tables 21-26 (public_inputs_v2 formulas): numbers + ids."""
        f = lambda c: kr[:, c].float()  # noqa: E731
        # PUB_CARD_META
        m = (kt == int(Ent.PUB_CARD_META)) & (own < v0)
        g = lambda c, z=0: torch.where(m, kr[:, c].long(), z)  # noqa: E731
        role, cid, up, ench = g(p._pcm_role), g(p._pcm_cid), g(p._pcm_up), g(p._pcm_ench)
        eamt, ecost, bd, bb = g(p._pcm_eamt, -1), g(p._pcm_ecost, -1), g(p._pcm_bdmg, -1), g(p._pcm_bblk, -1)
        rep, fl, cnt = g(p._pcm_rep), g(p._pcm_flags).int(), g(p._pcm_cnt)
        en_ok = (ench > 0) & (ench < p._ench_rows)
        for j, v in enumerate((torch.where((cid > 0) & (cid < p._card_rows), p._card_off + cid, 0),
                               torch.where((cid > 0) & (cid < p._card_st_rows), p._card_st_off + cid * p._card_levels
                                           + up.clamp(0, p._card_levels - 1), 0),
                               torch.where(en_ok, p._ench_off + ench, 0),
                               torch.where(role > 0, self.reg["pcm_role"] + role.clamp(0, 7), 0))):
            kc[j] = torch.where(m, v, kc[j])
        sm = lambda x: torch.where(x < 0, 0.0, _symlog(x.float()))  # noqa: E731
        pcm = torch.stack([_symlog(cnt.float()), (cnt == 1).float(), (cnt >= 2).float(), up * 0.5, (up > 0).float(),
                           en_ok.float(), (eamt < 0).float(), sm(eamt), (ecost < 0).float(),
                           torch.where(ecost < 0, 0.0, ecost * 0.2), (ecost == 0).float(), (ecost == 1).float(),
                           (ecost == 2).float(), (ecost >= 3).float(), (bd < 0).float(), sm(bd), (bb < 0).float(),
                           sm(bb), rep.clamp(min=0) / 3.0, (rep > 0).float(), *_bits(fl, 5)], 1) * m[:, None]
        # acting seat gold
        tb, rb = tt.view(B, T), tr.view(B, T, -1)
        seat = torch.where(tb == int(Ent.DECISION), rb[:, :, p._dec_act_seat].long().clamp(0, 3), 0).sum(1)
        is_s = (tb == int(Ent.SEAT)) & (rb[:, :, p._seat_id].long() == seat[:, None])
        gold = torch.where(is_s, rb[:, :, p._seat_gold].float().clamp(min=0.0), 0.0).sum(1)[own_s // T]
        # PUB_RUN
        m = (kt == int(Ent.PUB_RUN)) & own_ok
        ru, rp = f(p._pr_rem_used).clamp(min=0.0), f(p._pr_rem_price).clamp(min=0.0)
        nv, ev, wl = (f(c).clamp(min=0.0) for c in (p._pr_norm_vis, p._pr_elite_vis, p._pr_weak_len))
        ln, le = kr[:, p._pr_last_norm].long(), kr[:, p._pr_last_elite].long()
        ln_ok, le_ok = m & (ln > 0) & (ln < p._enc_rows), m & (le > 0) & (le < p._enc_rows)
        kc[0] = torch.where(ln_ok, p._enc_off + ln, kc[0])
        kc[1] = torch.where(le_ok, self.reg["enc2"] + le, kc[1])
        pr = lambda c: f(c).clamp(0.0, 10000.0) * 1e-4  # noqa: E731
        prun = torch.stack([ru * 0.2, _symlog(ru), rp * 0.005, _symlog(rp), (gold >= rp).float(), _symlog(gold - rp),
                            (rp / gold.clamp(min=1.0)).clamp(0.0, 4.0) * 0.25, nv * 0.1, ev * 0.25, wl * 0.25,
                            (wl - nv).clamp(min=0.0) * 0.25, (nv < wl).float(), ln_ok.float(), le_ok.float(),
                            pr(p._pr_p_mon), pr(p._pr_p_el), pr(p._pr_p_tr), pr(p._pr_p_sh), pr(p._pr_p_ev)],
                           1) * m[:, None]
        # PUB_FOE_PASSIVE
        ed, nd = f(p._pf_end).clamp(min=0.0), f(p._pf_next).clamp(min=0.0)
        su, fl = kr[:, p._pf_stuck].long().clamp(min=0), kr[:, p._pf_flags].int()
        m = (kt == int(Ent.PUB_FOE_PASSIVE)) & own_ok & ((ed > 0) | (nd > 0) | (su > 0) | (fl != 0))
        ot, orw = tt[own_s], tr[own_s]
        ehp = torch.where(m & (ot == int(Ent.CREATURE)), orw[:, p._cre_hp].float().clamp(min=0.0)
                          + orw[:, p._cre_block].float().clamp(min=0.0), 0.0)
        es = ehp.clamp(min=1.0)
        kc[0] = torch.where(m & (su > 0), self.reg["stuck"] + su.clamp(0, 15), kc[0])
        pfoe = torch.stack([torch.ones_like(ed), _symlog(ed), (ed > 0).float(), (ed / es).clamp(0.0, 2.0),
                            _symlog(ehp - ed), _symlog(nd), (nd > 0).float(), (nd / es).clamp(0.0, 2.0),
                            _symlog(ehp - nd), su * 0.25, _symlog(su.float()), (su > 0).float(), *_bits(fl, 7)],
                           1) * m[:, None]
        # PUB_CARD_ROW_EXTRA
        m = (kt == int(Ent.PUB_CARD_ROW_EXTRA)) & own_ok
        rc, vc = f(p._pce_ret).clamp(min=0.0), f(p._pce_vcnt).clamp(min=0.0)
        mt, mr = kr[:, p._pce_mstype].long().clamp(0, 7), kr[:, p._pce_msrider].long().clamp(0, 15)
        fl = kr[:, p._pce_flags].int()
        ms = ((fl & 1) != 0) | (mt > 0) | (mr > 0)
        combo = torch.where(ms, (mt * 10 + mr).clamp(0, 63), 0)
        for j, (v, k) in enumerate(((mt, "ms_type"), (mr, "ms_rider"), (combo, "ms_combo"))):
            kc[j] = torch.where(m & (v > 0), self.reg[k] + v, kc[j])
        oc = m & (ot == int(Ent.CARD))
        cc = torch.where(oc, orw[:, p._c_cnt].float().clamp(min=1.0), 1.0)
        cz = torch.where(oc, orw[:, p._c_zone].long().clamp(min=0), 0)
        pcx = torch.stack([_symlog(rc), (rc > 0).float(), (rc / cc).clamp(0.0, 1.0), ((rc >= cc) & (rc > 0)).float(),
                           _symlog(vc), (vc > 0).float(), (vc / cc).clamp(0.0, 1.0), ((vc >= cc) & (vc > 0)).float(),
                           *_bits(fl, 2), *((cz == int(z)).float() for z in (Zone.HAND, Zone.DRAW, Zone.DISCARD,
                                                                             Zone.DECK))], 1) * m[:, None]
        # PUB_MAP_NODE_ODDS
        m = (kt == int(Ent.PUB_MAP_NODE_ODDS)) & own_ok
        q = [pr(c) for c in (p._pmno_mon, p._pmno_el, p._pmno_tr, p._pmno_sh, p._pmno_ev)]
        pmn = torch.stack([*q, *((x > 0).float() for x in q[:4]), *_bits(kr[:, p._pmno_fl].int(), 5)], 1) * m[:, None]
        # PUB_PARENT_MENU
        m = (kt == int(Ent.PUB_PARENT_MENU)) & own_ok
        pk, ik = kr[:, p._ppm_pkind].long().clamp(0, 15), kr[:, p._ppm_ikind].long().clamp(0, 15)
        vk, vid = kr[:, p._ppm_vcat].long().clamp(0, 7), kr[:, p._ppm_vid].long()
        vi = vk.clamp(0, 4)
        vok = m & (vi > 0) & (vid > 0) & (vid < p._ppm_cat_lim[vi])
        kc[0] = torch.where(vok, p._ppm_cat_off[vi] + vid.clamp(min=0), kc[0])
        for j, (v, k) in enumerate(((pk, "pkind"), (ik, "ikind"), (vk, "vcat"))):
            kc[j + 1] = torch.where(m & (v > 0), self.reg[k] + v, kc[j + 1])
        price, amt = f(p._ppm_price), f(p._ppm_amt)
        hp, ha, pp = price >= 0, amt >= 0, price.clamp(min=0.0)
        ppm = torch.stack([vok.float(), hp.float(), *(torch.where(hp, x, 0.0) for x in (
            _symlog(pp), pp * 0.005, (gold >= pp).float(), _symlog(gold - pp),
            (pp / gold.clamp(min=1.0)).clamp(0.0, 4.0) * 0.25)), ha.float(),
            torch.where(ha, _symlog(amt.clamp(min=0.0)), 0.0), *_bits(kr[:, p._ppm_fl].int(), 4),
            f(p._ppm_slot).clamp(0.0, 32.0) * 0.0625], 1) * m[:, None]
        return [pcm, prun, pfoe, pcx, pmn, ppm], kc, pcm

    # ------------------------------------------------------------------ fully packed input ("k"): nothing parameter-free is left
    K_F, K_I = ("tok", "kid", "var", "act", "glb"), ("ids_tok", "ids_kid", "ids_var", "ids_act", "ids_glb")
    K_X = ("link", "var_dst", "var_tgt", "kid_parent", "kid_dst", "kid_glb", "edge_src", "edge_dst", "act_rel")

    @torch.no_grad()
    def k_to_coo(self, k):
        """pack()'s output as the learner would receive it from actor + collator: sparse feature matrices and id bags, ready index arrays
        (link: -1 = none; act_seat as flat token addresses of the acting seat's rows are folded into a bool array)."""
        o = {}
        for tag, nm in (("f", ["F_" + s for s in self.K_F]), ("i", self.K_I)):
            adr, val, off = [], [], 0
            for n in nm:
                x = k[n].reshape(-1); j = x.nonzero()[:, 0]; adr.append(j + off); val.append(x[j]); off += x.numel()
            adr, val = torch.cat(adr), torch.cat(val); cap = -(-(adr.numel() + 1) // 4096) * 4096
            o["kadr_" + tag] = F.pad(adr, (0, cap - adr.numel()), value=off).to(torch.int32)
            o["kval_" + tag] = F.pad(val, (0, cap - val.numel())).to(torch.bfloat16 if tag == "f" else torch.int16)
        for n in self.K_X:
            o["k_" + n] = (torch.where(k["link_ok"], k["link"], -1) if n == "link" else k[n]).to(torch.int32)
        o["k_act_seat"] = k["act_seat"]
        return o

    def k_from_coo(self, c, B, T, Nk, Nv, A):
        """flat form (f_sid present): token and action rows are flat lists, their capacities are read from the arrays"""
        BT, NA = c["k_act_seat"].shape[0], c["k_act_rel"].shape[0]
        if "k_s_lp" in c:
            return self._k_lean(c, BT, NA, Nk, B)
        nx = c["k_xg_sid"].shape[0] if "k_xg_sid" in c else 0  # extra per-decision rows: one per acting seat of a decision with several
        rows, k = dict(tok=BT, kid=Nk, var=Nv, act=NA, glb=B + nx), {}
        if nx:
            k.update(xg_sid=c["k_xg_sid"].long(), xg_w=c["k_xg_w"], single=c["k_single"], seat_row=c["k_seat_row"].long())
        ki = dict(tok=self.k_tok, kid=5, var=self.dec_var.k_ids, act=self.k_act, glb=1)
        for tag, nm, w in (("f", "F_", self.c), ("i", "ids_", ki)):
            n = sum(rows[s] * w[s] for s in self.K_F)
            x = torch.zeros(n + 1, device=c["kadr_f"].device, dtype=c["kval_" + tag].dtype).scatter(0, c["kadr_" + tag].long(), c["kval_" + tag])
            lo = 0
            for s in self.K_F:
                y = x[lo:lo + rows[s] * w[s]].view(rows[s], w[s]); lo += rows[s] * w[s]
                k[nm + s] = y if tag == "f" else y.long()
        for n in self.K_X:
            k[n] = c["k_" + n].long()
        k["link_ok"] = k["link"] >= 0
        # missing links read a spread-out row (result is masked): one shared row would serialise the backward's atomic adds
        k["link"] = torch.where(k["link_ok"], k["link"], torch.arange(k["link"].shape[0], device=k["link"].device) % BT)
        k["act_seat"] = c["k_act_seat"]
        k.update({n: c[n].long() for n in c if n[:2] == "f_"})
        return k

    @property
    def n_table(self):
        """rows of the shared id table: vocabulary + extra rows"""
        return self.n_vocab + self.extra.shape[0]

    def _k_lean(self, c, BT, NA, Nk, B):
        """inputs of forward_lean (lean.py): scalar matrices, var rows distinct; ids and links stay sorted lists"""
        nx = c["k_xg_sid"].shape[0] if "k_xg_sid" in c else 0; k = {n: v for n, v in c.items() if n[:4] == "k_s_"}
        if nx:
            k.update(xg_sid=c["k_xg_sid"].long(), xg_w=c["k_xg_w"], single=c["k_single"], seat_row=c["k_seat_row"].long())
        k["n_rows"] = (BT, Nk, c["k_s_vbo"].shape[0] - 1, NA, B + nx)
        k["act_rel"], k["act_seat"] = c["k_act_rel"].long(), c["k_act_seat"]; k.update({n: c[n].long() for n in c if n[:2] == "f_"})
        return k

    def forward_lean(self, k, table, B):
        """forward() on lean.py's inputs: same function; var rows computed once per distinct content, sums over sorted lists"""
        from sumops import bag, rsum, splin
        S = lambda n, src, o, i: rsum(src, k["k_s_" + o + "p"], k["k_s_" + o + "o"], k["k_s_" + i + "p"], k["k_s_" + i + "o"]).split(n)  # noqa: E731
        BT, Nk, Nu, NA, G = sz = k["n_rows"]; d = self.d; tb = torch.cat([table, self.extra.to(table.dtype)])
        E = bag(tb, *(k["k_s_" + n] for n in ("ip", "io", "cp", "co", "cd"))); dt = E.dtype; e_tok, e_kid, e_var, e_act, e_glb, k["e_ban"] = E.split([BT, Nk, Nu, NA, G, B])
        F_, at, r0 = {}, 0, 0  # sparse scalars times the segment's weight; pieces of segment j start at slot at + j (offsets) / at (columns)
        for j, (s, n) in enumerate(zip(self.K_F, sz)):
            cap = self.c[s] + k["k_s_fv"].shape[0] // 256 + 1
            F_[s] = splin(getattr(self, "p_" + s).weight, k["k_s_fv"], k["k_s_fc"], k["k_s_fo"][r0:r0 + n + 1], k["k_s_gv"], k["k_s_gr"], k["k_s_go"][at + j:at + j + cap + 1], k["k_s_gd"][at:at + cap]); at += cap; r0 += n
        x, g, s = (F_["tok"] + self.e_tok(e_tok)).split([d, self.d_g, self.d_s], 1)
        act = lambda n, y: F.gelu(n(y).to(dt) if self.row_norm else y, approximate="tanh")  # noqa: E731
        s = act(getattr(self, "n_s", None), s)
        l_tok, l_kid, l_src, l_tgt, ed0, ed1 = S([BT, Nk, Nu, Nu, BT, BT], s, "l", "lb")
        v = act(getattr(self, "n_v", None), F_["var"] + self.e_var(torch.cat([e_var, l_src, l_tgt], 1)))
        v_tok, v_kid, v_act = S([BT, Nk, NA], v, "v", "vb"); (ch,) = S([Nk], e_kid, "p", "pb")
        h = act(getattr(self, "n_k", None), F_["kid"] + self.e_kid(torch.cat([e_kid, l_kid, v_kid, ch], 1)))
        k_tok, k_glb = S([BT, G], h, "h", "hb")
        x = x + self.out(torch.cat([F.gelu(g, approximate="tanh"), l_tok, ed0, ed1, v_tok, k_tok], 1))
        a = F_["act"] + self.e_act(torch.cat([e_act, v_act], 1))
        pre, post, seat = (F_["glb"] + self.e_glb(torch.cat([e_glb, k_glb], 1))).split(d, 1); row = k["f_sid"]
        if G > B:
            one, w = k["single"][:, None].to(pre.dtype), k["xg_w"][:, None].to(pre.dtype)
            pre, post = (z[:B] * one + z.new_zeros(B, d).index_add(0, k["xg_sid"], z[B:] * w) for z in (pre, post)); row = k["seat_row"]
        return add_rows(x, seat_tokens(k["act_seat"], row, G), seat), a, pre, post, tb

    # ------------------------------------------------------------------ learned part
    def forward(self, k: dict[str, Tensor], table: Tensor, B: int, T: int, bag=_Bag.apply):
        if "k_s_lp" in k:
            assert not self.row_mlp
            return self.forward_lean(k, table, B)
        BT, d = k["F_tok"].shape[0], self.d
        Nk, Nv, NA = k["F_kid"].shape[0], k["F_var"].shape[0], k["F_act"].shape[0]
        dt = k["F_tok"].dtype
        tb = torch.cat([table, self.extra.to(table.dtype)])
        e = lambda n: bag(k[n], tb).to(dt)  # noqa: E731
        t = self.p_tok(k["F_tok"]) + self.e_tok(e("ids_tok"))
        x, g, s = t.split([d, self.d_g, self.d_s], 1)
        if self.row_norm:
            s = self.n_s(s).to(dt)
        s = F.gelu(s, approximate="tanh")
        ln = s.index_select(0, k["link"]) * k["link_ok"][:, None].to(s.dtype)
        l_tok, l_kid, l_src, l_tgt = ln.split([BT, Nk, Nv, Nv])
        v = self.p_var(k["F_var"]) + self.e_var(torch.cat([e("ids_var"), l_src, l_tgt], 1))
        if self.row_norm:
            v = self.n_v(v).to(dt)
        if self.row_mlp:
            v = self.h_v(v)
        v = F.gelu(v, approximate="tanh")
        acc = v.new_zeros(BT + Nk + NA + SINK, self.d_v).index_add(0, k["var_dst"], v).index_add(0, k["var_tgt"], v)
        v_tok, v_kid, v_act, _ = acc.split([BT, Nk, NA, SINK])
        ek = e("ids_kid")
        ch = ek.new_zeros(Nk + SINK, self.di).index_add(0, k["kid_parent"], ek)[:Nk]
        h = self.p_kid(k["F_kid"]) + self.e_kid(torch.cat([ek, l_kid, v_kid, ch], 1))
        if self.row_norm:
            h = self.n_k(h).to(dt)
        if self.row_mlp:
            h = self.h_k(h)
        h = F.gelu(h, approximate="tanh")
        k_tok = h.new_zeros(BT + SINK, self.d_k).index_add(0, k["kid_dst"], h)[:BT]
        G = k["F_glb"].shape[0]  # B, or B + rows of the acting seats
        k_glb = h.new_zeros(G + SINK, self.d_k).index_add(0, k["kid_glb"], h)[:G]
        if G > B:  # a seat's row sees the run's kids and its own
            k_glb = torch.cat([k_glb[:B], k_glb[B:] + k_glb[:B].index_select(0, k["xg_sid"])])
        ed = s.new_zeros(2 * BT + SINK, self.d_s).index_add(0, k["edge_dst"], s.index_select(0, k["edge_src"]))
        x = x + self.out(torch.cat([F.gelu(g, approximate="tanh"), l_tok, ed[:BT], ed[BT:2 * BT], v_tok, k_tok], 1))
        a = self.p_act(k["F_act"]) + self.e_act(torch.cat([e("ids_act"), v_act], 1))
        eg = [e("ids_glb"), k_glb]
        pre, post, seat = (self.p_glb(k["F_glb"]) + self.e_glb(torch.cat(eg, 1))).split(d, 1)
        if G > B:
            # several acting seats: each seat token reads its own row; the sample's conditioning is the mean of what every seat's row gives
            one, w = k["single"][:, None].to(pre.dtype), k["xg_w"][:, None].to(pre.dtype)
            pre, post = (z[:B] * one + z.new_zeros(B, d).index_add(0, k["xg_sid"], z[B:] * w) for z in (pre, post))
            x = add_rows(x, seat_tokens(k["act_seat"], k["seat_row"], G), seat) if LEAN else x + seat.index_select(0, k["seat_row"]) * k["act_seat"][:, None].to(x.dtype)
            return (x if "f_sid" in k else x.view(B, T, d)), a, pre, post, tb
        if "f_sid" in k and LEAN:
            return add_rows(x, seat_tokens(k["act_seat"], k["f_sid"], B), seat), a, pre, post, tb
        if "f_sid" in k:
            return x + seat.index_select(0, k["f_sid"]) * k["act_seat"][:, None].to(x.dtype), a, pre, post, tb
        x = x.view(B, T, d)
        x = x + seat[:, None] * k["act_seat"].view(B, T, 1).to(x.dtype)
        return x, a, pre, post, tb


def _forward(self, batch, *, _pre=None, flags=FULL_FAST_FLAGS):
    """SpireNet._forward with the v2 front end (steps 4-6 as in spire.model): front stage, trunk, head stage."""
    st = front_stage(self, batch, _pre=_pre, flags=flags)
    return head_stage(self, batch, st, trunk_stage(self, batch, st))


def trunk_stage(self, batch, st):
    h, c = st["h"], st["c"]
    fused = getattr(self, "fused", None)
    if fused is not None:  # fused_trunk.py: flat rows + offsets, own kernels, keep it out of torch.compile
        return fused(h, st["off"].int(), c, batch["tok_mask"].shape[1])
    m = batch["tok_mask"][:, None, None, :]
    for blk in self.blocks:
        h = blk(h, m, c, flat=st["flat"]) if "flat" in st else blk(h, m, c)
    return h


def front_stage(self, batch, *, _pre=None, flags=FULL_FAST_FLAGS):
    """-> h: token states entering the trunk, c: conditioning, and what the head stage needs"""
    if _pre is None:
        _pre = _eager_ext(self)(batch, flags)
    act_mask, tok_mask = batch["act_mask"], batch["tok_mask"]
    B, T = tok_mask.shape
    A, BT, d = act_mask.shape[1], B * T, self.config.d_model
    if "K" in _pre:  # packed form already on the device (actor: made once for the policy and the export)
        mech = k = None
    elif "kadr_f" in _pre or "k_s_lp" in _pre:  # everything parameter-free was done by an actor
        mech = None
    elif "adr_f" in _pre:  # precomputed by an actor
        mech = self.front.from_coo(_pre, B, T, batch["kid_mask"].shape[0], batch["var_mask"].shape[0], A)
    elif "M_tok" in _pre:
        mech = _pre
    else:
        assert not any(q[:2] == "k_" for q in _pre), "packed inputs of an unknown form"
        mech = self.front.mech_from_pre(batch, _pre)
    k = _pre["K"] if "K" in _pre else (self.front.k_from_coo(_pre, B, T, batch["kid_mask"].shape[0], batch["var_mask"].shape[0], A) if mech is None
         else self.front.pack(self, batch, mech))
    table = torch.cat([self.ids.weight, self.static(self.ids.weight)])
    x, P_act, pre_g, post_g, table = self.front(k, table, B, T)
    # 4. conditioning + transformer
    cond = batch["cond"]
    chars = cond[:, 2:].clamp(0, self.cond_char.num_embeddings - 1)
    plan = self.plan_cond_emb is not None
    c0 = cond[:, 0].long()
    c = self.cond_mlp(self.cond_asc(((c0 & PLAN_ASC_MASK) if plan else c0).clamp(0, 15))
                      + self.cond_seats(cond[:, 1].clamp(0, 4)) + self.character_condition(chars))
    if plan:
        pi = ((c0 >> PLAN_ID_SHIFT) & 0xFF).clamp(0, self.config.plan_slots)
        free = (pi == 0).unsqueeze(-1)

        def pe(emb):
            y = emb(pi)
            return torch.where(free, y.detach(), y)
        c = c + pe(self.plan_cond_emb).to(c.dtype)
    if self.ban_cond_proj is not None and "ban_card_ids" in batch:
        ban = batch["ban_card_ids"].long().clamp(0, self._ban_card_rows - 1)
        bm = ban > 0
        cnt = bm.sum(1, keepdim=True)
        lean = "e_ban" in k  # summed with all other ids (lean.py)
        be = k["e_ban"].float() if lean else F.embedding_bag(torch.where(bm, ban + self._ban_card_off, 0), table, mode="sum", padding_idx=0)
        if self._ban_card_static_off > 0 and not lean:
            be = be + F.embedding_bag(torch.where(bm, ban * self._ban_card_levels + self._ban_card_static_off, 0), table,
                                      mode="sum", padding_idx=0)
        be = F.layer_norm(be / cnt.clamp_min(1).to(be.dtype), (be.shape[-1],))
        feat = torch.cat([be.to(c.dtype), (cnt > 0).to(c.dtype), cnt.to(c.dtype) * (1.0 / MAX_RANDOM_BAN_CARDS)], 1)
        c = torch.where(cnt > 0, c + self.ban_cond_proj(feat).to(c.dtype), c)
    h = self.in_norm(x) if self.front.in_norm else x if self.front.bf16_res else x.float()  # the output matmul returns bf16, and bf16 + bf16 stays bf16 under autocast: the float32 residual stream starts here
    if plan:
        pre_g, post_g = pre_g + pe(self.plan_global_emb).to(pre_g.dtype), post_g + pe(self.plan_post_emb).to(post_g.dtype)
    fl = "f_sid" in k  # flat token list: h is (Ntok, d); h0 = every sample's first token
    if fl:
        sid, asid, t0 = k["f_sid"], k["f_asid"], k["f_tok0"]
        off = k["f_off"]
        has = (off[1:B + 1] > off[:B])[:, None]  # padded samples have no row (tok_mask cannot tell: they keep one unmasked slot)
        h = h.index_add(0, t0, (pre_g * has.to(pre_g.dtype)).to(h.dtype))
    else:
        first = (torch.arange(T, device=h.device) == 0).view(1, T, 1).to(h.dtype)
        h = h + pre_g.to(h.dtype)[:, None] * first
    if self.front.bf16_res and torch.is_autocast_enabled(h.device.type):
        h = h.to(torch.bfloat16)
    st = dict(h=h, c=c, P_act=P_act, post_g=post_g, act_rel=k["act_rel"])
    if fl:
        st.update(flat=(sid, k.get("f_p2f"), k.get("f_f2p")), off=k["f_off"], has=has, t0=t0, asid=asid, a2f=k["f_a2f"])
        if "k_s_tp" in k: st["take"] = tuple(k["k_s_" + q] for q in ("tp", "to", "tbp", "tbo", "ap", "ao", "abp", "abo"))
    return st


def _scaled(g, s):
    """g unchanged; the gradient that comes back through it is multiplied by s (0-dim tensor, read at every replay of a captured graph)"""
    d = g.detach(); return d + (g - d) * s


def head_stage(self, batch, st, h):
    act_mask, cond, c, P_act, post_g = batch["act_mask"], batch["cond"], st["c"], st["P_act"], st["post_g"]
    fl, (B, T), A, d, Nt = "off" in st, batch["tok_mask"].shape, act_mask.shape[1], self.config.d_model, st["h"].shape[0]
    if fl:
        t0, asid, has = st["t0"], st["asid"], st["has"]
    else:
        first = (torch.arange(T, device=h.device) == 0).view(1, T, 1).to(h.dtype)
        Nt = B * T
    if getattr(self, "fused", None) is None or self.fused.d:  # the fused trunk without a down projection ends with this norm
        h = self.out_norm(h)
    lean = fl and LEAN
    if lean:  # the heads read the samples' first rows and the rows actions refer to; post_g sits on the first rows
        R = st["act_rel"]; ra, Na = R.reshape(-1), R.shape[0]; ok = ra < Nt
        pg = post_g.float() * has.float(); far = torch.arange(3 * Na, device=ra.device) % Nt
        T_ = st.get("take")
        if T_ is not None:
            from sumops import rsum
            z = rsum(h, *T_[:4]).float()
        else: z = _Rows.apply(h, torch.cat([t0, torch.where(ok, ra, far)]))
        g = z[:B] + pg
        first = ok & (ra == t0.index_select(0, asid)[:, None].expand(-1, 3).reshape(-1))
        refs = ((z[B:] + pg.index_select(0, asid)[:, None].expand(-1, 3, -1).reshape(3 * Na, d) * first[:, None]) * ok[:, None]).view(Na, 3 * d)
    elif fl:
        h = h.float()
        h = h.index_add(0, t0, (post_g * has.to(post_g.dtype)).to(h.dtype))
        g = h.index_select(0, t0)
    else:
        h = h.float()
        h = h + post_g.to(h.dtype)[:, None] * first
        g = h[:, 0]
    gv = ga = g; ts = getattr(self, "trunk_scale", None)  # learner only (rlv2.py): [value, auxiliary] share of the head's gradient that reaches the shared net
    if ts is not None: gv, ga = _scaled(g, ts[0]), _scaled(g, ts[1])
    # 5. policy over action rows
    if not lean:
        R = st["act_rel"]
        ra, Na = R.reshape(-1), R.shape[0]
        refs = _take(h.reshape(Nt, d), ra, ra < Nt).view(Na, 3 * d)
    if self.mend_target_gate is not None:
        target = R[:, 1]
        if fl:
            local, seats = target - t0.index_select(0, asid), cond[:, 1].index_select(0, asid)
        else:
            local, seats = target % T, cond[:, 1].repeat_interleave(A)
        is_mend = (target < Nt) & (local >= 2) & (local < 2 + seats)
        r0, r1, r2 = refs.chunk(3, dim=1)
        refs = torch.cat([r0, r1 * torch.where(is_mend, self.mend_target_gate, 1).unsqueeze(1), r2], dim=1)
    ctx = self.act_ctx(g)
    a = P_act.float() + self.act_refs(refs) + ((rsum(ctx, *T_[4:]) if lean and T_ is not None else ctx.index_select(0, asid)) if fl else ctx.repeat_interleave(A, 0))
    if self.cycle_ban:
        bans = batch["history"][:, -CYCLE_BAN_SLOTS:]
        action_ids = torch.arange(1, A + 1, device=act_mask.device)
        only = bans[:, :1]
        if self.rules_mode != "mask":
            if not fl:
                return self._rules_policy(a, act_mask, action_ids, bans, g, B, A), h, c
            # SpireNet._rules_policy with the scores computed on the action list
            keep = act_mask & ~(action_ids[None, :, None] == bans[:, None, :]).any(2)
            rule = (only < 0) & (action_ids[None, :] == -only)
            legal = keep if self.rules_mode == "free" else keep & ((only >= 0) | rule)
            score = self.act_score_out(self.act_score(a).reshape(-1).index_select(0, st["a2f"]).view(B, A).float())
            aux = self.aux_head(ga).float()
            return {"logits": score.masked_fill(~legal, float("-inf")), **self._value_outputs(gv), "pwin_logit": aux[:, 0], "floors_pred": aux[:, 1],
                    "hp_pred": aux[:, 2], **SM.removal_terms(score, keep, rule)}, h, c
        act_mask = (act_mask & ~(action_ids[None, :, None] == bans[:, None, :]).any(2)
                    & ((only >= 0) | (action_ids[None, :] == -only)))
    sc = self.act_score(a)
    score = self.act_score_out((sc.reshape(-1).index_select(0, st["a2f"]) if fl else sc).view(B, A).float())
    aux = self.aux_head(ga).float()
    return {"logits": score.masked_fill(~act_mask, float("-inf")), **self._value_outputs(gv),
            "pwin_logit": aux[:, 0], "floors_pred": aux[:, 1], "hp_pred": aux[:, 2]}, h, c


def fuse(net, cls):
    """Run the trunk through cls = fused_trunk.FusedTrunk (same function, flat inputs only); call after .cuda()."""
    t = net.blocks[0]; b0 = t.full[0]; sd = t.state_dict(); bias = b0.qkv.bias is not None; d = net.config.d_model if t.up is not None else 0
    f = cls(d=d, dt=t.d_t, h=b0.h, hid=b0.ff2.in_features, n=len(t.full), dc=net.config.d_cond, bias=bias).to(next(t.parameters()).device)
    with torch.no_grad():
        ln = t.down_norm if d else net.out_norm
        f.down_norm.weight.copy_(ln.weight); f.down_norm.bias.copy_(ln.bias)
        if d:
            f.up.load_state_dict(t.up.state_dict()); f.down.load_state_dict(t.down.state_dict())
        for q in ("weight", "bias"):
            getattr(f.film, q).copy_(torch.cat([sd[f"full.{i}.film.{q}"] for i in range(f.n)]))
        for i, k, v in f.mats(f.flat):  # nn.Linear layout
            v.copy_(sd[f"full.{i}.{k[:-2]}.bias" if k.endswith("_b") else f"full.{i}.{k}.weight"])
    net.fused = f.bind()
    net.blocks = nn.ModuleList()
    if not d:
        net.out_norm = nn.Identity()
    net.register_state_dict_post_hook(_plain_names)  # checkpoints, EMA copies and published weights keep the ordinary names
    net.register_load_state_dict_pre_hook(_fused_names)
    return net


def _plain_map(f, get, d):
    """ordinary name -> view of the fused trunk's tensor (get(name) -> tensor of FusedTrunk)"""
    o = {f"blocks.0.full.{i}.{k[:-2]}.bias" if k.endswith("_b") else f"blocks.0.full.{i}.{k}.weight": v for i, k, v in f.mats(get("flat"))}
    for q in ("weight", "bias"):
        o.update({f"blocks.0.full.{i}.film.{q}": v for i, v in enumerate(get(f"film.{q}").chunk(f.n))})
        o[("blocks.0.down_norm." if d else "out_norm.") + q] = get(f"down_norm.{q}")
        if d:
            o.update({f"blocks.0.{m}.{q}": get(f"{m}.{q}") for m in ("up", "down")})
    return o


def _plain_names(net, sd, prefix, meta):
    f = net.fused; o = _plain_map(f, lambda n: sd[f"{prefix}fused.{n}"], f.d)
    for k in [k for k in sd if k.startswith(prefix + "fused.")]:
        del sd[k]
    sd.update({prefix + k: v for k, v in o.items()})


def _fused_names(net, sd, prefix, *a):
    f = net.fused; p = prefix + "fused."
    if p + "flat" in sd or prefix + "blocks.0.full.0.qkv.weight" not in sd:
        return
    own = dict(f.named_parameters()); new = {n: torch.empty_like(x) for n, x in own.items()}
    with torch.no_grad():
        for k, v in _plain_map(f, new.__getitem__, f.d).items():
            v.copy_(sd.pop(prefix + k))
    sd.update({p + n: x for n, x in new.items()})


# ------------------------------------------------------------------ installation
class _Holder:
    """Hides the lazily built eager extractor from nn.Module registration, state_dict and deepcopy."""

    def __init__(self):
        self.ext = None

    def __deepcopy__(self, memo):
        return _Holder()


def _eager_ext(net):
    h = net._front_ext
    if h.ext is None:
        orig = torch.compile
        torch.compile = lambda fn=None, *a, **k: fn if fn is not None else (lambda f: f)
        try:
            h.ext = SM.CompiledSpireNet(net)
        finally:
            torch.compile = orig
    return h.ext._extract_all


def _empty_batch(net, L, w: int):
    B, T, A, K = 1, 16, 8, 64
    N, M = B * T + 2 * K + B * A, 256
    z = torch.zeros
    dv = net.ids.weight.device
    lg = dict(dtype=torch.long, device=dv)
    b = dict(types=z(M, **lg), raw=z(M, w, dtype=torch.int16, device=dv), rel=torch.full((M, 3), N, **lg),
             dest=torch.full((M,), N + 1, **lg), edges=torch.tensor([[N, N, 0]] * K, **lg),
             tok_mask=torch.ones(B, T, dtype=torch.bool, device=dv), act_mask=z(B, A, dtype=torch.bool, device=dv),
             kid_mask=z(K, dtype=torch.bool, device=dv), var_mask=z(K, dtype=torch.bool, device=dv),
             cond=z(B, 6, **lg))
    return b


KEEP = ("ids", "static", "in_norm", "cond_asc", "cond_seats", "cond_char", "cond_mlp", "blocks", "out_norm", "act_refs",
        "act_ctx", "act_score", "act_score_out", "value_head", "val_dist", "aux_head", "plan_cond_emb", "plan_global_emb",
        "plan_post_emb", "ban_cond_proj", "critic", "front")
UNSUPPORTED = ("calc6r6_inputs_v1", "draw_top_select_v1", "enchant_select_v1", "dominated_and_power_first_v1",
               "regent_control_v2", "pile_forecast_v2")


def apply(net: SM.SpireNet, layout, opts: dict | None = None):
    """Replace the front end in place (before the net moves to the GPU). ``layout``: the tokenizer's TokenLayout."""
    for n in UNSUPPORTED:
        assert getattr(net, n) is None, f"frontv2: module {n} is not mapped"
    from spire.tokenize import FeatureDecoder
    assert type(net.decoder) is FeatureDecoder, "frontv2: wrapped decoders (--events smart) are not mapped"
    o = dict(opts or {})
    raw_w = 1 + max(int(layout.decoder_tables()[k].max()) for k in ("num_src", "num_src2", "id_slot"))
    object.__setattr__(net, "_front_ext", _Holder())
    with torch.no_grad():
        net._front_pre = _eager_ext(net)(_empty_batch(net, layout, max(32, raw_w)))
    net._front_ext.ext = None
    net._front_layout = layout
    try:
        front = FrontV2(net, init_std=net.config.init_std, **o)
    finally:
        del net._front_pre, net._front_layout
    # v1 projections: dead. Their modules stay (the extractors read slots, buffers and dtypes) with parameters demoted
    # to non-persistent buffers, so they are neither trained, counted, saved nor published.
    for name, m in net.named_children():
        if name in KEEP:
            continue
        for s in m.modules():
            for pn, p in list(s._parameters.items()):
                if p is not None:
                    del s._parameters[pn]
                    s.register_buffer(pn, p.detach(), persistent=False)
    for pn, p in list(net._parameters.items()):
        if p is not None and pn != "mend_target_gate":
            del net._parameters[pn]
            net.register_buffer(pn, p.detach(), persistent=False)
    net.front = front
    net._forward = _types.MethodType(_forward, net)
    return net
