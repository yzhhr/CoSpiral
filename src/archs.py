"""Architecture extensions of the distillation students (arch search, Dec 2026), applied on top of a stock SpireNet.

Nothing under py is modified. An extension replaces ``net.blocks`` with a ``ModuleList`` holding ONE module
whose call signature is the one SpireNet._forward uses for a Block (``blk(h, attn_mask, cond)``), so every other part
of the network (token construction, manual modules, pooling, heads, FastExtractor / CompiledSpireNet / GraphRunner)
is untouched. The extension is recorded in the student's meta as ``meta["arch_ext"]`` and rebuilt by
``train.build_from_meta``.

Extension kinds
  latent  Perceiver-style bottleneck: ``n_full`` ordinary blocks over all T tokens, cross-attention write into K
          learned latents, ``n_lat`` self-attention blocks over the latents only, cross-attention read-back from every
          token into the latents (+ optional token FFN). Optionally the trunk runs at its own width ``d_t`` (up/down
          projections around it), so a narrow token front-end (manual modules, pooling, heads at d_model) can feed a
          wide trunk.
  wide    ordinary full-token blocks at width ``d_t`` != d_model (up/down projections), no latents.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from spire.model import Block


class XBlock(nn.Module):
    """Pre-norm cross-attention block (queries attend to a key/value set); FiLM on the query LayerNorms like Block."""

    def __init__(self, d: int, n_heads: int, d_ff: int, d_cond: int, ff: bool = True) -> None:
        super().__init__()
        assert d % n_heads == 0
        self.h, self.ff = n_heads, ff
        self.lnq = nn.LayerNorm(d, elementwise_affine=False)
        self.lnkv = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.proj = nn.Linear(d, d)
        self.film = nn.Linear(d_cond, (4 if ff else 2) * d)
        if ff:
            self.ln2 = nn.LayerNorm(d, elementwise_affine=False)
            self.ff1 = nn.Linear(d, d_ff)
            self.ff2 = nn.Linear(d_ff, d)

    def forward(self, xq: torch.Tensor, xkv: torch.Tensor, mask: torch.Tensor | None, cond: torch.Tensor) -> torch.Tensor:
        B, Tq, d = xq.shape
        Tk = xkv.shape[1]
        f = self.film(cond).unsqueeze(1).chunk(4 if self.ff else 2, dim=-1)
        hq = self.lnq(xq) * (1 + f[0]) + f[1]
        q = self.q(hq).view(B, Tq, self.h, d // self.h).transpose(1, 2)
        k, v = self.kv(self.lnkv(xkv)).view(B, Tk, 2, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        xq = xq + self.proj(a.transpose(1, 2).reshape(B, Tq, d))
        if self.ff:
            h = self.ln2(xq) * (1 + f[2]) + f[3]
            xq = xq + self.ff2(F.gelu(self.ff1(h), approximate="tanh"))
        return xq


class _Gather(torch.autograd.Function):
    """rows idx of x; backward = inverse gather (slots outside inv have zero gradient by construction). """
    @staticmethod
    def forward(ctx, x, idx, inv):
        ctx.save_for_backward(inv)
        return x.index_select(0, idx)

    @staticmethod
    def backward(ctx, g):
        return g.index_select(0, ctx.saved_tensors[0]), None, None


class _Pick(torch.autograd.Function):
    """rows f2p of the grid; backward = g[p2f], pad slots zeroed."""
    @staticmethod
    def forward(ctx, a, f2p, p2f, m):
        ctx.save_for_backward(p2f, m)
        return a.index_select(0, f2p)

    @staticmethod
    def backward(ctx, g):
        p2f, m = ctx.saved_tensors
        return g.index_select(0, p2f) * m, None, None, None


class SwiGLUBlock(Block):
    """spire Block (same attention / FiLM / LayerNorms / biases) whose FF is SwiGLU: gate and value come from ONE fused
    linear d -> 2 * hidden. ``d_ff`` is the hidden size per branch; hidden = 2/3 of the GELU d_ff matches params/FLOPs."""

    def __init__(self, d: int, n_heads: int, d_ff: int, d_cond: int, bias: bool = True) -> None:
        super().__init__(d, n_heads, d_ff, d_cond)
        self.ff1 = nn.Linear(d, 2 * d_ff, bias=bias)
        if not bias:
            self.qkv, self.proj, self.ff2 = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False), nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, cond: torch.Tensor, char_id=None) -> torch.Tensor:
        B, T, d = x.shape
        s1, b1, s2, b2 = self.film(cond).unsqueeze(1).chunk(4, dim=-1)
        h = self.ln1(x) * (1 + s1) + b1
        q, k, v = self.qkv(h).view(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, d))
        h = self.ln2(x) * (1 + s2) + b2
        g, u = self.ff1(h).chunk(2, dim=-1)
        return x + self.ff2(F.silu(g) * u)

    def forward_flat(self, x, mask, cond, flat, real):
        """x (N, d) = list of tokens; only attention sees the (B, T) grid. flat = (sid, p2f, f2p), real = (B*T, 1) slots that hold a token"""
        (N, d), (B, T), (sid, p2f, f2p) = x.shape, (mask.shape[0], mask.shape[-1]), flat
        s1, b1, s2, b2 = self.film(cond).index_select(0, sid).chunk(4, dim=-1)
        h = self.ln1(x) * (1 + s1) + b1
        q, k, v = _Gather.apply(self.qkv(h), p2f, f2p).view(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(_Pick.apply(a.transpose(1, 2).reshape(B * T, d), f2p, p2f, real))
        h = self.ln2(x) * (1 + s2) + b2
        g, u = self.ff1(h).chunk(2, dim=-1)
        return x + self.ff2(F.silu(g) * u)


class TrunkExt(nn.Module):
    """Replacement of SpireNet.blocks' contents (see module doc). Returns token states of width d_model."""

    def __init__(self, d: int, d_cond: int, *, kind: str, d_t: int, n_heads: int, d_ff: int, n_full: int,
                 n_lat: int = 0, n_lat_tokens: int = 0, read_ff: bool = True, init_std: float = 0.02, act: str = "gelu", bias: bool = True) -> None:
        super().__init__()
        assert kind in ("latent", "wide")
        assert act == "gelu" or (act == "swiglu" and kind == "wide")
        self.kind, self.d, self.d_t = kind, d, d_t
        self.up = nn.Linear(d, d_t) if d_t != d else None
        self.full = nn.ModuleList([SwiGLUBlock(d_t, n_heads, d_ff, d_cond, bias=bias) if act == "swiglu" else Block(d_t, n_heads, d_ff, d_cond) for _ in range(n_full)])
        n_res = n_full
        if kind == "latent":
            assert n_lat_tokens > 0
            self.latents = nn.Parameter(torch.empty(n_lat_tokens, d_t))
            self.write = XBlock(d_t, n_heads, d_ff, d_cond, ff=True)
            self.lat = nn.ModuleList([Block(d_t, n_heads, d_ff, d_cond) for _ in range(n_lat)])
            self.read = XBlock(d_t, n_heads, d_ff, d_cond, ff=read_ff)
            n_res += n_lat + 2
        if self.up is not None:
            self.down_norm = nn.LayerNorm(d_t)
            self.down = nn.Linear(d_t, d)
        self._init(init_std, max(1, n_res))

    def _init(self, std: float, n_res: int) -> None:
        out_std = std / math.sqrt(2 * n_res)  # GPT-2 residual scaling, like SpireNet.reset_parameters
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for m in self.modules():
            if isinstance(m, (Block, XBlock)):
                nn.init.normal_(m.proj.weight, std=out_std)
                if getattr(m, "ff2", None) is not None:
                    nn.init.normal_(m.ff2.weight, std=out_std)
        if self.kind == "latent":
            nn.init.normal_(self.latents, std=std)

    def forward(self, h: torch.Tensor, mask: torch.Tensor, cond: torch.Tensor, char_id=None, flat=None) -> torch.Tensor:
        x = self.up(h) if self.up is not None else h
        if flat is not None:
            # a slot holds a token iff the row it points to points back to it (padded samples keep one unmasked slot without a row)
            real = (flat[2].index_select(0, flat[1]) == torch.arange(flat[1].shape[0], device=h.device))[:, None]
        for b in self.full:
            x = b(x, mask, cond) if flat is None else b.forward_flat(x, mask, cond, flat, real)
        if self.kind == "latent":
            B = x.shape[0]
            z = self.latents.to(x.dtype).unsqueeze(0).expand(B, -1, -1)
            z = self.write(z, x, mask, cond)
            for b in self.lat:
                z = b(z, None, cond)
            x = self.read(x, z, None, cond)
        if self.up is not None:
            return h + self.down(self.down_norm(x))
        return x


def apply(net, ext: dict | None, layout=None):
    """Install extension ``ext`` (meta["arch_ext"]) into a freshly built SpireNet, in place; returns net.
    ``ext["front"]`` (dict, may be empty): front end v2 (frontv2.py; needs the tokenizer's ``layout``)."""
    if not ext:
        return net
    cfg = net.config
    e = dict(ext)
    front = e.pop("front", None)
    if front is not None:
        import frontv2
        frontv2.apply(net, layout, front)
    kind = e.pop("kind", None)
    if kind is None:
        return net
    net.blocks = nn.ModuleList([TrunkExt(cfg.d_model, cfg.d_cond, kind=kind, init_std=cfg.init_std, **e)])
    return net


# ------------------------------------------------------------------ registry: arch name -> (cfg overrides, ext)
# front-ends (token construction, manual modules, pooling, heads run at d_model)
SMALL_FRONT = dict(d_model=128, n_heads=4, d_ff=512, d_id=64, d_static=96)
MID_FRONT = dict(d_model=192, n_heads=6, d_ff=768, d_id=64, d_static=96)

NEW = {
    # mid front-end, latent trunk at d 192 (params ~mid)
    "lat_m1": (dict(MID_FRONT, n_layers=1),
               dict(kind="latent", d_t=192, n_heads=6, d_ff=768, n_full=1, n_lat=6, n_lat_tokens=32, read_ff=True)),
    # mid front-end, wide latent trunk d 384 (params between mid and orig)
    "lat_m2w": (dict(MID_FRONT, n_layers=1),
                dict(kind="latent", d_t=384, n_heads=8, d_ff=1536, n_full=1, n_lat=6, n_lat_tokens=32, read_ff=False)),
    # small front-end, wide latent trunk d 384 (orig-like trunk capacity on latents)
    "lat_s2w": (dict(SMALL_FRONT, n_layers=1),
                dict(kind="latent", d_t=384, n_heads=8, d_ff=1536, n_full=1, n_lat=6, n_lat_tokens=32, read_ff=False)),
    # mid front-end, deeper trunk (10 x d 192): upweighted backbone, front unchanged
    "mid_l10": (dict(MID_FRONT, n_layers=10), None),
    # mid front-end, wider trunk 6 x d 320 (up/down projections)
    "wide_m6": (dict(MID_FRONT, n_layers=1),
                dict(kind="wide", d_t=320, n_heads=8, d_ff=1280, n_full=6)),
    # small front-end, full-token trunk 4 x d 256
    "wide_s4": (dict(SMALL_FRONT, n_layers=1),
                dict(kind="wide", d_t=256, n_heads=8, d_ff=1024, n_full=4)),
}

# MFU study: the front-end is a fixed time per micro-batch, so width in the trunk is where FLOPs are cheap
NEW.update({
    "w384l6": (dict(MID_FRONT, n_layers=1), dict(kind="wide", d_t=384, n_heads=6, d_ff=1536, n_full=6)),
    "w512l4": (dict(MID_FRONT, n_layers=1), dict(kind="wide", d_t=512, n_heads=8, d_ff=2048, n_full=4)),
    "w768l4": (dict(MID_FRONT, n_layers=1), dict(kind="wide", d_t=768, n_heads=12, d_ff=3072, n_full=4)),
    "d256l6": (dict(n_layers=6, d_model=256, n_heads=8, d_ff=1024, d_id=64, d_static=96), None),
})


# token-drop variants: arch name -> (base arch, rules)
TOKDROP = {
    "mid_nomap": ("mid", ["map_nonmap"]),
    "mid_nomap_relic": ("mid", ["map_nonmap", "relic_easy"]),
}
for _k, (_b, _r) in TOKDROP.items():
    NEW[_k] = (dict(MID_FRONT, n_layers=6) if _b == "mid" else dict(SMALL_FRONT, n_layers=2), None)


def cfg_fn(name):
    over = NEW[name][0]
    return lambda base: dict(over)


def ext_of(name):
    return dict(NEW[name][1]) if name in NEW and NEW[name][1] else None


def tok_drop_of(name):
    return list(TOKDROP[name][1]) if name in TOKDROP else None


# ------------------------------------------------------------------ token dropping (transformer keys only)
# meta["tok_drop"]: list of rules. A dropped token is removed from the attention KEY set of every transformer layer
# (batch["tok_mask"] is used by SpireNet._forward only for the attention mask), so no other token can read it; the
# token itself is still embedded / pooled / fed to the manual modules, and its own state is still computed (action
# heads may reference it). A deployment would compact the kept tokens (fewer transformer token-steps).
#   map_nonmap   MAP_NODE tokens of every decision whose kind is not MAP
#   relic_easy   RELIC tokens of the easy non-combat kinds (REWARD, MAP, EVENT, REST, TREASURE)
TOK_DROP_RULES = ("map_nonmap", "relic_easy")


def tok_keep(net, batch, rules):
    from spire.tokenize import Ent
    from spire.schema import G, Kind
    tok_mask = batch["tok_mask"]
    B, T = tok_mask.shape
    BT = B * T
    N = BT + batch["kid_mask"].shape[0] + batch["var_mask"].shape[0] + B * batch["act_mask"].shape[1]
    dest = batch["dest"]
    tt = batch["types"].new_zeros(N + 2).index_copy(0, dest, batch["types"])[:BT].view(B, T)
    ks = net._tokdrop_kind_slot
    kind = batch["raw"].new_zeros(N + 2).index_copy(0, dest, batch["raw"][:, ks])[:BT].view(B, T)[:, :1]
    drop = torch.zeros_like(tok_mask)
    if "map_nonmap" in rules:
        drop = drop | ((tt == int(Ent.MAP_NODE)) & (kind != int(Kind.MAP)))
    if "relic_easy" in rules:
        easy = (kind == int(Kind.REWARD)) | (kind == int(Kind.MAP)) | (kind == int(Kind.EVENT)) | \
               (kind == int(Kind.REST)) | (kind == int(Kind.TREASURE))
        drop = drop | ((tt == int(Ent.RELIC)) & easy)
    return tok_mask & ~drop


def apply_tok_drop(net, layout, rules):
    if not rules:
        return net
    import types as _types
    from spire.model import SpireNet
    from spire.tokenize import Ent
    from spire.schema import G
    assert all(r in TOK_DROP_RULES for r in rules), rules
    net._tokdrop_kind_slot = layout.slot(Ent.GLOBAL, G.KIND)
    rules = tuple(rules)

    def _forward(self, batch, *, _pre=None, flags=None):
        b = dict(batch)
        b["tok_mask"] = tok_keep(self, batch, rules)
        if flags is None:
            return SpireNet._forward(self, b, _pre=_pre)
        return SpireNet._forward(self, b, _pre=_pre, flags=flags)
    net._forward = _types.MethodType(_forward, net)
    return net

# front end v2 (frontv2.py): the stock mid trunk, and the w512l4 trunk
NEW.update({
    "mid_f2": (dict(MID_FRONT, n_layers=6), dict(front={})),
    "w512l4_f2": (dict(MID_FRONT, n_layers=1), dict(kind="wide", d_t=512, n_heads=8, d_ff=2048, n_full=4, front={})),
    "w768l4_f2": (dict(MID_FRONT, n_layers=1), dict(kind="wide", d_t=768, n_heads=12, d_ff=3072, n_full=4, front={})),
    "sw768l4_f2": (dict(MID_FRONT, n_layers=1), dict(kind="wide", d_t=768, n_heads=12, d_ff=2048, n_full=4, act="swiglu", front={})),
    "orig_f2": (dict(d_model=384, n_layers=8, n_heads=8, d_ff=1536, d_id=96, d_cond=64, d_static=128), dict(front={})),  # the teachers' own size, explicit: base configs differ (rl_config is mid)
    "d256l6_f2": (dict(MID_FRONT, n_layers=6, d_model=256, n_heads=8, d_ff=1024), dict(front={})),
    # SwiGLU twins (swiglu study's block; hidden = 2/3 of the GELU d_ff, multiple of 64)
    "sw192l6_f2": (dict(MID_FRONT, n_layers=1), dict(kind="wide", d_t=192, n_heads=6, d_ff=512, n_full=6, act="swiglu", front={})),
    "sw256l6_f2": (dict(MID_FRONT, n_layers=1, d_model=256, n_heads=8), dict(kind="wide", d_t=256, n_heads=8, d_ff=704, n_full=6, act="swiglu", front={})),
    "sw512l4_f2": (dict(MID_FRONT, n_layers=1), dict(kind="wide", d_t=512, n_heads=8, d_ff=1344, n_full=4, act="swiglu", front={})),
})

# repaired front end v2 (see FrontV2): z = zero-init of the direct manual columns; r = z + row MLPs + 128-wide links
_Z, _R = dict(zero_mech=True), dict(zero_mech=True, row_mlp=True, d_s=128)
# every size keeps d_model 192 outside the trunk: front end, heads and conditioning have identical parameters, so a small-trunk run can
# hand its front end, its recorded rows and its critic head to a larger trunk (kickstart)
for _s, _f in (("z", _Z), ("r", _R)):
    for _n, _d, _h, _ff, _l in (("sw192l6", 192, 6, 512, 6), ("sw256l6t", 256, 8, 704, 6), ("sw384l6", 384, 6, 1024, 6), ("sw384l8", 384, 8, 1024, 8), ("sw512l4", 512, 8, 1344, 4)):
        NEW[f"{_n}_f2{_s}"] = (dict(MID_FRONT, n_layers=1), dict(kind="wide", d_t=_d, n_heads=_h, d_ff=_ff, n_full=_l, act="swiglu", front=dict(_f)))

# m, w: no hidden layer on the kid / var rows (one wide matmul -> LayerNorm -> GELU per row).  w = no waist: the model width IS the trunk width, so packed rows go straight to d_t (no up / down projection, heads read d_t) and
# every relation / var / kid / link path has width d_t; bf16 residual stream. Front end and heads then depend on the trunk width.
for _n, _d, _h, _ff, _l in (("sw192l6", 192, 6, 512, 6), ("sw256l6t", 256, 8, 704, 6), ("sw384l6", 384, 6, 1024, 6), ("sw384l8", 384, 8, 1024, 8), ("sw512l4", 512, 8, 1344, 4)):
    NEW[f"{_n}_f2w"] = (dict(MID_FRONT, n_layers=1, d_model=_d, n_heads=_h), dict(kind="wide", d_t=_d, n_heads=_h, d_ff=_ff, n_full=_l, act="swiglu",
                        front=dict(zero_mech=True, row_norm=True, bf16_res=True, hidden_rows=16, d_g=_d, d_s=_d, d_v=_d, d_k=_d)))
    # f2m: token rows straight to the trunk width (no waist, no up projection); kid / var rows and links at 192; one output matmul
    NEW[f"{_n}_f2m"] = (dict(MID_FRONT, n_layers=1, d_model=_d, n_heads=_h), dict(kind="wide", d_t=_d, n_heads=_h, d_ff=_ff, n_full=_l, act="swiglu",
                        front=dict(zero_mech=True, row_norm=True, bf16_res=True, hidden_rows=16, d_g=192, d_s=192, d_v=192, d_k=192)))
    # f2n: f2m for the fused trunk: no biases in the trunk matmuls, no input norm (the output matmul is the trunk input)
    NEW[f"{_n}_f2n"] = (dict(MID_FRONT, n_layers=1, d_model=_d, n_heads=_h), dict(kind="wide", d_t=_d, n_heads=_h, d_ff=_ff, n_full=_l, act="swiglu", bias=False,
                        front=dict(zero_mech=True, row_norm=True, bf16_res=True, hidden_rows=16, in_norm=False, d_g=192, d_s=192, d_v=192, d_k=192)))
    # f2s: f2n + columns for per-seat acting features (perseat.py) + the owner's character on every owned row and action; the main-run default
    _o, _e = NEW[f"{_n}_f2n"]; NEW[f"{_n}_f2s"] = (dict(_o), dict(_e, front=dict(_e["front"], bf16_res=False, seat_ref=True, owner_char=True)))  # residual stream float32, as torch autocast
    # f2t: f2s with the trunk biases and the input norm back (f2m's trunk: stage-1 KL .0283 against .0315 without, one run each)
    _o, _e = NEW[f"{_n}_f2s"]; NEW[f"{_n}_f2t"] = (dict(_o), dict(_e, bias=True, front=dict(_e["front"], in_norm=True)))
    # f2u: f2s + the input norm only (f2t's trunk biases are slow: a separate add and column sum per matmul). f2i: its stage-1 form (f2n + input norm)
    _o, _e = NEW[f"{_n}_f2s"]; NEW[f"{_n}_f2u"] = (dict(_o), dict(_e, front=dict(_e["front"], in_norm=True)))
    _o, _e = NEW[f"{_n}_f2n"]; NEW[f"{_n}_f2i"] = (dict(_o), dict(_e, front=dict(_e["front"], in_norm=True)))
    _o, _e = NEW[f"{_n}_f2s"]; NEW[f"{_n}_f2sb"] = (dict(_o), dict(_e, front=dict(_e["front"], bf16_res=True)))  # timing only: bf16 residual stream
